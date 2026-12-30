// Static PC decode: keep the last lease of each Bank, move earlier and
// phone Regions' sequence state to CPU contexts with identical layer bounds.
struct cycle_decode_state {
    std::vector<std::vector<uint8_t>> pc_kv;
    llama_token first = -1;
    int64_t export_us = 0;

    explicit cycle_decode_state(int stages) : pc_kv(stages) {}
};

static void decode_check_kv(runner & r, int tokens) {
    require(r.ctx && llama_memory_seq_pos_min(llama_get_memory(r.ctx.get()), 0) == 0 &&
            llama_memory_seq_pos_max(llama_get_memory(r.ctx.get()), 0) == tokens - 1,
            "decode KV positions do not cover prompt");
}

static std::vector<uint8_t> decode_export_kv(runner & r, int tokens) {
    require(bool(r.ctx), "missing KV source context");
    llama_synchronize(r.ctx.get());
    decode_check_kv(r, tokens);
    const size_t bytes = llama_state_seq_get_size(r.ctx.get(), 0);
    require(bytes > 0 && bytes <= (1ull << 30), "invalid decode KV export size");
    std::vector<uint8_t> state(bytes);
    require(llama_state_seq_get_data(r.ctx.get(), state.data(), state.size(), 0) == bytes,
            "failed to export decode KV");
    return state;
}

static void decode_import_kv(runner & r, const std::vector<uint8_t> & state, int tokens) {
    require(r.ctx && !state.empty(), "missing decode model or KV");
    llama_synchronize(r.ctx.get());
    llama_memory_clear(llama_get_memory(r.ctx.get()), false);
    require(llama_state_seq_set_data(r.ctx.get(), state.data(), state.size(), 0) == state.size(),
            "failed to import decode KV: check layer bounds, attention layout and KV type");
    decode_check_kv(r, tokens);
}

// The old activation stream must be completely drained before sending these
// frames. One frame per phone Region; no new socket or weight transmission.
static constexpr uint64_t decode_kv_magic = 0x4b564431u;

static void decode_send_phone_kv(connection & link, std::vector<std::unique_ptr<runner>> & phone, int total) {
    for (size_t p = 0; p < phone.size(); ++p) {
        const auto begin = ggml_time_us();
        auto state = decode_export_kv(*phone[p], total);
        const auto exported = ggml_time_us();
        uint64_t header[] = {decode_kv_magic, p, uint64_t(total), state.size()};
        link.transfer(header, sizeof(header), true);
        link.transfer(state.data(), state.size(), true);
        fprintf(stderr, "CYCLE_DECODE_KV role=phone p=%zu bytes=%zu export_ms=%.3f send_ms=%.3f\n",
                p, state.size(), (exported-begin)/1e3, (ggml_time_us()-exported)/1e3);
    }
}

static std::vector<uint8_t> decode_recv_phone_kv(connection & link, int p, int total, int dim, int n_layer) {
    uint64_t header[4]{};
    link.transfer(header, sizeof(header), false);
    // A conservative bound using full-width FP16 K and V, plus metadata.
    const uint64_t max_bytes = uint64_t(total)*dim*4*n_layer + (1ull << 20);
    require(header[0] == decode_kv_magic && header[1] == uint64_t(p) &&
            header[2] == uint64_t(total) && header[3] > 0 &&
            header[3] <= max_bytes && header[3] <= (1ull << 30),
            "invalid phone decode KV frame");
    std::vector<uint8_t> state(size_t(header[3]), uint8_t(0));
    link.transfer(state.data(), state.size(), false);
    return state;
}

static void cycle_decode_pc(connection & link, const std::vector<region> & regions, const cycle_topology & topology,
                            cycle_bank * slots, int count, cycle_decode_state & state,
                            const std::vector<std::unique_ptr<runner>> & canonical,
                            const std::vector<std::unique_ptr<runner>> & phone_cpu,
                            int total, int max_steps, bool cuda, runner * ref, bool equal_chunks) {
    const auto switch_start = ggml_time_us();
    const int stages = int(topology.gpu.size());
    std::vector<runner *> chain(regions.size(), nullptr);
    size_t pc_bytes = 0, phone_bytes = 0;
    int gpu_layers = 0, cpu_layers = 0;

    // Receive in the sender's order before local CPU restores, so phone
    // exports can run concurrently with the end of the GPU prefill.
    for (int p = 0; p < int(topology.phone.size()); ++p) {
        const int i = topology.phone[p];
        const auto begin = ggml_time_us();
        auto kv = decode_recv_phone_kv(link, p, total, phone_cpu[p]->dim, regions[i].size());
        const auto received = ggml_time_us();
        phone_bytes += kv.size();
        decode_import_kv(*phone_cpu[p], kv, total);
        chain[i] = phone_cpu[p].get();
        cpu_layers += regions[i].size();
        fprintf(stderr, "CYCLE_DECODE_KV role=pc p=%d bytes=%zu recv_ms=%.3f import_ms=%.3f\n",
                p, kv.size(), (received-begin)/1e3, (ggml_time_us()-received)/1e3);
    }
    for (int g = 0; g < stages; ++g) {
        const int i = topology.gpu[g];
        if (g + count >= stages) {
            require(bool(slots[g % count].active), "missing retained Bank lease");
            chain[i] = slots[g % count].active.get();
            decode_check_kv(*chain[i], total);
            (cuda ? gpu_layers : cpu_layers) += regions[i].size();
        } else {
            pc_bytes += state.pc_kv[g].size();
            decode_import_kv(*canonical[g], state.pc_kv[g], total);
            std::vector<uint8_t>().swap(state.pc_kv[g]);
            chain[i] = canonical[g].get();
            cpu_layers += regions[i].size();
        }
    }
    require(gpu_layers + cpu_layers == regions.back().hi &&
            std::all_of(chain.begin(), chain.end(), [](runner * r) { return r && r->ctx; }),
            "incomplete static decode placement");
    fprintf(stderr, "CYCLE_DECODE_LAYOUT cpu_layers=%d gpu_layers=%d phone_layers=0 retained_banks=%d weight_streaming=0\n",
            cpu_layers, gpu_layers, count);
    const auto switched = ggml_time_us();

    const auto * vocab = llama_model_get_vocab(chain.front()->model.get());
    auto token = state.first;
    require(token >= 0 && token < chain.front()->vocab, "missing first token from prefill");
    int steps = 0;
    int64_t decode_us = 0, first_step_us = 0;
    while (steps < max_steps && !llama_vocab_is_eog(vocab, token)) {
        const int pos = total + steps;
        const auto begin = ggml_time_us();
        float * out = nullptr;
        for (size_t i = 0; i < chain.size(); ++i) {
            out = chain[i]->run(pos, 1, i ? nullptr : &token, i ? out : nullptr, i + 1 != chain.size());
        }
        for (int v = 0; v < chain.front()->vocab; ++v) {
            require(std::isfinite(out[v]), "nonfinite static decode logit");
        }
        const llama_token next = llama_token(std::max_element(out, out + chain.front()->vocab) - out);
        const auto elapsed = ggml_time_us() - begin;
        if (!steps) { first_step_us = elapsed; }
        decode_us += elapsed;
        if (ref) { cycle_check(*ref, &token, pos, 1, out, equal_chunks); }
        ++steps;
        fprintf(stderr, "CYCLE_DECODE_TOKEN step=%d pos=%d input_id=%d next_id=%d step_ms=%.3f\n",
                steps, pos, token, next, elapsed/1e3);
        token = next;
    }
    fprintf(stderr, "CYCLE_DECODE_DONE prompt=%d first_id=%d requested=%d decode_steps=%d "
            "pc_kv_bytes=%zu phone_kv_bytes=%zu pc_export_ms=%.3f switch_ms=%.3f "
            "first_step_ms=%.3f decode_ms=%.3f decode_tps=%.3f eog=%d reference=%d\n",
            total, state.first, max_steps, steps, pc_bytes, phone_bytes, state.export_us/1e3,
            (switched-switch_start)/1e3, first_step_us/1e3, decode_us/1e3,
            decode_us ? steps*1e6/decode_us : 0.0, int(llama_vocab_is_eog(vocab, token)), int(bool(ref)));

    // The prepared model/buffer objects stay allocated for the next request.
    // Only these final leases and contexts are released, as in prefill-only.
    for (int g = stages - count; g < stages; ++g) {
        auto & slot = slots[g % count];
        llama_synchronize(slot.active->ctx.get());
        slot.active->ctx.reset();
        slot.active.reset();
    }
    // Clear CPU context sequences now; reusable models and contexts stay alive.
    for (int g = 0; g < stages - count; ++g) {
        llama_synchronize(canonical[g]->ctx.get());
        llama_memory_clear(llama_get_memory(canonical[g]->ctx.get()), false);
    }
    for (const auto & r : phone_cpu) {
        llama_synchronize(r->ctx.get());
        llama_memory_clear(llama_get_memory(r->ctx.get()), false);
    }
}

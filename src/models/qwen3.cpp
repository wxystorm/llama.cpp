#include "llama-hybrid.h"
#include "models.h"

#include <cstdlib>
#include <cstdio>

static int qwen3_ffn_chunk_count() {
    constexpr int default_chunks = 2;
    const char *  value          = std::getenv("LLAMA_CHUNKS");
    if (value == nullptr) {
        return default_chunks;
    }
    const int chunks = std::atoi(value);
    return chunks > 0 ? chunks : default_chunks;
}

static int qwen3_prefill_ffn_chunk_count() {
    const char * value = std::getenv("LLAMA_PREFILL_CHUNKS");
    return value == nullptr ? 0 : std::max(1, std::atoi(value));
}

void llama_model_qwen3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 28:
            type = hparams.n_embd == 1024 ? LLM_TYPE_0_6B : LLM_TYPE_1_7B;
            break;
        case 36:
            type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_8B;
            break;
        case 40:
            type = LLM_TYPE_14B;
            break;
        case 64:
            type = LLM_TYPE_32B;
            break;
        default:
            type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    // Interior cycle regions receive hidden rows directly. Retain the table
    // on a tied terminal head to support TENSOR_DUPLICATED.
    const bool skip_embedding = dual_begin() > 0 && (dual_split() > 0 ||
        (params.dual_pc_region && ml->get_weight("output.weight")));
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab },
                             skip_embedding ? TENSOR_SKIP : 0);

    // Skip remote blocks (including optional scales and packed QKV) before
    // creating tensors. Account for them like the loader's TENSOR_SKIP path.
    if (dual_split()) {
        for (const auto & entry : ml->weights_map) {
            int il = -1;
            if (std::sscanf(entry.first.c_str(), "blk.%d.", &il) == 1 && !owns_block(il)) {
                ml->size_data -= ggml_nbytes(entry.second.tensor);
                ++ml->n_created;
            }
        }
    }

    // output
    const int skip_head = dual_split() > 0 ? TENSOR_SKIP : 0;
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, skip_head);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | skip_head);
    // if output is NULL, init from the input tok embed
    if (!skip_head && output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // output rerank head
    cls_out = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_cls_out }, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        if (!owns_block(i)) {
            continue;
        }
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i), { n_embd, n_ff }, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen3::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    const bool stage_graph       = params.hybrid_layer_end >= 0;
    const int split = model.dual_split();
    GGML_ASSERT(!split || !stage_graph);
    const int  layer_begin       = stage_graph ? params.hybrid_layer_begin : model.dual_begin();
    const int  layer_end         = stage_graph ? params.hybrid_layer_end : (split > 0 ? split : n_layer);
    const bool hidden_input      = stage_graph && params.hybrid_hidden_input;
    const bool build_output_head = split <= 0 && (!stage_graph || params.hybrid_output_head);
    const bool embedding_only    = stage_graph && params.hybrid_embedding_only;
    // The terminal PC-only Head consumes a single Phone-produced l_out.
    // An empty layer interval is legal ONLY for the final RMSNorm/LM Head.
    const bool dual_head_only = split < 0 && layer_begin == n_layer;
    const bool head_only = layer_begin == n_layer && layer_end == n_layer &&
        build_output_head && !embedding_only &&
        ((stage_graph && hidden_input) || dual_head_only);

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);
    GGML_ASSERT(layer_begin >= 0 &&
                (layer_begin < layer_end || head_only) &&
                layer_end <= n_layer);
    GGML_ASSERT(layer_begin == 0 || hidden_input || split != 0);
    GGML_ASSERT(!build_output_head || layer_end == n_layer);
    GGML_ASSERT(!hidden_input || (ubatch.token == nullptr && ubatch.embd != nullptr));
    GGML_ASSERT(!embedding_only || (layer_begin == 0 && !hidden_input));

    if (head_only) {
        ggml_tensor * cur = build_inp_stage();
        if (dual_head_only) {
            cur = ggml_get_rows(ctx0, cur, build_inp_out_ids());
        }
        cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
        cb(cur, "result_norm", -1);
        res->t_embd = cur;
        cur = build_lora_mm(model.output, cur, model.output_s);
        cb(cur, "result_output", -1);
        res->t_logits = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = (hidden_input || !model.tok_embd) ? build_inp_stage() : build_inp_embd(model.tok_embd);

    // Region Ring GPU-first prelude: build only the token embedding on the
    // CPU-only worker. The real GPU stage is rebuilt with hidden_input=true.
    if (embedding_only) {
        if (!ggml_is_contiguous(inpL)) {
            inpL = ggml_cont(ctx0, inpL);
            cb(inpL, "embedding_prelude_cont", -1);
        }
        res->t_stage_output = inpL;
        ggml_build_forward_expand(gf, inpL);
        return;
    }

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_output_head ? build_inp_out_ids() : nullptr;

    // The outer Region Ring already supplies one causal token interval to
    // this stage.  When it contains one complete C2P -> Phone Full -> P2C
    // island, expose the Phone layer chain as one device-local RPC graph.
    // The existing Attention/KV inputs are created once above and reused
    // for every Phone layer in this interval; no per-layer host bounce.
    //
    // Opt in for Dense A/B validation.  Without this switch the previously
    // validated per-subgraph Dense path is unchanged.
    const char * dense_region_env =
        std::getenv("LLAMA_HYBRID_DENSE_PHONE_REGION");
    const bool dense_region_requested =
        dense_region_env != nullptr && std::atoi(dense_region_env) != 0;
    int dense_region_c2p = -1;
    int dense_region_p2c = -1;
    bool dense_region_unique = true;
    if (dense_region_requested && stage_graph) {
        for (int il = layer_begin; il < layer_end; ++il) {
            const auto mode = model.hybrid_layer_mode(il);
            if (mode == llama_hybrid_layer_mode::TENSOR_C2P) {
                if (dense_region_c2p >= 0) { dense_region_unique = false; }
                dense_region_c2p = il;
            } else if (mode == llama_hybrid_layer_mode::TENSOR_P2C) {
                if (dense_region_p2c >= 0) { dense_region_unique = false; }
                dense_region_p2c = il;
            }
        }
    }
    bool dense_region_phone_only =
        dense_region_unique && dense_region_c2p == layer_begin &&
        dense_region_p2c > dense_region_c2p + 1 &&
        dense_region_p2c == layer_end - 1;
    if (dense_region_phone_only) {
        for (int il = dense_region_c2p + 1;
                il < dense_region_p2c; ++il) {
            dense_region_phone_only =
                model.hybrid_layer_mode(il) ==
                    llama_hybrid_layer_mode::PHONE_ONLY &&
                cvec->tensor_for(il) == nullptr &&
                (size_t) il < cparams.embeddings_layer_inp.size() &&
                !cparams.embeddings_layer_inp[(size_t) il] &&
                dense_region_phone_only;
        }
    }
    const bool dense_region_active =
        dense_region_requested && stage_graph &&
        dense_region_phone_only && !build_output_head &&
        n_tokens > 1 && params.hybrid_chunk_tokens > 0 &&
        n_tokens <= params.hybrid_chunk_tokens &&
        ubatch.n_pos == 1 && ubatch.n_seqs_unq == 1 &&
        (!ubatch.equal_seqs() || ubatch.n_seqs == 1) &&
        model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
        loras->empty();
    if (dense_region_requested && stage_graph && n_tokens > 1) {
        LLAMA_LOG_ERROR(
            "[DENSE_PHONE_REGION_GRAPH] arch=qwen3 "
            "c2p=%d phone=[%d,%d) p2c=%d "
            "tokens=%lld outer_chunk=%d attention_inputs=1 "
            "kv_input_reuse=1 graph_per_chunk=1 "
            "status=%s\n",
            dense_region_c2p, dense_region_c2p + 1,
            dense_region_p2c, dense_region_p2c,
            (long long) n_tokens, params.hybrid_chunk_tokens,
            dense_region_active ? "READY" : "FALLBACK_LEGACY");
    }

    for (int il = layer_begin; il < layer_end; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn, model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s, Qcur, Kcur,
                             Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
            if (dense_region_active &&
                    il > dense_region_c2p && il < dense_region_p2c) {
                const std::string name =
                    "phone_region_attn_chunk_0";
                cb(cur, name.c_str(), il);
            } else {
                cb(cur, "attn_out", il);
            }
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const llama_hybrid_layer_mode hybrid_mode = model.hybrid_layer_mode(il);

        const int                     n_decode_chunks  = std::min<int64_t>(qwen3_ffn_chunk_count(), n_embd);
        // Match the validated MoE directional path: Region Ring stage
        // graphs carry their own macro chunk and fixed layouts intentionally
        // may not have a global Tensor runtime plan.  C2P/P2C must therefore
        // use the stage chunk first, falling back to the legacy global plan
        // only for non-stage/full-graph execution.
        const int planned_chunk_tokens =
            stage_graph && params.hybrid_chunk_tokens > 0 ?
                params.hybrid_chunk_tokens :
                llama_hybrid_runtime_prefill_chunk_tokens();
        const int n_prefill_chunks = planned_chunk_tokens > 0 ?
            (cur->ne[1] + planned_chunk_tokens - 1) / planned_chunk_tokens :
            std::min<int64_t>(qwen3_prefill_ffn_chunk_count(), cur->ne[1]);
        const bool use_decode_chunked_ffn = n_tokens == 1 && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                                            hybrid_mode == llama_hybrid_layer_mode::TENSOR_SPLIT &&
                                            n_decode_chunks >= 1 && loras->empty() && cvec->tensor_for(il) == nullptr;
        const bool use_prefill_chunked_ffn = n_tokens > 1 && cur->ne[1] > 1 &&
                                             model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                                             llama_hybrid_layer_mode_uses_split_ffn_chunks(hybrid_mode) &&
                                             n_prefill_chunks >= 1 && loras->empty() && cvec->tensor_for(il) == nullptr;

        if (stage_graph &&
                llama_hybrid_layer_mode_directional_tensor(hybrid_mode) &&
                std::getenv("GGML_META_PIPELINE_DEBUG") != nullptr) {
            LLAMA_LOG_ERROR(
                "[DENSE_DIRECTIONAL_STAGE] arch=qwen3 layer=%d "
                "layers=[%d,%d) tokens=%lld outer_chunk=%d "
                "planned_chunk=%d n_prefill_chunks=%d chunked=%d status=READY\n",
                il, layer_begin, layer_end, (long long) n_tokens,
                params.hybrid_chunk_tokens,
                planned_chunk_tokens,
                n_prefill_chunks,
                use_prefill_chunked_ffn ? 1 : 0);
        }


        if (use_decode_chunked_ffn) {
            ggml_tensor * ffn_hidden = build_ffn(cur, model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
                                                 model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s, nullptr,
                                                 nullptr, nullptr, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            std::vector<ggml_tensor *> chunks;
            chunks.reserve(n_decode_chunks);
            for (int i = 0; i < n_decode_chunks; ++i) {
                const int64_t offset = n_embd * i / n_decode_chunks;
                const int64_t end    = n_embd * (i + 1) / n_decode_chunks;
                const int64_t length = end - offset;
                ggml_tensor * down =
                    ggml_view_2d(ctx0, model.layers[il].ffn_down, model.layers[il].ffn_down->ne[0], length,
                                 model.layers[il].ffn_down->nb[1], offset * model.layers[il].ffn_down->nb[1]);
                ggml_tensor *     out        = build_lora_mm(down, ffn_hidden);
                const std::string chunk_name = "ffn_down_chunk_" + std::to_string(i);
                cb(out, chunk_name.c_str(), il);
                if (model.layers[il].ffn_down_s != nullptr) {
                    out = ggml_mul(ctx0, out, model.layers[il].ffn_down_s);
                }
                ggml_tensor * residual =
                    ggml_view_2d(ctx0, ffn_inp, length, ffn_inp->ne[1], ffn_inp->nb[1], offset * ffn_inp->nb[0]);
                chunks.push_back(ggml_add(ctx0, out, residual));
            }
            cur = chunks[0];
            for (int i = 1; i < n_decode_chunks; ++i) {
                cur = ggml_concat(ctx0, cur, chunks[i], 0);
            }
        } else if (use_prefill_chunked_ffn) {
            std::vector<ggml_tensor *> chunks;
            chunks.reserve(n_prefill_chunks);
            const std::vector<int> chunk_sizes = planned_chunk_tokens > 0 ?
                llama_hybrid_split_by_chunk_size((int) cur->ne[1], planned_chunk_tokens) :
                llama_hybrid_split_chunks((int) cur->ne[1], n_prefill_chunks);
            GGML_ASSERT((int) chunk_sizes.size() == n_prefill_chunks);
            int64_t token_begin = 0;
            for (int i = 0; i < n_prefill_chunks; ++i) {
                const int64_t token_count = chunk_sizes[i];
                const int64_t token_end   = token_begin + token_count;
                GGML_ASSERT(token_count > 0);
                ggml_tensor * norm_chunk =
                    ggml_view_2d(ctx0, cur, cur->ne[0], token_count, cur->nb[1], token_begin * cur->nb[1]);
                const std::string norm_name = "prefill_ffn_norm_chunk_" + std::to_string(i);
                if (llama_hybrid_layer_mode_directional_tensor(hybrid_mode)) {
                    norm_chunk->flags |= GGML_TENSOR_FLAG_META_SEND_READY;
                }
                cb(norm_chunk, norm_name.c_str(), il);
                ggml_tensor * down_chunk =
                    build_ffn(norm_chunk, model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
                              model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s, model.layers[il].ffn_down,
                              NULL, model.layers[il].ffn_down_s, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                const std::string down_name = "prefill_ffn_down_chunk_" + std::to_string(i);
                if (llama_hybrid_layer_mode_directional_tensor(hybrid_mode)) {
                    down_chunk->flags |= GGML_TENSOR_FLAG_META_SEND_PARTIAL;
                }
                cb(down_chunk, down_name.c_str(), il);
                chunks.push_back(down_chunk);
                token_begin = token_end;
            }
            cur = chunks.back();
            for (int i = (int) chunks.size() - 2; i >= 0; --i) {
                cur = ggml_concat(ctx0, chunks[i], cur, 1);
            }
            cur = ggml_add(ctx0, cur, ffn_inp);
        } else {
            cur = build_ffn(cur, model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s, model.layers[il].ffn_gate,
                            NULL, model.layers[il].ffn_gate_s, model.layers[il].ffn_down, NULL,
                            model.layers[il].ffn_down_s, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cur = ggml_add(ctx0, cur, ffn_inp);
        }
        cb(cur, "ffn_out", il);

        cur = build_cvec(cur, il);
        if (dense_region_active && il == dense_region_p2c - 1) {
            // Meta recognizes this exact terminal and submits all Phone
            // Attention/FFN subgraphs for this interval as one RPC graph.
            // Keep the P2C input as a distinct zero-copy l_out alias: the
            // following Attention remains Phone-owned, while its READY and
            // PARTIAL transmissions retain the existing Dense protocol.
            cb(cur, "phone_region_chunk_end_0", il);
            ggml_build_forward_expand(gf, cur);
            ggml_tensor * region_output = ggml_view_2d(
                ctx0, cur, cur->ne[0], cur->ne[1], cur->nb[1], 0);
            cb(region_output, "l_out", il);
            inpL = region_output;
        } else {
            cb(cur, "l_out", il);
            inpL = cur;
        }
    }
    cur = inpL;

    if (split > 0) {
        // Raw residual stream, before output RMSNorm. Return every row.
        res->t_embd = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }
    if (!build_output_head) {
        res->t_stage_output = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

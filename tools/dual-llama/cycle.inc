// Included inside dual.cpp's anonymous namespace. One prefill, dense Qwen3.
struct region {
    int lo, hi;

    int size() const { return hi - lo; }
};

static std::vector<region> parse_layout(const std::string & spec) {
    std::vector<region> regions;
    size_t              i  = 0;
    int                 lo = 0;
    for (;;) {
        require(i < spec.size() && spec[i++] == (regions.size() % 2 ? 'P' : 'G'), "expected G,P,...,G");
        const auto start = i;
        while (i < spec.size() && spec[i] >= '0' && spec[i] <= '9') {
            ++i;
        }
        const int n = number(spec.substr(start, i - start).c_str(), 1, 1024);
        require(lo + n <= 1024, "too many blocks");
        regions.push_back({ lo, lo + n });
        lo += n;
        if (i == spec.size()) {
            break;
        }
        require(spec[i++] == ',', "expected comma");
    }
    require(regions.size() >= 3 && regions.size() % 2, "layout must start and finish on PC");
    return regions;
}

struct cycle_bank {
    ggml_backend_buffer_t                weights = nullptr;
    std::unique_ptr<runner>              active;
    std::future<std::unique_ptr<runner>> loading;

    ~cycle_bank() {
        if (loading.valid()) {
            loading.wait();
            loading = {};
        }
        active.reset();
        if (weights) {
            ggml_backend_buffer_free(weights);
        }
    }
};

struct packet {
    uint32_t           region_id, pos, n;
    std::vector<float> hidden;

    void transfer(connection & link, bool send) {
        uint32_t hdr[] = { region_id, pos, n };
        link.transfer(hdr, sizeof(hdr), send);
        require(hdr[0] == region_id && hdr[1] == pos && hdr[2] == n, "cycle response mismatch");
        link.transfer(hidden.data(), hidden.size() * sizeof(float), send);
    }
};

// A single socket owner overlaps one complete phone transaction with PC compute.
struct cycle_link {
    connection &                    link;
    std::mutex                      mutex;
    std::condition_variable         changed;
    std::deque<packet>              pending;
    std::vector<std::deque<packet>> ready;
    std::exception_ptr              error;
    bool                            stop = false;
    std::thread                     worker;

    cycle_link(connection & link, size_t count) : link(link), ready(count), worker([this] { work(); }) {}

    ~cycle_link() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        changed.notify_all();
#ifdef _WIN32
        shutdown(link.fd, SD_BOTH);
#else
        shutdown(link.fd, SHUT_RDWR);
#endif
        worker.join();
    }

    void work() {
        try {
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] { return stop || !pending.empty(); });
                if (stop) {
                    return;
                }
                packet job = std::move(pending.front());
                pending.pop_front();
                lock.unlock();
                const auto start = ggml_time_us();
                job.transfer(link, true);
                job.transfer(link, false);
                fprintf(stderr, "CYCLE_RPC region=%u pos=%u roundtrip_ms=%.3f\n", job.region_id, job.pos,
                        (ggml_time_us() - start) / 1e3);
                lock.lock();
                ready[job.region_id + 1].push_back(std::move(job));
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            error = std::current_exception();
            changed.notify_all();
        }
    }
};

static void cycle_check(runner & ref, llama_token * ids, int pos, int n, const float * scores) {
    const float * expected = ref.run(pos, n, ids, nullptr, false);
    double        diff = 0, norm = 0;
    for (int i = 0; i < ref.vocab; ++i) {
        const double d = double(scores[i]) - expected[i];
        diff += d * d;
        norm += double(expected[i]) * expected[i];
    }
    const double rel = sqrt(diff / std::max(norm, 1e-20));
    fprintf(stderr, "CYCLE_CHECK pos=%d n=%d rel_l2=%.8g\n", pos, n, rel);
    require(rel <= 1e-4, "cycle logits mismatch");
}

static int cycle_run(int argc, char ** argv) {
    const bool pc    = !strcmp(argv[1], "cycle-pc");
    const bool check = pc && argc == 11 && !strcmp(argv[10], "--check");
    require(pc ? (argc == 10 || check) : argc == 8,
            "cycle-phone MODEL LAYOUT IP PORT THREADS SESSIONS | cycle-pc MODEL LAYOUT IP PORT THREADS cpu|cuda BANKS "
            "PROMPT [--check]");
    const auto regions  = parse_layout(argv[3]);
    const int  port     = number(argv[5], 1, 65535);
    const int  threads  = number(argv[6], 1, 256);
    const int  sessions = pc ? 0 : number(argv[7], 0, 16);
    const bool cuda     = pc && !strcmp(argv[7], "cuda");
    require(!pc || cuda || !strcmp(argv[7], "cpu"), "expected cpu or cuda");
    const int                            count      = pc ? number(argv[8], 1, 2) : 0;
    const auto                           cold_start = ggml_time_us();
    int64_t                              load_us    = 0;
    const int                            stages     = int(regions.size() / 2) + 1;
    const int                            layers     = regions.back().hi;
    std::vector<std::unique_ptr<runner>> phone(stages - 1);
    std::mutex                           loader;
    cycle_bank                           slots[2];
    auto                                 load = [&](int g) {
        auto &                      slot  = slots[g % count];
        const auto                  r     = regions[2 * g];
        const int                   split = g + 1 == stages ? -r.lo : r.hi;
        std::lock_guard<std::mutex> lock(loader);
        const auto                  start = ggml_time_us();
        auto m = std::make_unique<runner>(argv[2], split, threads, cuda ? r.size() : 0, 0, split > 0 ? r.lo : 0, 0,
                                          &slot.weights, true);
        require(llama_model_n_layer(m->model.get()) == layers, "layout does not cover model");
        require(slot.weights, "missing weight bank");
        const auto end = ggml_time_us();
        load_us += end - start;
        fprintf(stderr, "CYCLE_LOAD g=%d bank=%d layers=%d..%d begin_us=%lld end_us=%lld load_ms=%.3f bytes=%zu\n", g,
                g % count, r.lo, r.hi - 1, (long long) start, (long long) end, (end - start) / 1e3,
                ggml_backend_buffer_get_size(slot.weights));
        return m;
    };
    if (pc) {
        for (int i = 0; i < count; ++i) {
            slots[i].active = load(i);
        }
    } else {
        int offset = 0;
        for (int i = 0; i < stages - 1; ++i) {
            const auto r = regions[2 * i + 1];
            require(sessions <= r.size(), "sessions must fit every P region");
            phone[i] =
                std::make_unique<runner>(argv[2], r.hi, threads, sessions ? r.size() : 0, sessions, r.lo, offset);
            require(llama_model_n_layer(phone[i]->model.get()) == layers, "layout does not cover model");
            if (sessions) {
                offset = (offset + r.size()) % sessions;
            }
        }
    }
    const auto preload_us = ggml_time_us() - cold_start;
    fprintf(stderr, "CYCLE_PLAN role=%s layout=%s banks=%d sessions=%d preload_ms=%.3f\n", argv[1], argv[3], count,
            sessions, preload_us / 1e3);
    runner &                 first = pc ? *slots[0].active : *phone[0];
    const int                dim = first.dim, vocab = first.vocab;
    const uint64_t           size = llama_model_size(first.model.get());
    std::vector<llama_token> tokens(capacity);
    int                      total = 0;
    if (pc) {
        total = llama_tokenize(llama_model_get_vocab(first.model.get()), argv[9], int(strlen(argv[9])), tokens.data(),
                               capacity, true, true);
        require(total > 0 && total <= capacity, "invalid prompt length");
    }
    std::unique_ptr<runner> ref;
    if (check) {
        ref = std::make_unique<runner>(argv[2], 0, threads, 0);
    }
    connection link;
    link.open(argv[4], port, !pc);
    int one = 1;
    require(setsockopt(link.fd, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one)) == 0,
            "cannot set TCP_NODELAY");
    std::vector<uint32_t> hello = { 0x43594331,           uint32_t(dim), uint32_t(vocab), uint32_t(size),
                                    uint32_t(size >> 32), chunk,         capacity,        uint32_t(regions.size()),
                                    uint32_t(total) };
    auto                  peer  = hello;
    link.transfer(hello.data(), hello.size() * 4, true);
    link.transfer(peer.data(), peer.size() * 4, false);
    require(std::equal(hello.begin(), hello.end() - 1, peer.begin()), "cycle model/protocol mismatch");
    if (!pc) {
        require(peer.back() && peer.back() <= capacity, "invalid prompt size");
        total = int(peer.back());
    }
    hello.clear();
    for (auto r : regions) {
        hello.push_back(r.hi);
    }
    peer = hello;
    link.transfer(hello.data(), hello.size() * 4, true);
    link.transfer(peer.data(), peer.size() * 4, false);
    require(peer == hello, "cycle layout mismatch");
    const auto       start = ggml_time_us();
    std::vector<int> progress(stages);
    if (!pc) {
        std::vector<float> buf(size_t(chunk) * dim);
        for (int left = (stages - 1) * ((total + chunk - 1) / chunk); left; --left) {
            uint32_t hdr[3];
            link.transfer(hdr, sizeof(hdr), false);
            require(hdr[0] < phone.size(), "bad phone region");
            const int i = int(hdr[0]), pos = progress[i];
            const int n = std::min(chunk, total - pos);
            require(n && hdr[1] == uint32_t(pos) && hdr[2] == uint32_t(n), "bad phone position");
            link.transfer(buf.data(), size_t(n) * dim * 4, false);
            const auto begin = ggml_time_us();
            float *    out   = phone[i]->run(pos, n, nullptr, buf.data(), true);
            fprintf(stderr, "CYCLE_PHONE p=%d pos=%d n=%d compute_ms=%.3f\n", i, pos, n,
                    (ggml_time_us() - begin) / 1e3);
            link.transfer(hdr, sizeof(hdr), true);
            link.transfer(out, size_t(n) * dim * 4, true);
            progress[i] += n;
        }
        fprintf(stderr, "CYCLE_DONE phone tokens=%d\n", total);
        return 0;
    }
    cycle_link  io(link, stages);
    llama_token next         = -1;
    int64_t     bank_wait_us = 0;
    int         owner[]      = { 0, 1 };
    while (progress.back() < total) {
        int    g = -1;
        packet job{};
        {
            std::unique_lock<std::mutex> lock(io.mutex);
            for (;;) {
                if (io.error) {
                    std::rethrow_exception(io.error);
                }
                int waiting = -1;
                for (int i = 0; i < stages; ++i) {
                    if (progress[i] == total || owner[i % count] != i || (i && io.ready[i].empty())) {
                        continue;
                    }
                    auto & slot = slots[i % count];
                    if (slot.loading.valid() &&
                        slot.loading.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                        if (waiting < 0) {
                            waiting = i;
                        }
                        continue;
                    }
                    g = i;
                    break;
                }
                if (g >= 0) {
                    break;
                }
                if (waiting >= 0) {
                    lock.unlock();
                    const auto before = ggml_time_us();
                    slots[waiting % count].loading.wait();
                    bank_wait_us += ggml_time_us() - before;
                    lock.lock();
                } else {
                    io.changed.wait(lock);
                }
            }
            if (g) {
                job = std::move(io.ready[g].front());
                io.ready[g].pop_front();
            }
        }
        auto & slot = slots[g % count];
        if (slot.loading.valid()) {
            slot.active = slot.loading.get();
        }
        auto &     local = *slot.active;
        const bool last  = g + 1 == stages;
        const auto r     = regions[2 * g];
        const int  pos = progress[g], n = std::min(chunk, total - pos);
        require(!g || (job.pos == uint32_t(pos) && job.n == uint32_t(n)), "out-of-order hidden rows");
        if (!local.ctx) {
            local.initialize(threads, cuda ? r.size() : 0, last ? -r.lo : r.hi);
        }
        const auto begin = ggml_time_us();
        float *    out   = local.run(pos, n, g ? nullptr : tokens.data() + pos, g ? job.hidden.data() : nullptr, !last);
        fprintf(stderr, "CYCLE_PC g=%d bank=%d pos=%d n=%d begin_us=%lld end_us=%lld\n", g, g % count, pos, n,
                (long long) begin, (long long) ggml_time_us());
        if (last) {
            if (ref) {
                cycle_check(*ref, tokens.data() + pos, pos, n, out);
            }
            for (int k = 0; k < vocab; ++k) {
                require(std::isfinite(out[k]), "nonfinite logit");
            }
            next = llama_token(std::max_element(out, out + vocab) - out);
        } else {
            job.region_id = g;
            job.pos       = pos;
            job.n         = n;
            job.hidden.assign(out, out + size_t(n) * dim);
            std::lock_guard<std::mutex> lock(io.mutex);
            io.pending.push_back(std::move(job));
            io.changed.notify_all();
        }
        progress[g] += n;
        if (progress[g] == total) {
            // All outputs have been materialized. No decode KV survives this one-shot request.
            llama_synchronize(local.ctx.get());
            slot.active.reset();
            const int refill = g + count;
            owner[g % count] = refill;
            if (refill < stages) {
                if (count == 1) {
                    const auto before = ggml_time_us();
                    slot.active       = load(refill);
                    bank_wait_us += ggml_time_us() - before;
                } else {
                    slot.loading = std::async(std::launch::async, load, refill);
                }
            }
        }
    }
    const auto elapsed = ggml_time_us() - start;
    fprintf(stderr,
            "CYCLE_DONE pc tokens=%d first_id=%d banks=%d prefill_ms=%.3f tps=%.3f "
            "preload_plus_prefill_ms=%.3f pc_cold_ms=%.3f load_sum_ms=%.3f bank_wait_ms=%.3f\n",
            total, next, count, elapsed / 1e3, total * 1e6 / elapsed, (preload_us + elapsed) / 1e3,
            (start - cold_start + elapsed) / 1e3, load_us / 1e3, bank_wait_us / 1e3);
    return 0;
}

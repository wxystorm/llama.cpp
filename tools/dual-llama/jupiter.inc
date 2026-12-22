// Jupiter: one contiguous CPU/CUDA prefix, one Phone suffix, one PC head.
// Different sequence cuts are supplied by Jupiter's unchanged Python DP.
struct jup_job {
    int index = 0;
    std::vector<float> hidden;
    int64_t service_us = 0;
};

static std::vector<int> jup_cuts(const std::string & s, int maximum) {
    std::vector<int> result;
    std::istringstream in(s);
    std::string x;
    while (std::getline(in, x, ',')) {
        result.push_back(number(x.c_str(), 1, maximum));
    }
    require(!result.empty() && result.size() <= 16, "invalid Jupiter chunk count");
    return result;
}

static std::vector<llama_token> jup_tokens(runner & r, const std::string & path, int limit) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "cannot open Jupiter prompt");
    std::string prompt((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (prompt.compare(0, 3, "\xef\xbb\xbf") == 0) { prompt.erase(0, 3); }
    const auto * vocab = llama_model_get_vocab(r.model.get());
    std::vector<llama_token> ids(capacity);
    int n = llama_tokenize(vocab, prompt.data(), int(prompt.size()), ids.data(), capacity, true, true);
    if (n < 0 && limit) {
        ids.resize(-n);
        n = llama_tokenize(vocab, prompt.data(), int(prompt.size()), ids.data(), int(ids.size()), true, true);
    }
    require(n > 0 && (limit ? n >= limit : n <= capacity), "invalid Jupiter prompt length");
    ids.resize(limit ? limit : n);
    return ids;
}

static std::unique_ptr<runner> jup_model(const char * path, int split, int begin, int threads,
                                         int ngl, int sessions, bool pc, bool mmap, bool cuda_backend = false) {
    auto r = std::make_unique<runner>(path, split, threads, ngl, sessions, begin, 0, nullptr, pc,
                                      nullptr, true, false, sessions, pc && mmap, true, cuda_backend);
    r->initialize(threads, ngl, split);
    return r;
}

static void jup_reset(runner & r) {
    llama_memory_clear(llama_get_memory(r.ctx.get()), false);
}

static void jup_phone_request(connection & link, runner & phone, const std::vector<int> & cuts, int window) {
    const int count = int(cuts.size()), dim = phone.dim;
    std::deque<jup_job> input, output;
    cycle_workers io(link);
    io.start([&] {
        for (int i = 0; i < count; ++i) {
            jup_job job;
            job.index = i;
            job.hidden.resize(size_t(cuts[i]) * dim);
            link.transfer(job.hidden.data(), job.hidden.size() * sizeof(float), false);
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || input.size() < size_t(window); });
            io.check();
            input.push_back(std::move(job));
            io.changed.notify_all();
        }
    }, [&] {
        for (int i = 0; i < count; ++i) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !output.empty(); });
            io.check();
            auto job = std::move(output.front());
            output.pop_front();
            lock.unlock();
            require(job.index == i, "Jupiter Phone output order");
            uint32_t hdr[] = {uint32_t(i), uint32_t(cuts[i])};
            link.transfer(hdr, sizeof(hdr), true);
            link.transfer(&job.service_us, sizeof(job.service_us), true);
            if (i + 1 == count) {
                link.transfer(job.hidden.data(), size_t(dim) * sizeof(float), true);
            }
        }
    });
    int pos = 0;
    for (int i = 0; i < count; ++i) {
        std::unique_lock<std::mutex> lock(io.mutex);
        io.changed.wait(lock, [&] { return io.stop || !input.empty(); });
        io.check();
        auto job = std::move(input.front());
        input.pop_front();
        io.changed.notify_all();
        lock.unlock();
        require(job.index == i, "Jupiter Phone input order");
        const auto start = ggml_time_us();
        const float * out = phone.run(pos, cuts[i], nullptr, job.hidden.data(), true);
        if (i + 1 == count) {
            std::copy_n(out + size_t(cuts[i]-1) * dim, dim, job.hidden.data());
            job.hidden.resize(dim);
        } else {
            job.hidden.clear();
        }
        job.service_us = std::max<int64_t>(1, ggml_time_us() - start);
        pos += cuts[i];
        lock.lock();
        output.push_back(std::move(job));
        io.changed.notify_all();
    }
    io.finish();
}

static void jup_pc_request(connection & link, runner * cpu, runner & gpu, runner & head, runner * ref,
                           std::vector<llama_token> & ids, const std::vector<int> & cuts, bool profile, bool pipeline_cpu) {
    const int count = int(cuts.size()), dim = gpu.dim, total = int(ids.size());
    int sum = 0;
    for (int x : cuts) { sum += x; }
    require(sum == total, "Jupiter cuts do not match prompt");
    const int window = profile ? 1 : 2;
    jup_reset(gpu);
    if (cpu) { jup_reset(*cpu); }
    jup_reset(head);
    uint32_t hdr[] = {uint32_t(count), uint32_t(window), uint32_t(total)};
    link.transfer(hdr, sizeof(hdr), true);
    std::vector<uint32_t> wire(cuts.begin(), cuts.end());
    link.transfer(wire.data(), wire.size() * sizeof(uint32_t), true);
    uint32_t ready = 0;
    link.transfer(&ready, sizeof(ready), false);
    require(ready == 1, "Jupiter Phone not ready");

    // Offline DP uses two physical stages. Historical per-prompt DP can
    // pipeline CPU and CUDA separately. TCP/Phone runs independently.
    std::vector<int64_t> cpu_us(count), gpu_us(count), phone_us(count);
    std::vector<float> last(dim);
    std::deque<jup_job> pending, cpu_ready;
    int admitted = 0, completed = 0;
    cycle_workers io(link);
    const auto start = ggml_time_us();
    io.start([&] {
        for (int i = 0; i < count; ++i) {
            uint32_t ack[2];
            link.transfer(ack, sizeof(ack), false);
            require(ack[0] == uint32_t(i) && ack[1] == uint32_t(cuts[i]), "Jupiter ack mismatch");
            link.transfer(&phone_us[i], sizeof(int64_t), false);
            require(phone_us[i] > 0, "missing Jupiter Phone service");
            if (i + 1 == count) { link.transfer(last.data(), size_t(dim) * sizeof(float), false); }
            std::lock_guard<std::mutex> lock(io.mutex);
            ++completed;
            io.changed.notify_all();
        }
    }, [&] {
        for (int i = 0; i < count; ++i) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !pending.empty(); });
            io.check();
            auto job = std::move(pending.front());
            pending.pop_front();
            lock.unlock();
            require(job.index == i, "Jupiter send order");
            link.transfer(job.hidden.data(), job.hidden.size() * sizeof(float), true);
        }
    });
    std::thread cpu_worker;
    if (cpu && pipeline_cpu && !profile) {
        cpu_worker = std::thread([&] { io.guarded([&] {
            int pos = 0;
            for (int i = 0; i < count; ++i) {
                std::unique_lock<std::mutex> lock(io.mutex);
                io.changed.wait(lock, [&] { return io.stop || cpu_ready.size() < size_t(window); });
                io.check();
                lock.unlock();
                const auto t = ggml_time_us();
                const float * out = cpu->run(pos, cuts[i], ids.data()+pos, nullptr, true);
                jup_job job;
                job.index = i;
                job.hidden.assign(out, out + size_t(cuts[i])*dim);
                cpu_us[i] = std::max<int64_t>(1, ggml_time_us()-t);
                pos += cuts[i];
                lock.lock();
                cpu_ready.push_back(std::move(job));
                io.changed.notify_all();
            }
        }); });
    }
    int pos = 0;
    try {
        for (int i = 0; i < count; ++i) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || (admitted-completed < window &&
                                (!cpu_worker.joinable() || !cpu_ready.empty())); });
            io.check();
            ++admitted;
            jup_job cpu_output;
            if (cpu_worker.joinable()) {
                cpu_output = std::move(cpu_ready.front());
                cpu_ready.pop_front();
                require(cpu_output.index == i, "Jupiter CPU output order");
                io.changed.notify_all();
            }
            lock.unlock();
            const int n = cuts[i];
            float * hidden = nullptr;
            if (cpu_worker.joinable()) {
                hidden = cpu_output.hidden.data();
            } else if (cpu) {
                auto t = ggml_time_us();
                hidden = cpu->run(pos, n, ids.data() + pos, nullptr, true);
                cpu_us[i] = std::max<int64_t>(1, ggml_time_us() - t);
            }
            auto t = ggml_time_us();
            float * out = gpu.run(pos, n, cpu ? nullptr : ids.data() + pos, hidden, true);
            jup_job job;
            job.index = i;
            job.hidden.assign(out, out + size_t(n) * dim);
            gpu_us[i] = std::max<int64_t>(1, ggml_time_us() - t);
            pos += n;
            lock.lock();
            pending.push_back(std::move(job));
            io.changed.notify_all();
        }
        if (cpu_worker.joinable()) { cpu_worker.join(); }
    } catch (...) {
        io.cancel();
        if (cpu_worker.joinable()) { cpu_worker.join(); }
        throw;
    }
    io.finish();
    const auto head_begin = ggml_time_us();
    float * scores = head.run(0, 1, nullptr, last.data(), false);
    const auto end = ggml_time_us();
    for (int i = 0; i < head.vocab; ++i) { require(std::isfinite(scores[i]), "nonfinite Jupiter logit"); }
    const int first = int(std::max_element(scores, scores + head.vocab) - scores);
    if (ref) {
        jup_reset(*ref);
        int y = 0;
        for (int x : cuts) {
            if (y+x == total) { cycle_check(*ref, ids.data()+y, y, x, scores, true); }
            else { ref->run(y, x, ids.data()+y, nullptr, false); }
            y += x;
        }
    }
    pos = 0;
    if (profile) {
        for (int i = 0; i < count; ++i) {
            printf("JUPITER_DUAL_SAMPLE x=%d y=%d cpu_ms=%.3f cuda_ms=%.3f phone_ms=%.3f\n",
                   cuts[i], pos, cpu_us[i]/1e3, gpu_us[i]/1e3, phone_us[i]/1e3);
            pos += cuts[i];
        }
    }
    std::string applied;
    for (int x : cuts) { applied += (applied.empty() ? "" : ",") + std::to_string(x); }
    printf("JUPITER_DUAL_DONE tokens=%d chunks=%d cuts=%s prefill_ms=%.3f prefill_tps=%.6f head_ms=%.3f first_id=%d\n",
            total, count, applied.c_str(), (end-start)/1e3, total*1e6/(end-start), (end-head_begin)/1e3, first);
    fflush(stdout);
}

static int jupiter_run(int argc, char ** argv) {
    const bool pc = !strcmp(argv[1], "jupiter-pc");
    require(pc ? (argc == 13 || (argc == 14 && !strcmp(argv[13], "--check"))) : argc == 11,
            "jupiter-pc MODEL C G P IP PORT THREADS cuda|cpu MAX_CHUNK MMAP SESSIONS [--check] | "
            "jupiter-phone MODEL C G P IP PORT THREADS SESSIONS MAX_CHUNK");
    const int c = number(argv[3], 0, 1024), g = number(argv[4], 1, 1024), p = number(argv[5], 1, 1024);
    const int layers = c+g+p, port = number(argv[7], 1, 65535), threads = number(argv[8], 1, 256);
    const bool cuda = pc && !strcmp(argv[9], "cuda");
    require(!pc || cuda || !strcmp(argv[9], "cpu"), "expected cuda or cpu");
    const bool mmap = pc && number(argv[11], 0, 1);
    const int sessions = number(argv[pc ? 12 : 9], 0, 4);
    require(sessions <= p, "too many HTP sessions");
    const int maximum = number(argv[10], 1, capacity);
    chunk = maximum;
    std::unique_ptr<runner> cpu, gpu, phone, head, ref;
    if (pc) {
        if (c) { cpu = jup_model(argv[2], c, 0, threads, 0, 0, true, mmap, cuda); }
        gpu = jup_model(argv[2], c+g, c, threads, cuda ? g : 0, 0, true, mmap);
        chunk = 1;
        head = jup_model(argv[2], -layers, 0, threads, 0, 0, true, mmap, cuda);
        chunk = maximum;
        if (argc == 14) { ref = std::make_unique<runner>(argv[2], 0, threads, 0); }
    } else {
        phone = jup_model(argv[2], layers, c+g, threads, sessions ? p : 0, sessions, false, false);
    }
    runner & local = pc ? *gpu : *phone;
    require(llama_model_n_layer(local.model.get()) == layers, "Jupiter layout must cover all layers");
    fprintf(stderr, "JUPITER_DUAL_LAYOUT C=%d G=%d P=%d sessions=%d mmap=%d max_chunk=%d\n",
            c, g, p, sessions, int(mmap), maximum);
    connection link;
    link.open(argv[6], port, !pc);
    int one = 1;
    require(setsockopt(link.fd, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one)) == 0, "TCP_NODELAY failed");
    const uint64_t size = llama_model_size(local.model.get());
    uint32_t hello[] = {0x4a555031, uint32_t(c), uint32_t(g), uint32_t(p), uint32_t(local.dim),
                        uint32_t(local.vocab), uint32_t(size), uint32_t(size>>32), uint32_t(maximum), uint32_t(sessions)};
    auto peer = std::vector<uint32_t>(sizeof(hello)/sizeof(uint32_t));
    link.transfer(hello, sizeof(hello), true);
    link.transfer(peer.data(), sizeof(hello), false);
    require(!memcmp(hello, peer.data(), sizeof(hello)), "Jupiter model/layout mismatch");
    if (!pc) {
        for (;;) {
            uint32_t hdr[3];
            link.transfer(hdr, sizeof(hdr), false);
            if (!hdr[0]) { break; }
            require(hdr[0] <= 16 && hdr[1] >= 1 && hdr[1] <= 2 && hdr[2] <= capacity, "invalid Jupiter request");
            std::vector<uint32_t> wire(hdr[0]);
            link.transfer(wire.data(), wire.size()*sizeof(uint32_t), false);
            std::vector<int> cuts;
            unsigned total = 0;
            for (auto x : wire) {
                require(x && x <= uint32_t(maximum), "invalid Jupiter width");
                cuts.push_back(int(x)); total += x;
            }
            require(total == hdr[2], "Jupiter token count mismatch");
            jup_reset(*phone);
            uint32_t ready = 1;
            link.transfer(&ready, sizeof(ready), true);
            jup_phone_request(link, *phone, cuts, int(hdr[1]));
        }
        return 0;
    }
    printf("JUPITER_DUAL_READY\n"); fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "STOP") { break; }
        std::istringstream in(line);
        std::string cmd, mode, limit, cuts, path;
        std::getline(in, cmd, '\t');
        if (cmd == "COUNT") {
            std::getline(in, path);
            auto ids = jup_tokens(local, path, 0);
            printf("JUPITER_DUAL_COUNT tokens=%zu\n", ids.size()); fflush(stdout);
        } else {
            require(cmd == "RUN" && bool(std::getline(in, mode, '\t')) &&
                    bool(std::getline(in, limit, '\t')) && bool(std::getline(in, cuts, '\t')) &&
                    bool(std::getline(in, path)), "invalid Jupiter request command");
            require(mode == "profile" || mode == "formal" || mode == "formal3", "invalid Jupiter mode");
            auto ids = jup_tokens(local, path, number(limit.c_str(), 0, capacity));
            jup_pc_request(link, cpu.get(), *gpu, *head, ref.get(), ids, jup_cuts(cuts, maximum), mode == "profile", mode == "formal3");
        }
    }
    uint32_t stop[3]{};
    link.transfer(stop, sizeof(stop), true);
    return 0;
}

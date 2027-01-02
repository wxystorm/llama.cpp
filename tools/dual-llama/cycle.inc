// Included inside dual.cpp's anonymous namespace. One prefill, dense Qwen3.
struct region {
    int lo, hi;
    bool phone = false;

    int size() const { return hi - lo; }
};

static std::vector<region> parse_layout(const std::string & spec) {
    std::vector<region> regions;
    size_t              i  = 0;
    int                 lo = 0;
    for (;;) {
        require(i < spec.size() && (spec[i] == 'G' || spec[i] == 'P'), "expected G or P region");
        const bool phone = spec[i++] == 'P';
        require(!phone || (!regions.empty() && !regions.back().phone), "phone region must follow GPU");
        const auto start = i;
        while (i < spec.size() && spec[i] >= '0' && spec[i] <= '9') {
            ++i;
        }
        const int n = number(spec.substr(start, i - start).c_str(), 1, 1024);
        require(lo + n <= 1024, "too many blocks");
        regions.push_back({ lo, lo + n, phone });
        lo += n;
        if (i == spec.size()) {
            break;
        }
        require(spec[i++] == ',', "expected comma");
    }
    require(!regions.empty() && !regions.front().phone &&
            std::any_of(regions.begin(), regions.end(), [](const region & r) { return r.phone; }),
            "layout must start on PC and contain phone layers");
    // A terminal Phone Region returns its raw hidden rows to a CPU-only LM head.
    // This synthetic local Region owns no transformer weights.
    if (regions.back().phone) {
        regions.push_back({lo, lo, false});
    }
    return regions;
}

// GPU windows are independent of logical cross-device cycles.
struct cycle_topology {
    std::vector<int> gpu, phone, phone_after_gpu, gpu_after_phone;
    bool local_edges = false;

    explicit cycle_topology(const std::vector<region> & regions) {
        for (size_t i = 0; i < regions.size(); ++i) {
            if (regions[i].phone) {
                phone_after_gpu.back() = int(phone.size());
                phone.push_back(int(i));
                gpu_after_phone.push_back(int(gpu.size()));
            } else {
                if (i && !regions[i-1].phone) { local_edges = true; }
                gpu.push_back(int(i));
                phone_after_gpu.push_back(-1);
            }
        }
    }
};

enum class cycle_runtime_mode { full, no_async_prefetch, no_drain_first, no_multi_cycle, no_gpu_weight_streaming, resident_cycle };

#include "planner.inc"

struct cycle_bank {
    ggml_backend_buffer_t                weights = nullptr;
    std::shared_ptr<runner>              active;
    std::vector<std::shared_ptr<runner>> prepared;
    std::future<std::shared_ptr<runner>> loading;

    ~cycle_bank() {
        if (loading.valid()) {
            loading.wait();
            loading = {};
        }
        active.reset();
        prepared.clear();
        if (weights) {
            ggml_backend_buffer_free(weights);
        }
    }
};

struct packet {
    uint32_t           region_id = 0, pos = 0, n = 0;
    std::vector<float> hidden;
    int64_t            queued_us = 0, sent_begin_us = 0, sent_end_us = 0, received_us = 0;

    void send(connection & link) {
        uint32_t hdr[] = { region_id, pos, n };
        link.transfer(hdr, sizeof(hdr), true);
        link.transfer(hidden.data(), hidden.size() * sizeof(float), true);
    }

    void receive_header(connection & link) const {
        uint32_t hdr[3];
        link.transfer(hdr, sizeof(hdr), false);
        require(hdr[0] == region_id && hdr[1] == pos && hdr[2] == n, "cycle response mismatch");
    }
};

// Single reader and single writer of the TCP byte stream. Failure wakes all
// queues and interrupts the opposite socket operation before joining threads.
struct cycle_workers {
    connection &            link;
    connection *            auxiliary;
    std::mutex              mutex;
    std::condition_variable changed;
    std::exception_ptr      error;
    bool                    stop = false;
    std::thread             reader, writer;

    explicit cycle_workers(connection & link, connection * auxiliary = nullptr) : link(link), auxiliary(auxiliary) {}

    template<typename Reader, typename Writer>
    void start(Reader read, Writer write) {
        try {
            reader = std::thread([this, read] { guarded(read); });
            writer = std::thread([this, write] { guarded(write); });
        } catch (...) {
            cancel();
            join();
            throw;
        }
    }

    template<typename Work>
    void guarded(Work work) {
        try {
            work();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!stop) {
                    error = std::current_exception();
                }
            }
            cancel();
        }
    }

    void cancel() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        changed.notify_all();
        link.interrupt();
        if (auxiliary) { auxiliary->interrupt(); }
    }

    void join() {
        if (reader.joinable()) { reader.join(); }
        if (writer.joinable()) { writer.join(); }
    }

    void finish() {
        join();
        if (error) {
            std::rethrow_exception(error);
        }
    }

    void check() const {
        if (error) {
            std::rethrow_exception(error);
        }
        require(!stop, "cycle transport stopped");
    }

    ~cycle_workers() {
        if (reader.joinable() || writer.joinable()) {
            cancel();
            join();
        }
    }
};

static void reserve_packets(std::vector<packet> & pool, size_t count, size_t elements) {
    pool.resize(count);
    for (auto & job : pool) {
        job.hidden.reserve(elements);
    }
}

// PC moves each chunk's buffer through pending -> awaiting -> ready.
// Credits count network transactions, not ready outputs (which may have to
// wait for an entire region to drain before its next weight bank is loaded).
struct cycle_link {
    const int                       window, transactions;
    int                             inflight = 0, peak_inflight = 0;
    std::deque<packet>              pending, awaiting;
    std::vector<std::deque<packet>> ready;
    const std::vector<int> &        gpu_after_phone;
    cycle_workers                   io;

    cycle_link(connection & link, size_t count, int window, int transactions, const std::vector<int> & gpu_after_phone) :
        window(window), transactions(transactions), ready(count), gpu_after_phone(gpu_after_phone), io(link) {
        io.start([this] { receive(); }, [this] { send(); });
    }

    void send() {
        for (int i = 0; i < transactions; ++i) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || (!pending.empty() && inflight < window); });
            if (io.stop) { return; }
            packet job = std::move(pending.front());
            pending.pop_front();
            peak_inflight = std::max(peak_inflight, ++inflight);
            lock.unlock();

            job.sent_begin_us = ggml_time_us();
            job.send(io.link);
            job.sent_end_us = ggml_time_us();
            fprintf(stderr, "CYCLE_PC_SEND region=%u pos=%u n=%u begin_us=%lld end_us=%lld queue_ms=%.3f\n",
                    job.region_id, job.pos, job.n, (long long) job.sent_begin_us, (long long) job.sent_end_us,
                    (job.sent_begin_us - job.queued_us) / 1e3);

            lock.lock();
            awaiting.push_back(std::move(job));
            io.changed.notify_all();
        }
    }

    void receive() {
        for (int i = 0; i < transactions; ++i) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !awaiting.empty(); });
            if (io.stop) { return; }
            packet job = std::move(awaiting.front());
            awaiting.pop_front();
            lock.unlock();

            const auto begin = ggml_time_us();
            job.receive_header(io.link);
            const auto payload = ggml_time_us();
            io.link.transfer(job.hidden.data(), job.hidden.size() * sizeof(float), false);
            const auto end = ggml_time_us();
            fprintf(stderr, "CYCLE_PC_RECV region=%u pos=%u n=%u begin_us=%lld payload_us=%lld end_us=%lld\n",
                    job.region_id, job.pos, job.n, (long long) begin, (long long) payload, (long long) end);
            fprintf(stderr, "CYCLE_RPC region=%u pos=%u roundtrip_ms=%.3f\n",
                    job.region_id, job.pos, (end - job.sent_begin_us) / 1e3);

            lock.lock();
            job.received_us = end;
            ready[gpu_after_phone.at(job.region_id)].push_back(std::move(job));
            --inflight;
            io.changed.notify_all();
        }
    }
};

// Phone input and output share a bounded arena of movable buffers. Each
// output is copied out of llama's context before that context can run again.
static constexpr uint64_t decode_kv_magic = 0x4b564431u;
static std::vector<uint8_t> decode_export_kv(runner & r, int tokens);

struct cycle_phone_link {
    struct kv_job {
        int region_id = 0;
        std::vector<uint8_t> state;
        size_t offset = 0, fragments = 0;
        int64_t export_us = 0, begin_us = 0, send_us = 0;
    };
    const int             dim, total, regions, transactions;
    std::vector<packet>   free;
    std::deque<packet>    inputs, outputs;
    std::deque<int>       kv_exports;
    std::deque<kv_job>    kv_outputs;
    size_t                peak_slots = 0;
    const size_t          slots;
    connection * const    kv_link;
    const size_t          kv_fragment;
    cycle_workers         io;
    std::thread           exporter;

    cycle_phone_link(connection & link, int dim, int total, int regions, int window, int transactions,
                     connection * kv_link = nullptr, size_t kv_fragment = 0) :
        dim(dim), total(total), regions(regions), transactions(transactions), slots(std::min(window, transactions)),
        kv_link(kv_link), kv_fragment(kv_fragment), io(link, kv_link) {
        require(!kv_link || kv_fragment > 0, "invalid KV fragment size");
        reserve_packets(free, slots, size_t(chunk) * dim);
    }

    ~cycle_phone_link() {
        if (exporter.joinable()) {
            io.cancel();
            exporter.join();
        }
    }

    void receive() {
        std::vector<int> progress(regions);
        for (int i = 0; i < transactions; ++i) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !free.empty(); });
            if (io.stop) { return; }
            packet job = std::move(free.back());
            free.pop_back();
            peak_slots = std::max(peak_slots, slots - free.size());
            lock.unlock();

            const auto begin = ggml_time_us();
            uint32_t hdr[3];
            io.link.transfer(hdr, sizeof(hdr), false);
            require(hdr[0] < uint32_t(regions), "bad phone region");
            const int pos = progress[hdr[0]];
            const int n = std::min(chunk, total - pos);
            require(n > 0 && hdr[1] == uint32_t(pos) && hdr[2] == uint32_t(n), "bad phone position");
            job.region_id = hdr[0];
            job.pos = hdr[1];
            job.n = hdr[2];
            job.hidden.resize(size_t(n) * dim);
            const auto payload = ggml_time_us();
            io.link.transfer(job.hidden.data(), job.hidden.size() * sizeof(float), false);
            job.received_us = ggml_time_us();
            progress[job.region_id] += n;
            fprintf(stderr, "CYCLE_PHONE_RX p=%u pos=%u n=%u begin_us=%lld payload_us=%lld end_us=%lld\n",
                    job.region_id, job.pos, job.n, (long long) begin, (long long) payload,
                    (long long) job.received_us);

            lock.lock();
            inputs.push_back(std::move(job));
            io.changed.notify_all();
        }
        require(std::all_of(progress.begin(), progress.end(), [&](int pos) { return pos == total; }),
                "incomplete phone input");
    }

    void send() {
        int sent = 0, kv_sent = 0;
        while (sent < transactions || (kv_link && kv_sent < regions)) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !outputs.empty() || !kv_outputs.empty(); });
            if (io.stop) { return; }
            if (outputs.empty()) {
                // Only this writer submits bytes to either socket. Yield to any
                // newly queued activation after every KV fragment.
                kv_job job = std::move(kv_outputs.front());
                kv_outputs.pop_front();
                lock.unlock();
                const auto begin = ggml_time_us();
                if (!job.offset) {
                    require(job.region_id == kv_sent, "out-of-order phone KV");
                    job.begin_us = begin;
                    uint64_t header[] = {decode_kv_magic, uint64_t(job.region_id), uint64_t(total), job.state.size()};
                    kv_link->transfer(header, sizeof(header), true);
                }
                const auto n = std::min(kv_fragment, job.state.size() - job.offset);
                kv_link->transfer(job.state.data() + job.offset, n, true);
                job.offset += n;
                ++job.fragments;
                const auto end = ggml_time_us();
                job.send_us += end - begin;
                if (job.offset == job.state.size()) {
                    ++kv_sent;
                    fprintf(stderr, "CYCLE_DECODE_KV role=phone p=%d bytes=%zu export_ms=%.3f send_ms=%.3f "
                            "fragments=%zu span_ms=%.3f begin_us=%lld end_us=%lld\n",
                            job.region_id, job.state.size(), job.export_us/1e3, job.send_us/1e3,
                            job.fragments, (end-job.begin_us)/1e3, (long long) job.begin_us, (long long) end);
                } else {
                    lock.lock();
                    kv_outputs.push_front(std::move(job));
                }
                continue;
            }
            packet job = std::move(outputs.front());
            outputs.pop_front();
            lock.unlock();

            const auto begin = ggml_time_us();
            job.send(io.link);
            const auto end = ggml_time_us();
            fprintf(stderr, "CYCLE_PHONE_TX p=%u pos=%u n=%u begin_us=%lld end_us=%lld queue_ms=%.3f\n",
                    job.region_id, job.pos, job.n, (long long) begin, (long long) end,
                    (begin - job.queued_us) / 1e3);

            lock.lock();
            free.push_back(std::move(job));
            ++sent;
            io.changed.notify_all();
        }
    }

    void export_kv(std::vector<std::unique_ptr<runner>> & phone) {
        for (int p = 0; p < regions; ++p) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !kv_exports.empty(); });
            if (io.stop) { return; }
            require(kv_exports.front() == p, "out-of-order completed phone region");
            kv_exports.pop_front();
            lock.unlock();
            const auto begin = ggml_time_us();
            kv_job job;
            job.region_id = p;
            job.state = decode_export_kv(*phone[p], total);
            job.export_us = ggml_time_us() - begin;
            lock.lock();
            if (io.stop) { return; }
            kv_outputs.push_back(std::move(job));
            io.changed.notify_all();
        }
    }

    void run(std::vector<std::unique_ptr<runner>> & phone, std::vector<double> * sample = nullptr) {
        require(!kv_link || !sample, "KV overlap is not used during calibration");
        io.start([this] { receive(); }, [this] { send(); });
        if (kv_link) {
            exporter = std::thread([this, &phone] { io.guarded([&] { export_kv(phone); }); });
        }
        std::vector<int> progress(regions);
        for (int left = transactions; left; --left) {
            std::unique_lock<std::mutex> lock(io.mutex);
            io.changed.wait(lock, [&] { return io.stop || !inputs.empty(); });
            io.check();
            packet job = std::move(inputs.front());
            inputs.pop_front();
            lock.unlock();

            require(job.pos == uint32_t(progress[job.region_id]), "out-of-order phone compute");
            const auto begin = ggml_time_us();
            float * out = phone[job.region_id]->run(job.pos, job.n, nullptr, job.hidden.data(), true);
            const auto end = ggml_time_us();
            std::copy_n(out, job.hidden.size(), job.hidden.data());
            job.queued_us = ggml_time_us();
            fprintf(stderr, "CYCLE_PHONE p=%u pos=%u n=%u compute_ms=%.3f begin_us=%lld end_us=%lld "
                    "queue_ms=%.3f copy_ms=%.3f\n", job.region_id, job.pos, job.n, (end - begin) / 1e3,
                    (long long) begin, (long long) end, (begin - job.received_us) / 1e3,
                    (job.queued_us - end) / 1e3);
            if (sample && job.n == uint32_t(chunk)) {
                sample->at(job.region_id) += std::max<int64_t>(1, end - begin) / 1e3;
            }
            progress[job.region_id] += job.n;

            lock.lock();
            io.check();
            if (kv_link && progress[job.region_id] == total) {
                kv_exports.push_back(int(job.region_id));
            }
            outputs.push_back(std::move(job));
            io.changed.notify_all();
        }
        io.finish();
        if (exporter.joinable()) { exporter.join(); }
        require(free.size() == slots && inputs.empty() && outputs.empty() && kv_exports.empty() && kv_outputs.empty(),
                "phone buffers not drained");
        fprintf(stderr, "CYCLE_PIPELINE role=phone slots=%zu peak_slots=%zu transactions=%d\n",
                slots, peak_slots, transactions);
    }
};

static void cycle_check(runner & ref, llama_token * ids, int pos, int n, const float * scores, bool equal_chunks) {
    const float * expected = ref.run(pos, n, ids, nullptr, false);
    double        diff = 0, norm = 0;
    for (int i = 0; i < ref.vocab; ++i) {
        const double d = double(scores[i]) - expected[i];
        diff += d * d;
        norm += double(expected[i]) * expected[i];
    }
    const double rel = sqrt(diff / std::max(norm, 1e-20));
    // Changing microbatch shapes changes CPU attention/GEMM rounding (including
    // FP16 KV). Keep the original strict equal-shape check; explicitly allow a
    // small numerical deviation for heterogeneous shapes in CPU smoke tests.
    const double tolerance = equal_chunks ? 1e-4 : 5e-3;
    uint64_t fingerprint = 14695981039346656037ULL;
    for (int i = 0; i < ref.vocab; ++i) {
        uint32_t bits;
        memcpy(&bits, scores + i, sizeof(bits));
        fingerprint = (fingerprint ^ bits) * 1099511628211ULL;
    }
    fprintf(stderr, "CYCLE_CHECK pos=%d n=%d rel_l2=%.8g fingerprint=%016llx\n",
            pos, n, rel, (unsigned long long) fingerprint);
    require(rel <= tolerance, "cycle logits mismatch");
}

#include "decode.inc"

template<typename Load>
static void cycle_execute(connection & link, const std::vector<region> & regions, const cycle_topology & topology, cycle_bank * slots,
                          Load load, int count, int stages, int threads, bool cuda, int window,
                          int dim, int vocab, int total, int xp, std::vector<llama_token> & tokens,
                          runner * ref, int64_t start, int64_t cold_start, int64_t preload_us,
                          int64_t & load_us, std::vector<double> * sample = nullptr,
                          double plan_ms = 0, double predicted = 0, int tried = 0,
                          cycle_runtime_mode mode = cycle_runtime_mode::full, int native_prefix_ngl = 0,
                          const std::vector<int> & resident_ngl = {}, cycle_decode_state * decode = nullptr) {
    const int chunks = (total + xp - 1) / xp;
    const int transactions = int(topology.phone.size()) * chunks;
    std::vector<int> progress(stages);
    const bool resident_cycle = mode == cycle_runtime_mode::resident_cycle;
    const bool native = mode == cycle_runtime_mode::no_gpu_weight_streaming || resident_cycle;
    const bool fifo = mode == cycle_runtime_mode::no_drain_first || resident_cycle;
    const bool sync_refill = mode == cycle_runtime_mode::no_async_prefetch;
    std::vector<int64_t> kv_ready(fifo ? stages : 0, start);
    // One buffer per logical chunk, independent of the number of regions.
    // A full region may drain even with a single weight bank.
    std::vector<packet> free;
    reserve_packets(free, chunks, size_t(xp) * dim);
    std::vector<packet> assembling(stages);
    std::vector<float> input;
    if (chunk != xp) { input.resize(size_t(chunk) * dim); }
    const bool equal_chunks = chunk == xp;
    // Ready queues contain contiguous XP intervals. XG may consume part of a packet.
    auto recycle = [&](packet && job) { free.push_back(std::move(job)); };
    auto take = [&]() {
        packet job;
        if (!free.empty()) { job = std::move(free.back()); free.pop_back(); }
        return job;
    };
    cycle_link io(link, stages, window, transactions, topology.gpu_after_phone);
    llama_token next         = -1;
    int64_t     bank_wait_us = 0;
    std::vector<int> owner(count);
    for (int i = 0; i < count; ++i) { owner[i] = i; }
    while (progress.back() < total) {
        int    g = -1;
        packet job{};
        {
            std::unique_lock<std::mutex> lock(io.io.mutex);
            for (;;) {
                io.io.check();
                int waiting = -1;
                int64_t oldest = 0;
                for (int i = 0; i < stages; ++i) {
                    if (progress[i] == total || owner[i % count] != i) {
                        continue;
                    }
                    const int end = std::min(total, progress[i] + chunk);
                    if (i && (io.ready[i].empty() ||
                              io.ready[i].back().pos + io.ready[i].back().n < uint32_t(end))) {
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
                    if (!fifo) {
                        g = i;
                        break;
                    }
                    // Dependencies (including preceding KV commit), not Bank
                    // ownership, determine a task's place in the FIFO.
                    int64_t ready_us = kv_ready[i];
                    if (i) {
                        for (const auto & src : io.ready[i]) {
                            if (src.pos + src.n >= uint32_t(end)) {
                                ready_us = std::max(ready_us, src.received_us);
                                break;
                            }
                        }
                    }
                    if (g < 0 || ready_us < oldest) {
                        g = i;
                        oldest = ready_us;
                    }
                }
                if (g >= 0) {
                    if (fifo) {
                        fprintf(stderr, "CYCLE_FIFO_CLAIM g=%d pos=%d ready_us=%lld\n",
                                g, progress[g], (long long) oldest);
                    }
                    break;
                }
                if (waiting >= 0) {
                    lock.unlock();
                    const auto before = ggml_time_us();
                    slots[waiting % count].loading.wait();
                    bank_wait_us += ggml_time_us() - before;
                    lock.lock();
                } else {
                    io.io.changed.wait(lock);
                }
            }
            if (g && equal_chunks) {
                job = std::move(io.ready[g].front());
                io.ready[g].pop_front();
            } else if (g) {
                auto & ready = io.ready[g];
                const int end = std::min(total, progress[g] + chunk);
                int at = progress[g];
                while (at < end) {
                    require(!ready.empty(), "missing interval");
                    auto & src = ready.front();
                    require(src.pos <= uint32_t(at) && uint32_t(at) < src.pos + src.n,
                            "noncontiguous ready interval");
                    const int n = std::min(end - at, int(src.pos + src.n) - at);
                    std::copy_n(src.hidden.data() + size_t(at - src.pos) * dim,
                                size_t(n) * dim, input.data() + size_t(at - progress[g]) * dim);
                    at += n;
                    if (uint32_t(at) == src.pos + src.n) {
                        recycle(std::move(src));
                        ready.pop_front();
                    }
                }
            }
        }
        auto & slot = slots[g % count];
        if (sync_refill && !slot.active) {
            const auto before = ggml_time_us();
            slot.active = load(g);
            bank_wait_us += ggml_time_us() - before;
            fprintf(stderr, "CYCLE_DEMAND_REFILL g=%d bank=%d\n", g, g % count);
        }
        if (slot.loading.valid()) {
            slot.active = slot.loading.get();
        }
        auto &     local = *slot.active;
        const bool last  = g + 1 == stages;
        const auto r     = regions[topology.gpu[g]];
        const int  pos = progress[g], n = std::min(chunk, total - pos);
        require(!g || !equal_chunks || (job.pos == uint32_t(pos) && job.n == uint32_t(n)), "out-of-order hidden rows");
        if (!local.ctx) {
            const int ngl = resident_cycle ? resident_ngl.at(g) :
                cuda ? (native && !g ? native_prefix_ngl : r.size()) : 0;
            local.initialize(threads, ngl, last ? -r.lo : r.hi);
        }
        const auto begin = ggml_time_us();
        float *    out   = local.run(pos, n, g ? nullptr : tokens.data() + pos, g ? (equal_chunks ? job.hidden.data() : input.data()) : nullptr, !last);
        if (sample && n == chunk) {
            sample->at(topology.gpu[g]) += std::max<int64_t>(1, ggml_time_us() - begin) / 1e3;
        }
        fprintf(stderr, "CYCLE_PC g=%d bank=%d pos=%d n=%d begin_us=%lld end_us=%lld\n", g, resident_cycle ? -1 : g % count, pos, n,
                (long long) begin, (long long) ggml_time_us());
        if (last) {
            if (ref) {
                cycle_check(*ref, tokens.data() + pos, pos, n, out, equal_chunks);
            }
            for (int k = 0; k < vocab; ++k) {
                require(std::isfinite(out[k]), "nonfinite logit");
            }
            next = llama_token(std::max_element(out, out + vocab) - out);
            if (equal_chunks) { recycle(std::move(job)); }
        } else if (topology.phone_after_gpu[g] < 0) {
            // A physical GPU window boundary is a host-local activation
            // handoff; it never creates a phone transaction.
            if (!equal_chunks) { job = take(); }
            else if (!g) {
                require(!free.empty(), "missing local chunk buffer");
                job = std::move(free.back());
                free.pop_back();
            }
            job.pos = pos;
            job.n = n;
            job.hidden.resize(size_t(n) * dim);
            std::copy_n(out, job.hidden.size(), job.hidden.data());
            job.received_us = ggml_time_us();
            std::lock_guard<std::mutex> lock(io.io.mutex);
            io.io.check();
            io.ready[g + 1].push_back(std::move(job));
            io.io.changed.notify_all();
        } else if (equal_chunks) {
            if (!g) {
                require(!free.empty(), "missing PC chunk buffer");
                job = std::move(free.back());
                free.pop_back();
            }
            job.region_id = topology.phone_after_gpu[g];
            job.pos       = pos;
            job.n         = n;
            job.hidden.resize(size_t(n) * dim);
            std::copy_n(out, job.hidden.size(), job.hidden.data());
            job.queued_us = ggml_time_us();
            std::lock_guard<std::mutex> lock(io.io.mutex);
            io.io.check();
            io.pending.push_back(std::move(job));
            io.io.changed.notify_all();
        } else {
            auto & dst = assembling[g];
            int consumed = 0;
            while (consumed < n) {
                if (!dst.n) {
                    dst = take();
                    dst.region_id = topology.phone_after_gpu[g];
                    dst.pos = pos + consumed;
                    dst.n = std::min(xp, total - int(dst.pos));
                    dst.hidden.clear();
                    dst.hidden.reserve(size_t(dst.n) * dim);
                }
                const int filled = int(dst.hidden.size() / dim);
                require(dst.pos + filled == uint32_t(pos + consumed), "noncontiguous outgoing interval");
                const int append = std::min(n - consumed, int(dst.n) - filled);
                dst.hidden.insert(dst.hidden.end(), out + size_t(consumed) * dim,
                                  out + size_t(consumed + append) * dim);
                consumed += append;
                if (dst.hidden.size() == size_t(dst.n) * dim) {
                    dst.queued_us = ggml_time_us();
                    std::lock_guard<std::mutex> lock(io.io.mutex);
                    io.io.check();
                    io.pending.push_back(std::move(dst));
                    dst = packet{};
                    io.io.changed.notify_all();
                }
            }
        }
        progress[g] += n;
        if (fifo) { kv_ready[g] = ggml_time_us(); }
        if (progress[g] == total) {
            llama_synchronize(local.ctx.get());
            if (decode) {
                if (g + count >= stages) {
                    // No further refill of this Bank: keep its weights and KV.
                    continue;
                }
                const auto begin = ggml_time_us();
                decode->pc_kv[g] = decode_export_kv(local, total);
                const auto elapsed = ggml_time_us() - begin;
                decode->export_us += elapsed;
                fprintf(stderr, "CYCLE_DECODE_KV role=pc g=%d bytes=%zu export_ms=%.3f\n",
                        g, decode->pc_kv[g].size(), elapsed/1e3);
            }
            local.ctx.reset();
            if (native) { continue; } // Retain ordinary model buffers across requests.
            slot.active.reset();
            const int refill = g + count;
            owner[g % count] = refill;
            if (refill < stages && !sync_refill) {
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
    io.io.finish();
    require((!equal_chunks || free.size() == size_t(chunks)) && io.inflight == 0 && io.pending.empty() && io.awaiting.empty() &&
            std::all_of(io.ready.begin(), io.ready.end(), [](const auto & q) { return q.empty(); }) &&
            std::all_of(assembling.begin(), assembling.end(), [](const auto & p) { return !p.n; }),
            "PC buffers not drained");
    if (sample) { return; }
    const auto elapsed = ggml_time_us() - start;
    if (decode) {
        decode->first = next;
        decode->prefill_end_us = start + elapsed;
    }
    if (resident_cycle) {
        fprintf(stderr, "CYCLE_RESIDENT_SPAN begin_us=%lld end_us=%lld\n",
                (long long) start, (long long) (start + elapsed));
    }
    fprintf(stderr, "CYCLE_PIPELINE role=pc window=%d peak_inflight=%d buffers=%d transactions=%d\n",
            window, io.peak_inflight, int(free.size()), transactions);
    fprintf(stderr,
            "CYCLE_DONE pc tokens=%d first_id=%d banks=%d prefill_ms=%.3f tps=%.3f "
            "preload_plus_prefill_ms=%.3f pc_cold_ms=%.3f load_sum_ms=%.3f bank_wait_ms=%.3f xg=%d xp=%d "
            "planner_ms=%.3f predicted_ms=%.3f tried=%d\n",
            total, next, native ? 0 : count, elapsed / 1e3, total * 1e6 / elapsed, (preload_us + elapsed) / 1e3,
            (start - cold_start + elapsed) / 1e3, load_us / 1e3, bank_wait_us / 1e3, chunk, xp, plan_ms, predicted, tried);
}

struct sweep_request {
    int xg, xp;
    std::string prompt;
};

static std::vector<sweep_request> read_sweep(const char * path) {
    std::ifstream manifest(path);
    require(bool(manifest), "cannot open sweep manifest");
    std::vector<sweep_request> requests;
    std::string line;
    while (std::getline(manifest, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line.empty()) { continue; }
        std::istringstream row(line);
        std::string xg, xp, file;
        require(bool(std::getline(row, xg, '\t')) && bool(std::getline(row, xp, '\t')) &&
                bool(std::getline(row, file)) && !file.empty(), "manifest requires XG TAB XP TAB PROMPT_FILE");
        std::ifstream in(file, std::ios::binary);
        require(bool(in), "cannot open sweep prompt file");
        std::ostringstream content;
        content << in.rdbuf();
        require(!in.bad(), "cannot read sweep prompt");
        std::string prompt = content.str();
        if (prompt.compare(0, 3, "\xef\xbb\xbf") == 0) { prompt.erase(0, 3); }
        require(!prompt.empty() && prompt.size() <= 1u << 20, "empty or oversized sweep prompt");
        requests.push_back({number(xg.c_str(), 1, capacity), number(xp.c_str(), 1, capacity), std::move(prompt)});
    }
    require(!requests.empty(), "empty sweep manifest");
    return requests;
}

// Recorded calibration is for scoring only. Keep the live warmup and
// all runtime state transitions unchanged, including the initial Banks.
struct cycle_profile_replay {
    std::vector<cycle_profile> profiles;
    std::vector<size_t> ids;
};

static cycle_profile_replay read_profile_replay(const char * path, const std::string & layout,
                                                size_t regions, size_t stages, size_t jobs,
                                                bool coalesce, bool adaptive_chunks) {
    std::ifstream in(path);
    std::string actual_layout;
    size_t count = 0, n_jobs = 0;
    require(bool(in >> actual_layout >> count >> n_jobs) && actual_layout == layout &&
            count >= 1 && count <= 2 && n_jobs == jobs, "invalid recorded profile header/layout");
    cycle_profile_replay result;
    const auto widths = cycle_profile_widths(coalesce, adaptive_chunks);
    for (size_t k = 0; k < count; ++k) {
        size_t n = 0;
        require(bool(in >> n) && n == widths.size(), "invalid recorded profile width count");
        cycle_profile p;
        for (int w : widths) {
            cycle_profile::point pt{};
            require(bool(in >> pt.width >> pt.link_ms) && pt.width == w &&
                    std::isfinite(pt.link_ms) && pt.link_ms > 0, "invalid recorded link sample");
            pt.compute_ms.resize(regions);
            for (double & t : pt.compute_ms) {
                require(bool(in >> t) && std::isfinite(t) && t > 0, "invalid recorded compute sample");
            }
            p.samples.push_back(std::move(pt));
        }
        p.refill_ms.resize(stages);
        for (double & t : p.refill_ms) {
            require(bool(in >> t) && std::isfinite(t) && t > 0, "invalid recorded refill sample");
        }
        result.profiles.push_back(std::move(p));
    }
    for (size_t i = 0; i < jobs; ++i) {
        size_t id = 0;
        require(bool(in >> id) && id < count, "invalid recorded profile request id");
        result.ids.push_back(id);
    }
    std::string trailing;
    require(!(in >> trailing), "unexpected recorded profile data");
    return result;
}

static int cycle_run(int argc, char ** argv) {
    const bool sweep = !strcmp(argv[1], "cycle-pc-sweep") || !strcmp(argv[1], "cycle-phone-sweep");
    const bool pc    = !strcmp(argv[1], "cycle-pc") || !strcmp(argv[1], "cycle-pc-sweep");
    const bool check = pc && argc == 11 && !strcmp(argv[10], "--check");
    const char * decode_env = std::getenv("LLAMA_DUAL_DECODE_TOKENS");
    const int decode_tokens = decode_env ? number(decode_env, 0, capacity-1) : 0;
    const char * overlap_env = std::getenv("LLAMA_DUAL_KV_OVERLAP");
    const bool kv_overlap = decode_tokens && overlap_env && number(overlap_env, 0, 1);
    const char * fragment_env = std::getenv("LLAMA_DUAL_KV_FRAGMENT_KIB");
    const size_t kv_fragment = size_t(kv_overlap && fragment_env ? number(fragment_env, 16, 1024) : 256) * 1024;
    require(!decode_tokens || sweep, "static decode requires cycle sweep mode on both peers");
    require(pc ? (argc == 10 || check) : argc == 8,
            "cycle-phone MODEL LAYOUT IP PORT THREADS SESSIONS | cycle-pc MODEL LAYOUT IP PORT THREADS cpu|cuda BANKS "
            "PROMPT [--check]; use cycle-pc-sweep MANIFEST and cycle-phone-sweep for persistent requests");
    const char * chunk_env = std::getenv("LLAMA_DUAL_CHUNK");
    chunk = !sweep && chunk_env ? number(chunk_env, 1, capacity) : 128;
    auto requests = sweep && pc ? read_sweep(argv[9]) : std::vector<sweep_request>{};
    fprintf(stderr, "CYCLE_CHUNK size=%d\n", chunk);
    const char * window_env = std::getenv("LLAMA_DUAL_WINDOW");
    const int window = window_env ? number(window_env, 1, 16) : 4;
    const auto regions  = parse_layout(argv[3]);
    const cycle_topology topology(regions);
    const char * mode_env = std::getenv("LLAMA_DUAL_RUNTIME_ABLATION");
    const std::string mode_name = pc && mode_env ? mode_env : "full";
    cycle_runtime_mode mode = cycle_runtime_mode::full;
    if (mode_name == "wo-async-prefetch") { mode = cycle_runtime_mode::no_async_prefetch; }
    else if (mode_name == "wo-drain-first") { mode = cycle_runtime_mode::no_drain_first; }
    else if (mode_name == "wo-multi-cycle") { mode = cycle_runtime_mode::no_multi_cycle; }
    else if (mode_name == "wo-gpu-weight-streaming") { mode = cycle_runtime_mode::no_gpu_weight_streaming; }
    else if (mode_name == "resident-cycle") { mode = cycle_runtime_mode::resident_cycle; }
    else { require(mode_name == "full", "invalid LLAMA_DUAL_RUNTIME_ABLATION"); }
    const bool resident_cycle = mode == cycle_runtime_mode::resident_cycle;
    const bool legacy_native = mode == cycle_runtime_mode::no_gpu_weight_streaming;
    const bool native = legacy_native || resident_cycle;
    const bool head_only = regions.back().size() == 0;
    require(!decode_tokens || !head_only, "static decode requires a final PC Region");
    require(!head_only || (sweep && (!pc || resident_cycle)), "terminal Phone requires resident-cycle sweep mode");
    if (pc) {
        require(mode != cycle_runtime_mode::no_multi_cycle || (topology.local_edges && topology.phone.size() == 1),
                "wo-multi-cycle requires a single phone region and adjacent GPU windows");
        fprintf(stderr, "CYCLE_RUNTIME_ABLATION mode=%s async_prefetch=%d drain_first=%d cycles=%zu gpu_windows=%zu weight_streaming=%d\n",
                mode_name.c_str(), int(!native && mode != cycle_runtime_mode::no_async_prefetch),
                int(mode != cycle_runtime_mode::no_drain_first && !resident_cycle), topology.phone.size(), topology.gpu.size(), int(!native));
    }
    const int  port     = number(argv[5], 1, 65535);
    require(!kv_overlap || port < 65535, "KV overlap requires port+1");
    const int  threads  = number(argv[6], 1, 256);
    const int  sessions = pc ? 0 : number(argv[7], 0, 16);
    const bool cuda     = pc && !strcmp(argv[7], "cuda");
    require(!pc || cuda || !strcmp(argv[7], "cpu"), "expected cpu or cuda");
    const int banks = pc ? number(argv[8], native ? 0 : 1, native ? 0 : 2) : 0;
    const int count = resident_cycle ? int(topology.gpu.size()) : legacy_native ? 2 : banks;
    const char * native_ngl_env = std::getenv("LLAMA_DUAL_NATIVE_PREFIX_NGL");
    const int native_prefix_ngl = legacy_native && cuda ? (native_ngl_env ? number(native_ngl_env, 0, regions.front().size() - 1) : 1) : 0;
    require(!legacy_native || (sweep && topology.gpu.size() == 2 && topology.phone.size() == 1 &&
                        native_prefix_ngl < regions.front().size()), "native GPG requires one PC prefix, one phone region and one PC suffix");
    require(!legacy_native || cuda || !native_ngl_env || !strcmp(native_ngl_env, "0"), "CPU native GPG requires native prefix NGL=0");
    std::vector<int> resident_ngl;
    if (resident_cycle) {
        require(sweep && std::all_of(requests.begin(), requests.end(), [](const sweep_request & job) {
            return job.xg == job.xp;
        }), "resident-cycle requires homogeneous fixed chunks");
        require(head_only, "resident-cycle requires terminal Phone and a common CPU-only LM head");
        const char * env = std::getenv("LLAMA_DUAL_RESIDENT_NGL");
        require(env && *env, "resident-cycle requires LLAMA_DUAL_RESIDENT_NGL");
        std::istringstream values(env);
        std::string value;
        int gpu_layers = 0;
        int cpu_layers = 0;
        int phone_layers = 0;
        for (int g = 0; g < count; ++g) {
            const int n = regions[topology.gpu[g]].size();
            require(bool(std::getline(values, value, ',')), "missing resident-cycle NGL entry");
            const int ngl = number(value.c_str(), 0, cuda ? n : 0);
            resident_ngl.push_back(ngl);
            gpu_layers += ngl;
            cpu_layers += n - ngl;
            fprintf(stderr, "CYCLE_RESIDENT_REGION g=%d layers=%d cpu=%d gpu=%d head_only=%d\n",
                    g, n, n-ngl, ngl, int(n == 0));
        }
        require(values.eof() && std::string(env).back() != ',', "extra resident-cycle NGL entry");
        for (int j : topology.phone) { phone_layers += regions[j].size(); }
        fprintf(stderr, "CYCLE_RESIDENT_PLAN cpu_layers=%d gpu_layers=%d phone_layers=%d head_only=%d banks=0\n",
                cpu_layers, gpu_layers, phone_layers, int(head_only));
    }
    const char * plan_env = std::getenv("LLAMA_DUAL_PLANNER");
    const bool adaptive = sweep && pc && plan_env && !strcmp(plan_env, "1");
    require(!resident_cycle || !adaptive, "resident-cycle requires fixed chunks and no Planner");
    const char * planner_mode_env = std::getenv("LLAMA_DUAL_PLANNER_ABLATION");
    const std::string planner_mode = pc && planner_mode_env ? planner_mode_env : "full";
    using llama_ring_planner::dual_score;
    const bool linear_no_dag = planner_mode == "wo-dag";
    dual_score scoring = dual_score::full;
    const char * label = nullptr;
    if (linear_no_dag) { label = "LINEAR_SUM_NO_QUEUE"; }
    else if (planner_mode == "serial-sum") { scoring = dual_score::serial; label = "SERIAL_SUM"; }
    else if (planner_mode == "resource-bound") { scoring = dual_score::resource; label = "RESOURCE_BOUND"; }
    else if (planner_mode == "pipeline-bound") { scoring = dual_score::pipeline; label = "PIPELINE_BOUND"; }
    else { require(planner_mode == "full", "invalid LLAMA_DUAL_PLANNER_ABLATION"); }
    if (label) {
        require(adaptive && mode == cycle_runtime_mode::full && banks == 2,
                "planner ablations require adaptive planning with the full two-bank runtime");
        fprintf(stderr, "CYCLE_PLANNER_ABLATION mode=%s scoring=%s event_simulation=0\n", planner_mode.c_str(), label);
    }
    const char * coalesce_env = std::getenv("LLAMA_DUAL_COALESCE_TAIL");
    const bool coalesce = coalesce_env && !strcmp(coalesce_env, "1");
    const char * adaptive_chunks_env = std::getenv("LLAMA_DUAL_ADAPTIVE_CHUNKS");
    const bool adaptive_chunks = pc && adaptive_chunks_env && !strcmp(adaptive_chunks_env, "1");
    require(!adaptive_chunks || (adaptive && mode == cycle_runtime_mode::full && !coalesce),
            "adaptive chunks require Full streaming Planner without legacy coalescing");
    if (adaptive_chunks) { fprintf(stderr, "CYCLE_CHUNK_POLICY mode=adaptive\n"); }
    require(!adaptive || native || count == 2, "streaming DAG requires two banks");
    require(!pc || mode == cycle_runtime_mode::full || (sweep && (native || banks == 2)),
            "streaming runtime ablations require a two-bank sweep");
    require(!native || !coalesce, "native GPG does not use streaming tail coalescing");
    require(!adaptive || (mode != cycle_runtime_mode::no_async_prefetch && mode != cycle_runtime_mode::no_drain_first),
            "replay Full Cycle chunks for scheduling ablations");
    cycle_profile profile;
    const auto                           cold_start = ggml_time_us();
    int64_t                              load_us    = 0;
    const int                            stages     = int(topology.gpu.size());
    const int                            layers     = regions.back().hi;
    profile.refill_ms.resize(stages);
    bool calibrating = adaptive;
    cycle_profile_replay replay;
    const char * replay_path = pc ? std::getenv("LLAMA_DUAL_PROFILE_REPLAY") : nullptr;
    if (replay_path) {
        require(adaptive && mode == cycle_runtime_mode::full && banks == 2,
                "recorded profiles require full adaptive two-bank runtime");
        replay = read_profile_replay(replay_path, argv[3], regions.size(), stages, requests.size(), coalesce, adaptive_chunks);
    }
    std::vector<std::unique_ptr<runner>> phone(topology.phone.size());
    std::mutex                           loader;
    // Sources outlive the leased GPU Banks and their asynchronous uploads.
    std::vector<std::unique_ptr<runner>> canonical(stages);
    const char * mmap_env = std::getenv("LLAMA_DUAL_MMAP");
    const bool pc_mmap = pc && mmap_env && !strcmp(mmap_env, "1");
    const char * resident_env = std::getenv("LLAMA_DUAL_RESIDENT_WEIGHTS");
    const bool resident = pc && !native && (resident_env ? !strcmp(resident_env, "1") : sweep && !pc_mmap);
    require(!native || (!pc_mmap && (!resident_env || !strcmp(resident_env, "0"))),
            "native GPG requires ordinary no-mmap weights, without a canonical cache");
    require(!pc_mmap || llama_supports_mmap(), "PC mmap is not supported on this platform");
    require(!pc_mmap || !resident, "PC mmap cannot be combined with resident weights");
    if (pc) {
        fprintf(stderr, "CYCLE_WEIGHT_SOURCE mode=%s resident=%d mmap=%d\n",
                native ? "NATIVE_RESIDENT" : pc_mmap ? "MMAP" : resident ? "CPU_RESIDENT" : "FILE_READ", int(resident), int(pc_mmap));
    }
    const char * reuse_env = std::getenv("LLAMA_DUAL_BANK_REUSE");
    require(!reuse_env || !strcmp(reuse_env, "0") || !strcmp(reuse_env, "1"),
            "LLAMA_DUAL_BANK_REUSE must be 0 or 1");
    const bool reuse = resident && (!reuse_env || !strcmp(reuse_env, "1"));
    if (pc) {
        fprintf(stderr, "CYCLE_BANK_REUSE enabled=%d\n", int(reuse));
    }
    if (decode_tokens && pc) {
        require(mode == cycle_runtime_mode::full && count == 2 && stages >= count && reuse &&
                resident && !head_only && !pc_mmap,
                "static decode requires Full two prepared resident Banks and a final PC Region");
        require(!check || !cuda, "static decode --check requires CPU backend on both peers");
    }
    // Uploader and canonical CPU sources outlive every Bank and its future.
    std::unique_ptr<llama_dual_weight_uploader, decltype(&llama_dual_weight_uploader_free)> uploader{
        nullptr, llama_dual_weight_uploader_free};
    std::vector<cycle_bank> slots(count);
    if (resident) {
        const auto start = ggml_time_us();
        for (int g = 0; g < stages; ++g) {
            const auto r = regions[topology.gpu[g]];
            const int split = g + 1 == stages ? -r.lo : r.hi;
            canonical[g] = std::make_unique<runner>(argv[2], split, threads, 0, 0, split > 0 ? r.lo : 0, 0, nullptr, true);
            require(llama_model_n_layer(canonical[g]->model.get()) == layers, "layout must cover all layers");
        }
        fprintf(stderr, "CYCLE_HOST_CACHE regions=%d preload_ms=%.3f source=CPU_RESIDENT\n", stages, (ggml_time_us() - start) / 1e3);
    }
    std::vector<std::unique_ptr<runner>> phone_cpu(pc && decode_tokens ? topology.phone.size() : 0);
    if (decode_tokens && pc) {
        const char * mmap_decode_env = std::getenv("LLAMA_DUAL_DECODE_MMAP");
        const bool mmap_decode = !mmap_decode_env || number(mmap_decode_env, 0, 1) != 0;
        require(!mmap_decode || llama_supports_mmap(), "decode mmap is not supported");
        const auto begin = ggml_time_us();
        // Canonical CPU sources are reused directly, without a second copy.
        for (int g = 0; g < stages - count; ++g) {
            canonical[g]->initialize(threads, 0, regions[topology.gpu[g]].hi, 1);
        }
        for (int p = 0; p < int(topology.phone.size()); ++p) {
            const auto r = regions[topology.phone[p]];
            phone_cpu[p] = std::make_unique<runner>(argv[2], r.hi, threads, 0, 0, r.lo, 0,
                                                   nullptr, true, nullptr, true, false, 0, mmap_decode);
            phone_cpu[p]->initialize(threads, 0, r.hi, 1);
            // Touch the mapped weights and prepare a one-token CPU graph once.
            std::vector<float> h(phone_cpu[p]->dim, 0.01f);
            phone_cpu[p]->run(0, 1, nullptr, h.data(), true);
            llama_synchronize(phone_cpu[p]->ctx.get());
            llama_memory_clear(llama_get_memory(phone_cpu[p]->ctx.get()), false);
        }
        fprintf(stderr, "CYCLE_DECODE_PREPARE cpu_phone_regions=%zu mmap=%d elapsed_ms=%.3f\n",
                phone_cpu.size(), int(mmap_decode), (ggml_time_us()-begin)/1e3);
    }
    if (reuse) {
        const auto start = ggml_time_us();
        ggml_backend_buffer_type_t type = nullptr;
        size_t required[2] = {};
        for (int b = 0; b < count; ++b) { slots[b].prepared.resize(stages); }
        for (int g = 0; g < stages; ++g) {
            auto & slot = slots[g % count];
            const auto r = regions[topology.gpu[g]];
            const int split = g + 1 == stages ? -r.lo : r.hi;
            auto m = std::make_shared<runner>(argv[2], split, threads, cuda ? r.size() : 0, 0, split > 0 ? r.lo : 0, 0,
                                             &slot.weights, true, canonical[g]->model.get(), false, false, 0, false, true);
            require(llama_model_n_layer(m->model.get()) == layers, "layout does not cover model");
            auto * buft = llama_dual_model_bank_type(m->model.get());
            const size_t bytes = llama_dual_model_bank_size(m->model.get());
            require(buft && bytes && (!type || buft == type), "incompatible prepared Bank buffer type");
            type = buft;
            required[g % count] = std::max(required[g % count], bytes);
            slot.prepared[g] = std::move(m);
        }
        for (int b = 0; b < count; ++b) {
            auto & slot = slots[b];
            slot.weights = ggml_backend_buft_alloc_buffer(type, required[b]);
            require(slot.weights, "prepared weight Bank allocation failed; try one bank or smaller G regions");
            for (auto & m : slot.prepared) {
                if (m) {
                    require(llama_dual_model_bind_bank(m->model.get(), slot.weights), "cannot bind prepared Region");
                }
            }
            fprintf(stderr, "CYCLE_BANK_CAPACITY bank=%d bytes=%zu\n", b, ggml_backend_buffer_get_size(slot.weights));
        }
        uploader.reset(llama_dual_weight_uploader_init(type));
        require(uploader != nullptr, "cannot initialize reusable Bank uploader");
        fprintf(stderr, "CYCLE_BANK_PREPARE regions=%d banks=%d elapsed_ms=%.3f\n",
                stages, count, (ggml_time_us() - start) / 1e3);
    }
    auto load = [&](int g) {
        auto &                      slot  = slots[g % count];
        const auto                  r     = regions[topology.gpu[g]];
        const int                   split = g + 1 == stages ? -r.lo : r.hi;
        std::lock_guard<std::mutex> lock(loader);
        const auto                  start = ggml_time_us();
        std::shared_ptr<runner> m;
        if (native) {
            require(!slot.active && !slot.weights, "native GPG must not reload weights");
            const int ngl = resident_cycle ? resident_ngl.at(g) :
                cuda ? (g ? r.size() : native_prefix_ngl) : 0;
            m = std::make_shared<runner>(argv[2], split, threads, ngl, 0, split > 0 ? r.lo : 0, 0,
                                         nullptr, true, nullptr, true, false, 0, false, false, true,
                                         cuda && r.size() > 0);
        } else if (reuse) {
            m = slot.prepared[g];
            require(m && !m->ctx, "prepared Region is still in use");
            require(llama_dual_model_refill_bank(m->model.get(), uploader.get()), "prepared Bank refill failed");
        } else {
            m = std::make_shared<runner>(argv[2], split, threads, cuda ? r.size() : 0, 0, split > 0 ? r.lo : 0, 0,
                                         &slot.weights, true, canonical[g] ? canonical[g]->model.get() : nullptr,
                                         false, false, 0, pc_mmap);
        }
        require(llama_model_n_layer(m->model.get()) == layers, "layout does not cover model");
        require(native || slot.weights, "missing weight bank");
        const auto end = ggml_time_us();
        load_us += end - start;
        if (calibrating && !native) { profile.refill_ms[g] = std::max<int64_t>(1, end - start) / 1e3; }
        if (native) {
            fprintf(stderr, "CYCLE_NATIVE_LOAD g=%d layers=%d..%d load_ms=%.3f\n",
                    g, r.lo, r.hi - 1, (end - start) / 1e3);
            return m;
        }
        fprintf(stderr, "CYCLE_LOAD g=%d bank=%d layers=%d..%d begin_us=%lld end_us=%lld load_ms=%.3f bytes=%zu\n", g,
                g % count, r.lo, r.hi - 1, (long long) start, (long long) end, (end - start) / 1e3,
                ggml_backend_buffer_get_size(slot.weights));
        return m;
    };
    if (pc) {
        if (legacy_native) {
            fprintf(stderr, "CYCLE_NATIVE_GPG cpu_layers=%d gpu_layers=%d phone_layers=%d prefix_ngl=%d banks=0\n",
                    regions.front().size() - native_prefix_ngl + (cuda ? 0 : regions.back().size()),
                    native_prefix_ngl + (cuda ? regions.back().size() : 0), regions[1].size(), native_prefix_ngl);
        }
        for (int i = 0; i < count; ++i) {
            slots[i].active = load(i);
        }
    } else {
        const char * mapping_env = std::getenv("LLAMA_DUAL_HTP_MAPPING");
        require(!mapping_env || !strcmp(mapping_env, "legacy") || !strcmp(mapping_env, "rpc") || !strcmp(mapping_env, "balanced"),
                "LLAMA_DUAL_HTP_MAPPING must be legacy, rpc or balanced");
        const bool balanced_mapping = sessions > 0 && mapping_env && !strcmp(mapping_env, "balanced");
        require(!balanced_mapping || head_only, "balanced HTP mapping requires terminal Phone");
        const bool rpc_mapping = sessions > 0 && mapping_env && (!strcmp(mapping_env, "rpc") || balanced_mapping);
        if (sessions) {
            fprintf(stderr, "CYCLE_HTP_MAPPING mode=%s sessions=%d\n",
                    balanced_mapping ? "balanced" : rpc_mapping ? "rpc" : "legacy", sessions);
        }
        int offset = 0;
        for (int i = 0; i < int(topology.phone.size()); ++i) {
            const auto r = regions[topology.phone[i]];
            // Short regions use a subset of the globally rotated HTP devices.
            const int local_sessions = std::min(sessions, r.size());
            const int rotate = sessions ? (balanced_mapping ? offset : llama_dual_phone_region_rotation(i, offset, sessions, rpc_mapping)) : 0;
            phone[i] =
                std::make_unique<runner>(argv[2], r.hi, threads, sessions ? r.size() : 0, local_sessions, r.lo, rotate,
                                         nullptr, false, nullptr, sweep || coalesce, rpc_mapping, sessions);
            require(llama_model_n_layer(phone[i]->model.get()) == layers, "layout does not cover model");
            if (sessions) {
                offset = (offset + r.size()) % sessions;
            }
        }
    }
    const auto preload_us = ggml_time_us() - cold_start;
    fprintf(stderr, "CYCLE_PLAN role=%s layout=%s banks=%d sessions=%d preload_ms=%.3f window=%d\n", argv[1], argv[3], banks,
            sessions, preload_us / 1e3, window);
    runner &                 first = pc ? *slots[0].active : *phone[0];
    const int                dim = first.dim, vocab = first.vocab;
    const uint64_t           size = llama_model_size(first.model.get());
    std::vector<llama_token> tokens(capacity);
    int                      total = 0;
    if (pc && !sweep) {
        total = llama_tokenize(llama_model_get_vocab(first.model.get()), argv[9], int(strlen(argv[9])), tokens.data(),
                               capacity, true, true);
        require(total > 0 && total <= capacity, "invalid prompt length");
    }
    std::unique_ptr<runner> ref;
    if (check && !sweep && !coalesce) {
        ref = std::make_unique<runner>(argv[2], 0, threads, 0);
    }
    connection link, kv_link;
    link.open(argv[4], port, !pc);
    int one = 1;
    require(setsockopt(link.fd, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one)) == 0,
            "cannot set TCP_NODELAY");
    std::vector<uint32_t> hello = { topology.local_edges ? (sweep ? 0x43594335u : 0x43594336u) :
                                    sweep ? 0x43594333u : coalesce ? 0x43594334u : 0x43594332u,
                                    uint32_t(dim), uint32_t(vocab), uint32_t(size),
                                    uint32_t(size >> 32), sweep ? 0u : uint32_t(chunk),         capacity,        uint32_t(regions.size()),
                                    uint32_t(window), uint32_t(total) };
    // A mismatched old binary or disabled peer fails before any extra frames.
    if (decode_tokens) { hello[0] ^= 0x80000000u; }
    if (kv_overlap) { hello[0] ^= 0x40000000u; }
    auto                  peer  = hello;
    link.transfer(hello.data(), hello.size() * 4, true);
    link.transfer(peer.data(), peer.size() * 4, false);
    require(std::equal(hello.begin(), hello.end() - 1, peer.begin()), "cycle model/protocol/window mismatch");
    if (!pc && !sweep) {
        require(peer.back() && peer.back() <= capacity, "invalid prompt size");
        total = int(peer.back());
    }
    hello.clear();
    for (auto r : regions) {
        hello.push_back(uint32_t(r.hi) | (topology.local_edges && r.phone ? 0x80000000u : 0u));
    }
    peer = hello;
    link.transfer(hello.data(), hello.size() * 4, true);
    link.transfer(peer.data(), peer.size() * 4, false);
    require(peer == hello, "cycle layout mismatch");
    if (decode_tokens) {
        uint32_t local_decode = uint32_t(decode_tokens), peer_decode = 0;
        link.transfer(&local_decode, sizeof(local_decode), true);
        link.transfer(&peer_decode, sizeof(peer_decode), false);
        require(local_decode == peer_decode, "cycle decode token count mismatch");
        fprintf(stderr, "CYCLE_DECODE_MODE role=%s max_steps=%d\n", argv[1], decode_tokens);
        if (kv_overlap) {
            uint32_t local_fragment = uint32_t(kv_fragment), peer_fragment = 0;
            link.transfer(&local_fragment, sizeof(local_fragment), true);
            link.transfer(&peer_fragment, sizeof(peer_fragment), false);
            require(local_fragment == peer_fragment, "KV fragment size mismatch");
            if (pc) {
                uint32_t ready = 0;
                link.transfer(&ready, sizeof(ready), false);
                require(ready == 1, "KV listener not ready");
            }
            kv_link.open(argv[4], port+1, !pc, !pc ? &link : nullptr);
            require(setsockopt(kv_link.fd, IPPROTO_TCP, TCP_NODELAY, (const char *) &one, sizeof(one)) == 0,
                    "cannot set KV TCP_NODELAY");
            if (!pc) {
                // Bound the queued KV data; the OS may adjust this value.
                const int sndbuf = int(kv_fragment);
                require(setsockopt(kv_link.fd, SOL_SOCKET, SO_SNDBUF, (const char *) &sndbuf, sizeof(sndbuf)) == 0,
                        "cannot set KV socket send buffer");
            }
        }
        fprintf(stderr, "CYCLE_KV_MODE role=%s mode=%s port=%d fragment_bytes=%zu\n",
                argv[1], kv_overlap ? "async" : "sync", kv_overlap ? port+1 : port, kv_overlap ? kv_fragment : 0);
    }
    if (!sweep && coalesce) {
        const int requested = chunk;
        chunk = llama_region_ring_coalesced_chunk_width(total, requested);
        fprintf(stderr, "CYCLE_TAIL_COALESCE role=%s tokens=%d requested_xg=%d requested_xp=%d xg=%d xp=%d\n",
                argv[1], total, requested, requested, chunk, chunk);
        if (!pc) {
            for (int i = 0; i < int(topology.phone.size()); ++i) {
                const auto r = regions[topology.phone[i]];
                phone[i]->initialize(threads, sessions ? r.size() : 0, r.hi);
            }
        } else if (check) {
            ref = std::make_unique<runner>(argv[2], 0, threads, 0);
        }
        // Do not charge the adjusted phone context initialization to prefill.
        uint32_t ready = 1;
        link.transfer(&ready, sizeof(ready), !pc);
        require(ready == 1, "invalid coalesced context ready");
    }
    if (sweep && !pc) {
        int index = 0, previous_xp = 0;
        for (;;) {
            uint32_t request[3];
            link.transfer(request, sizeof(request), false);
            if (!request[0]) {
                require(!request[1] && !request[2], "invalid sweep stop");
                break;
            }
            const bool sampling = request[1] == 0; // reserved calibration header
            require(request[0] <= capacity && request[1] <= capacity &&
                    request[2] > 0 && request[2] <= capacity, "invalid sweep request");
            total = int(request[0]);
            chunk = int(request[2]);
            if (sampling) {
                require(chunk <= 320 && total >= chunk, "invalid calibration shape");
                probe_frame(link, chunk, dim, false);
            } else {
                ++index;
            }
            fprintf(stderr, "CYCLE_REQUEST role=phone index=%d tokens=%d xg=%u xp=%d\n",
                    index, total, request[1], chunk);
            const auto setup = ggml_time_us();
            if (chunk != previous_xp) {
                for (auto & runner : phone) { runner->ctx.reset(); }
                for (int i = 0; i < int(topology.phone.size()); ++i) {
                    const auto r = regions[topology.phone[i]];
                    phone[i]->initialize(threads, sessions ? r.size() : 0, r.hi);
                }
            } else {
                for (auto & runner : phone) {
                    llama_synchronize(runner->ctx.get());
                    llama_memory_clear(llama_get_memory(runner->ctx.get()), false);
                }
            }
            fprintf(stderr, "CYCLE_REQUEST_SETUP role=phone index=%d setup_ms=%.3f context_reused=%d\n",
                    index, (ggml_time_us() - setup) / 1e3, int(previous_xp == chunk));
            previous_xp = chunk;
            const int transactions = int(topology.phone.size()) * ((total + chunk - 1) / chunk);
            cycle_phone_link transport(link, dim, total, int(topology.phone.size()), window, transactions,
                                       kv_overlap && !sampling ? &kv_link : nullptr, kv_fragment);
            std::vector<double> sample(topology.phone.size());
            transport.run(phone, sampling ? &sample : nullptr);
            if (sampling) {
                link.transfer(sample.data(), sample.size()*sizeof(double), true);
                for (auto & r : phone) { r->ctx.reset(); }
                previous_xp = 0;
                continue;
            }
            if (decode_tokens && !kv_overlap) { decode_send_phone_kv(link, phone, total); }
            fprintf(stderr, "CYCLE_DONE phone tokens=%d\n", total);
        }
        fprintf(stderr, "CYCLE_SWEEP_DONE role=phone requests=%d\n", index);
        return 0;
    }
    if (sweep) {
        const char * delay_env = std::getenv("LLAMA_DUAL_SWEEP_DELAY");
        const int delay = delay_env ? number(delay_env, 0, 120) : 5;
        if (adaptive) {
            const auto calibration = ggml_time_us();
            std::vector<double> refill_sum(stages);
            int64_t last_preload = 0;
            const auto & anchor = requests.front().prompt;
            int anchor_n = llama_tokenize(llama_model_get_vocab(first.model.get()), anchor.data(),
                                                int(anchor.size()), tokens.data(), capacity, true, true);
            require(anchor_n >= (adaptive_chunks ? 1 : 32) && anchor_n <= capacity, "invalid calibration anchor");
            if (adaptive_chunks && anchor_n < 1280) {
                // Keep the full width envelope on short/resumed sweeps.
                const int original_n = anchor_n;
                for (; anchor_n < 1280; ++anchor_n) { tokens[anchor_n] = tokens[anchor_n % original_n]; }
            }
            for (int sample_width : cycle_profile_widths(coalesce, adaptive_chunks)) {
                if (sample_width > anchor_n && !coalesce) { break; }
                const int width = std::min(sample_width, anchor_n);
                if (!profile.samples.empty() && width == profile.samples.back().width) { break; }
                chunk = width;
                const int n = std::min(anchor_n / width, 4) * width;
                uint32_t header[] = {uint32_t(n), 0, uint32_t(width)};
                link.transfer(header, sizeof(header), true);
                const double net = probe_frame(link, width, dim, true);
                std::vector<double> times(regions.size()), remote(topology.phone.size());
                cycle_execute(link, regions, topology, slots.data(), load, count, stages, threads, cuda, window,
                              dim, vocab, n, width, tokens, nullptr, ggml_time_us(), 0, 0, load_us, &times,
                              0, 0, 0, native ? mode : cycle_runtime_mode::full, native_prefix_ngl);
                link.transfer(remote.data(), remote.size()*sizeof(double), false);
                for (size_t j = 0; j < topology.phone.size(); ++j) { times[topology.phone[j]] = remote[j]; }
                size_t gpu_rank = 0;
                for (size_t j = 0; j < times.size(); ++j) {
                    times[j] /= n / width;
                    require(std::isfinite(times[j]) && times[j] > 0, "invalid calibration");
                    fprintf(stderr, "CYCLE_SAMPLE region=%zu width=%d chunks=%d compute_ms=%.6f link_ms=%.6f refill_ms=%.6f\n",
                            j, width, n/width, times[j], net, regions[j].phone ? 0.0 : profile.refill_ms[gpu_rank++]);
                }
                for (int j = 0; j < stages; ++j) { refill_sum[j] += profile.refill_ms[j]; }
                profile.samples.push_back({width, net, std::move(times)});
                if (native) {
                    for (int b = 0; b < count; ++b) {
                        require(slots[b].active && !slots[b].active->ctx && !slots[b].weights &&
                                !slots[b].loading.valid(), "native GPG calibration must retain weights");
                    }
                } else {
                    load_us = 0;
                    for (int b = 0; b < count; ++b) { slots[b].active = load(b); }
                    last_preload = load_us;
                }
            }
            calibrating = false;
            for (int j = 0; j < stages; ++j) {
                profile.refill_ms[j] = refill_sum[j] / profile.samples.size();
            }
            fprintf(stderr, "CYCLE_CALIBRATION samples=%zu elapsed_ms=%.3f\n",
                    profile.samples.size(), (ggml_time_us() - calibration)/1e3);
            if (!native) { load_us = last_preload; }
        }
        for (size_t i = 0; i < requests.size(); ++i) {
            auto & request = requests[i];
            chunk = request.xg;
            const auto request_start = (i || adaptive) ? ggml_time_us() : cold_start;
            auto request_preload = adaptive && !native ? load_us : preload_us;
            if (i) {
                load_us = 0;
                const auto begin = ggml_time_us();
                for (int b = 0; b < count; ++b) {
                    if (native) {
                        require(slots[b].active && !slots[b].active->ctx && !slots[b].weights && !slots[b].loading.valid(),
                                "native GPG model not retained");
                    } else {
                        require(!slots[b].active && !slots[b].loading.valid(), "previous bank not drained");
                        slots[b].active = load(b);
                    }
                }
                request_preload = ggml_time_us() - begin;
            }
            total = llama_tokenize(llama_model_get_vocab(slots[0].active->model.get()), request.prompt.data(),
                                   int(request.prompt.size()), tokens.data(), capacity, true, true);
            require(total > 0 && total <= capacity - decode_tokens, "prompt plus decode exceeds context capacity");
            std::unique_ptr<cycle_decode_state> decode;
            if (decode_tokens) { decode = std::make_unique<cycle_decode_state>(stages); }
            double plan_ms = 0, predicted = 0;
            int tried = 0;
            std::array<int, 2> requested = {request.xg, request.xp};
            if (adaptive) {
                const auto begin = ggml_time_us();
                const auto & scoring_profile = replay_path ? replay.profiles.at(replay.ids.at(i)) : profile;
                std::array<int, 2> seeds{};
                const auto best = scoring_profile.choose(regions, total, dim, tried, coalesce, &requested, native, window,
                                                         linear_no_dag, scoring, true, std::numeric_limits<double>::infinity(),
                                                         adaptive_chunks, &seeds);
                if (adaptive_chunks) {
                    fprintf(stderr, "CYCLE_CHUNK_SEEDS index=%zu gpu=%d phone=%d\n", i+1, seeds[0], seeds[1]);
                }
                plan_ms = (ggml_time_us() - begin)/1e3;
                if (!native && !label) {
                    const auto & d = best.dual;
                    using llama_ring_planner::device;
                    fprintf(stderr, "CYCLE_DAG index=%zu resource_lb_ms=%.6f dependency_lb_ms=%.6f pipeline_lb_ms=%.6f "
                            "serial_ms=%.6f gpu_busy_ms=%.6f phone_busy_ms=%.6f link_up_busy_ms=%.6f link_down_busy_ms=%.6f "
                            "weight_busy_ms=%.6f gpu_phone_overlap_ms=%.6f gpu_weight_overlap_ms=%.6f "
                            "weight_exposed_ms=%.6f pipeline_fill_ms=%.6f pipeline_drain_ms=%.6f pruned=%d drain_overrides=%d\n",
                            i+1, d.resource, d.dependency, d.pipeline, d.serial,
                            best.busy_ms[(size_t) device::GPU], best.busy_ms[(size_t) device::PHONE],
                            best.transfer_busy_ms[1], best.transfer_busy_ms[2], best.weight_h2d_busy_ms,
                            d.gpu_phone, d.gpu_weight, best.weight_h2d_exposed_ms, d.fill, d.drain, d.pruned, d.overrides);
                }
                if (replay_path) {
                    fprintf(stderr, "CYCLE_PROFILE_REPLAY index=%zu profile=%zu\n", i+1, replay.ids.at(i));
                }
                chunk = request.xg = best.xg;
                request.xp = best.xp;
                predicted = best.wall_ms;
                fprintf(stderr, "CYCLE_SELECT index=%zu tokens=%d xg=%d xp=%d planner_ms=%.3f predicted_ms=%.3f tried=%d requested_xg=%d requested_xp=%d\n",
                        i+1, total, chunk, request.xp, plan_ms, predicted, tried, requested[0], requested[1]);
            }
            if (coalesce) {
                if (!adaptive) {
                    chunk = request.xg = llama_region_ring_coalesced_chunk_width(total, requested[0]);
                    request.xp = llama_region_ring_coalesced_chunk_width(total, requested[1]);
                }
                fprintf(stderr, "CYCLE_TAIL_COALESCE role=pc index=%zu tokens=%d requested_xg=%d requested_xp=%d xg=%d xp=%d\n",
                        i+1, total, requested[0], requested[1], chunk, request.xp);
            }
            fprintf(stderr, "CYCLE_REQUEST role=pc index=%zu xg=%d xp=%d\n", i + 1, chunk, request.xp);
            if (check) { ref = std::make_unique<runner>(argv[2], 0, threads, 0); }
            uint32_t header[] = { uint32_t(total), uint32_t(chunk), uint32_t(request.xp) };
            const auto start = ggml_time_us();
            if (decode && kv_overlap) {
                decode->receiver = std::make_unique<decode_kv_receiver>(link, kv_link, regions, topology, total, dim, kv_fragment);
            }
            link.transfer(header, sizeof(header), true);
            cycle_execute(link, regions, topology, slots.data(), load, count, stages, threads, cuda, window, dim, vocab, total,
                          request.xp, tokens, ref.get(), start, request_start, request_preload, load_us, nullptr, plan_ms, predicted, tried, mode, native_prefix_ngl, resident_ngl, decode.get());
            if (decode) {
                cycle_decode_pc(link, regions, topology, slots.data(), count, *decode, canonical, phone_cpu,
                                total, decode_tokens, cuda, ref.get(), request.xg == request.xp);
            }
            ref.reset();
            if (i + 1 < requests.size()) {
                std::this_thread::sleep_for(std::chrono::seconds(delay));
            }
        }
        uint32_t stop[3]{};
        link.transfer(stop, sizeof(stop), true);
        fprintf(stderr, "CYCLE_SWEEP_DONE role=pc requests=%zu\n", requests.size());
        return 0;
    }
    const int chunks = (total + chunk - 1) / chunk;
    const int transactions = int(topology.phone.size()) * chunks;
    if (!pc) {
        cycle_phone_link transport(link, dim, total, int(topology.phone.size()), window, transactions);
        transport.run(phone);
        fprintf(stderr, "CYCLE_DONE phone tokens=%d\n", total);
        return 0;
    }
    cycle_execute(link, regions, topology, slots.data(), load, count, stages, threads, cuda, window, dim, vocab, total,
                  chunk, tokens, ref.get(), ggml_time_us(), cold_start, preload_us, load_us);
    return 0;
}

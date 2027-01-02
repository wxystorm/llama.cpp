// Fixed-placement dual sweep. All samples are collected on this connection.
inline std::vector<int> cycle_profile_widths(bool coalesce, bool adaptive_chunks) {
    if (adaptive_chunks) {
        // Measure both sides of likely kernel transitions and small tails.
        return {1, 8, 16, 24, 32, 33, 48, 64, 65, 80, 96, 97, 112, 128, 129,
                160, 192, 193, 224, 256, 257, 320};
    }
    return coalesce ? std::vector<int>{16,24,32,64,96,128,192,256,320}
                    : std::vector<int>{16,24,32,64,96,128,192,256};
}
struct cycle_profile {
    struct point {
        int width;
        double link_ms;
        std::vector<double> compute_ms;
    };
    std::vector<point> samples;
    std::vector<double> refill_ms;

    template<class Value>
    double estimate(int n, Value value) const {
        const point * prev = nullptr;
        for (const auto & p : samples) {
            if (p.width >= n) {
                if (!prev || p.width == n) { return value(p); }
                return value(*prev) + (value(p) - value(*prev)) *
                    (n - prev->width) / (p.width - prev->width);
            }
            prev = &p;
        }
        throw std::runtime_error("unprofiled chunk width");
    }

    // Pick a device-specific seed from measured aggregate Region service.
    // Keep legacy and sampled widths, even below the efficient seed, because
    // smaller chunks may improve overlap. Evaluate both tail strategies.
    std::vector<int> adaptive_widths(const std::vector<region> & regions, int total,
                                     bool phone, int & seed) const {
        const int cap = std::min(samples.back().width, phone ? total : total / 2);
        const auto unit_cost = [&](const point & p) {
            double ms = 0;
            for (size_t i = 0; i < regions.size(); ++i) {
                if (regions[i].phone == phone) { ms += p.compute_ms.at(i); }
            }
            return ms / p.width;
        };
        double best = std::numeric_limits<double>::infinity();
        for (const auto & p : samples) {
            if (p.width >= 16 && p.width <= cap) { best = std::min(best, unit_cost(p)); }
        }
        seed = 0;
        std::vector<int> widths;
        const auto add = [&](int w) {
            if (w >= 16 && w <= cap) { widths.push_back(w); }
        };
        for (const auto & p : samples) {
            add(p.width);
            if (!seed && p.width >= 16 && p.width <= cap && unit_cost(p) <= 1.15 * best) {
                seed = p.width;
            }
        }
        for (int w : llama_ring_planner::first_cycle_chunk_candidates) { add(w); }
        if (seed) {
            for (int w = seed; w <= cap; w += seed) {
                add(w);
                // For a target count ceil(N/w), the smallest width preserving
                // that count is ceil(N / ceil(N/w)).
                const int count = (total + w - 1) / w;
                add((total + count - 1) / count);
            }
        }
        // The raw candidate always survives; coalescing is another candidate.
        const size_t n = widths.size();
        for (size_t i = 0; i < n; ++i) {
            const int w = llama_region_ring_coalesced_chunk_width(total, widths[i]);
            if (w <= samples.back().width) { widths.push_back(w); }
        }
        std::sort(widths.begin(), widths.end());
        widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
        return widths;
    }

    // Native GPG drains the PC prefix before running the suffix. Both
    // share the same PC worker; the phone and two TCP directions overlap.
    // All weights are resident. Compute samples include native op offload.
    bool score_native(int total, int window, llama_ring_planner::candidate & c) const {
        using llama_ring_planner::device;
        const auto compute = [&](int region, int n) {
            return estimate(n, [&](const point & p) { return p.compute_ms.at(region); });
        };
        const auto transfer = [&](int n) {
            return estimate(n, [](const point & p) { return p.link_ms; });
        };
        const int ng = (total + c.xg - 1) / c.xg, np = (total + c.xp - 1) / c.xp;
        std::vector<double> prefix_end(ng), return_end(np);
        double prefix = 0, sent = 0, phone = 0, returned = 0;
        for (int i = 0; i < ng; ++i) {
            prefix += compute(0, std::min(c.xg, total - i*c.xg));
            prefix_end[i] = prefix;
        }
        for (int i = 0; i < np; ++i) {
            const int n = std::min(c.xp, total - i*c.xp);
            const int end = i*c.xp + n;
            const double t = transfer(n);
            const double credit = i >= window ? return_end[i-window] : 0.0;
            sent = std::max({sent, prefix_end[(end-1)/c.xg], credit}) + t;
            const double p = compute(1, n);
            phone = std::max(phone, sent) + p;
            returned = std::max(returned, phone) + t;
            return_end[i] = returned;
            c.busy_ms[(size_t) device::PHONE] += p;
            c.transfer_service_ms[1] += t;
            c.transfer_service_ms[2] += t;
        }
        double suffix = prefix;
        c.busy_ms[(size_t) device::GPU] = prefix;
        for (int i = 0; i < ng; ++i) {
            const int n = std::min(c.xg, total - i*c.xg);
            const int end = i*c.xg + n;
            const double t = compute(2, n);
            suffix = std::max(suffix, return_end[(end-1)/c.xp]) + t;
            c.busy_ms[(size_t) device::GPU] += t;
        }
        c.transfer_event_count[1] = c.transfer_event_count[2] = np;
        c.wall_ms = suffix;
        return std::isfinite(suffix) && suffix > 0;
    }

    // w/o DAG: adapt the historical score_linear_no_dag to the dual
    // runtime's measured Region service and XP-sized TCP frames in both
    // directions. Fractional chunk counts deliberately ignore tail events;
    // all rolling refills are exposed. No queues, dependencies or overlap.
    bool score_linear_no_dag(const std::vector<region> & regions, int total,
                             llama_ring_planner::candidate & c) const {
        using llama_ring_planner::device;
        if (total <= 0 || c.xg <= 0 || c.xp <= 0) { return false; }
        size_t gpu_rank = 0;
        for (size_t i = 0; i < regions.size(); ++i) {
            const bool phone = regions[i].phone;
            const int x = phone ? c.xp : c.xg;
            const double work = estimate(x, [&](const point & p) { return p.compute_ms.at(i); });
            if (!std::isfinite(work) || work < 0) { return false; }
            c.busy_ms[(size_t) (phone ? device::PHONE : device::GPU)] += work * (double(total) / x);
            if (!phone) {
                // The first two banks are preloaded outside Prefill.
                if (gpu_rank >= 2) {
                    const double refill = refill_ms.at(gpu_rank);
                    if (!std::isfinite(refill) || refill < 0) { return false; }
                    c.weight_h2d_busy_ms += refill;
                }
                ++gpu_rank;
            }
            if (i + 1 < regions.size() && phone != regions[i + 1].phone) {
                const size_t lane = phone ? 2 : 1;
                const double transfer = estimate(c.xp, [](const point & p) { return p.link_ms; });
                if (!std::isfinite(transfer) || transfer < 0) { return false; }
                const double service = transfer * (double(total) / c.xp);
                c.transfer_busy_ms[lane] += service;
                c.transfer_service_ms[lane] += service;
                c.transfer_event_count[lane] += (total + c.xp - 1) / c.xp;
            }
        }
        c.weight_h2d_exposed_ms = c.weight_h2d_busy_ms;
        c.wall_ms = c.weight_h2d_busy_ms;
        for (size_t i = 0; i < c.busy_ms.size(); ++i) {
            c.wall_ms += c.busy_ms[i];
            c.service_ms_per_token[i] = c.busy_ms[i] / total;
        }
        for (double t : c.transfer_busy_ms) { c.wall_ms += t; }
        c.pc_compute_bound_ms = c.busy_ms[(size_t) device::GPU];
        c.phone_link_ms_per_token = (c.transfer_busy_ms[1] + c.transfer_busy_ms[2]) / total;
        c.coarse_ms = c.wall_ms;
        return std::isfinite(c.wall_ms) && c.wall_ms > 0;
    }

    llama_ring_planner::candidate choose(const std::vector<region> & regions, int total, int dim,
                                         int & tried, bool coalesce = false,
                                         std::array<int, 2> * requested = nullptr,
                                         bool native = false, int window = 16,
                                         bool linear_no_dag = false,
                                         llama_ring_planner::dual_score scoring = llama_ring_planner::dual_score::full,
                                         bool prune = true,
                                         double budget = std::numeric_limits<double>::infinity(),
                                         bool adaptive_chunks = false,
                                         std::array<int, 2> * seeds = nullptr) const {
        using namespace llama_ring_planner;
        model m;
        m.dual_mode = scoring;
        int skipped = 0;
        m.dual_cutoff = budget;
        double lowest = std::numeric_limits<double>::infinity();
        m.layers = regions.back().hi;
        m.tokens = total;
        m.hidden = dim;
        m.phone_full_return_stream = true;
        m.shared_phone_link = false;
        m.gpu_weight_streaming = !native;
        std::vector<llama_region_ring_region> layout;
        std::vector<int> index(m.layers, -1), gpu_rank(m.layers, -1);
        int gpu_count = 0, phone_count = 0;
        for (size_t i = 0; i < regions.size(); ++i) {
            index[regions[i].lo] = int(i);
            layout.emplace_back(regions[i].phone ? device::PHONE : device::GPU, regions[i].lo, regions[i].hi);
            if (regions[i].phone) { ++phone_count; }
            else { gpu_rank[regions[i].lo] = gpu_count++; }
        }
        // The simulator checks the generic callback but dispatches by exact region.
        m.compute_ms = [](device, int, int, int, double &) { return false; };
        m.compute_region_ms = [&](device, int lo, int, int n, int, bool, double & ms) {
            ms = estimate(n, [&](const point & p) { return p.compute_ms.at(index.at(lo)); });
            return ms > 0;
        };
        m.transfer_ms = [&](device, device, size_t bytes, double & ms) {
            ms = estimate(int(bytes / sizeof(float) / dim), [](const point & p) { return p.link_ms; });
            return ms > 0;
        };
        m.region_refill_ms = [&](int lo, int, double & ms) {
            ms = refill_ms.at(gpu_rank.at(lo));
            return ms > 0;
        };
        candidate best;
        std::vector<int> widths;
        if (total <= 256) { widths = {16, 24}; }
        widths.insert(widths.end(), first_cycle_chunk_candidates.begin(), first_cycle_chunk_candidates.end());
        std::vector<int> gpu_widths = widths, phone_widths = widths;
        if (adaptive_chunks) {
            int g = 0, p = 0;
            gpu_widths = adaptive_widths(regions, total, false, g);
            phone_widths = adaptive_widths(regions, total, true, p);
            if (seeds) { *seeds = {g, p}; }
        }
        std::unordered_set<uint32_t> evaluated;
        for (int xg : gpu_widths) {
            if ((!adaptive_chunks && !native && 2*xg > total) || xg > samples.back().width) { continue; }
            for (int xp : phone_widths) {
                if ((!native && xp > total) || xp > samples.back().width) { continue; }
                candidate c;
                c.xg = native ? std::min(total, xg) : coalesce ? llama_region_ring_coalesced_chunk_width(total, xg) : xg;
                c.xp = native ? std::min(total, xp) : coalesce ? llama_region_ring_coalesced_chunk_width(total, xp) : xp;
                if (c.xg > samples.back().width || c.xp > samples.back().width) { continue; }
                if (!evaluated.insert((uint32_t(c.xg) << 16) | uint32_t(c.xp)).second) { continue; }
                c.cycles = phone_count;
                ++tried;
                if (prune && best.wall_ms > 0) { m.dual_cutoff = std::min(budget, best.wall_ms); }
                const bool valid = native ? score_native(total, window, c) :
                    linear_no_dag ? score_linear_no_dag(regions, total, c) : simulate(m, layout, c);
                skipped += c.dual.pruned;
                if (c.dual.pruned) { lowest = std::min(lowest, c.dual.pipeline); }
                if (valid && std::isfinite(c.wall_ms) && c.wall_ms > 0 &&
                    (!best.wall_ms || llama_dual_plan_rank(c) < llama_dual_plan_rank(best))) {
                    best = std::move(c);
                    if (requested) { *requested = {xg, xp}; }
                }
            }
        }
        // Every candidate missed the remaining layout budget. Return only
        // the certificate, never a fabricated makespan or chunk selection.
        if (skipped && std::isfinite(budget) && (!best.wall_ms || best.wall_ms > budget)) {
            if (best.wall_ms) { lowest = std::min(lowest, best.wall_ms); }
            best = candidate{};
            best.dual.pipeline = lowest;
            best.dual.pruned = skipped;
            return best;
        }
        require(best.wall_ms > 0, "no dual plan: need >=32 tokens and a valid calibration");
        best.dual.pruned = skipped;
        return best;
    }
};

#ifndef LLAMA_DUAL_OFFLINE_PROFILE
// Echo the actual FP32 frame size. Half the median RTT assumes a symmetric link.
static double probe_frame(connection & link, int width, int dim, bool pc) {
    std::vector<float> frame(size_t(width) * dim);
    std::array<double, 3> times;
    for (auto & t : times) {
        const auto start = ggml_time_us();
        link.transfer(frame.data(), frame.size()*sizeof(float), pc);
        link.transfer(frame.data(), frame.size()*sizeof(float), !pc);
        t = std::max<int64_t>(1, ggml_time_us() - start) / 2000.0;
    }
    std::sort(times.begin(), times.end());
    return times[1];
}
#endif

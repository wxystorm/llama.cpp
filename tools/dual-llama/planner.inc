// Fixed-placement dual sweep. All samples are collected on this connection.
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

    llama_ring_planner::candidate choose(const std::vector<region> & regions, int total, int dim,
                                         int & tried, bool coalesce = false,
                                         std::array<int, 2> * requested = nullptr) const {
        using namespace llama_ring_planner;
        model m;
        m.layers = regions.back().hi;
        m.tokens = total;
        m.hidden = dim;
        m.phone_full_return_stream = true;
        m.shared_phone_link = false;
        m.gpu_weight_streaming = true;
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
        std::unordered_set<uint32_t> evaluated;
        for (int xg : widths) {
            if (2*xg > total || xg > samples.back().width) { continue; }
            for (int xp : widths) {
                if (xp > total || xp > samples.back().width) { continue; }
                candidate c;
                c.xg = coalesce ? llama_region_ring_coalesced_chunk_width(total, xg) : xg;
                c.xp = coalesce ? llama_region_ring_coalesced_chunk_width(total, xp) : xp;
                if (c.xg > samples.back().width || c.xp > samples.back().width) { continue; }
                if (!evaluated.insert((uint32_t(c.xg) << 16) | uint32_t(c.xp)).second) { continue; }
                c.cycles = phone_count;
                ++tried;
                if (simulate(m, layout, c) && std::isfinite(c.wall_ms) && c.wall_ms > 0 &&
                    (!best.wall_ms || llama_dual_plan_rank(c) < llama_dual_plan_rank(best))) {
                    best = std::move(c);
                    if (requested) { *requested = {xg, xp}; }
                }
            }
        }
        require(best.wall_ms > 0, "no dual DAG plan: need >=32 tokens and a valid calibration");
        return best;
    }
};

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

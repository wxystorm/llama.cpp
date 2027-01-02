// Offline layout scoring with the same fixed-placement DAG as llama-dual.
#include "planner-ranking.h"

#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <iostream>
#include <stdexcept>

struct region {
    int lo, hi;
    bool phone;
};

static void require(bool condition, const char * error) {
    if (!condition) {
        throw std::runtime_error(error);
    }
}

#define LLAMA_DUAL_OFFLINE_PROFILE
#include "planner.inc"
#undef LLAMA_DUAL_OFFLINE_PROFILE

static std::vector<region> parse(const std::string & spec, int layers) {
    std::vector<region> layout;
    int lo = 0;
    for (size_t i = 0; i < spec.size();) {
        const char dev = spec[i++];
        require(dev == 'G' || dev == 'P', "bad device");
        const size_t start = i;
        while (i < spec.size() && spec[i] >= '0' && spec[i] <= '9') { ++i; }
        require(i > start, "missing region depth");
        const int n = std::stoi(spec.substr(start, i - start));
        require(n > 0 && n <= layers - lo, "bad region depth");
        require(dev != 'P' || (!layout.empty() && !layout.back().phone), "bad phone region");
        layout.push_back({lo, lo+n, dev == 'P'});
        lo += n;
        if (i == spec.size()) { break; }
        require(spec[i++] == ',' && i < spec.size(), "bad region separator");
    }
    require(lo == layers && !layout.empty() && !layout.back().phone, "layout must cover model and end on PC");
    return layout;
}

template<class T>
static T read(std::istream & in) {
    T value{};
    require(bool(in >> value), "invalid or incomplete manifest");
    return value;
}

static double positive(std::istream & in) {
    const double x = read<double>(in);
    require(std::isfinite(x) && x > 0, "invalid profile time");
    return x;
}

int main(int argc, char ** argv) {
    try {
        const std::string mode = argc == 3 ? argv[2] : "";
        const bool bounded = mode == "--bound";
        require(argc == 2 || (argc == 3 && (bounded || mode == "--exhaustive")),
                "usage: llama-dual-layout-plan MANIFEST [--bound|--exhaustive]");
        std::map<int, double> incumbents;
        std::ifstream in(argv[1]);
        require(bool(in), "cannot open manifest");
        require(read<std::string>(in) == "DUAL_LAYOUT_PLAN_V1", "bad manifest version");
        const int layers = read<int>(in), dim = read<int>(in), chunk_policy = read<int>(in);
        const int count = read<int>(in), nwidths = read<int>(in), nlengths = read<int>(in);
        require(layers > 0 && layers <= 1024 && dim > 0 && dim <= 65536 &&
                (chunk_policy >= 0 && chunk_policy <= 2) && count > 0 && nwidths > 0 && nwidths <= 32 &&
                nlengths > 0 && nlengths <= 512, "bad manifest shape");
        std::vector<int> lengths(nlengths);
        for (int & n : lengths) {
            n = read<int>(in);
            require(n >= 32 && n <= 4096, "bad prompt length");
        }
        const std::string header = "layout,tokens,xg,xp,predicted_ms,tried,pruned,resource_lb_ms,dependency_lb_ms,pipeline_lb_ms,"
                     "serial_ms,gpu_phone_overlap_ms,gpu_weight_overlap_ms,pipeline_fill_ms,pipeline_drain_ms,"
                     "weight_exposed_ms,drain_overrides,gpu_busy_ms,phone_busy_ms,weight_busy_ms,link_up_busy_ms,link_down_busy_ms,layout_bound_ms\n";
        std::cout << header << std::setprecision(12);
        for (int i = 0; i < count; ++i) {
            const auto spec = read<std::string>(in);
            const auto layout = parse(spec, layers);
            cycle_profile profile;
            int phones = 0;
            for (const auto & r : layout) {
                if (r.phone) { ++phones; }
                else { profile.refill_ms.push_back(positive(in)); }
            }
            require(phones > 0, "missing phone region");
            for (int w = 0; w < nwidths; ++w) {
                cycle_profile::point pt;
                pt.width = read<int>(in);
                require(pt.width > 0 && pt.width <= 1024 &&
                        (profile.samples.empty() || pt.width > profile.samples.back().width), "bad widths");
                pt.link_ms = positive(in);
                for (size_t j = 0; j < layout.size(); ++j) {
                    pt.compute_ms.push_back(positive(in));
                }
                profile.samples.push_back(std::move(pt));
            }
            using namespace llama_ring_planner;
            // Compare sums over the same lengths, separately per Cycle count.
            // Never report an optimistic bound as a simulated latency.
            auto & incumbent = incumbents[phones];
            double sum = 0;
            int attempts = 0, skipped = 0;
            std::ostringstream rows;
            rows << std::setprecision(12);
            bool eliminated = false;
            for (const int n : lengths) {
                int tried = 0;
                const double remaining = bounded && incumbent > 0 ?
                    std::max(0.0, incumbent - sum) + 1e-6 * std::max(1.0, incumbent) :
                    std::numeric_limits<double>::infinity();
                const auto best = profile.choose(layout, n, dim, tried, chunk_policy == 1, nullptr,
                                                 false, 16, false, dual_score::full, bounded, remaining, chunk_policy == 2);
                attempts += tried;
                skipped += best.dual.pruned;
                if (!best.wall_ms) {
                    // Previous exact minima + this length's lower bound +
                    // zero for unvisited lengths. No second graph pass.
                    const double lb = (sum + best.dual.pipeline) / lengths.size();
                    std::cout << '"' << spec << "\",,,,," << attempts << ',' << skipped
                              << std::string(std::count(header.begin(), header.end(), ',') - 6, ',') << lb << '\n';
                    eliminated = true;
                    break;
                }
                sum += best.wall_ms;
                const auto & d = best.dual;
                rows << '"' << spec << '"' << ',' << n << ',' << best.xg << ',' << best.xp
                          << ',' << best.wall_ms << ',' << tried << ',' << d.pruned << ',' << d.resource
                          << ',' << d.dependency << ',' << d.pipeline << ',' << d.serial << ',' << d.gpu_phone
                          << ',' << d.gpu_weight << ',' << d.fill << ',' << d.drain << ',' << best.weight_h2d_exposed_ms
                          << ',' << d.overrides << ',' << best.busy_ms[(size_t) device::GPU]
                          << ',' << best.busy_ms[(size_t) device::PHONE] << ',' << best.weight_h2d_busy_ms
                          << ',' << best.transfer_busy_ms[1] << ',' << best.transfer_busy_ms[2] << ",\n";
            }
            if (eliminated) { continue; }
            std::cout << rows.str();
            if (!incumbent || sum < incumbent) { incumbent = sum; }
        }
        in >> std::ws;
        require(in.eof(), "trailing manifest data");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "layout-plan: " << error.what() << '\n';
        return 1;
    }
}

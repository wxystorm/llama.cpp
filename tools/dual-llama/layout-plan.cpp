// Offline layout scoring with the same fixed-placement DAG as llama-dual.
#include "planner-ranking.h"

#include <fstream>
#include <iomanip>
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
        require(argc == 2, "usage: llama-dual-layout-plan MANIFEST");
        std::ifstream in(argv[1]);
        require(bool(in), "cannot open manifest");
        require(read<std::string>(in) == "DUAL_LAYOUT_PLAN_V1", "bad manifest version");
        const int layers = read<int>(in), dim = read<int>(in), coalesce = read<int>(in);
        const int count = read<int>(in), nwidths = read<int>(in), nlengths = read<int>(in);
        require(layers > 0 && layers <= 1024 && dim > 0 && dim <= 65536 &&
                (coalesce == 0 || coalesce == 1) && count > 0 && nwidths > 0 && nwidths <= 32 &&
                nlengths > 0 && nlengths <= 512, "bad manifest shape");
        std::vector<int> lengths(nlengths);
        for (int & n : lengths) {
            n = read<int>(in);
            require(n >= 32 && n <= 4096, "bad prompt length");
        }
        std::cout << "layout,tokens,xg,xp,predicted_ms,tried\n" << std::setprecision(12);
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
            for (const int n : lengths) {
                int tried = 0;
                const auto best = profile.choose(layout, n, dim, tried, coalesce != 0);
                std::cout << '"' << spec << '"' << ',' << n << ',' << best.xg << ',' << best.xp
                          << ',' << best.wall_ms << ',' << tried << '\n';
            }
        }
        in >> std::ws;
        require(in.eof(), "trailing manifest data");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "layout-plan: " << error.what() << '\n';
        return 1;
    }
}

// Offline fixed-layout integer oracle. The online Planner and runtime are untouched.
#include "planner-ranking.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

struct region { int lo, hi; bool phone; };
static void require(bool ok, const char * msg) { if (!ok) { throw std::runtime_error(msg); } }

#define LLAMA_DUAL_OFFLINE_PROFILE
#include "planner.inc"
#undef LLAMA_DUAL_OFFLINE_PROFILE

using namespace llama_ring_planner;
using clock_type = std::chrono::steady_clock;
static constexpr double inf = std::numeric_limits<double>::infinity();

static double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}
static double tolerance(double x) { return 1e-6 * std::max(1.0, x); }
static double conservative(double x) { return std::max(0., x-tolerance(x)); }

template<class T> static T read(std::istream & in) {
    T x{}; require(bool(in >> x), "incomplete manifest"); return x;
}
static double positive(std::istream & in) {
    const double x = read<double>(in);
    require(std::isfinite(x) && x > 0, "invalid profile time"); return x;
}
static std::vector<region> parse_layout(const std::string & spec, int layers) {
    std::vector<region> a;
    int lo = 0;
    for (size_t i = 0; i < spec.size();) {
        const char d = spec[i++];
        require(d == (a.size() % 2 ? 'P' : 'G'), "oracle needs alternating G,P,...,G");
        const size_t start = i;
        while (i < spec.size() && spec[i] >= '0' && spec[i] <= '9') { ++i; }
        require(i > start, "missing region depth");
        const int n = std::stoi(spec.substr(start, i-start));
        require(n > 0 && n <= layers-lo, "invalid region depth");
        a.push_back({lo, lo+n, d == 'P'}); lo += n;
        if (i == spec.size()) { break; }
        require(spec[i++] == ',' && i < spec.size(), "bad region separator");
    }
    require(lo == layers && a.size() >= 3 && !a.back().phone, "invalid alternating G/P layout");
    return a;
}

// Effective legal integer domain of the current adaptive policy: every base
// width in its cap, plus the existing coalescing rule applied to every base
// width. In particular odd N may admit ceil(N/2) for G after coalescing.
static std::vector<int> integer_domain(int total, int maximum, bool phone) {
    const int cap = std::min(maximum, phone ? total : total/2);
    std::set<int> out;
    for (int x = 16; x <= cap; ++x) {
        out.insert(x);
        const int merged = llama_region_ring_coalesced_chunk_width(total, x);
        if (merged <= maximum && merged <= total) { out.insert(merged); }
    }
    require(!out.empty(), "empty integer width domain");
    return {out.begin(), out.end()};
}

struct width_data {
    int m = 0, first = 0, tail = 0;
    double work = 0, link = 0;
    std::vector<double> by_region;
    std::vector<double> first_gpu_prefix, final_gpu_suffix;
};

struct oracle_model {
    const cycle_profile & profile;
    const std::vector<region> & regions;
    const int total, dim, cycles, max_width;
    std::vector<llama_region_ring_region> layout;
    // Identical compute/transfer lookups as cycle_profile::choose. Cache
    // interpolation once per integer length, including all tails.
    std::vector<std::vector<double>> compute;
    std::vector<double> link;
    std::map<int, width_data> g, p;
    double refill_work = 0;

    oracle_model(const cycle_profile & pr, const std::vector<region> & rs, int n, int hidden)
        : profile(pr), regions(rs), total(n), dim(hidden), cycles(int(rs.size()/2)),
          max_width(pr.samples.back().width), compute(rs.size(), std::vector<double>(max_width+1)),
          link(max_width+1) {
        for (size_t r = 0; r < regions.size(); ++r) {
            const auto & a = regions[r];
            layout.emplace_back(a.phone ? device::PHONE : device::GPU, a.lo, a.hi);
            for (int x = 1; x <= max_width; ++x) {
                compute[r][x] = profile.estimate(x, [r](const cycle_profile::point & pt) { return pt.compute_ms.at(r); });
            }
        }
        for (int x = 1; x <= max_width; ++x) {
            link[x] = profile.estimate(x, [](const cycle_profile::point & pt) { return pt.link_ms; });
        }
        for (size_t j = 2; j < profile.refill_ms.size(); ++j) { refill_work += profile.refill_ms[j]; }
        for (int x : integer_domain(total, max_width, false)) { g.emplace(x, precompute(x, false)); }
        for (int x : integer_domain(total, max_width, true)) { p.emplace(x, precompute(x, true)); }
    }

    width_data precompute(int x, bool phone) const {
        width_data a;
        a.m = (total+x-1)/x; a.first = std::min(x, total);
        a.tail = total-(a.m-1)*x;
        a.by_region.assign(regions.size(), 0);
        a.first_gpu_prefix.assign(a.m+1, 0);
        a.final_gpu_suffix.assign(a.m+1, 0);
        for (size_t r = 0; r < regions.size(); ++r) {
            if (regions[r].phone != phone) { continue; }
            for (int j = 0; j < a.m; ++j) {
                a.by_region[r] += compute[r][j+1 == a.m ? a.tail : x];
            }
            a.work += a.by_region[r];
        }
        if (phone) {
            for (int j = 0; j < a.m; ++j) {
                a.link += link[j+1 == a.m ? a.tail : x];
            }
        } else {
            for (int j = 0; j < a.m; ++j) {
                a.first_gpu_prefix[j+1] = a.first_gpu_prefix[j]+compute.front()[j+1 == a.m ? a.tail : x];
            }
            for (int j = a.m-1; j >= 0; --j) {
                a.final_gpu_suffix[j] = a.final_gpu_suffix[j+1]+compute.back()[j+1 == a.m ? a.tail : x];
            }
        }
        return a;
    }

    // Exact same profile callbacks and flags as the current non-native mixed
    // cycle_profile::choose. No assumptions about the hardware beyond that
    // model; in particular this does not introduce a transaction-window bound.
    model make_model(double cutoff=inf) const {
        model m;
        m.dual_mode = dual_score::full; m.dual_cutoff = cutoff;
        m.layers = regions.back().hi; m.tokens = total; m.hidden = dim;
        m.phone_full_return_stream = true; m.shared_phone_link = false;
        m.gpu_weight_streaming = true;
        m.compute_ms = [](device, int, int, int, double &) { return false; };
        m.compute_region_ms = [this](device, int lo, int, int n, int, bool, double & ms) {
            const auto it = std::find_if(regions.begin(), regions.end(), [lo](const region & r) { return r.lo == lo; });
            if (it == regions.end() || n < 1 || n > max_width) { return false; }
            ms = compute[size_t(it-regions.begin())][n]; return ms > 0;
        };
        m.transfer_ms = [this](device, device, size_t bytes, double & ms) {
            const size_t n = bytes / sizeof(float) / size_t(dim);
            if (n < 1 || n > size_t(max_width)) { return false; }
            ms = link[n]; return ms > 0;
        };
        m.region_refill_ms = [this](int lo, int, double & ms) {
            int rank = 0;
            for (const auto & r : regions) {
                if (r.phone) { continue; }
                if (r.lo == lo) { ms = profile.refill_ms.at(rank); return ms > 0; }
                ++rank;
            }
            return false;
        };
        return m;
    }

    double fast_bound(int xg, int xp) const {
        const auto & a = g.at(xg); const auto & b = p.at(xp);
        const int u = (b.first+xg-1)/xg;
        const int v = (total-b.tail)/xg;
        const double A = a.first_gpu_prefix[u], B = a.final_gpu_suffix[v];
        const double net_first = link[b.first], net_last = link[b.tail];
        const double p_first = compute[1][b.first], p_last = compute[regions.size()-2][b.tail];
        const double net_work = cycles*b.link;
        // These H/W/Q are mandatory prerequisites/work/suffixes of the
        // current alternating Full G/P model. Both physical directions use
        // XP-sized frames. No approximation or logical intersection count
        // is charged as communication. Ignore all extra scheduling waits.
        double lb = std::max({a.work,
            A+net_first+b.work+net_last+B,
            A+net_work+p_last+net_last+B,
            A+net_first+p_first+net_work+B});
        if (cycles >= 2) {
            lb = std::max(lb, a.by_region.front()+refill_work+a.by_region.back());
        }
        // Two same-Bank chains, never sum the chains: the two Banks overlap.
        double bank[2] = {0,0};
        for (int j = 0; j <= cycles; ++j) {
            bank[j%2] += a.by_region[2*j];
            if (j >= 2) { bank[j%2] += profile.refill_ms[j]; }
        }
        return std::max({lb,bank[0],bank[1]});
    }
};

static auto rank_of(const candidate & c) {
    return std::tuple_cat(llama_dual_plan_rank(c), std::make_tuple(c.xg,c.xp));
}

struct pair_row {
    int xg, xp;
    double fast, dag = 0, wall = 0;
    std::string status = "unvisited";
    bool mixed = false;
};
struct oracle_result {
    candidate best;
    size_t domain=0, visited=0, scorer_calls=0, simulated=0, fast_pruned=0, dag_pruned=0, unvisited=0;
    double ms=0, lower=0, precompute_ms=0, cumulative_ms=0;
    std::vector<pair_row> rows;
};

static oracle_result search_pairs(const oracle_model & o, bool equal_only, bool exhaustive, size_t budget,
                     const candidate & seed, const std::set<int> & mg, const std::set<int> & mp,
                     bool keep_rows) {
    const auto start = clock_type::now();
    oracle_result r;
    if (seed.wall_ms > 0 && (!equal_only || seed.xg == seed.xp)) { r.best = seed; }
    for (const auto & a : o.g) for (const auto & b : o.p) {
        if (equal_only && a.first != b.first) { continue; }
        pair_row row{a.first,b.first,o.fast_bound(a.first,b.first)};
        row.mixed = mg.count(row.xg) && mp.count(row.xp);
        r.rows.push_back(row);
    }
    r.domain = r.rows.size();
    // Best-first ordering does not eliminate any candidate. Only mathematically
    // conservative bounds may prune. Exhaustive visits the original order.
    if (!exhaustive) {
        std::sort(r.rows.begin(), r.rows.end(), [](const pair_row & a, const pair_row & b) {
            return std::make_tuple(a.fast,a.xg != a.xp,a.xg,a.xp) < std::make_tuple(b.fast,b.xg != b.xp,b.xg,b.xp);
        });
    }
    double remaining = inf;
    for (auto & row : r.rows) {
        const double upper = r.best.wall_ms > 0 ? r.best.wall_ms : inf;
        if (!exhaustive && std::isfinite(upper) && row.fast > upper+tolerance(upper)) {
            ++r.fast_pruned; ++r.visited; row.status="fast_pruned";
            remaining=std::min(remaining,conservative(row.fast)); continue;
        }
        if (!exhaustive && budget && r.scorer_calls >= budget) {
            ++r.unvisited; remaining=std::min(remaining,conservative(row.fast)); continue;
        }
        ++r.visited; ++r.scorer_calls;
        candidate c; c.xg=row.xg; c.xp=row.xp; c.cycles=o.cycles;
        std::string reason;
        const bool ok = simulate(o.make_model(exhaustive ? inf : upper),o.layout,c,&reason);
        if (!ok) {
            // Any other failure is an experiment error, not a discarded point.
            if (exhaustive || reason!="DUAL_BOUND_PRUNED" || !c.dual.pruned) {
                throw std::runtime_error("oracle simulation failed at "+std::to_string(row.xg)+"/"+std::to_string(row.xp)+": "+reason);
            }
            ++r.dag_pruned; row.status="dag_pruned"; row.dag=c.dual.pipeline;
            require(row.fast <= row.dag+tolerance(row.dag), "fast bound exceeds mandatory DAG bound");
            remaining=std::min(remaining,conservative(std::max(row.fast,row.dag))); continue;
        }
        ++r.simulated; row.status="simulated"; row.dag=c.dual.pipeline; row.wall=c.wall_ms;
        require(row.fast<=c.wall_ms+tolerance(c.wall_ms) && row.dag<=c.wall_ms+tolerance(c.wall_ms),
                "lower bound exceeds full makespan");
        require(row.fast<=row.dag+tolerance(row.dag), "fast bound exceeds mandatory DAG bound");
        const int frames=o.cycles*o.p.at(row.xp).m;
        require(c.transfer_event_count[1]==frames && c.transfer_event_count[2]==frames, "wrong physical frame count");
        const uint64_t bytes=uint64_t(o.cycles)*o.total*o.dim*sizeof(float);
        require(c.transfer_payload_bytes[1]==bytes && c.transfer_payload_bytes[2]==bytes,"wrong physical frame bytes");
        if (!r.best.wall_ms || rank_of(c)<rank_of(r.best)) { r.best=std::move(c); }
    }
    require(r.best.wall_ms>0,"no feasible oracle incumbent");
    require(r.simulated+r.fast_pruned+r.dag_pruned+r.unvisited==r.domain, "oracle accounting mismatch");
    // Completed search certifies the exact modeled optimum. For a budget
    // stop, include the floating-point safety margin in the remaining bound.
    r.lower=r.unvisited ? std::min(r.best.wall_ms,remaining) : r.best.wall_ms;
    require(r.lower>0,"zero numerical lower bound");
    r.ms=elapsed(start);
    if (!keep_rows) { r.rows.clear(); }
    return r;
}

static void emit(const std::string & spec, int total, const std::string & policy, const oracle_result & r,
                 const oracle_model & o) {
    const auto & c=r.best;
    const auto & a=o.g.at(c.xg); const auto & b=o.p.at(c.xp);
    std::cout << '"' << spec << "\"," << total << ',' << policy << ',' << c.xg << ',' << c.xp
              << ',' << a.m << ',' << b.m << ',' << a.tail << ',' << b.tail << ','
              << c.wall_ms << ',' << r.lower << ',' << std::max(0.,c.wall_ms/r.lower-1.)
              << ',' << r.domain << ',' << r.visited << ',' << r.scorer_calls << ',' << r.simulated << ','
              << r.fast_pruned << ',' << r.dag_pruned << ',' << r.unvisited << ',' << r.ms
              << ',' << r.precompute_ms << ',' << r.cumulative_ms
              << ',' << c.dual.pipeline << ',' << c.transfer_event_count[1] << ',' << c.transfer_event_count[2]
              << ',' << c.transfer_payload_bytes[1] << ',' << c.transfer_payload_bytes[2] << '\n';
}

int main(int argc, char ** argv) {
    try {
        require(argc >= 2, "usage: llama-dual-chunk-oracle MANIFEST [--exhaustive] [--budget N] [--grid CSV]");
        bool exhaustive=false; size_t budget=0; std::string grid_path;
        for (int i=2;i<argc;++i) {
            const std::string a=argv[i];
            if (a=="--exhaustive") { exhaustive=true; }
            else if (a=="--budget" && i+1<argc) { budget=std::stoull(argv[++i]); require(budget>0,"invalid budget"); }
            else if (a=="--grid" && i+1<argc) { grid_path=argv[++i]; }
            else { throw std::runtime_error("invalid option: "+a); }
        }
        require(!exhaustive || !budget,"exhaustive cannot have a budget");
        std::ifstream in(argv[1]); require(bool(in),"cannot open manifest");
        require(read<std::string>(in)=="DUAL_CHUNK_ORACLE_V1","bad manifest version");
        const int layers=read<int>(in), dim=read<int>(in), nw=read<int>(in), nl=read<int>(in);
        require(layers>0 && layers<=1024 && dim>0 && dim<=65536 && nl>0 && nl<=512,"invalid manifest shape");
        const auto expected=cycle_profile_widths(false,true);
        require(nw==int(expected.size()),"oracle requires exactly the current dense calibration widths");
        const auto spec=read<std::string>(in);
        const auto regions=parse_layout(spec,layers);
        cycle_profile pr;
        for (const auto & r:regions) if (!r.phone) { pr.refill_ms.push_back(positive(in)); }
        for (int i=0;i<nw;++i) {
            cycle_profile::point pt; pt.width=read<int>(in);
            require(pt.width==expected[i],"incompatible dense profile width");
            pt.link_ms=positive(in);
            for (size_t j=0;j<regions.size();++j) { pt.compute_ms.push_back(positive(in)); }
            pr.samples.push_back(std::move(pt));
        }
        std::vector<int> lengths(nl);
        for (int & n:lengths) { n=read<int>(in); require(n>=32 && n<=4096,"invalid prompt length"); }
        in>>std::ws; require(in.eof(),"trailing manifest data");
        std::ofstream grid;
        if (!grid_path.empty()) {
            grid.open(grid_path); require(grid.is_open(),"cannot open grid output");
            grid << "tokens,xg,xp,mixed,fast_lb_ms,dag_lb_ms,predicted_ms,status\n" << std::setprecision(15);
        }
        std::cout << "layout,tokens,policy,xg,xp,m_g,m_p,tail_g,tail_p,predicted_ms,certificate_lower_ms,certificate_relative_gap,"
                     "domain_pairs,visited,scorer_calls,simulated,fast_pruned,dag_pruned,unvisited,search_ms,precompute_ms,cumulative_ms,pipeline_lb_ms,"
                     "up_frames,down_frames,up_bytes,down_bytes\n" << std::setprecision(15);
        for (int n:lengths) {
            const auto prep_start=clock_type::now();
            oracle_model o(pr,regions,n,dim);
            const double prep_ms=elapsed(prep_start);
            int sg=0,sp=0,tried=0;
            const auto mg_vec=pr.adaptive_widths(regions,n,false,sg);
            const auto mp_vec=pr.adaptive_widths(regions,n,true,sp);
            const std::set<int> mg(mg_vec.begin(),mg_vec.end()),mp(mp_vec.begin(),mp_vec.end());
            for (int w:mg) { require(o.g.count(w),"mixed effective GPU width outside oracle domain"); }
            for (int w:mp) { require(o.p.count(w),"mixed effective phone width outside oracle domain"); }
            const auto t=clock_type::now();
            auto mixed=pr.choose(regions,n,dim,tried,false,nullptr,false,16,false,dual_score::full,true,inf,true);
            oracle_result mix; mix.best=mixed; mix.lower=mixed.wall_ms; mix.domain=mg.size()*mp.size();
            mix.visited=tried; mix.scorer_calls=tried; mix.dag_pruned=mixed.dual.pruned;
            mix.simulated=tried-mixed.dual.pruned; mix.ms=elapsed(t); mix.cumulative_ms=mix.ms;
            require(mix.domain==size_t(tried),"mixed candidate domain mismatch");
            // Same winning width scored with the standalone exact callbacks.
            candidate check; check.xg=mixed.xg;check.xp=mixed.xp;check.cycles=o.cycles;
            std::string reason;
            require(simulate(o.make_model(),o.layout,check,&reason),"oracle mixed replay failed");
            require(rank_of(check)==rank_of(mixed),"oracle and mixed scorer disagree");
            emit(spec,n,"adaptive_mixed",mix,o);
            auto homo=search_pairs(o,true,exhaustive,budget,mixed,mg,mp,false);
            homo.ms+=prep_ms; homo.precompute_ms=prep_ms; homo.cumulative_ms=elapsed(prep_start);
            emit(spec,n,"integer_homogeneous",homo,o);
            // Use the best completed homogeneous or mixed candidate as a valid
            // full-space incumbent, accounting for its separate measured time.
            auto seed=rank_of(homo.best)<rank_of(mixed)?homo.best:mixed;
            auto all=search_pairs(o,false,exhaustive,budget,seed,mg,mp,grid.is_open());
            all.ms+=prep_ms; all.precompute_ms=prep_ms; all.cumulative_ms=elapsed(prep_start);
            emit(spec,n,"integer_heterogeneous",all,o);
            require(all.best.wall_ms<=mixed.wall_ms+tolerance(mixed.wall_ms) &&
                    all.best.wall_ms<=homo.best.wall_ms+tolerance(homo.best.wall_ms),"oracle worse than an incumbent");
            if (grid.is_open()) for (const auto & row:all.rows) {
                grid << n << ',' << row.xg << ',' << row.xp << ',' << row.mixed << ',' << row.fast << ',';
                if (row.dag>0) { grid<<row.dag; }
                grid<<',';
                if (row.wall>0) { grid<<row.wall; }
                grid<<','<<row.status<<'\n';
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "chunk-oracle: " << e.what() << '\n'; return 1;
    }
}

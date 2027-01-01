#pragma once

// Read-only Region Ring Planner: search G/C/P cycles and independent Chunk
// sizes, then simulate token-interval dependencies. It never modifies the
// live Ring scheduler, buffers, KV cache, or Phone RPC state.
#include "llama-region-ring.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llama_ring_planner {

using device = llama_region_ring_device;

// Automatic APPLY_WIDE searches 2..5 full G/[C]/P cycles. Legacy
// preview/fixed-topology modes keep their historical limits.
// Keep all per-Cycle traces and diversity reservoirs sized from this.
static constexpr int k_runtime_min_cycles = 2;
static constexpr int k_runtime_max_cycles = 5;

enum class dual_score { disabled, full, serial, resource, pipeline };

struct dual_metrics {
    double resource = 0, dependency = 0, pipeline = 0, serial = 0;
    double gpu_phone = 0, gpu_weight = 0, fill = 0, drain = 0;
    int pruned = 0, overrides = 0;
};

struct candidate {
    int cycles = 0;
    int c = 0;
    int g = 0;
    int p = 0;
    int tail_c = 0;
    int tail_g = 0;
    int xc = 64;
    int xg = 64;
    int xp = 64;
    // Exact ordered full-stage layout for non-uniform cycles. Empty retains
    // the historical uniform (G,C,P)*cycles + optional tail generator.
    std::vector<llama_region_ring_region> concrete_regions;
    // Complete first-Cycle-seeded prefix trace (not a runtime measurement).
    // Used to explain how each subsequent Cycle compensates previous load.
    int prefix_cycles = 0;
    // Full-layout refinement can start from either a uniform or prefix plan.
    // It is not a new first-Cycle prefix trajectory.
    bool throughput_seed = false;
    // CPU-optional G,[C],P cycle candidate; zero-length Regions are omitted.
    bool cpu_optional_seed = false;
    bool local_refined = false;
    bool local_from_prefix = false;
    bool local_from_throughput = false;
    std::array<double, k_runtime_max_cycles> prefix_error {};
    std::array<std::array<double, 3>, k_runtime_max_cycles> prefix_service {};
    double balance = 0.0;
    double coarse_ms = 0.0;
    double wall_ms = 0.0;
    std::array<double, 3> busy_ms {};
    // Non-zero only when the legacy CPU/CUDA serialization model is enabled.
    double pc_gate_busy_ms = 0.0;
    // Lower-bound PC compute span under the selected runtime semantics:
    // sum(CPU,GPU) when gated, max(CPU,GPU) when independent.
    double pc_compute_bound_ms = 0.0;
    // Total per-token service demand after simulation (or coarse estimation).
    std::array<double, 3> service_ms_per_token {};
    // Local one-cycle terms for the G->C->P ring balance equations:
    //   A = C*fC(XC)/XC
    //   B = G*fG(XG)/XG
    //   D = P*fP(XP)/XP
    //   e1 = |A-(D+TP2C)| / max(A,D+TP2C)
    //   e2 = |A-B|         / max(A,B)
    //   e3 = |D-(B+TC2P)| / max(D,B+TC2P)
    // balance is the minimax objective max(e1,e2,e3).
    std::array<double, 3> ring_stage_ms_per_token {};
    double ring_p2c_ms_per_token = 0.0;
    double ring_c2p_ms_per_token = 0.0;
    std::array<double, 3> ring_error {};
    double ring_error_max = 0.0;
    double ring_error_mean = 0.0;
    double phone_link_ms_per_token = 0.0;
    double pc_local_link_ms_per_token = 0.0;
    std::array<double, 3> transfer_busy_ms {};
    // Read-only diagnostics: [PC_LOCAL, PC_TO_PHONE, PHONE_TO_PC].
    // Physical full-stage transfers are one producer GET or destination SET
    // per Chunk, even if token intersections create many logical consumers.
    // Preserve interval-credit behavior only in artificial bounded-slot tests.
    std::array<int, 3> transfer_event_count {};
    std::array<int, 3> stage_copy_call_proxy_count {};
    std::array<double, 3> transfer_service_ms {};
    std::array<uint64_t, 3> transfer_payload_bytes {};
    // A/B only: duration when two independent phone directions were active.
    double duplex_overlap_ms = 0.0;
    // Shared host-side graph/split preparation lane. This is service time,
    // not lock wait; queueing is reconstructed by simulate().
    double prepare_busy_ms = 0.0;
    double weight_prepare_busy_ms = 0.0;
    // Single CPU-owned CUDA transfer lane used by rolling two-Bank weight
    // streaming. This is one load per logical GPU Region, not per Chunk.
    double weight_h2d_busy_ms = 0.0;
    // The first two GPU Regions are load-time resident in Bank A/B and do not
    // contribute to prompt latency. Only rolling rank>=2 replacements are
    // modeled here; their H2D is exposed only when it misses the natural-ready
    // point of the target GPU Region.
    double weight_h2d_startup_ms = 0.0;
    double weight_h2d_exposed_ms = 0.0;
    double weight_h2d_hidden_ms = 0.0;
    int tasks = 0;
    int edges = 0;
    int max_live_slots = 0;
    // Non-final Phone Full -> PC returns using the opt-in P2C Arena stream.
    // Each frame covers exactly one Phone Chunk, regardless of downstream X.
    int phone_full_stream_frames = 0;
    uint64_t phone_full_stream_bytes = 0;
    // Autonomous Phone owns a whole-UBatch pre-registration phase, not
    // an RPC registration delay on the critical path of each Phone Chunk.
    double phone_auto_setup_ms = 0.0;
    double phone_auto_head_ms = 0.0;
    double phone_prepare_busy_ms = 0.0;
    int phone_auto_terminal_frames = 0;
    uint64_t phone_auto_terminal_bytes = 0;
    dual_metrics dual;
};

struct model {
    int layers = 48;
    int tokens = 358;
    int kv_start = 0;
    int hidden = 2048;
    int slot_pool = (int) LLAMA_REGION_RING_SLOT_POOL_SIZE;
    int max_tail = 12;
    bool shared_phone_link = true; // Historical conservative serial baseline.
    // Optional A/B-only measured network contention. When both phone link
    // directions are active, virtual transport work advances at 1/slowdown
    // per wall-ms. When either direction completes, the survivor resumes
    // at its measured solo speed. Asymmetric sizes use direction-specific
    // interpolation of the measured equal-size probe as a first estimate.
    bool duplex_phone_contention = false;
    std::function<bool(size_t, size_t, double &, double &)>
        duplex_slowdown;
    // Opt-in Phone Full Arena push: one complete Phone Chunk per TCP frame.
    // The Receiver publishes all overlapping PC Chunk dependencies only after
    // the entire frame arrives. Legacy GET and directional Tensor remain off.
    bool phone_full_return_stream = false;
    // Full autonomous Phone graphs are registered before the first Ring
    // worker. The terminal Phone can publish its final hidden states to an
    // independent PC Head. Both switches are opt-in; legacy paths unchanged.
    bool phone_autonomous_prebuild = false;
    bool phone_autonomous_final = false;
    // Negative: use the existing registration Profile cost per graph.
    // Nonnegative: measured PC registration cost per immutable Chunk graph.
    double phone_auto_setup_per_graph_ms = -1.0;
    // Measured wall time for the PC-owned zero-layer Head (prepare+compute+
    // synchronize), scheduled only after ALL terminal P2C frames arrive.
    double phone_auto_final_head_ms = 0.0;
    // A Phone-owned preparation worker can upload/bind Chunk N+1 while
    // its independent compute worker executes Chunk N. Two shared Slots
    // still limit the number of prepared or executing Phone Chunks.
    bool phone_autonomous_prepare_overlap = false;
    // Optional setup service time for a concrete autonomous graph shape.
    // If absent, the existing registration Profile is retained.
    std::function<bool(int, int, bool, double &)>
        phone_autonomous_graph_setup_ms;
    // Current Region Ring runtime has independent CPU and CUDA compute lanes.
    // Keep this switch only so tests can compare the historical gated model.
    bool pc_compute_gate = false;
    // Runtime contract: logical CUDA layer count may exceed VRAM because
    // weights are rolled through two persistent Banks. Adjacent GPU Regions
    // may interleave; only same-Bank rank k-2 lifetime is serialized.
    bool gpu_weight_streaming = false;
    // Planning-only ablation: score service and transfers serially.
    bool linear_no_dag_ablation = false;
    // Fix every searched Chunk; zero retains the ordinary adaptive grid.
    int fixed_planner_chunk = 0;
    double phone_register_ms = 0.0; // Legacy MoE P5 fallback only.
    // Dense: measured/proxied RPC graph bytes, not a hard-coded P5 graph.
    // embedded_directional means C2P -> Phone Full -> P2C runs inside Meta.
    // The callback accounts for one fused graph when that feature is enabled,
    // or for the actual per-layer Meta SG submissions when it is disabled.
    std::function<bool(
        llama_region_ring_stage_kind, int, int, bool, double &)>
        phone_registration_cost;
    // Return false when no measured/interpolated profile supports the shape.
    std::function<bool(device, int, int, int, double &)> compute_ms;
    // The full DAG additionally knows the concrete layer range and whether
    // the Phone region is terminal; real-path Stage samples can distinguish
    // those while older synthetic/independent profiles remain unchanged.
    std::function<bool(device, int, int, int, int, bool, double &)>
        compute_region_ms;
    // Optional host-side scheduler prepare cost for the same shape. Missing
    // callbacks preserve the historical zero-prepare simulator behaviour.
    std::function<bool(device, int, int, int, double &)> prepare_ms;
    std::function<bool(device, int, int, int, int, bool, double &)>
        prepare_region_ms;
    // One directional Tensor layer already includes its internal route,
    // split-FFN, return and reduce traffic. Keeping this callback separate
    // prevents C2P/P2C from being mis-scored as ordinary Phone Full work.
    std::function<bool(
        llama_region_ring_stage_kind, int, int, double &)> directional_ms;
    std::function<bool(
        llama_region_ring_stage_kind, int, int, double &)>
        directional_prepare_ms;
    std::function<bool(device, device, size_t, double &)> transfer_ms;
    // Exact weight bytes for one contiguous logical GPU Region and the
    // measured/proxied host->CUDA transfer time for those bytes.
    std::function<bool(int, int, size_t &)> gpu_region_weight_bytes;
    std::function<bool(size_t, double &)> gpu_weight_h2d_ms;
    // Optional measured full bank refill for a concrete region.
    std::function<bool(int, int, double &)> region_refill_ms;
    // APPLY_WIDE GPU budget: fraction of backend-reported free VRAM.
    // CUDA residency additionally charges the two weight Bank peaks, KV,
    // cross-stage Slots, profiled per-Bank compute buffers and miscellaneous
    // CUDA runtime/transfer/graph reserve. A zero budget rejects streaming.
    long double gpu_memory_budget_bytes = 0.0L;
    long double gpu_kv_bytes_per_layer = 0.0L;
    // Limit each streamed GPU Region's resident weights to half of
    // the available CUDA budget (APPLY_WIDE uses 0.97 * free VRAM).
    long double gpu_max_region_budget_fraction = 0.50L;
    std::function<bool(int, size_t &)> gpu_compute_buffer_bytes;
    long double gpu_cuda_other_reserve_bytes = 0.0L;
    std::function<bool(const candidate &)> memory_feasible;
    // Unlike memory_feasible(candidate), this callback accepts per-cycle
    // C/G boundaries. It is used ONLY by the real APPLY-safe search.
    std::function<bool(const std::vector<llama_region_ring_region> &)>
        region_memory_feasible;
    dual_score dual_mode = dual_score::disabled;
    double dual_cutoff = std::numeric_limits<double>::infinity();
};

inline int chunk_for(const candidate & c, device d) {
    return d == device::CPU ? c.xc : d == device::GPU ? c.xg : c.xp;
}

inline bool phone_registration_cost(
        const model & m, llama_region_ring_stage_kind kind,
        int layers, int tokens, bool embedded_directional,
        double & cost) {
    if (kind != llama_region_ring_stage_kind::PHONE &&
            !llama_region_ring_stage_is_directional(kind)) {
        cost = 0.0;
        return true;
    }
    if (m.phone_registration_cost) {
        if (!m.phone_registration_cost(
                kind, layers, tokens, embedded_directional, cost) ||
                !std::isfinite(cost) || cost < 0.0) {
            return false;
        }
        return true;
    }
    // Preserve the historical MoE/fixture model if no Dense probe exists.
    cost = m.phone_register_ms * (double) layers / 5.0;
    return std::isfinite(cost) && cost >= 0.0;
}

inline device region_input_owner(
        const llama_region_ring_region & region) {
    switch (region.kind) {
        case llama_region_ring_stage_kind::C2P:
            return device::CPU;
        case llama_region_ring_stage_kind::P2C:
            return device::PHONE;
        default:
            return region.device;
    }
}

inline device region_output_owner(
        const llama_region_ring_region & region) {
    switch (region.kind) {
        case llama_region_ring_stage_kind::C2P:
            return device::PHONE;
        case llama_region_ring_stage_kind::P2C:
            return device::CPU;
        default:
            return region.device;
    }
}

inline device region_queue_device(
        const llama_region_ring_region & region) {
    // Queue on the Attention/MAIN owner. The conservative simulator below
    // still reserves both CPU and Phone compute resources for Tensor work.
    return region.kind == llama_region_ring_stage_kind::C2P ?
        device::CPU :
        region.kind == llama_region_ring_stage_kind::P2C ?
            device::PHONE : region.device;
}

inline uint8_t region_resource_mask(
        const llama_region_ring_region & region) {
    if (llama_region_ring_stage_is_directional(region.kind)) {
        return (uint8_t) (
            (1u << (unsigned) device::CPU) |
            (1u << (unsigned) device::PHONE));
    }
    return (uint8_t) (1u << (unsigned) region.device);
}

inline int chunk_for_region(
        const candidate & c,
        const llama_region_ring_region & region) {
    // Current Region Ring executes directional Meta stages with XP.
    return llama_region_ring_stage_is_directional(region.kind) ?
        c.xp : chunk_for(c, region.device);
}

inline bool make_regions(const candidate & c, int total_layers,
                         std::vector<llama_region_ring_region> & regions) {
    regions.clear();
    if (!c.concrete_regions.empty()) {
        // The independent Stage widths in each Cycle are authoritative.
        // Reject invalid ownership/coverage instead of reconstructing a
        // repeated (G,C,P) geometry from the first Cycle.
        if (llama_region_ring_has_directional_stages(c.concrete_regions) ||
                (!llama_region_ring_apply_topology_compatible(
                     c.concrete_regions, total_layers) &&
                 !llama_region_ring_single_cycle_force_compatible(
                     c.concrete_regions, total_layers))) {
            return false;
        }
        regions = c.concrete_regions;
        return true;
    }
    if (c.cycles < 1 || c.c < 1 || c.g < 1 || c.p < 1 ||
        c.tail_c < 0 || c.tail_g < 0 ||
        c.cycles * (c.c + c.g + c.p) + c.tail_c + c.tail_g != total_layers) {
        return false;
    }
    int layer = 0;
    auto append = [&](device d, int n) {
        if (n > 0) {
            regions.push_back({d, layer, layer + n});
            layer += n;
        }
    };
    if (c.tail_c > 0 && c.tail_g <= 0) {
        return false;
    }
    for (int i = 0; i < c.cycles; ++i) {
        append(device::GPU, c.g);
        append(device::CPU, c.c);
        append(device::PHONE, c.p);
    }
    append(device::GPU, c.tail_g);
    append(device::CPU, c.tail_c);
    return layer == total_layers;
}

inline bool gpu_weight_bank_peaks(
        const model & m,
        const std::vector<llama_region_ring_region> & regions,
        std::array<size_t, 2> & peaks,
        size_t * total_bytes = nullptr) {
    peaks = {};
    if (total_bytes) {
        *total_bytes = 0;
    }
    if (!m.gpu_weight_streaming) {
        return true;
    }
    // A zero-GPU forced layout has no weights to bank, even if the
    // optional CUDA weight-size profiler is unavailable.
    if (!m.gpu_region_weight_bytes) {
        return std::none_of(
            regions.begin(), regions.end(),
            [](const llama_region_ring_region & r) {
                return r.device == device::GPU;
            });
    }

    size_t gpu_ordinal = 0;
    for (const auto & region : regions) {
        if (region.device != device::GPU) {
            continue;
        }
        size_t bytes = 0;
        if (!m.gpu_region_weight_bytes(
                region.layer_begin, region.layer_end, bytes) ||
                bytes == 0) {
            return false;
        }
        const size_t bank =
            llama_region_ring_gpu_weight_bank_for_rank(gpu_ordinal);
        peaks[bank] = std::max(peaks[bank], bytes);
        if (total_bytes) {
            if (bytes > std::numeric_limits<size_t>::max() - *total_bytes) {
                return false;
            }
            *total_bytes += bytes;
        }
        ++gpu_ordinal;
    }
    return true;
}

// Single streamed Region footprint guard, independent of combined Bank fit.
inline bool gpu_streamed_region_within_limit(
        const model & m, size_t weight_bytes) {
    if (!m.gpu_weight_streaming) { return true; }
    if (!std::isfinite(m.gpu_memory_budget_bytes) ||
            m.gpu_memory_budget_bytes <= 0.0L ||
            !std::isfinite(m.gpu_max_region_budget_fraction) ||
            m.gpu_max_region_budget_fraction <= 0.0L ||
            m.gpu_max_region_budget_fraction > 1.0L) {
        return false;
    }
    return (long double) weight_bytes <=
        m.gpu_max_region_budget_fraction * m.gpu_memory_budget_bytes;
}

// Reserve the per-Bank CUDA compute buffers from a representative, actually
// allocated GPU profile graph. There are two independent CUDA schedulers, so
// their transient buffers may coexist. Other CUDA allocations have a separate
// non-weight safety reserve. Missing explicitly requested profiles fail closed.
inline long double gpu_cuda_additional_reserve_bytes(
        const model & m, int xg, int physical_banks = 2) {
    if (xg <= 0 || physical_banks < 1 || physical_banks > 2 ||
            !std::isfinite(m.gpu_cuda_other_reserve_bytes) ||
            m.gpu_cuda_other_reserve_bytes < 0.0L) {
        return std::numeric_limits<long double>::infinity();
    }
    long double extra = m.gpu_cuda_other_reserve_bytes;
    if (m.gpu_compute_buffer_bytes) {
        size_t per_bank_bytes = 0;
        if (!m.gpu_compute_buffer_bytes(xg, per_bank_bytes) ||
                per_bank_bytes == 0) {
            return std::numeric_limits<long double>::infinity();
        }
        extra += (long double) physical_banks * (long double) per_bank_bytes;
    }
    return extra;
}

// Bank A and Bank B are INDEPENDENT weight-cache schedulers with dynamic
// allocation. The old "GPU free / 2" limit was a false hard constraint:
// a 2500 MiB Bank A and a 2200 MiB Bank B can coexist if their combined
// peaks plus GPU KV/scratch fit in the actual CUDA budget.
// "One Bank capacity" means the remaining GPU budget AFTER reserving
// the OTHER Bank, GPU KV and scratch; it is not an equal partition.
// Use complete GPU layer count for a final Plan and an optimistic
// minimum for a prefix. Unknown streaming budgets fail closed.
inline long double gpu_streamed_single_bank_capacity_bytes(
        const model & m, int total_gpu_layers, int xg,
        long double other_bank_peak_bytes = 0.0L,
        int physical_banks = 2) {
    if (!m.gpu_weight_streaming || m.gpu_memory_budget_bytes <= 0.0L ||
            total_gpu_layers < 0 || xg <= 0 ||
            !std::isfinite(m.gpu_memory_budget_bytes) ||
            !std::isfinite(m.gpu_kv_bytes_per_layer) ||
            m.gpu_kv_bytes_per_layer < 0.0L ||
            !std::isfinite(other_bank_peak_bytes) ||
            other_bank_peak_bytes < 0.0L) {
        return 0.0L;
    }
    const long double gpu_kv =
        (long double) total_gpu_layers * m.gpu_kv_bytes_per_layer;
    const long double scratch = m.slot_pool > 0 ?
        (long double) m.slot_pool * xg * m.hidden *
            sizeof(float) * 3 : 0.0L;
    const long double cuda_extra =
        gpu_cuda_additional_reserve_bytes(m, xg, physical_banks);
    const long double available =
        m.gpu_memory_budget_bytes - gpu_kv - scratch -
        cuda_extra - other_bank_peak_bytes;
    return std::isfinite(available) && available > 0.0L ?
        available : 0.0L;
}

inline bool gpu_streamed_banks_fit(
        const model & m,
        const std::vector<llama_region_ring_region> & regions,
        int xg, long double * bank_capacity_bytes = nullptr,
        std::array<size_t, 2> * bank_peaks_bytes = nullptr,
        std::array<long double, 2> * bank_capacities_bytes = nullptr) {
    if (!m.gpu_weight_streaming) { return true; }
    int gpu_layers = 0;
    int gpu_regions = 0;
    for (const auto & r : regions) {
        if (r.device == device::GPU) {
            if (r.layer_end <= r.layer_begin) { return false; }
            gpu_layers += r.layer_end - r.layer_begin;
            ++gpu_regions;
        }
    }
    // A zero-GPU layout has no CUDA Banks or GPU compute buffer to reserve.
    if (gpu_layers == 0) {
        if (bank_capacity_bytes) { *bank_capacity_bytes = 0.0L; }
        if (bank_peaks_bytes) { *bank_peaks_bytes = {}; }
        if (bank_capacities_bytes) { *bank_capacities_bytes = {}; }
        return true;
    }
    if (m.gpu_memory_budget_bytes <= 0.0L) { return false; }
    std::array<size_t, 2> peaks {};
    const bool known = gpu_weight_bank_peaks(m, regions, peaks);
    if (!known) { return false; }
    for (const auto & region : regions) {
        if (region.device != device::GPU) { continue; }
        size_t weight = 0;
        if (!m.gpu_region_weight_bytes ||
                !m.gpu_region_weight_bytes(
                    region.layer_begin, region.layer_end, weight) ||
                !gpu_streamed_region_within_limit(m, weight)) {
            return false;
        }
    }
    const int physical_banks = std::min(gpu_regions, 2);
    const std::array<long double, 2> capacities {{
        gpu_streamed_single_bank_capacity_bytes(
            m, gpu_layers, xg, (long double) peaks[1],
            physical_banks),
        gpu_streamed_single_bank_capacity_bytes(
            m, gpu_layers, xg, (long double) peaks[0],
            physical_banks),
    }};
    // Historical optional scalar output now means the dynamically
    // available Bank A capacity after accounting for Bank B.
    if (bank_capacity_bytes) { *bank_capacity_bytes = capacities[0]; }
    if (bank_peaks_bytes) { *bank_peaks_bytes = peaks; }
    if (bank_capacities_bytes) { *bank_capacities_bytes = capacities; }
    return known && capacities[0] > 0.0L && capacities[1] > 0.0L &&
        (long double) peaks[0] < capacities[0] &&
        (long double) peaks[1] < capacities[1];
}

// A safe GPU-memory lower bound for a prefix of completed G/C/P Cycles.
// On a streamed GPU, each cycle's GPU Region occupies alternating Banks;
// peaks of BOTH Banks coexist, so VRAM weights = max(even-cycle regions)
// + max(odd-cycle regions), never the sum of all logical GPU weights.
// The following Cycle must begin with at least one GPU layer at
// prefix.back().layer_end, which is included BEFORE picking an E seed.
// Future GPU KV allocations are bounded below by one layer per missing
// Cycle. This test may accept a prefix that later fails, but never rejects a
// full plan that passes the original GPU part of memory_feasible().
struct gpu_prefix_memory_bound {
    long double bank0_bytes = 0.0L;
    long double bank1_bytes = 0.0L;
    long double gpu_kv_min_bytes = 0.0L;
    long double scratch_bytes = 0.0L;
    long double cuda_extra_bytes = 0.0L;
    long double total_min_bytes = 0.0L;
    long double budget_bytes = 0.0L;
    // Bank A/B residual capacities after the OTHER currently known
    // Bank peak. For an incomplete prefix these are optimistic bounds.
    long double single_bank_capacity_bytes = 0.0L;
    long double bank1_capacity_bytes = 0.0L;
};

inline bool gpu_prefix_memory_feasible(
        const model & m,
        const std::vector<llama_region_ring_region> & prefix,
        int total_cycles,
        int xg,
        gpu_prefix_memory_bound * bound = nullptr) {
    gpu_prefix_memory_bound estimate;
    estimate.budget_bytes = m.gpu_memory_budget_bytes;
    if (estimate.budget_bytes <= 0.0L) {
        if (bound) { *bound = estimate; }
        return !m.gpu_weight_streaming; // Streaming must never bypass its Bank limit.
    }
    if (!m.gpu_region_weight_bytes || total_cycles < 2 ||
            total_cycles > k_runtime_max_cycles || xg <= 0 || prefix.empty() ||
            prefix.back().layer_end > m.layers ||
            prefix.back().device != device::PHONE ||
            prefix.size() % 3 != 0) {
        return false;
    }
    const int known_cycles = (int) prefix.size() / 3;
    if (known_cycles < 1 || known_cycles > total_cycles) {
        return false;
    }
    size_t known_gpu_layers = 0;
    long double unstreamed_weights = 0.0L;
    int gpu_rank = 0;
    for (const auto & region : prefix) {
        if (region.device != device::GPU) {
            continue;
        }
        size_t weight_bytes = 0;
        if (!m.gpu_region_weight_bytes(
                region.layer_begin, region.layer_end, weight_bytes) ||
                weight_bytes == 0) {
            return false;
        }
        if (m.gpu_weight_streaming) {
            if (!gpu_streamed_region_within_limit(m, weight_bytes)) {
                return false;
            }
            long double & bank = gpu_rank % 2 == 0 ?
                estimate.bank0_bytes : estimate.bank1_bytes;
            bank = std::max(bank, (long double) weight_bytes);
        } else {
            unstreamed_weights += (long double) weight_bytes;
        }
        known_gpu_layers += (size_t) (region.layer_end - region.layer_begin);
        ++gpu_rank;
    }
    if (gpu_rank != known_cycles) {
        return false;
    }
    const int remaining_cycles = total_cycles - known_cycles;
    if (remaining_cycles > 0) {
        // Next GPU Region starts exactly at the end of this Phone Region.
        const int next_begin = prefix.back().layer_end;
        if (next_begin >= m.layers) {
            return false;
        }
        size_t one_layer_bytes = 0;
        if (!m.gpu_region_weight_bytes(
                next_begin, next_begin + 1, one_layer_bytes) ||
                one_layer_bytes == 0) {
            return false;
        }
        if (m.gpu_weight_streaming) {
            if (!gpu_streamed_region_within_limit(m, one_layer_bytes)) {
                return false;
            }
            long double & bank = gpu_rank % 2 == 0 ?
                estimate.bank0_bytes : estimate.bank1_bytes;
            bank = std::max(bank, (long double) one_layer_bytes);
        } else {
            unstreamed_weights += (long double) one_layer_bytes;
        }
    }
    estimate.gpu_kv_min_bytes = std::max(0.0L, m.gpu_kv_bytes_per_layer) *
        (known_gpu_layers + (size_t) remaining_cycles);
    if (m.slot_pool > 0) {
        estimate.scratch_bytes =
            (long double) m.slot_pool * xg * m.hidden * sizeof(float) * 3;
    }
    estimate.cuda_extra_bytes = m.gpu_weight_streaming ?
        gpu_cuda_additional_reserve_bytes(m, xg) : 0.0L;
    estimate.total_min_bytes =
        (m.gpu_weight_streaming ?
            estimate.bank0_bytes + estimate.bank1_bytes :
            unstreamed_weights) +
        estimate.gpu_kv_min_bytes + estimate.scratch_bytes +
        estimate.cuda_extra_bytes;
    if (m.gpu_weight_streaming) {
        // Prefix KV / future GPU Region sizes are LOWER bounds.
        // Do not invent an equal Bank split: each scheduler can have
        // a different dynamically allocated weight-cache footprint.
        const long double remain = estimate.budget_bytes -
            estimate.gpu_kv_min_bytes - estimate.scratch_bytes -
            estimate.cuda_extra_bytes;
        estimate.single_bank_capacity_bytes =
            std::max(0.0L, remain - estimate.bank1_bytes);
        estimate.bank1_capacity_bytes =
            std::max(0.0L, remain - estimate.bank0_bytes);
    }
    if (bound) {
        *bound = estimate;
    }
    return std::isfinite(estimate.total_min_bytes) &&
        estimate.total_min_bytes <= estimate.budget_bytes &&
        (!m.gpu_weight_streaming ||
         (estimate.single_bank_capacity_bytes > 0.0L &&
          estimate.bank1_capacity_bytes > 0.0L &&
          estimate.bank0_bytes < estimate.single_bank_capacity_bytes &&
          estimate.bank1_bytes < estimate.bank1_capacity_bytes));
}

// Exact minimum GPU VRAM required by any legal completion of a first
// G/C/P Cycle, considering the same later-Cycle width limits as the Beam.
// For GPU memory alone, later GPU Regions of length one are optimal:
// additional GPU layers can only increase both weight bytes and KV bytes.
// Thus searching subsequent Cycle WIDTHS with G=1 is an existential test,
// not a heuristic restriction on later G during the real Planner search.
// Returns a lower bound across complete Cycle layouts, WITHOUT XG scratch.
inline bool gpu_minimum_complete_first_cycle_memory(
        const model & m,
        int first_g, int first_c, int first_p, int n_cycles,
        int width_low, int width_high, int width_spread,
        gpu_prefix_memory_bound & best) {
    best = {};
    best.budget_bytes = m.gpu_memory_budget_bytes;
    if (m.gpu_memory_budget_bytes <= 0.0L) {
        return true;
    }
    if (!m.gpu_region_weight_bytes || n_cycles < 2 ||
            n_cycles > k_runtime_max_cycles || first_g < 1 || first_c < 1 ||
            first_p < 1 || width_spread < 0) {
        return false;
    }
    const int first_width = first_g + first_c + first_p;
    if (first_width < width_low || first_width > width_high ||
            first_width >= m.layers) {
        return false;
    }
    size_t first_weight = 0;
    if (!m.gpu_region_weight_bytes(0, first_g, first_weight) ||
            first_weight == 0 ||
            (m.gpu_weight_streaming &&
             !gpu_streamed_region_within_limit(m, first_weight))) {
        return false;
    }
    const long double gpu_kv_floor =
        std::max(0.0L, m.gpu_kv_bytes_per_layer) *
        (first_g + n_cycles - 1);
    // An overfull first Bank cannot be rescued by later Cycles.
    // Before the next Bank's exact geometry is chosen, reserve the
    // optimistic KV floor only; DFS below accounts for the second
    // Bank's guaranteed first layer. Never halve the whole VRAM budget.
    const long double optimistic_bank_capacity =
        m.gpu_memory_budget_bytes - gpu_kv_floor;
    if (m.gpu_weight_streaming &&
            (optimistic_bank_capacity <= 0.0L ||
             (long double) first_weight >= optimistic_bank_capacity)) {
        return false;
    }
    best.total_min_bytes = std::numeric_limits<long double>::infinity();

    std::function<void(int, int, int, int,
                       long double, long double, long double)> walk;
    walk = [&](int completed, int begin, int min_width, int max_width,
               long double bank0, long double bank1,
               long double unstreamed) {
        if (completed == n_cycles) {
            if (begin != m.layers) {
                return;
            }
            const long double bytes =
                (m.gpu_weight_streaming ? bank0 + bank1 :
                 unstreamed) + gpu_kv_floor;
            if ((m.gpu_weight_streaming &&
                     bytes >= m.gpu_memory_budget_bytes) ||
                    bytes >= best.total_min_bytes) {
                return;
            }
            if (bytes < best.total_min_bytes) {
                best.bank0_bytes = m.gpu_weight_streaming ? bank0 : 0.0L;
                best.bank1_bytes = m.gpu_weight_streaming ? bank1 : 0.0L;
                best.gpu_kv_min_bytes = gpu_kv_floor;
                best.total_min_bytes = bytes;
            }
            return;
        }
        const int later = n_cycles - completed - 1;
        const int next_low = std::max(
            width_low, max_width - width_spread);
        const int next_high = std::min(
            width_high, min_width + width_spread);
        for (int width = next_low; width <= next_high; ++width) {
            const int rest = m.layers - (begin + width);
            if (rest < later * width_low ||
                    rest > later * width_high ||
                    (later == 0 && rest != 0)) {
                continue;
            }
            const int new_min = std::min(min_width, width);
            const int new_max = std::max(max_width, width);
            if (new_max - new_min > width_spread) {
                continue;
            }
            const int later_low = std::max(
                width_low, new_max - width_spread);
            const int later_high = std::min(
                width_high, new_min + width_spread);
            if (rest < later * later_low ||
                    rest > later * later_high) {
                continue;
            }
            // A future Cycle always begins with a positive CUDA Region.
            // G=1, C=1, P=width-2 is a valid minimal-GPU completion.
            size_t layer_weight = 0;
            if (begin < 0 || begin >= m.layers ||
                    !m.gpu_region_weight_bytes(
                        begin, begin + 1, layer_weight) ||
                    layer_weight == 0 ||
                    (m.gpu_weight_streaming &&
                     !gpu_streamed_region_within_limit(m, layer_weight))) {
                continue;
            }
            const long double bytes = (long double) layer_weight;
            const long double b0 =
                m.gpu_weight_streaming && completed % 2 == 0 ?
                    std::max(bank0, bytes) : bank0;
            const long double b1 =
                m.gpu_weight_streaming && completed % 2 != 0 ?
                    std::max(bank1, bytes) : bank1;
            const long double all = unstreamed +
                (m.gpu_weight_streaming ? 0.0L : bytes);
            const long double gpu_lower =
                (m.gpu_weight_streaming ? b0 + b1 : all) +
                gpu_kv_floor;
            if (gpu_lower > best.budget_bytes ||
                    gpu_lower >= best.total_min_bytes ||
                    (m.gpu_weight_streaming &&
                     gpu_lower >= best.budget_bytes)) {
                continue;
            }
            walk(completed + 1, begin + width,
                 new_min, new_max, b0, b1, all);
        }
    };
    walk(1, first_width, first_width, first_width,
         m.gpu_weight_streaming ? (long double) first_weight : 0.0L,
         0.0L, (long double) first_weight);
    return std::isfinite(best.total_min_bytes);
}

inline bool gpu_weight_h2d_total(
        const model & m,
        const std::vector<llama_region_ring_region> & regions,
        double & total_ms) {
    total_ms = 0.0;
    if (!m.gpu_weight_streaming) {
        return true;
    }
    // The first one or two GPU Regions are prepared before prompt timing;
    // no H2D transfer curve is needed unless there is a rolling replacement.
    size_t gpu_rank = 0;
    for (const auto & region : regions) {
        if (region.device != device::GPU) {
            continue;
        }
        // rank0/rank1 are primed during load/warmup and already resident when
        // prompt timing begins. Weight Streaming accounts only rolling
        // replacements from rank2 onward.
        if (gpu_rank++ < 2) {
            continue;
        }
        size_t bytes = 0;
        double ms = 0.0;
        if (!m.gpu_region_weight_bytes ||
                !m.gpu_weight_h2d_ms ||
                !m.gpu_region_weight_bytes(
                    region.layer_begin, region.layer_end, bytes) ||
                !m.gpu_weight_h2d_ms(bytes, ms) ||
                !std::isfinite(ms) || ms < 0.0) {
            return false;
        }
        total_ms += ms;
    }
    return std::isfinite(total_ms);
}

struct task {
    int region = 0;
    int begin = 0;
    int end = 0;
    int previous = -1;
    int next = -1;
    int inputs = 0;
    int outputs = 0;
    int queue_device = 0;
    uint8_t resource_mask = 0;
    // Number of downstream consumers that still retain this producer slot.
    int remaining_outputs = 0;
    double prepare_duration = 0.0;
    double duration = 0.0;
    bool queued = false;
    bool preparing = false;
    bool prepared = false;
    bool started = false;
    bool done = false;
};
struct edge {
    int producer = -1;
    int consumer = -1;
    int lane = 0; // 0=PC-local, 1=PC->Phone, 2=Phone->PC (when independent)
    double duration = 0.0;
    bool started = false;
    // A single Phone Full frame may satisfy several smaller PC Chunks.
    // All consumers are released at the SAME frame-receive completion event.
    std::vector<int> extra_consumers;
    // Synchronous legacy GET returns from the Phone worker; unlike Arena
    // Stream, it keeps that worker occupied until the full TCP frame arrives.
    bool release_phone_worker_on_complete = false;
    size_t payload_bytes = 0;
};
// Dual G/P only. Region order is topological. Collapse each transfer
// and Bank refill to a weighted arc, retaining its own lane demand.
// Head and tail exclude the operation itself, including for frame fanout.
inline dual_metrics dual_bounds(
        const std::vector<task> & tasks, const std::vector<edge> & edges,
        const std::vector<std::vector<int>> & outgoing,
        const std::vector<std::vector<int>> & groups,
        const std::vector<int> & gpu, const std::vector<double> & loads) {
    dual_metrics result;
    struct lane {
        double work = 0;
        double head = std::numeric_limits<double>::infinity();
        double tail = std::numeric_limits<double>::infinity();
        void add(double h, double t, double q) {
            head = std::min(head, h);
            work += t;
            tail = std::min(tail, q);
        }
    };
    // GPU, Phone, uplink, downlink, refill.
    std::array<lane, 5> lanes {};
    std::vector<double> head(tasks.size()), tail(tasks.size());
    std::vector<int> refill(groups.size(), -1);
    for (size_t k = 2; k < gpu.size(); ++k) {
        refill[gpu[k-2]] = gpu[k];
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t n = 0; n < tasks.size(); ++n) {
            const size_t i = pass ? tasks.size()-1-n : n;
            const auto & t = tasks[i];
            const double finish = head[i] + t.duration;
            auto arc = [&](int dst, double cost) {
                if (!pass) {
                    head[dst] = std::max(head[dst], finish + cost);
                    return 0.0;
                }
                const double q = tasks[dst].duration + tail[dst];
                tail[i] = std::max(tail[i], cost + q);
                return q;
            };
            if (t.next >= 0) {
                arc(t.next, 0);
            } else if (refill[t.region] >= 0) {
                const int r = refill[t.region];
                const double q = arc(groups[r].front(), loads[r]);
                if (pass) { lanes[4].add(finish, loads[r], q); }
            }
            for (int id : outgoing[i]) {
                const auto & e = edges[id];
                double q = arc(e.consumer, e.duration);
                for (int dst : e.extra_consumers) {
                    q = std::max(q, arc(dst, e.duration));
                }
                if (pass && e.lane) { lanes[1+e.lane].add(finish, e.duration, q); }
            }
            if (pass) {
                lanes[t.queue_device == (int) device::GPU ? 0 : 1].add(head[i], t.duration, tail[i]);
                result.dependency = std::max(result.dependency, finish);
            }
        }
    }
    result.pipeline = result.dependency;
    for (const auto & l : lanes) {
        if (!l.work) { continue; }
        result.serial += l.work;
        result.resource = std::max(result.resource, l.work);
        result.pipeline = std::max(result.pipeline, l.head + l.work + l.tail);
    }
    return result;
}

enum class event_kind : uint8_t {
    TASK = 0,
    EDGE = 1,
    WEIGHT = 2,
    PHONE_PREPARE = 3,
};

struct event {
    double at = 0.0;
    int id = -1;
    event_kind kind = event_kind::TASK;
    bool operator<(const event & rhs) const {
        if (at != rhs.at) { return at > rhs.at; }
        if (kind != rhs.kind) {
            return (int) kind > (int) rhs.kind;
        }
        return id > rhs.id;
    }
};

// Sum independently profiled single-Chunk service, preparation, transfers,
// and rolling H2D. No scheduling events, overlap or pipeline bubbles.
inline bool score_linear_no_dag(
        const model & m,
        const std::vector<llama_region_ring_region> & regions,
        candidate & c, std::string * reason = nullptr) {
    const auto reject = [&](const char * why) {
        if (reason) { *reason = why; }
        return false;
    };
    if (!m.compute_ms || !m.transfer_ms || m.tokens <= 0 ||
            m.hidden <= 0 || regions.empty()) {
        return reject("LINEAR_PROFILE_MISSING");
    }
    if (m.fixed_planner_chunk > 0 &&
            (c.xc != m.fixed_planner_chunk ||
             c.xg != m.fixed_planner_chunk ||
             c.xp != m.fixed_planner_chunk)) {
        return reject("FIXED_CHUNK_REQUIRED");
    }
    c.busy_ms = {};
    c.transfer_busy_ms = {};
    c.prepare_busy_ms = 0.0;
    c.weight_h2d_busy_ms = 0.0;
    c.weight_h2d_hidden_ms = 0.0;
    c.weight_h2d_exposed_ms = 0.0;
    c.weight_h2d_startup_ms = 0.0;
    c.phone_auto_setup_ms = 0.0;
    c.phone_auto_head_ms = 0.0;
    c.phone_prepare_busy_ms = 0.0;
    c.ring_error_max = 0.0;
    c.ring_error_mean = 0.0;
    c.tasks = 0;
    c.edges = 0;
    const int kv = m.kv_start + m.tokens / 2;
    int next_layer = 0;
    for (size_t ri = 0; ri < regions.size(); ++ri) {
        const auto & region = regions[ri];
        const int d = (int) region.device;
        const int layers = region.layer_end - region.layer_begin;
        if (d < 0 || d >= 3 || layers <= 0 ||
                region.layer_begin != next_layer) {
            return reject("INVALID_LINEAR_REGION");
        }
        next_layer = region.layer_end;
        const int x = chunk_for(c, region.device);
        if (x <= 0) { return reject("INVALID_CHUNK"); }
        const double steps = (double) m.tokens / x;
        const bool terminal = ri + 1 == regions.size();
        double work_ms = 0.0;
        if (!(m.compute_region_ms &&
              m.compute_region_ms(
                  region.device, region.layer_begin, region.layer_end,
                  x, kv, terminal, work_ms)) &&
            !m.compute_ms(region.device, layers, x, kv, work_ms)) {
            return reject("COMPUTE_PROFILE_MISSING");
        }
        if (!std::isfinite(work_ms) || work_ms < 0.0) {
            return reject("COMPUTE_PROFILE_INVALID");
        }
        c.busy_ms[(size_t) d] += work_ms * steps;
        double prepare_ms = 0.0;
        if (m.prepare_region_ms) {
            if (!m.prepare_region_ms(
                    region.device, region.layer_begin, region.layer_end,
                    x, kv, terminal, prepare_ms)) {
                return reject("PREPARE_PROFILE_MISSING");
            }
        } else if (m.prepare_ms &&
                   !m.prepare_ms(region.device, layers, x, kv, prepare_ms)) {
            return reject("PREPARE_PROFILE_MISSING");
        }
        if (!std::isfinite(prepare_ms) || prepare_ms < 0.0) {
            return reject("PREPARE_PROFILE_INVALID");
        }
        c.prepare_busy_ms += prepare_ms * steps;
        if (region.device == device::PHONE && !m.phone_autonomous_prebuild) {
            double registration_ms = 0.0;
            if (!phone_registration_cost(
                    m, region.kind, layers, x, false, registration_ms)) {
                return reject("REGISTRATION_PROFILE_MISSING");
            }
            c.prepare_busy_ms += registration_ms;
        }
    }
    if (next_layer != m.layers) {
        return reject("INCOMPLETE_LINEAR_LAYOUT");
    }
    for (size_t i = 0; i + 1 < regions.size(); ++i) {
        const device source = regions[i].device;
        const device dest = regions[i + 1].device;
        if (source == dest) { continue; }
        const int x = chunk_for(c, source);
        const size_t bytes = (size_t) std::min(x, m.tokens) *
            (size_t) m.hidden * sizeof(float);
        double transfer_ms = 0.0;
        if (!m.transfer_ms(source, dest, bytes, transfer_ms) ||
                !std::isfinite(transfer_ms) || transfer_ms < 0.0) {
            return reject("TRANSFER_PROFILE_MISSING");
        }
        const int lane = source == device::PHONE ? 2 :
                         dest == device::PHONE ? 1 : 0;
        c.transfer_busy_ms[(size_t) lane] +=
            transfer_ms * ((double) m.tokens / x);
    }
    if (!gpu_weight_h2d_total(m, regions, c.weight_h2d_busy_ms)) {
        return reject("WEIGHT_PROFILE_MISSING");
    }
    c.weight_h2d_exposed_ms = c.weight_h2d_busy_ms;
    c.wall_ms = c.prepare_busy_ms + c.weight_h2d_busy_ms;
    for (double v : c.busy_ms) { c.wall_ms += v; }
    for (double v : c.transfer_busy_ms) { c.wall_ms += v; }
    for (size_t i = 0; i < c.busy_ms.size(); ++i) {
        c.service_ms_per_token[i] = c.busy_ms[i] / m.tokens;
    }
    c.pc_compute_bound_ms = c.busy_ms[0] + c.busy_ms[1];
    c.phone_link_ms_per_token =
        (c.transfer_busy_ms[1] + c.transfer_busy_ms[2]) / m.tokens;
    c.pc_local_link_ms_per_token = c.transfer_busy_ms[0] / m.tokens;
    c.coarse_ms = c.wall_ms;
    return std::isfinite(c.wall_ms) && c.wall_ms > 0.0 ?
        true : reject("LINEAR_SCORE_INVALID");
}

// Simulate the current runtime contract: per-device FIFO queues preserve
// strict per-region KV order while boundary activations live in full-ubatch
// storage with no producer-credit limit. A non-zero slot_pool is retained
// only for bounded-slot regression tests. Boundary transfers are explicit
// link events.
inline bool simulate(const model & m,
                     const std::vector<llama_region_ring_region> & regions,
                     candidate & c, std::string * reason = nullptr) {
    auto reject = [&](const char * why) {
        if (reason) { *reason = why; }
        return false;
    };
    if (m.linear_no_dag_ablation) {
        return score_linear_no_dag(m, regions, c, reason);
    }
    if (regions.empty() || m.tokens <= 0 || m.hidden <= 0 ||
        m.slot_pool < 0 || !m.compute_ms || !m.transfer_ms) {
        return reject("INVALID_MODEL");
    }
    // Weight-transfer profiles are needed only for GPU rank >= 2.
    // Rank0/A and rank1/B are preloaded, and a forced 0/1-GPU-Region
    // layout has no rolling H2D work inside the measured prompt.
    if (m.duplex_phone_contention &&
            (m.shared_phone_link || !m.duplex_slowdown)) {
        return reject("INVALID_DUPLEX_LINK_MODEL");
    }
    if (m.phone_full_return_stream &&
            llama_region_ring_has_directional_stages(regions)) {
        return reject("PHONE_FULL_STREAM_DIRECTIONAL_UNSUPPORTED");
    }
    if ((m.phone_autonomous_prebuild &&
            (!m.phone_full_return_stream || m.slot_pool != 0)) ||
        (m.phone_autonomous_final &&
            (!m.phone_autonomous_prebuild ||
             regions.back().kind != llama_region_ring_stage_kind::PHONE)) ||
        !std::isfinite(m.phone_auto_final_head_ms) ||
        m.phone_auto_final_head_ms < 0.0 ||
        !std::isfinite(m.phone_auto_setup_per_graph_ms) ||
        m.phone_auto_setup_per_graph_ms < -1.0) {
        return reject("PHONE_AUTONOMOUS_MODEL_INVALID");
    }
    c.phone_auto_setup_ms = 0.0;
    c.phone_auto_head_ms = 0.0;
    c.phone_prepare_busy_ms = 0.0;
    c.phone_auto_terminal_frames = 0;
    c.phone_auto_terminal_bytes = 0;
    c.phone_full_stream_frames = 0;
    c.phone_full_stream_bytes = 0;
    c.transfer_event_count = {};
    c.stage_copy_call_proxy_count = {};
    c.transfer_service_ms = {};
    c.transfer_payload_bytes = {};
    c.duplex_overlap_ms = 0.0;

    std::vector<task> tasks;
    std::vector<std::vector<int>> by_region(regions.size());
    for (size_t r = 0; r < regions.size(); ++r) {
        const auto & region = regions[r];
        const auto d = region.device;
        const bool directional =
            llama_region_ring_stage_is_directional(region.kind);
        const int x = chunk_for_region(c, region);
        if (x <= 0) { return reject("INVALID_CHUNK"); }
        if (directional &&
                (!m.directional_ms ||
                 !m.directional_prepare_ms)) {
            return reject("DIRECTIONAL_PROFILE_MISSING");
        }

        int previous = -1;
        for (int begin = 0; begin < m.tokens; begin += x) {
            const int end = std::min(m.tokens, begin + x);
            const int kv = m.kv_start + end;
            const int layers =
                region.layer_end - region.layer_begin;
            double ms = 0.0;
            double prepare_ms = 0.0;
            const bool compute_ok = directional ?
                m.directional_ms(
                    region.kind, end - begin, kv, ms) :
                m.compute_region_ms ?
                    m.compute_region_ms(
                        d, region.layer_begin, region.layer_end,
                        end - begin, kv, r + 1 == regions.size(), ms) :
                    m.compute_ms(
                        d, layers, end - begin, kv, ms);
            if (!compute_ok || !std::isfinite(ms) || ms < 0.0) {
                return reject(
                    directional ?
                        "DIRECTIONAL_PROFILE_MISSING" :
                        "COMPUTE_PROFILE_MISSING");
            }

            if (directional) {
                if (!m.directional_prepare_ms(
                        region.kind, end - begin, kv,
                        prepare_ms) ||
                        !std::isfinite(prepare_ms) ||
                        prepare_ms < 0.0) {
                    return reject(
                        "DIRECTIONAL_PREPARE_PROFILE_MISSING");
                }
            } else {
                const bool prepared_ok = m.prepare_region_ms ?
                    m.prepare_region_ms(
                        d, region.layer_begin, region.layer_end,
                        end - begin, kv, r + 1 == regions.size(),
                        prepare_ms) :
                    !m.prepare_ms ||
                    m.prepare_ms(
                        d, layers, end - begin, kv, prepare_ms);
                if (!prepared_ok || !std::isfinite(prepare_ms) ||
                        prepare_ms < 0.0) {
                    return reject("PREPARE_PROFILE_MISSING");
                }
            }

            // Directional stages submit Phone-side work, but only a
            // C2P/Phone/P2C island uses the Dense Meta fusion graph.
            const bool embedded_directional =
                region.kind == llama_region_ring_stage_kind::PHONE &&
                r > 0 && r + 1 < regions.size() &&
                regions[r - 1].kind ==
                    llama_region_ring_stage_kind::C2P &&
                regions[r + 1].kind ==
                    llama_region_ring_stage_kind::P2C;
            double registration_ms = 0.0;
            if (!phone_registration_cost(
                    m, region.kind, layers, end - begin,
                    embedded_directional, registration_ms)) {
                return reject("PHONE_REGISTRATION_PROFILE_MISSING");
            }
            const bool autonomous_graph =
                m.phone_autonomous_prebuild &&
                region.kind == llama_region_ring_stage_kind::PHONE &&
                r > 0 && (r + 1 < regions.size() ||
                          m.phone_autonomous_final);
            if (autonomous_graph) {
                double setup_ms = registration_ms;
                if (m.phone_autonomous_graph_setup_ms &&
                        !m.phone_autonomous_graph_setup_ms(
                            layers, end - begin,
                            r + 1 == regions.size(), setup_ms)) {
                    return reject("PHONE_AUTONOMOUS_SETUP_PROFILE_MISSING");
                }
                c.phone_auto_setup_ms +=
                    m.phone_auto_setup_per_graph_ms >= 0.0 ?
                        m.phone_auto_setup_per_graph_ms : setup_ms;
            } else {
                ms += registration_ms;
            }

            task t;
            t.region = (int) r;
            t.begin = begin;
            t.end = end;
            t.previous = previous;
            t.queue_device = (int) region_queue_device(region);
            t.resource_mask = region_resource_mask(region);
            t.prepare_duration = prepare_ms;
            t.duration = ms;
            const int id = (int) tasks.size();
            tasks.push_back(t);
            if (previous >= 0) {
                tasks[(size_t) previous].next = id;
            }
            by_region[r].push_back(id);
            previous = id;
        }
    }

    std::vector<edge> edges;
    std::vector<std::vector<int>> outgoing_edges(tasks.size());
    for (size_t r = 0; r + 1 < regions.size(); ++r) {
        const auto a = region_output_owner(regions[r]);
        const auto b = region_input_owner(regions[r + 1]);
        const int lane = a == device::PHONE ?
            (m.shared_phone_link ? 1 : 2) :
            b == device::PHONE ? 1 : 0;
        // Direction identity is independent of physical lane sharing.
        const size_t direction = a == device::PHONE ? 2 :
            b == device::PHONE ? 1 : 0;
        if (a != b) {
            // Comparison basis, not a corrected transport prediction:
            // PHONE and GPU stage outputs are materialized once per
            // producing chunk; input SET happens once per destination chunk.
            // Internal Meta subgraph transfers are not represented here.
            const bool source_owned_copy =
                a == device::PHONE ||
                (a == device::GPU && b != device::PHONE);
            c.stage_copy_call_proxy_count[direction] +=
                (int) (source_owned_copy ?
                    by_region[r].size() : by_region[r + 1].size());
        }

        // Cross-backend transfers are charged at the actual materialization
        // granularity, NOT once per producer/consumer token intersection.
        //
        //  * Phone->PC GET: one complete producer Phone Chunk, which can
        //    release several smaller consumer Chunks after one receive.
        //  * GPU->CPU GET: likewise one producer GPU Chunk staged to host.
        //  * PC->Phone SET / CPU->GPU SET: one destination Chunk; all
        //    overlapping producers must have written their host output.
        //
        // The Phone Arena Stream and legacy synchronous GET have the same
        // frame/byte count, but different worker ownership while receiving.
        const bool phone_output =
            regions[r].kind == llama_region_ring_stage_kind::PHONE &&
            a == device::PHONE && b != device::PHONE;
        const bool source_frame =
            phone_output || (a == device::GPU && b == device::CPU);
        const bool destination_frame =
            (a != b && b == device::PHONE) ||
            (a == device::CPU && b == device::GPU);
        // Bounded slot pools are only retained for historical regression
        // tests. Preserve interval-level producer credits there: folding
        // several producers into one wire packet would otherwise orphan
        // the earlier producers' artificial slot reservations. Production
        // uses slot_pool=0 and the physical frame model below.
        if (source_frame && m.slot_pool == 0) {
            size_t di = 0;
            for (const int src : by_region[r]) {
                const auto & producer = tasks[(size_t) src];
                while (di < by_region[r + 1].size() &&
                        tasks[(size_t) by_region[r + 1][di]].end <=
                            producer.begin) {
                    ++di;
                }
                const size_t bytes =
                    (size_t) (producer.end - producer.begin) *
                    (size_t) m.hidden * sizeof(float);
                double ms = 0.0;
                if (!m.transfer_ms(a, b, bytes, ms) ||
                        !std::isfinite(ms) || ms < 0.0) {
                    return reject("SOURCE_FRAME_TRANSFER_PROFILE_MISSING");
                }
                edge frame;
                frame.producer = src;
                frame.lane = lane;
                frame.duration = ms;
                frame.payload_bytes = bytes;
                frame.release_phone_worker_on_complete =
                    phone_output && !m.phone_full_return_stream;
                for (size_t j = di; j < by_region[r + 1].size(); ++j) {
                    const int dst = by_region[r + 1][j];
                    const auto & consumer = tasks[(size_t) dst];
                    if (consumer.begin >= producer.end) {
                        break;
                    }
                    if (consumer.end <= producer.begin) {
                        continue;
                    }
                    if (frame.consumer < 0) {
                        frame.consumer = dst;
                    } else {
                        frame.extra_consumers.push_back(dst);
                    }
                    ++tasks[(size_t) src].outputs;
                    ++tasks[(size_t) dst].inputs;
                }
                if (frame.consumer < 0) {
                    return reject("SOURCE_FRAME_WITHOUT_CONSUMER");
                }
                const int edge_id = (int) edges.size();
                edges.push_back(std::move(frame));
                outgoing_edges[(size_t) src].push_back(edge_id);
                ++c.transfer_event_count[direction];
                c.transfer_service_ms[direction] += ms;
                c.transfer_payload_bytes[direction] += (uint64_t) bytes;
                if (phone_output && m.phone_full_return_stream) {
                    ++c.phone_full_stream_frames;
                    c.phone_full_stream_bytes += (uint64_t) bytes;
                }
            }
            continue;
        }

        if (destination_frame && m.slot_pool == 0) {
            size_t si = 0;
            for (const int dst : by_region[r + 1]) {
                const auto & consumer = tasks[(size_t) dst];
                while (si < by_region[r].size() &&
                        tasks[(size_t) by_region[r][si]].end <=
                            consumer.begin) {
                    ++si;
                }
                int last_src = -1;
                for (size_t j = si; j < by_region[r].size(); ++j) {
                    const int src = by_region[r][j];
                    const auto & producer = tasks[(size_t) src];
                    if (producer.begin >= consumer.end) {
                        break;
                    }
                    if (producer.end > consumer.begin) {
                        // Intra-region Chunk FIFO ensures every earlier
                        // overlapping producer has completed by last_src.
                        last_src = src;
                    }
                }
                if (last_src < 0) {
                    return reject("DESTINATION_FRAME_WITHOUT_PRODUCER");
                }
                const size_t bytes =
                    (size_t) (consumer.end - consumer.begin) *
                    (size_t) m.hidden * sizeof(float);
                double ms = 0.0;
                if (!m.transfer_ms(a, b, bytes, ms) ||
                        !std::isfinite(ms) || ms < 0.0) {
                    return reject("DESTINATION_FRAME_TRANSFER_PROFILE_MISSING");
                }
                const int edge_id = (int) edges.size();
                edge transfer;
                transfer.producer = last_src;
                transfer.consumer = dst;
                transfer.lane = lane;
                transfer.duration = ms;
                edges.push_back(std::move(transfer));
                edges.back().payload_bytes = bytes;
                outgoing_edges[(size_t) last_src].push_back(edge_id);
                ++tasks[(size_t) last_src].outputs;
                ++tasks[(size_t) dst].inputs;
                ++c.transfer_event_count[direction];
                c.transfer_service_ms[direction] += ms;
                c.transfer_payload_bytes[direction] += (uint64_t) bytes;
            }
            continue;
        }

        // Same-owner and directional-only boundaries retain exact token
        // intersections, but do NOT represent additional network packets.
        size_t si = 0;
        size_t di = 0;
        while (si < by_region[r].size() &&
               di < by_region[r + 1].size()) {
            const int src = by_region[r][si];
            const int dst = by_region[r + 1][di];
            const auto & producer = tasks[(size_t) src];
            const auto & consumer = tasks[(size_t) dst];
            const int overlap =
                std::min(producer.end, consumer.end) -
                std::max(producer.begin, consumer.begin);
            if (overlap > 0) {
                const size_t bytes =
                    (size_t) overlap * (size_t) m.hidden * sizeof(float);
                double ms = 0.0;
                // Same-owner adjacency is device-local. Directional stage
                // timing has already charged its internal network traffic.
                if (a != b &&
                        (!m.transfer_ms(a, b, bytes, ms) ||
                         !std::isfinite(ms) || ms < 0.0)) {
                    return reject("TRANSFER_PROFILE_MISSING");
                }
                const int edge_id = (int) edges.size();
                edge transfer;
                transfer.producer = src;
                transfer.consumer = dst;
                transfer.lane = lane;
                transfer.duration = ms;
                edges.push_back(std::move(transfer));
                edges.back().payload_bytes = bytes;
                outgoing_edges[(size_t) src].push_back(edge_id);
                if (a != b) {
                    ++c.transfer_event_count[direction];
                    c.transfer_service_ms[direction] += ms;
                    c.transfer_payload_bytes[direction] += (uint64_t) bytes;
                }
                ++tasks[(size_t) src].outputs;
                ++tasks[(size_t) dst].inputs;
            }
            if (producer.end <= consumer.end) {
                ++si;
            }
            if (consumer.end <= producer.end) {
                ++di;
            }
        }
    }
    // Final autonomous Phone also publishes a full l_out frame for EVERY
    // Chunk, including the 38-token tail. There is no downstream Region,
    // but the PC Head can start only after all frames are drained. This
    // mirrors the real PC "ready.all_done() -> Head" barrier.
    int terminal_returns_pending = 0;
    if (m.phone_autonomous_final) {
        const size_t r = regions.size() - 1;
        for (const int src : by_region[r]) {
            const auto & producer = tasks[(size_t) src];
            const size_t bytes =
                (size_t) (producer.end - producer.begin) *
                (size_t) m.hidden * sizeof(float);
            double ms = 0.0;
            if (!m.transfer_ms(device::PHONE, device::CPU, bytes, ms) ||
                    !std::isfinite(ms) || ms < 0.0) {
                return reject("TERMINAL_PHONE_RETURN_PROFILE_MISSING");
            }
            edge frame;
            frame.producer = src;
            frame.consumer = -1; // P2C to PC Head, not another Region task.
            frame.lane = m.shared_phone_link ? 1 : 2;
            frame.duration = ms;
            frame.payload_bytes = bytes;
            const int edge_id = (int) edges.size();
            edges.push_back(std::move(frame));
            outgoing_edges[(size_t) src].push_back(edge_id);
            ++terminal_returns_pending;
            ++c.transfer_event_count[2];
            ++c.stage_copy_call_proxy_count[2];
            c.transfer_service_ms[2] += ms;
            c.transfer_payload_bytes[2] += (uint64_t) bytes;
            ++c.phone_full_stream_frames;
            c.phone_full_stream_bytes += (uint64_t) bytes;
            ++c.phone_auto_terminal_frames;
            c.phone_auto_terminal_bytes += (uint64_t) bytes;
        }
    }

    for (auto & t : tasks) {
        t.remaining_outputs = t.outputs;
    }

    std::vector<int> gpu_regions;
    std::vector<int> gpu_rank(regions.size(), -1);
    std::vector<double> gpu_weight_load_ms(regions.size(), 0.0);
    std::vector<double> gpu_weight_prepare_ms(regions.size(), 0.0);
    std::vector<bool> gpu_weight_ready(
        regions.size(), !m.gpu_weight_streaming);
    std::vector<bool> gpu_weight_enqueued(regions.size(), false);
    std::vector<double> gpu_weight_release_ms(
        regions.size(), -1.0);
    std::vector<double> gpu_weight_start_ms(
        regions.size(), -1.0);
    std::vector<double> gpu_weight_ready_ms(
        regions.size(), -1.0);
    std::vector<double> gpu_natural_ready_ms(
        regions.size(), -1.0);
    for (size_t r = 0; r < regions.size(); ++r) {
        if (regions[r].device != device::GPU) {
            continue;
        }
        gpu_rank[r] = (int) gpu_regions.size();
        gpu_regions.push_back((int) r);
        if (m.gpu_weight_streaming && gpu_rank[r] >= 2) {
            size_t bytes = 0;
            double ms = 0.0;
            const bool measured = m.region_refill_ms ?
                m.region_refill_ms(regions[r].layer_begin, regions[r].layer_end, ms) :
                (m.gpu_region_weight_bytes && m.gpu_weight_h2d_ms &&
                 m.gpu_region_weight_bytes(regions[r].layer_begin, regions[r].layer_end, bytes) &&
                 m.gpu_weight_h2d_ms(bytes, ms));
            if (!measured || !std::isfinite(ms) || ms < 0.0) {
                return reject("WEIGHT_PROFILE_MISSING");
            }
            gpu_weight_load_ms[r] = ms;
            if (m.prepare_ms) {
                const int layers =
                    regions[r].layer_end - regions[r].layer_begin;
                const int refill_tokens =
                    std::min(m.tokens, std::max(1, c.xg));
                const int refill_kv =
                    m.kv_start + refill_tokens;
                double prepare_ms = 0.0;
                if (!m.prepare_ms(
                        device::GPU, layers, refill_tokens,
                        refill_kv, prepare_ms) ||
                    !std::isfinite(prepare_ms) ||
                    prepare_ms < 0.0) {
                    return reject("WEIGHT_PREPARE_PROFILE_MISSING");
                }
                gpu_weight_prepare_ms[r] = prepare_ms;
            }
        }
    }

    const bool dual = m.dual_mode != dual_score::disabled;
    if (dual) {
        if (m.phone_autonomous_final || !m.phone_full_return_stream || !m.gpu_weight_streaming ||
                m.shared_phone_link || m.duplex_phone_contention || m.slot_pool != 0) {
            return reject("DUAL_MODEL_UNSUPPORTED");
        }
        c.dual = dual_bounds(tasks, edges, outgoing_edges, by_region, gpu_regions, gpu_weight_load_ms);
        if (m.dual_mode != dual_score::full) {
            c.wall_ms = m.dual_mode == dual_score::resource ? c.dual.resource :
                        m.dual_mode == dual_score::serial ? c.dual.serial : c.dual.pipeline;
            c.busy_ms = {};
            c.weight_h2d_busy_ms = 0;
            for (const auto & t : tasks) { c.busy_ms[t.queue_device] += t.duration; }
            c.transfer_busy_ms = c.transfer_service_ms;
            for (double ms : gpu_weight_load_ms) { c.weight_h2d_busy_ms += ms; }
            return true;
        }
        // Preserve equal makespans for secondary ranking and allow event rounding.
        if (c.dual.pipeline > m.dual_cutoff + 1e-6 * std::max(1.0, m.dual_cutoff)) {
            c.dual.pruned = 1;
            return reject("DUAL_BOUND_PRUNED");
        }
    }

    std::priority_queue<event> events;
    std::array<std::deque<int>, 3> ready_queues;
    // Phone verification/prepare runs on a separate worker from GPU compute.
    // Task admission is still gated by the prior Chunk entering compute,
    // which permits only ONE ahead per KV-ordered Region. A global two-Slot
    // pool limits all Phone Regions together.
    std::deque<int> phone_prepare_queue;
    bool phone_prepare_busy = false;
    int phone_slots_in_use = 0;
    double phone_prepare_busy_ms = 0.0;
    const auto is_auto_phone = [&](const task & t) {
        // The terminal Phone remains a legacy Meta Graph unless the
        // explicit autonomous-final mode is enabled.
        return m.phone_autonomous_prebuild &&
            m.phone_autonomous_prepare_overlap &&
            t.region > 0 &&
            ((size_t) t.region + 1 < regions.size() ||
             m.phone_autonomous_final) &&
            regions[(size_t) t.region].kind ==
                llama_region_ring_stage_kind::PHONE;
    };
    // Min edge-id per lane replicates the old src-major full scan order.
    // Producers enqueue only their own edges at completion; no global
    // O(total_edges) polling on every simulated event.
    std::array<std::priority_queue<
        int, std::vector<int>, std::greater<int>>, 3> ready_links;
    // Stream Sender follows Arena READY publication order, not preassigned
    // edge IDs. Preserve historical edge-ID priority with the flag off.
    std::array<std::deque<int>, 3> ready_links_fifo;
    std::array<bool, 3> device_busy {}, link_busy {};
    bool pc_compute_gate_busy = false;
    int next_pc_device = 0;
    std::vector<int> live_slots(regions.size(), 0);
    std::vector<bool> region_done(regions.size(), false);
    std::array<double, 3> busy_ms {}, transfer_busy_ms {};
    // In duplex mode, each physical transfer has remaining solo-time work,
    // rather than a precommitted EDGE completion timestamp. Changing from
    // one active direction to two (or back) changes its instantaneous rate.
    std::array<int, 3> active_duplex_edges {{-1, -1, -1}};
    std::array<double, 3> duplex_remaining_ms {};
    double duplex_overlap_ms = 0.0;
    std::deque<int> weight_queue;
    bool weight_busy = false;
    // A single shared PREPARE lane approximates region graph/split setup and
    // the single Bank mover's Region binding. The lane is
    // independent from CPU/CUDA/Phone compute.
    double prepare_available_ms = 0.0;
    double prepare_busy_ms = 0.0;
    double weight_prepare_busy_ms = 0.0;
    double weight_h2d_busy_ms = 0.0;
    double weight_h2d_startup_ms = 0.0;

    auto task_dependencies_ready = [&](int id) -> bool {
        if (id < 0 || id >= (int) tasks.size()) {
            return false;
        }
        const auto & t = tasks[(size_t) id];
        const bool predecessor_ready = t.previous < 0 ||
            (is_auto_phone(t) ?
                tasks[(size_t) t.previous].started :
                tasks[(size_t) t.previous].done);
        return !t.started && !t.done && t.inputs == 0 &&
               predecessor_ready;
    };
    auto task_ready = [&](int id) -> bool {
        return task_dependencies_ready(id) &&
               !tasks[(size_t) id].queued;
    };
    auto offer = [&](int id) {
        if (!task_ready(id)) {
            return;
        }
        auto & t = tasks[(size_t) id];
        t.queued = true;
        if (is_auto_phone(t)) {
            phone_prepare_queue.push_back(id);
        } else {
            ready_queues[(size_t) t.queue_device].push_back(id);
        }
    };
    // Publish one complete frame to all consumers. Legacy Phone GET owns
    // the Phone worker until this event; asynchronous Arena Stream does not.
    auto complete_edge = [&](int edge_id) -> bool {
        const auto & e = edges[(size_t) edge_id];
        link_busy[(size_t) e.lane] = false;
        if (e.release_phone_worker_on_complete) {
            device_busy[(size_t) device::PHONE] = false;
        }
        if (e.consumer < 0) {
            // Terminal P2C frame completed. It has no Region consumer, but
            // must drain before the zero-layer PC Head may be scheduled.
            if (!m.phone_autonomous_final ||
                    terminal_returns_pending <= 0) {
                return false;
            }
            --terminal_returns_pending;
            return true;
        }
        const auto publish = [&](int consumer_id) {
            auto & consumer = tasks[(size_t) consumer_id];
            if (--consumer.inputs < 0) {
                return false;
            }
            offer(consumer_id);
            return true;
        };
        if (!publish(e.consumer)) {
            return false;
        }
        for (const int consumer_id : e.extra_consumers) {
            if (!publish(consumer_id)) {
                return false;
            }
        }
        return true;
    };

    auto claimable = [&](int id) -> bool {
        const auto & t = tasks[(size_t) id];
        const int r = t.region;
        if (is_auto_phone(t) &&
                (!t.prepared ||
                 (t.previous >= 0 &&
                  !tasks[(size_t) t.previous].done))) {
            return false;
        }

        if (regions[(size_t) r].device == device::GPU &&
                m.gpu_weight_streaming) {
            const int rank = gpu_rank[(size_t) r];
            if (rank < 0) {
                return false;
            }
            if (rank >= 2) {
                const int predecessor =
                    gpu_regions[(size_t) rank - 2];
                if (!region_done[(size_t) predecessor]) {
                    return false;
                }
            }
            if (!gpu_weight_ready[(size_t) r]) {
                return false;
            }
        }

        for (int dev = 0; dev < 3; ++dev) {
            if ((t.resource_mask & (1u << (unsigned) dev)) != 0 &&
                    device_busy[(size_t) dev]) {
                return false;
            }
        }
        if (m.pc_compute_gate &&
                (t.resource_mask &
                 ((1u << (unsigned) device::CPU) |
                  (1u << (unsigned) device::GPU))) != 0 &&
                pc_compute_gate_busy) {
            return false;
        }

        if (m.slot_pool == 0) {
            return true;
        }
        return !(r + 1 < (int) regions.size() &&
                 live_slots[(size_t) r] >= m.slot_pool);
    };

    if (by_region.empty() || by_region[0].empty()) {
        return reject("NO_INITIAL_TASK");
    }
    offer(by_region[0].front());

    // Load-time residency contract: rank0(A) and rank1(B) are already
    // prepared and resident before prompt timing begins. The simulator starts
    // at t=0 with both Banks ready; only rank2+ rolling replacements consume
    // PREPARE/H2D service during the prompt.
    double now = 0.0;
    if (m.gpu_weight_streaming) {
        const size_t initial =
            llama_region_ring_gpu_initial_bank_count(gpu_regions.size());
        for (size_t i = 0; i < initial; ++i) {
            const int r = gpu_regions[i];
            gpu_weight_release_ms[(size_t) r] = 0.0;
            gpu_weight_start_ms[(size_t) r] = 0.0;
            gpu_weight_ready_ms[(size_t) r] = 0.0;
            gpu_weight_ready[(size_t) r] = true;
            gpu_weight_enqueued[(size_t) r] = true;
        }
    }

    double last_phone = -1;
    int completed = 0;
    int max_live = 0;
    const int n_tasks = (int) tasks.size();

    while (completed < n_tasks || terminal_returns_pending > 0) {
        bool scheduled = false;

        if (m.gpu_weight_streaming &&
                !weight_busy && !weight_queue.empty()) {
            const int r = weight_queue.front();
            weight_queue.pop_front();
            weight_busy = true;

            const double weight_prepare =
                gpu_weight_prepare_ms[(size_t) r];
            const double prepare_start =
                std::max(now, prepare_available_ms);
            const double prepare_end =
                prepare_start + weight_prepare;
            prepare_available_ms = prepare_end;
            prepare_busy_ms += weight_prepare;
            weight_prepare_busy_ms += weight_prepare;

            // H2D uses its own transfer backend/stream. The single dedicated
            // single Bank mover serializes refill jobs end-to-end.
            gpu_weight_start_ms[(size_t) r] = prepare_end;
            const double ms = gpu_weight_load_ms[(size_t) r];
            weight_h2d_busy_ms += ms;
            events.push({
                prepare_end + ms, r, event_kind::WEIGHT
            });
            scheduled = true;
        }

        // One transfer at a time per link lane. Arena Stream sends frames
        // in actual READY-publication FIFO order; legacy mode retains the
        // previous source-major edge-ID priority for exact A/B comparison.
        for (size_t lane = 0; lane < ready_links.size(); ++lane) {
            if (link_busy[lane]) {
                continue;
            }
            int edge_id = -1;
            if (m.phone_full_return_stream) {
                if (ready_links_fifo[lane].empty()) {
                    continue;
                }
                edge_id = ready_links_fifo[lane].front();
                ready_links_fifo[lane].pop_front();
            } else {
                if (ready_links[lane].empty()) {
                    continue;
                }
                edge_id = ready_links[lane].top();
                ready_links[lane].pop();
            }
            auto & it = edges[(size_t) edge_id];
            it.started = true;
            link_busy[lane] = true;
            transfer_busy_ms[lane] += it.duration;
            if (m.duplex_phone_contention && lane >= 1) {
                // Both directions are independent queues; completion is
                // projected from the remaining work later in this tick.
                active_duplex_edges[lane] = edge_id;
                duplex_remaining_ms[lane] = it.duration;
            } else {
                events.push({now + it.duration, edge_id, event_kind::EDGE});
            }
            scheduled = true;
        }

        // Record the first instant a GPU Region would be runnable if its
        // weights were already present. This is the profile-derived hiding
        // window endpoint used to decide whether a larger G is actually worth
        // its extra H2D traffic.
        if (m.gpu_weight_streaming &&
                !device_busy[(size_t) device::GPU]) {
            for (int r : gpu_regions) {
                if (gpu_natural_ready_ms[(size_t) r] >= 0.0 ||
                        by_region[(size_t) r].empty()) {
                    continue;
                }
                const int rank = gpu_rank[(size_t) r];
                bool bank_reusable = rank >= 0;
                if (bank_reusable && rank >= 2) {
                    const int predecessor =
                        gpu_regions[(size_t) rank - 2];
                    bank_reusable =
                        region_done[(size_t) predecessor];
                }
                const int first = by_region[(size_t) r].front();
                if (bank_reusable &&
                        task_dependencies_ready(first)) {
                    gpu_natural_ready_ms[(size_t) r] = now;
                }
            }
        }

        // Match llama_region_ring_ready::take_device_locked(): each device
        // owns a FIFO, but may skip an older READY task whose output edge has
        // no free slot. CPU and CUDA are independent unless the historical
        // gated model is explicitly requested.
        for (int turn = 0; turn < 3; ++turn) {
            const int dev = m.pc_compute_gate && turn < 2 ?
                (turn == 0 ? next_pc_device : 1 - next_pc_device) : turn;
            auto & q = ready_queues[(size_t) dev];
            auto it = std::find_if(q.begin(), q.end(),
                [&](int id) { return claimable(id); });
            const auto first_ready = it;
            if ((dual && dev == (int) device::GPU) ||
                    (dev == (int) device::PHONE && m.phone_autonomous_prepare_overlap)) {
                for (auto candidate_it = q.begin();
                        candidate_it != q.end(); ++candidate_it) {
                    if (claimable(*candidate_it) &&
                            (it == q.end() ||
                             std::tie(tasks[(size_t) *candidate_it].region,
                                      tasks[(size_t) *candidate_it].begin) <
                             std::tie(tasks[(size_t) *it].region,
                                      tasks[(size_t) *it].begin))) {
                        it = candidate_it;
                    }
                }
            }
            if (it == q.end()) {
                continue;
            }

            if (dual && it != first_ready) { ++c.dual.overrides; }
            const int selected = *it;
            q.erase(it);
            auto & t = tasks[(size_t) selected];
            t.queued = false;
            t.started = true;
            for (int resource = 0; resource < 3; ++resource) {
                if ((t.resource_mask &
                        (1u << (unsigned) resource)) != 0) {
                    device_busy[(size_t) resource] = true;
                }
            }
            const bool uses_pc_compute =
                (t.resource_mask &
                 ((1u << (unsigned) device::CPU) |
                  (1u << (unsigned) device::GPU))) != 0;
            if (m.pc_compute_gate && uses_pc_compute) {
                pc_compute_gate_busy = true;
                if (dev == (int) device::CPU ||
                        dev == (int) device::GPU) {
                    next_pc_device = 1 - dev;
                }
            }

            if (m.slot_pool > 0 &&
                    t.region + 1 < (int) regions.size()) {
                ++live_slots[(size_t) t.region];
                max_live = std::max(max_live,
                                    live_slots[(size_t) t.region]);
                if (live_slots[(size_t) t.region] > m.slot_pool) {
                    return reject("SLOT_POOL_OVERFLOW");
                }
            }

            const bool already_phone_prepared = is_auto_phone(t);
            const double prepare_start = already_phone_prepared ?
                now : std::max(now, prepare_available_ms);
            const double prepare_end = already_phone_prepared ?
                now : prepare_start + t.prepare_duration;
            if (!already_phone_prepared) {
                prepare_available_ms = prepare_end;
                prepare_busy_ms += t.prepare_duration;
            }
            if (already_phone_prepared) {
                // Allow the next Chunk to PREPARE while this one COMPUTES;
                // only its compute is gated by this Chunk completing.
                offer(t.next);
            }

            // The worker has already claimed this task, so it cannot claim
            // another while queued on PREPARE. CPU/CUDA/Phone compute lanes
            // remain independent once preparation completes.
            for (int resource = 0; resource < 3; ++resource) {
                if ((t.resource_mask &
                        (1u << (unsigned) resource)) != 0) {
                    busy_ms[(size_t) resource] += t.duration;
                }
            }
            events.push({
                prepare_end + t.duration,
                selected,
                event_kind::TASK
            });
            scheduled = true;
        }

        // Dispatch Phone Prepare AFTER compute claims at this same logical
        // instant. A Phone compute start can make the next KV-ordered Chunk
        // eligible for one-ahead preparation; postponing this check until
        // the next event would falsely serialize Prepare behind Compute.
        // Other resource claims and transport links remain independent.
        // Autonomous Upload and Slot Prepare have a dedicated worker and
        // a two-Slot capacity, independent from Phone Graph compute.
        // A PREPARED task can wait for KV FIFO without blocking preparation.
        if (m.phone_autonomous_prepare_overlap &&
                !phone_prepare_busy && phone_slots_in_use < 2 &&
                !phone_prepare_queue.empty()) {
            // The runtime searches its ordered (run,region,chunk) job map.
            const auto chosen = std::min_element(
                phone_prepare_queue.begin(), phone_prepare_queue.end(),
                [&](int a, int b) {
                    const task & left = tasks[(size_t) a];
                    const task & right = tasks[(size_t) b];
                    return std::tie(left.region, left.begin) <
                           std::tie(right.region, right.begin);
                });
            const int id = *chosen;
            phone_prepare_queue.erase(chosen);
            auto & t = tasks[(size_t) id];
            t.preparing = true;
            phone_prepare_busy = true;
            ++phone_slots_in_use;
            phone_prepare_busy_ms += t.prepare_duration;
            events.push({
                now + t.prepare_duration, id, event_kind::PHONE_PREPARE
            });
            scheduled = true;
        }


        // Find the earliest task/weight/local-link completion OR a phone
        // transport completion. A duplex edge is not pinned to a deadline:
        // each active link advances in solo-ms units at 1/slowdown, with
        // slowdown recomputed on every change of active directions.
        const bool c2p_active = active_duplex_edges[1] >= 0;
        const bool p2c_active = active_duplex_edges[2] >= 0;
        double c2p_slowdown = 1.0;
        double p2c_slowdown = 1.0;
        if (c2p_active && p2c_active) {
            const auto & c2p = edges[(size_t) active_duplex_edges[1]];
            const auto & p2c = edges[(size_t) active_duplex_edges[2]];
            if (!m.duplex_slowdown(
                    c2p.payload_bytes, p2c.payload_bytes,
                    c2p_slowdown, p2c_slowdown) ||
                    !std::isfinite(c2p_slowdown) ||
                    !std::isfinite(p2c_slowdown) ||
                    c2p_slowdown <= 0.0 || p2c_slowdown <= 0.0) {
                return reject("DUPLEX_PROFILE_INVALID");
            }
            // A slowdown below 1 in the small-packet measurements is
            // measurement jitter, not reliable network acceleration.
            c2p_slowdown = std::max(1.0, c2p_slowdown);
            p2c_slowdown = std::max(1.0, p2c_slowdown);
        }

        double next_at = events.empty() ?
            std::numeric_limits<double>::infinity() : events.top().at;
        if (c2p_active) {
            next_at = std::min(
                next_at, now + duplex_remaining_ms[1] * c2p_slowdown);
        }
        if (p2c_active) {
            next_at = std::min(
                next_at, now + duplex_remaining_ms[2] * p2c_slowdown);
        }
        if (!std::isfinite(next_at) || next_at < now - 1e-8) {
            return reject(scheduled ? "INTERNAL_EVENT_ERROR" :
                                      "SLOT_OR_KV_DEADLOCK");
        }
        const double elapsed_ms = std::max(0.0, next_at - now);
        if (dual) {
            const bool gpu = device_busy[(int) device::GPU];
            if (device_busy[(int) device::PHONE]) {
                if (last_phone < 0) { c.dual.fill = now; }
                last_phone = next_at;
                if (gpu) { c.dual.gpu_phone += elapsed_ms; }
            }
            if (gpu && weight_busy) { c.dual.gpu_weight += elapsed_ms; }
        }
        if (c2p_active) {
            duplex_remaining_ms[1] = std::max(
                0.0, duplex_remaining_ms[1] -
                    elapsed_ms / c2p_slowdown);
        }
        if (p2c_active) {
            duplex_remaining_ms[2] = std::max(
                0.0, duplex_remaining_ms[2] -
                    elapsed_ms / p2c_slowdown);
        }
        if (c2p_active && p2c_active) {
            duplex_overlap_ms += elapsed_ms;
        }
        now = next_at;

        // Process every completion at this timestamp before claiming more work.
        while (!events.empty() && events.top().at <= now + 1e-9) {
            const event current = events.top();
            events.pop();

            if (current.kind == event_kind::EDGE) {
                if (!complete_edge(current.id)) {
                    return reject("EDGE_COUNT_UNDERFLOW");
                }
                continue;
            }

            if (current.kind == event_kind::PHONE_PREPARE) {
                auto & t = tasks[(size_t) current.id];
                if (!t.preparing || !phone_prepare_busy ||
                        !is_auto_phone(t)) {
                    return reject("PHONE_PREPARE_EVENT_INVALID");
                }
                t.preparing = false;
                t.prepared = true;
                phone_prepare_busy = false;
                ready_queues[(size_t) device::PHONE].push_back(current.id);
                continue;
            }

            if (current.kind == event_kind::WEIGHT) {
                const int r = current.id;
                if (r < 0 || r >= (int) regions.size() ||
                        regions[(size_t) r].device != device::GPU) {
                    return reject("WEIGHT_EVENT_INVALID");
                }
                gpu_weight_ready[(size_t) r] = true;
                gpu_weight_ready_ms[(size_t) r] = now;
                weight_busy = false;
                continue;
            }

            auto & t = tasks[(size_t) current.id];
            if (t.done) {
                return reject("DUPLICATE_TASK_DONE");
            }
            t.done = true;
            if (is_auto_phone(t)) {
                if (phone_slots_in_use <= 0) {
                    return reject("PHONE_SLOT_COUNT_UNDERFLOW");
                }
                --phone_slots_in_use;
            }
            bool keep_phone_worker_for_get = false;
            for (int edge_id : outgoing_edges[(size_t) current.id]) {
                const int lane = edges[(size_t) edge_id].lane;
                keep_phone_worker_for_get |=
                    edges[(size_t) edge_id].release_phone_worker_on_complete;
                if (m.phone_full_return_stream) {
                    ready_links_fifo[(size_t) lane].push_back(edge_id);
                } else {
                    ready_links[(size_t) lane].push(edge_id);
                }
            }
            for (int resource = 0; resource < 3; ++resource) {
                if ((t.resource_mask &
                        (1u << (unsigned) resource)) != 0 &&
                        !(resource == (int) device::PHONE &&
                          keep_phone_worker_for_get)) {
                    device_busy[(size_t) resource] = false;
                }
            }
            if (m.pc_compute_gate &&
                    (t.resource_mask &
                     ((1u << (unsigned) device::CPU) |
                      (1u << (unsigned) device::GPU))) != 0) {
                pc_compute_gate_busy = false;
            }
            ++completed;

            if (t.next < 0) {
                region_done[(size_t) t.region] = true;
                if (m.gpu_weight_streaming &&
                        regions[(size_t) t.region].device == device::GPU) {
                    const int rank = gpu_rank[(size_t) t.region];
                    if (rank < 0) {
                        return reject("GPU_RANK_MISSING");
                    }
                    const auto next_rank =
                        llama_region_ring_gpu_weight_next_rank(
                            (size_t) rank, gpu_regions.size());
                    if (next_rank.has_value()) {
                        const int next_region =
                            gpu_regions[*next_rank];
                        if (!gpu_weight_enqueued[
                                (size_t) next_region]) {
                            gpu_weight_enqueued[
                                (size_t) next_region] = true;
                            gpu_weight_release_ms[
                                (size_t) next_region] = now;
                            weight_queue.push_back(next_region);
                        }
                    }
                }
            }

            // Bounded-slot accounting remains only for regression tests.
            // Production Region Ring uses slot_pool=0 and full per-boundary
            // activation storage, so producer completion never consumes a
            // finite output credit.
            if (m.slot_pool > 0) {
                for (const auto & e : edges) {
                    if (e.consumer != current.id &&
                            std::find(e.extra_consumers.begin(),
                                      e.extra_consumers.end(),
                                      current.id) == e.extra_consumers.end()) {
                        continue;
                    }
                    auto & producer = tasks[(size_t) e.producer];
                    if (--producer.remaining_outputs < 0) {
                        return reject("CONSUMER_COUNT_UNDERFLOW");
                    }
                    if (producer.remaining_outputs == 0) {
                        const int r = producer.region;
                        if (r + 1 >= (int) regions.size() ||
                            --live_slots[(size_t) r] < 0) {
                            return reject("SLOT_RELEASE_UNDERFLOW");
                        }
                    }
                }
            }

            offer(t.next);
        }

        // Complete one/both dynamic phone links at their projected finish.
        // When one finishes first, the other's remaining work automatically
        // uses solo speed on the following iteration.
        if (m.duplex_phone_contention) {
            for (int lane = 1; lane <= 2; ++lane) {
                const int edge_id = active_duplex_edges[(size_t) lane];
                if (edge_id < 0 ||
                        duplex_remaining_ms[(size_t) lane] > 1e-7) {
                    continue;
                }
                active_duplex_edges[(size_t) lane] = -1;
                duplex_remaining_ms[(size_t) lane] = 0.0;
                if (!complete_edge(edge_id)) {
                    return reject("DUPLEX_EDGE_COUNT_UNDERFLOW");
                }
            }
        }
    }

    if (m.phone_autonomous_prepare_overlap &&
            (phone_prepare_busy || phone_slots_in_use != 0 ||
             !phone_prepare_queue.empty())) {
        return reject("PHONE_PREPARE_NOT_DRAINED");
    }
    if (m.slot_pool > 0 &&
            std::any_of(live_slots.begin(), live_slots.end(),
                [](int x) { return x != 0; })) {
        return reject("LIVE_SLOTS_NOT_DRAINED");
    }
    if (m.pc_compute_gate &&
        busy_ms[(int) device::CPU] + busy_ms[(int) device::GPU] >
            now + std::max(1e-6, 1e-9 * now)) {
        return reject("PC_GATE_OVERCOMMITTED");
    }

    // Registration ran BEFORE workers; Head executes AFTER all P2C frames.
    // Keep both outside Phone compute/CPU Lane demand. In particular, their
    // fixed setup cost cannot artificially occupy the per-Chunk Phone lane.
    c.phone_auto_head_ms = m.phone_autonomous_final ?
        m.phone_auto_final_head_ms : 0.0;
    if (dual && last_phone >= 0) { c.dual.drain = now - last_phone; }
    c.wall_ms = now + c.phone_auto_setup_ms + c.phone_auto_head_ms;
    c.pc_gate_busy_ms = m.pc_compute_gate ?
        busy_ms[(int) device::CPU] + busy_ms[(int) device::GPU] : 0.0;
    c.pc_compute_bound_ms = m.pc_compute_gate ?
        busy_ms[(int) device::CPU] + busy_ms[(int) device::GPU] :
        std::max(busy_ms[(int) device::CPU],
                 busy_ms[(int) device::GPU]);
    c.busy_ms = busy_ms;
    c.transfer_busy_ms = transfer_busy_ms;
    c.duplex_overlap_ms = duplex_overlap_ms;
    c.prepare_busy_ms = prepare_busy_ms;
    c.phone_prepare_busy_ms = phone_prepare_busy_ms;
    c.weight_prepare_busy_ms = weight_prepare_busy_ms;
    c.weight_h2d_busy_ms = weight_h2d_busy_ms;
    c.weight_h2d_startup_ms = weight_h2d_startup_ms;
    c.weight_h2d_exposed_ms = weight_h2d_startup_ms;
    c.weight_h2d_hidden_ms = 0.0;
    if (m.gpu_weight_streaming) {
        const size_t initial =
            llama_region_ring_gpu_initial_bank_count(gpu_regions.size());
        for (size_t rank = initial;
                rank < gpu_regions.size(); ++rank) {
            const int r = gpu_regions[rank];
            const double start =
                gpu_weight_start_ms[(size_t) r];
            const double done =
                gpu_weight_ready_ms[(size_t) r];
            const double natural =
                gpu_natural_ready_ms[(size_t) r];
            const double duration =
                gpu_weight_load_ms[(size_t) r];
            if (start < 0.0 || done < 0.0 ||
                    natural < 0.0 || duration < 0.0) {
                return reject("WEIGHT_TIMELINE_INCOMPLETE");
            }

            // Actual transfer overlap, bounded by the transfer duration.
            c.weight_h2d_hidden_ms += std::min(
                duration,
                std::max(0.0, natural - start));

            // GPU stall due to weight availability. This may include queueing
            // behind an earlier Bank upload on the single H2D lane.
            c.weight_h2d_exposed_ms +=
                std::max(0.0, done - natural);
        }
    }
    for (size_t i = 0; i < c.service_ms_per_token.size(); ++i) {
        c.service_ms_per_token[i] =
            busy_ms[i] / std::max(1, m.tokens);
    }
    c.pc_local_link_ms_per_token =
        transfer_busy_ms[0] / std::max(1, m.tokens);
    c.phone_link_ms_per_token =
        (transfer_busy_ms[1] + transfer_busy_ms[2]) /
        std::max(1, m.tokens);
    c.tasks = n_tasks;
    c.edges = (int) edges.size();
    c.max_live_slots = max_live;
    return true;
}


struct boundary_anchor {
    int layer = -1;
    llama_region_ring_stage_kind first =
        llama_region_ring_stage_kind::C2P;
    int left_begin = -1;
    int left_end = -1;
    int right_begin = -1;
    int right_end = -1;
};

struct boundary_choice {
    std::vector<llama_region_ring_region> regions;
    candidate estimate;
    std::vector<int> widths;
    int tensor_layers = 0;
};

struct boundary_result {
    bool valid = false;
    bool baseline_valid = false;
    boundary_choice baseline;
    boundary_choice selected;
    std::vector<boundary_choice> top;
    size_t boundaries = 0;
    size_t enumerated = 0;
    size_t scored = 0;
    size_t rejected_shape = 0;
    size_t rejected_memory = 0;
    size_t rejected_profile = 0;
};

inline std::vector<boundary_anchor> boundary_anchors(
        const std::vector<llama_region_ring_region> & baseline) {
    std::vector<boundary_anchor> result;
    for (size_t i = 0; i + 1 < baseline.size(); ++i) {
        const auto & left = baseline[i];
        const auto & right = baseline[i + 1];
        if (llama_region_ring_stage_is_directional(left.kind) ||
                llama_region_ring_stage_is_directional(right.kind)) {
            return {};
        }

        llama_region_ring_stage_kind first;
        if (left.kind == llama_region_ring_stage_kind::CPU &&
                right.kind == llama_region_ring_stage_kind::PHONE) {
            first = llama_region_ring_stage_kind::C2P;
        } else if (left.kind == llama_region_ring_stage_kind::PHONE &&
                right.kind == llama_region_ring_stage_kind::GPU) {
            first = llama_region_ring_stage_kind::P2C;
        } else {
            continue;
        }

        result.push_back({
            left.layer_end,
            first,
            left.layer_begin,
            left.layer_end,
            right.layer_begin,
            right.layer_end,
        });
    }
    return result;
}

inline std::vector<int> boundary_legal_widths(
        const boundary_anchor & b) {
    std::vector<int> widths {0}; // NO_TENSOR is always a candidate.
    const int left_layers = b.left_end - b.left_begin;
    const int right_layers = b.right_end - b.right_begin;
    for (int k = 0;
            left_layers - (k + 1) >= 1 &&
            right_layers - k >= 1;
            ++k) {
        widths.push_back(1 + 2 * k);
    }
    return widths;
}

inline bool build_boundary_regions(
        const std::vector<llama_region_ring_region> & baseline,
        const std::vector<boundary_anchor> & anchors,
        const std::vector<int> & widths,
        int n_layer,
        std::vector<llama_region_ring_region> & regions) {
    regions.clear();
    if (n_layer <= 0 || baseline.empty() ||
            anchors.size() != widths.size()) {
        return false;
    }

    std::vector<llama_region_ring_stage_kind> kinds(
        (size_t) n_layer, llama_region_ring_stage_kind::CPU);
    std::vector<uint8_t> overwritten((size_t) n_layer, 0);

    int next = 0;
    for (const auto & r : baseline) {
        if (llama_region_ring_stage_is_directional(r.kind) ||
                r.layer_begin != next ||
                r.layer_end <= r.layer_begin ||
                r.layer_end > n_layer) {
            return false;
        }
        for (int il = r.layer_begin; il < r.layer_end; ++il) {
            kinds[(size_t) il] = r.kind;
        }
        next = r.layer_end;
    }
    if (next != n_layer) {
        return false;
    }

    for (size_t bi = 0; bi < anchors.size(); ++bi) {
        const int width = widths[bi];
        if (width == 0) {
            continue;
        }
        if (width < 0 || (width & 1) == 0) {
            return false;
        }
        const int k = (width - 1) / 2;
        const auto & b = anchors[bi];
        const int begin = b.layer - (k + 1);
        const int end = b.layer + k;
        if (begin < b.left_begin || end > b.right_end ||
                begin < 0 || end > n_layer ||
                end - begin != width) {
            return false;
        }

        auto kind = b.first;
        for (int il = begin; il < end; ++il) {
            if (overwritten[(size_t) il] != 0) {
                return false;
            }
            overwritten[(size_t) il] = 1;
            kinds[(size_t) il] = kind;
            kind = kind == llama_region_ring_stage_kind::C2P ?
                llama_region_ring_stage_kind::P2C :
                llama_region_ring_stage_kind::C2P;
        }
    }

    int begin = 0;
    while (begin < n_layer) {
        const auto kind = kinds[(size_t) begin];
        int end = begin + 1;
        // Directional layers intentionally remain one layer each; Full
        // regions may be compressed back into one contiguous stage.
        if (!llama_region_ring_stage_is_directional(kind)) {
            while (end < n_layer &&
                    kinds[(size_t) end] == kind) {
                ++end;
            }
        }
        regions.emplace_back(kind, begin, end);
        begin = end;
    }

    return llama_region_ring_directional_topology_compatible(
        regions, n_layer);
}

inline int boundary_tensor_layers(const std::vector<int> & widths) {
    int total = 0;
    for (int width : widths) {
        total += std::max(0, width);
    }
    return total;
}

inline boundary_result refine_optional_boundaries(
        const model & m,
        const std::vector<llama_region_ring_region> & baseline_regions,
        const candidate & baseline_candidate,
        double improve_epsilon_ms = 0.05) {
    boundary_result result;
    const auto anchors = boundary_anchors(baseline_regions);
    result.boundaries = anchors.size();

    auto score = [&](const std::vector<int> & widths,
                     boundary_choice & choice) -> bool {
        ++result.enumerated;
        choice = {};
        choice.widths = widths;
        choice.tensor_layers = boundary_tensor_layers(widths);
        if (!build_boundary_regions(
                baseline_regions, anchors, widths, m.layers,
                choice.regions)) {
            ++result.rejected_shape;
            return false;
        }
        if (m.region_memory_feasible &&
                !m.region_memory_feasible(choice.regions)) {
            ++result.rejected_memory;
            return false;
        }
        choice.estimate = baseline_candidate;
        std::string reason;
        if (!simulate(m, choice.regions, choice.estimate, &reason)) {
            ++result.rejected_profile;
            return false;
        }
        ++result.scored;
        return true;
    };

    std::vector<int> current_widths(anchors.size(), 0);
    if (!score(current_widths, result.baseline)) {
        return result;
    }
    result.baseline_valid = true;
    result.selected = result.baseline;

    std::vector<boundary_choice> seen;
    seen.push_back(result.baseline);
    auto record = [&](const boundary_choice & choice) {
        const std::string layout =
            llama_region_ring_layout_string(choice.regions);
        const auto it = std::find_if(
            seen.begin(), seen.end(),
            [&](const boundary_choice & x) {
                return llama_region_ring_layout_string(x.regions) ==
                    layout;
            });
        if (it == seen.end()) {
            seen.push_back(choice);
        }
    };

    // Coordinate search keeps this second-stage planner deliberately local.
    // Each update must improve the already selected Cycle plan, and a second
    // pass captures interactions between neighboring entry/exit boundaries.
    for (int pass = 0; pass < 2; ++pass) {
        bool changed = false;
        for (size_t bi = 0; bi < anchors.size(); ++bi) {
            boundary_choice local_best = result.selected;
            std::vector<int> local_widths = current_widths;

            for (int width : boundary_legal_widths(anchors[bi])) {
                if (width == current_widths[bi]) {
                    continue;
                }
                auto probe_widths = current_widths;
                probe_widths[bi] = width;
                boundary_choice probe;
                if (!score(probe_widths, probe)) {
                    continue;
                }
                record(probe);

                const bool faster =
                    probe.estimate.wall_ms <
                        local_best.estimate.wall_ms -
                        improve_epsilon_ms;
                const bool tie_fewer_tensor =
                    std::fabs(
                        probe.estimate.wall_ms -
                        local_best.estimate.wall_ms) <=
                        improve_epsilon_ms &&
                    probe.tensor_layers <
                        local_best.tensor_layers;
                if (faster || tie_fewer_tensor) {
                    local_best = probe;
                    local_widths = probe_widths;
                }
            }

            if (local_widths != current_widths) {
                current_widths = local_widths;
                result.selected = local_best;
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }

    std::sort(
        seen.begin(), seen.end(),
        [](const boundary_choice & a, const boundary_choice & b) {
            if (std::fabs(
                    a.estimate.wall_ms -
                    b.estimate.wall_ms) > 1e-9) {
                return a.estimate.wall_ms < b.estimate.wall_ms;
            }
            return a.tensor_layers < b.tensor_layers;
        });
    if (seen.size() > 10) {
        seen.resize(10);
    }
    result.top = std::move(seen);
    result.valid = result.baseline_valid;
    return result;
}

inline double relative_ring_mismatch(double lhs, double rhs) {
    const double denom = std::max(lhs, rhs);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        return std::numeric_limits<double>::infinity();
    }
    return std::abs(lhs - rhs) / denom;
}

// Minimax load imbalance of the first N cycles. The accumulated service
// vector contains real per-Chunk CPU/GPU/Phone profiled times divided by XC,
// XG/XP, including the Phone RPC graph cost. Link times are per-token
// G->C, C->P, P->G measurements. Multiplication by N preserves the existing
// cyclic E1 equation for the first cycle. The exact final boundary count,
// KV dependencies, PREPARE and H2D belong to the full Prompt simulator.
inline double prefix_cycle_max_error(
        const std::array<double, 3> & work,
        const std::array<double, 3> & links,
        int n_cycles) {
    if (n_cycles <= 0) {
        return std::numeric_limits<double>::infinity();
    }
    const double scale = (double) n_cycles;
    const double A = work[(size_t) device::CPU];
    const double B = work[(size_t) device::GPU];
    const double D = work[(size_t) device::PHONE];
    const double e1 = relative_ring_mismatch(
        B, D + scale * links[0]); // P -> G
    const double e2 = relative_ring_mismatch(
        A, B + scale * links[1]); // G -> C
    const double e3 = relative_ring_mismatch(
        D, A + scale * links[2]); // C -> P
    return std::max({e1, e2, e3});
}

// A single Cycle need not be balanced when it compensates earlier work.
// Accumulated E dominates; the weight on the current Cycle's own E fades
// towards zero in the terminal Cycle. Width variance is already limited by
// the legal geometry spread, so it receives only a light soft penalty.
inline double prefix_balanced_rank(
        const std::array<double, 3> & cycle_load,
        const std::array<double, 3> & cumulative_load,
        const std::array<double, 3> & links,
        int completed, int total_cycles, double width_variance) {
    if (completed < 1 || total_cycles < 2 ||
            completed > total_cycles || !std::isfinite(width_variance) ||
            width_variance < 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    const double cumulative_e =
        prefix_cycle_max_error(cumulative_load, links, completed);
    const double stage_e = prefix_cycle_max_error(cycle_load, links, 1);
    const double stage_weight =
        0.20 * (double) (total_cycles - completed) / (total_cycles - 1);
    return cumulative_e + stage_weight * stage_e +
        0.05 * width_variance / completed;
}

// Evaluate the same local ring equations for a concrete runtime layout whose
// three cycles need not have identical C/G widths (the fixed baseline ends in
// G3,C8,P5 rather than G4,C7,P5). A/B/D are the mean per-cycle station
// service rates; aggregate service demand is kept separately.
// Every cross-device wire packet has one producer-GET or consumer-SET
// granularity, independent of the number of token interval intersections.
// Arena Stream additionally releases the Phone worker while bytes are in
// flight; legacy GET holds that worker. The DAG simulator handles timing.
inline bool region_ring_handoff_ms_per_token(
        const model & m, device source, device target,
        int source_chunk, int target_chunk, double & per_token_ms) {
    per_token_ms = 0.0;
    if (m.tokens <= 0 || m.hidden <= 0 ||
        source_chunk <= 0 || target_chunk <= 0 ||
        !m.transfer_ms) {
        return false;
    }
    double total_ms = 0.0;
    const bool one_per_source =
        (source == device::PHONE && target != device::PHONE) ||
        (source == device::GPU && target == device::CPU);
    const bool one_per_destination =
        (source != target && target == device::PHONE) ||
        (source == device::CPU && target == device::GPU);
    if (one_per_source || one_per_destination) {
        const int x = one_per_source ? source_chunk : target_chunk;
        for (int begin = 0; begin < m.tokens; begin += x) {
            const int n = std::min(x, m.tokens - begin);
            double packet_ms = 0.0;
            if (!m.transfer_ms(
                    source, target,
                    (size_t) n * (size_t) m.hidden * sizeof(float),
                    packet_ms) ||
                    !std::isfinite(packet_ms) || packet_ms < 0.0) {
                return false;
            }
            total_ms += packet_ms;
        }
        per_token_ms = total_ms / m.tokens;
        return std::isfinite(per_token_ms) && per_token_ms >= 0.0;
    }

    int source_begin = 0;
    int target_begin = 0;
    while (source_begin < m.tokens && target_begin < m.tokens) {
        const int source_end =
            source_begin + std::min(source_chunk, m.tokens - source_begin);
        const int target_end =
            target_begin + std::min(target_chunk, m.tokens - target_begin);
        const int overlap =
            std::min(source_end, target_end) -
            std::max(source_begin, target_begin);
        if (overlap > 0) {
            double edge_ms = 0.0;
            const size_t bytes = (size_t) overlap *
                (size_t) m.hidden * sizeof(float);
            if (!m.transfer_ms(source, target, bytes, edge_ms) ||
                !std::isfinite(edge_ms) || edge_ms < 0.0) {
                return false;
            }
            total_ms += edge_ms;
        }
        if (source_end <= target_end) {
            source_begin = source_end;
        }
        if (target_end <= source_end) {
            target_begin = target_end;
        }
    }
    per_token_ms = total_ms / m.tokens;
    return std::isfinite(per_token_ms) && per_token_ms >= 0.0;
}

inline bool estimate_region_ring_balance(
        const model & m,
        const std::vector<llama_region_ring_region> & regions,
        candidate & c) {
    if (!m.compute_ms || !m.transfer_ms || m.hidden <= 0 ||
        regions.empty() || c.xc <= 0 || c.xg <= 0 || c.xp <= 0 ||
        (m.fixed_planner_chunk > 0 &&
         (c.xc != m.fixed_planner_chunk ||
          c.xg != m.fixed_planner_chunk ||
          c.xp != m.fixed_planner_chunk))) {
        return false;
    }

    const int kv = m.kv_start + m.tokens / 2;
    std::array<double, 3> stage_sum {};
    std::array<int, 3> stage_count {};
    for (size_t ri = 0; ri < regions.size(); ++ri) {
        const auto & region = regions[ri];
        const int d = (int) region.device;
        if (d < 0 || d >= 3) {
            return false;
        }
        const int x = chunk_for(c, region.device);
        const int layers = region.layer_end - region.layer_begin;
        double ms = 0.0;
        if (layers <= 0 ||
            !m.compute_ms(region.device, layers, x, kv, ms) ||
            !std::isfinite(ms) || ms < 0.0) {
            return false;
        }
        const bool embedded_directional =
            region.kind == llama_region_ring_stage_kind::PHONE &&
            ri > 0 && ri + 1 < regions.size() &&
            regions[ri - 1].kind ==
                llama_region_ring_stage_kind::C2P &&
            regions[ri + 1].kind ==
                llama_region_ring_stage_kind::P2C;
        double registration_ms = 0.0;
        if (!phone_registration_cost(
                m, region.kind, layers, x, embedded_directional,
                registration_ms)) {
            return false;
        }
        if (!(m.phone_autonomous_prebuild &&
              region.kind == llama_region_ring_stage_kind::PHONE &&
              ri > 0 && (ri + 1 < regions.size() ||
                         m.phone_autonomous_final))) {
            ms += registration_ms;
        }
        stage_sum[(size_t) d] += ms / x;
        ++stage_count[(size_t) d];
    }
    if (stage_count[1] <= 0 || stage_count[2] <= 0) {
        return false;
    }
    if (stage_count[0] < stage_count[2]) {
        // G->[C]->P: a skipped CPU stage creates a direct G->P edge.
        // The historical three-resource E formula would invent G->C and
        // C->P transfers, so use an active-resource workload proxy ONLY
        // for cheap screening. The complete event DAG decides ranking.
        std::array<double, 3> load = stage_sum;
        double p2g = 0.0;
        double pc2p = 0.0;
        for (size_t r = 0; r + 1 < regions.size(); ++r) {
            const device src = regions[r].device;
            const device dst = regions[r + 1].device;
            if (src == dst) { continue; }
            double link = 0.0;
            if (!region_ring_handoff_ms_per_token(
                    m, src, dst,
                    chunk_for(c, src), chunk_for(c, dst), link)) {
                return false;
            }
            load[(size_t) dst] += link;
            if (src == device::PHONE) { p2g += link; }
            if (dst == device::PHONE) { pc2p += link; }
        }
        double worst = 0.0;
        double total = 0.0;
        int pairs = 0;
        std::array<double, 3> errors {};
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 3; ++b) {
                if (stage_count[(size_t) a] == 0 ||
                        stage_count[(size_t) b] == 0) {
                    continue;
                }
                const double e = relative_ring_mismatch(
                    load[(size_t) a], load[(size_t) b]);
                if (!std::isfinite(e)) { return false; }
                errors[(size_t) pairs++] = e;
                worst = std::max(worst, e);
                total += e;
            }
        }
        c.ring_stage_ms_per_token = stage_sum;
        c.ring_p2c_ms_per_token = p2g;
        c.ring_c2p_ms_per_token = pc2p;
        c.ring_error = errors;
        c.ring_error_max = worst;
        c.ring_error_mean = pairs > 0 ? total / pairs : 0.0;
        c.balance = worst;
        if (!gpu_weight_h2d_total(m, regions, c.weight_h2d_busy_ms)) {
            return false;
        }
        c.coarse_ms = m.tokens *
            std::max({load[0], load[1], load[2]}) +
            c.weight_h2d_busy_ms;
        return std::isfinite(c.coarse_ms);
    }

    const double A = stage_sum[0] / stage_count[0];
    const double B = stage_sum[1] / stage_count[1];
    const double D = stage_sum[2] / stage_count[2];

    double TP2G = 0.0;
    double TC2P = 0.0;
    double TG2C = 0.0;
    // E uses the same interval-overlap transfers as the full DAG simulator.
    // Non-multiple XC/XG/XP can create several boundary edges per Chunk.
    if (!region_ring_handoff_ms_per_token(
            m, device::PHONE, device::GPU, c.xp, c.xg, TP2G) ||
        !region_ring_handoff_ms_per_token(
            m, device::CPU, device::PHONE, c.xc, c.xp, TC2P) ||
        !region_ring_handoff_ms_per_token(
            m, device::GPU, device::CPU, c.xg, c.xc, TG2C)) {
        return false;
    }

    const double e1 = relative_ring_mismatch(B, D + TP2G);
    const double e2 = relative_ring_mismatch(A, B + TG2C);
    const double e3 = relative_ring_mismatch(D, A + TC2P);
    if (!std::isfinite(e1) || !std::isfinite(e2) ||
        !std::isfinite(e3)) {
        return false;
    }

    c.ring_stage_ms_per_token = {A, B, D};
    c.ring_p2c_ms_per_token = TP2G;
    c.ring_c2p_ms_per_token = TC2P;
    c.ring_error = {e1, e2, e3};
    c.ring_error_max = std::max({e1, e2, e3});
    c.ring_error_mean = (e1 + e2 + e3) / 3.0;
    c.balance = c.ring_error_max;
    if (!gpu_weight_h2d_total(m, regions, c.weight_h2d_busy_ms)) {
        return false;
    }
    return true;
}

inline bool estimate_balance(const model & m, candidate & c) {
    if (!m.compute_ms || !m.transfer_ms || m.hidden <= 0 ||
        c.c <= 0 || c.g <= 0 || c.p <= 0 ||
        c.xc <= 0 || c.xg <= 0 || c.xp <= 0) {
        return false;
    }

    const int kv = m.kv_start + m.tokens / 2;
    double tc = 0.0, tg = 0.0, tp = 0.0;
    if (!m.compute_ms(device::CPU, c.c, c.xc, kv, tc) ||
        !m.compute_ms(device::GPU, c.g, c.xg, kv, tg) ||
        !m.compute_ms(device::PHONE, c.p, c.xp, kv, tp)) {
        return false;
    }
    double registration_ms = 0.0;
    if (!phone_registration_cost(
            m, llama_region_ring_stage_kind::PHONE,
            c.p, c.xp, false, registration_ms)) {
        return false;
    }
    if (!m.phone_autonomous_prebuild) {
        tp += registration_ms;
    }

    // Same E equations as before; the link terms now account for the
    // producer/consumer interval intersections, including non-multiple X.
    double TP2G = 0.0;
    double TC2P = 0.0;
    double TLOCAL = 0.0;
    if (!region_ring_handoff_ms_per_token(
            m, device::PHONE, device::GPU, c.xp, c.xg, TP2G) ||
        !region_ring_handoff_ms_per_token(
            m, device::CPU, device::PHONE, c.xc, c.xp, TC2P) ||
        !region_ring_handoff_ms_per_token(
            m, device::GPU, device::CPU, c.xg, c.xc, TLOCAL)) {
        return false;
    }

    const double A = tc / c.xc;
    const double B = tg / c.xg;
    const double D = tp / c.xp;
    if (!(A > 0.0) || !(B > 0.0) || !(D > 0.0) ||
        TP2G < 0.0 || TC2P < 0.0 || TLOCAL < 0.0 ||
        !std::isfinite(A) || !std::isfinite(B) || !std::isfinite(D) ||
        !std::isfinite(TP2G) || !std::isfinite(TC2P) ||
        !std::isfinite(TLOCAL)) {
        return false;
    }

    const double e1 = relative_ring_mismatch(B, D + TP2G);
    const double e2 = relative_ring_mismatch(A, B + TLOCAL);
    const double e3 = relative_ring_mismatch(D, A + TC2P);
    if (!std::isfinite(e1) || !std::isfinite(e2) ||
        !std::isfinite(e3)) {
        return false;
    }

    c.ring_stage_ms_per_token = {A, B, D};
    c.ring_p2c_ms_per_token = TP2G;
    c.ring_c2p_ms_per_token = TC2P;
    c.ring_error = {e1, e2, e3};
    c.ring_error_max = std::max({e1, e2, e3});
    c.ring_error_mean = (e1 + e2 + e3) / 3.0;
    // Keep the existing field as the public coarse-balance key.
    c.balance = c.ring_error_max;

    const double cpu_layer_per_token = A / std::max(c.c, 1);
    const double gpu_layer_per_token = B / std::max(c.g, 1);
    const double cpu_total =
        c.cycles * A + c.tail_c * cpu_layer_per_token;
    const double gpu_total =
        c.cycles * B + c.tail_g * gpu_layer_per_token;
    const double phone_total = c.cycles * D;

    const bool has_tail = c.tail_c + c.tail_g > 0;
    const int phone_to_pc_edges =
        std::max(0, c.cycles - 1) + (has_tail ? 1 : 0);
    const int pc_to_phone_edges = c.cycles;
    const int pc_local_edges =
        c.cycles + (c.tail_c > 0 && c.tail_g > 0 ? 1 : 0);
    const double phone_link_total =
        pc_to_phone_edges * TC2P + phone_to_pc_edges * TP2G;
    const double local_link_total = pc_local_edges * TLOCAL;

    c.service_ms_per_token = {cpu_total, gpu_total, phone_total};
    c.phone_link_ms_per_token = phone_link_total;
    c.pc_local_link_ms_per_token = local_link_total;

    std::vector<llama_region_ring_region> coarse_regions;
    if (!make_regions(c, m.layers, coarse_regions) ||
            !gpu_weight_h2d_total(
                m, coarse_regions, c.weight_h2d_busy_ms)) {
        return false;
    }

    if (m.pc_compute_gate) {
        // Historical compatibility path only. The current runtime does not
        // serialize CPU and CUDA compute, but retain a meaningful lower bound
        // for gated-regression tests.
        const double pc_total = cpu_total + gpu_total;
        c.coarse_ms = std::max(
            m.tokens *
                std::max({pc_total, phone_total,
                          phone_link_total, local_link_total}),
            c.weight_h2d_busy_ms);
    } else {
        // Coarse time is only a throughput lower bound. Candidate ordering for
        // large searches is driven first by the user's minimax ring mismatch
        // E=max(e1,e2,e3); exact FIFO simulation remains the final objective.
        c.coarse_ms = std::max(
            m.tokens *
                std::max({cpu_total, gpu_total, phone_total,
                          phone_link_total, local_link_total}),
            c.weight_h2d_busy_ms);
    }

    return std::isfinite(c.coarse_ms) &&
           std::isfinite(c.balance);
}

// Each selected first-Cycle seed is preserved for one-shot experiment
// diagnostics; only its best completed/simulated continuation is retained.
struct first_cycle_seed_record {
    size_t selection_rank = 0;
    std::string selection_reason;
    int cycles = 0;
    int g = 0;
    int c = 0;
    int p = 0;
    int width = 0;
    int xc = 0;
    int xg = 0;
    int xp = 0;
    double first_e = std::numeric_limits<double>::infinity();
    double first_absolute_proxy_ms = std::numeric_limits<double>::infinity();
    double first_joint_score = std::numeric_limits<double>::infinity();
    std::array<double, 3> first_service_mspt {};
    std::array<double, 3> first_handoff_mspt {};
    long double gpu_bank0_min_bytes = 0.0L;
    long double gpu_bank1_min_bytes = 0.0L;
    long double gpu_single_bank_capacity_bytes = 0.0L; // Bank A, after B reserve
    long double gpu_bank1_capacity_bytes = 0.0L;
    long double gpu_kv_min_bytes = 0.0L;
    long double gpu_peak_min_bytes = 0.0L;
    // Best achievable full-GPU-only footprint over legal later widths,
    // taking a one-layer GPU Region in each subsequent Cycle.
    long double gpu_full_possible_min_bytes = 0.0L;
    long double gpu_budget_bytes = 0.0L;
    size_t gpu_prefix_pruned = 0;
    size_t memory_prebeam_rejected = 0;
    size_t completed = 0;
    size_t duplicates = 0;
    size_t rejected_memory = 0;
    size_t rejected_profile = 0;
    size_t rejected_dag = 0;
    size_t simulated = 0;
    std::string best_layout;
    double best_predicted_ms = std::numeric_limits<double>::infinity();
    double best_final_e = std::numeric_limits<double>::infinity();
    double best_prefix_e = std::numeric_limits<double>::infinity();
    long double best_bank0_peak_bytes = 0.0L;
    long double best_bank1_peak_bytes = 0.0L;
    long double best_gpu_kv_bytes = 0.0L;
    long double best_gpu_total_bytes = 0.0L;
};

struct result {
    bool valid = false;
    candidate selected;
    candidate baseline;
    bool baseline_valid = false;
    size_t enumerated = 0;
    size_t profiled = 0;
    size_t simulated = 0;
    size_t rejected_memory = 0;
    size_t rejected_profile = 0;
    size_t rejected_deadlock = 0;
    size_t shortlisted = 0;
    size_t e_window_shortlisted = 0;
    size_t nonuniform_profiled = 0;
    size_t nonuniform_simulated = 0;
    size_t cpu_optional_enumerated = 0;
    size_t cpu_optional_profiled = 0;
    size_t cpu_optional_simulated = 0;
    // Final CPU-region shrink pass; zero-CPU/G-P seeds remain independent.
    size_t cpu_shrink_anchors = 0;
    size_t cpu_shrink_generated = 0;
    size_t cpu_shrink_memory_rejected = 0;
    size_t cpu_shrink_profile_rejected = 0;
    size_t cpu_shrink_profiled = 0;
    size_t cpu_shrink_shortlisted = 0;
    size_t cpu_shrink_dag_rejected = 0;
    size_t cpu_shrink_simulated = 0;
    size_t cpu_shrink_improved = 0;
    double cpu_shrink_before_ms = std::numeric_limits<double>::infinity();
    double cpu_shrink_after_ms = std::numeric_limits<double>::infinity();
    size_t first_cycle_profiled = 0;
    // Geometry/XG pairs rejected before E anchors or bitsets are built.
    size_t first_cycle_gpu_pairs_pruned = 0;
    size_t first_cycle_gpu_shapes_pruned = 0;
    size_t first_cycle_single_bank_pruned = 0;
    size_t first_cycle_e_pool = 0;
    size_t first_cycle_selected = 0;
    std::vector<first_cycle_seed_record> first_cycle_seeds;
    size_t prefix_expanded = 0;
    size_t prefix_gpu_memory_pruned = 0;
    size_t prefix_micro_pruned = 0;
    size_t prefix_full_memory_pruned = 0;
    size_t prefix_completed = 0;
    // Additional read-only DAG simulation from complete-layout neighbors.
    size_t throughput_shortlisted = 0;
    size_t throughput_simulated = 0;
    size_t local_anchors = 0;
    size_t local_generated = 0;
    size_t local_memory_rejected = 0;
    size_t local_profile_rejected = 0;
    size_t local_profiled = 0;
    size_t local_shortlisted = 0;
    size_t local_simulated = 0;
    size_t local_improved = 0;
    double first_cycle_e_min = std::numeric_limits<double>::infinity();
    double coarse_e_min = std::numeric_limits<double>::infinity();
    double coarse_e_limit = std::numeric_limits<double>::infinity();
    double shortlist_e_limit = std::numeric_limits<double>::infinity();
    std::vector<candidate> top;
};

inline result search(
        const model & m,
        int max_simulations = 256,
        double e_margin = 0.08,
        int min_simulations = 32) {
    result out;
    if (m.layers < 6 || m.tokens <= 0 || max_simulations <= 0 ||
        min_simulations < 0 || !std::isfinite(e_margin) ||
        e_margin < 0.0) {
        return out;
    }

    const std::array<int,10> x_cpu {32,48,64,80,96,112,128,160,192,256};
    const std::array<int,10> x_gpu {32,48,64,80,96,112,128,160,192,256};
    const std::array<int,10> x_phone {32,48,64,80,96,112,128,160,192,256};
    std::vector<candidate> coarse;

    for (int n = 2; n <= 4; ++n) {
        const int max_region_width = m.layers / n;
        for (int p = 2; p <= std::min(8, max_region_width - 2); ++p) {
            for (int c = 1; c <= max_region_width - p - 1; ++c) {
                for (int g = 1; g <= max_region_width - p - c; ++g) {
                    const int tail = m.layers - n * (c + g + p);
                    if (tail < 0 || tail > m.max_tail) {
                        continue;
                    }
                    for (int tg = 0; tg <= tail; ++tg) {
                        const int tc = tail - tg;
                        if (tc > 0 && tg == 0) {
                            continue;
                        }
                        for (int xc : x_cpu) for (int xg : x_gpu) for (int xp : x_phone) {
                            candidate plan;
                            plan.cycles = n;
                            plan.c = c;
                            plan.g = g;
                            plan.p = p;
                            plan.tail_c = tc;
                            plan.tail_g = tg;
                            plan.xc = xc;
                            plan.xg = xg;
                            plan.xp = xp;
                            ++out.enumerated;
                            if (m.memory_feasible && !m.memory_feasible(plan)) {
                                ++out.rejected_memory;
                                continue;
                            }
                            if (!estimate_balance(m, plan)) {
                                ++out.rejected_profile;
                                continue;
                            }
                            ++out.profiled;
                            coarse.push_back(std::move(plan));
                        }
                    }
                }
            }
        }
    }

    if (coarse.empty()) {
        return out;
    }

    std::sort(coarse.begin(), coarse.end(),
        [](const candidate & a, const candidate & b) {
            if (std::abs(a.ring_error_max - b.ring_error_max) > 1e-12) {
                return a.ring_error_max < b.ring_error_max;
            }
            if (std::abs(a.coarse_ms - b.coarse_ms) > 1e-9) {
                return a.coarse_ms < b.coarse_ms;
            }
            return a.ring_error_mean < b.ring_error_mean;
        });

    out.coarse_e_min = coarse.front().ring_error_max;
    out.coarse_e_limit = std::min(1.0, out.coarse_e_min + e_margin);

    std::vector<candidate> shortlist;
    shortlist.reserve((size_t) max_simulations);
    const auto exact_key = [](const candidate & c) {
        return std::make_tuple(c.cycles, c.c, c.g, c.p,
                               c.tail_c, c.tail_g, c.xc, c.xg, c.xp);
    };
    const auto family_key = [](const candidate & c) {
        return std::make_tuple(c.cycles, c.c, c.g, c.p,
                               c.tail_c, c.tail_g);
    };

    std::vector<std::tuple<int,int,int,int,int,int>> families;
    for (const auto & plan : coarse) {
        if (plan.ring_error_max > out.coarse_e_limit + 1e-12) break;
        const auto family = family_key(plan);
        if (std::find(families.begin(), families.end(), family) != families.end()) continue;
        families.push_back(family);
        shortlist.push_back(plan);
        if ((int) shortlist.size() >= max_simulations / 2) break;
    }

    for (const auto & plan : coarse) {
        if ((int) shortlist.size() >= max_simulations) break;
        if (plan.ring_error_max > out.coarse_e_limit + 1e-12) break;
        if (std::any_of(shortlist.begin(), shortlist.end(),
                [&](const candidate & x) { return exact_key(x) == exact_key(plan); })) continue;
        shortlist.push_back(plan);
    }

    const int floor_count = std::min(max_simulations, std::max(0, min_simulations));
    if ((int) shortlist.size() < floor_count) {
        for (const auto & plan : coarse) {
            if ((int) shortlist.size() >= floor_count) break;
            if (std::any_of(shortlist.begin(), shortlist.end(),
                    [&](const candidate & x) { return exact_key(x) == exact_key(plan); })) continue;
            shortlist.push_back(plan);
        }
    }

    out.shortlisted = shortlist.size();
    for (auto plan : shortlist) {
        std::vector<llama_region_ring_region> regions;
        if (!make_regions(plan, m.layers, regions)) continue;
        std::string reason;
        if (!simulate(m, regions, plan, &reason)) {
            ++out.rejected_deadlock;
            continue;
        }
        ++out.simulated;
        out.top.push_back(std::move(plan));
    }

    std::sort(out.top.begin(), out.top.end(),
        [](const candidate & a, const candidate & b) {
            if (std::abs(a.wall_ms - b.wall_ms) > 0.05) return a.wall_ms < b.wall_ms;
            if (std::abs(a.ring_error_max - b.ring_error_max) > 1e-9) {
                return a.ring_error_max < b.ring_error_max;
            }
            return a.ring_error_mean < b.ring_error_mean;
        });
    if (!out.top.empty()) {
        out.selected = out.top.front();
        out.valid = true;
        if (out.top.size() > 10) out.top.resize(10);
    }
    return out;
}

// Shared fine-Chunk grid for Prefix seeding and local X adjustments.
static constexpr std::array<int, 10> first_cycle_chunk_candidates {
    32, 48, 64, 80, 96, 112, 128, 160, 192, 256
};

inline bool first_cycle_chunk_supported(int x) {
    return std::find(first_cycle_chunk_candidates.begin(),
                     first_cycle_chunk_candidates.end(), x) !=
           first_cycle_chunk_candidates.end();
}

// Subsequent Cycles are small corrections to the FIRST Cycle's G/C/P
// allocation, never an independent repartition. CPU=0 is supported:
// a skipped C contributes zero layers. The final PC GPU head/tail
// belongs outside these Phone-final Cycle checks.
static constexpr int k_runtime_later_device_delta_layers = 2;
static constexpr int k_runtime_later_width_delta_layers = 3;

inline bool runtime_cycle_micro_adjusted(
        const std::vector<llama_region_ring_region> & regions) {
    std::array<int, 3> first {0, 0, 0};
    int first_width = 0;
    int cycle = 0;
    int next_layer = 0;
    size_t i = 0;
    while (i < regions.size()) {
        if (regions[i].device != device::GPU ||
                regions[i].layer_begin != next_layer) {
            return false;
        }
        const auto & g_region = regions[i++];
        const int g = g_region.layer_end - g_region.layer_begin;
        int c = 0;
        int p = 0;
        next_layer = g_region.layer_end;
        if (i < regions.size() && regions[i].device == device::CPU) {
            if (regions[i].layer_begin != next_layer) { return false; }
            c = regions[i].layer_end - regions[i].layer_begin;
            next_layer = regions[i++].layer_end;
        }
        if (i >= regions.size() || regions[i].device != device::PHONE ||
                regions[i].layer_begin != next_layer) {
            return false;
        }
        p = regions[i].layer_end - regions[i].layer_begin;
        next_layer = regions[i++].layer_end;
        if (g <= 0 || c < 0 || p <= 0) { return false; }
        const int width = g + c + p;
        if (cycle == 0) {
            first = {c, g, p};
            first_width = width;
        } else if (std::abs(g - first[(size_t) device::GPU]) >
                       k_runtime_later_device_delta_layers ||
                   std::abs(c - first[(size_t) device::CPU]) >
                       k_runtime_later_device_delta_layers ||
                   std::abs(p - first[(size_t) device::PHONE]) >
                       k_runtime_later_device_delta_layers ||
                   std::abs(width - first_width) >
                       k_runtime_later_width_delta_layers) {
            return false;
        }
        ++cycle;
    }
    return cycle >= 1;
}

// First-stage zero-CPU search. Keep legacy Uniform/Prefix E optimizers
// unchanged: they assume three nonempty regions per cycle. Expand only
// complete layouts by removing CPU regions from promising incumbents, plus
// independent two-device G/P uniform seeds. Memory is checked BEFORE any
// expensive DAG simulation; there is no additional real inference.
inline void search_runtime_cpu_optional(
        const model & m, result & out,
        std::unordered_set<std::string> & scored) {
    // Independent G/P seeds must still run when the 3-device search
    // produces NO survivors (e.g. every C stage violates memory).
    if (!m.memory_feasible) { return; }
    constexpr size_t k_dag_cap = 96;
    constexpr int k_anchors_per_cycles = 6;
    struct option {
        candidate value;
        double proxy = 0.0;
        bool cpu_free = false;
    };
    std::vector<option> proposals;
    std::unordered_set<std::string> generated;
    auto consider = [&](candidate plan,
                        const std::vector<llama_region_ring_region> & regions) {
        if (regions.empty() ||
                !llama_region_ring_apply_topology_compatible(regions, m.layers) ||
                regions.back().device != device::PHONE ||
                !runtime_cycle_micro_adjusted(regions)) {
            return;
        }
        plan.concrete_regions = regions;
        plan.cpu_optional_seed = true;
        plan.prefix_cycles = 0;
        plan.local_refined = false;
        plan.throughput_seed = false;
        const std::string key = llama_region_ring_layout_string(regions) + "/" +
            std::to_string(plan.xc) + "/" + std::to_string(plan.xg) + "/" +
            std::to_string(plan.xp);
        if (scored.count(key) || !generated.insert(key).second) {
            return;
        }
        ++out.cpu_optional_enumerated;
        ++out.enumerated;
        if (!m.memory_feasible(plan) ||
                (m.region_memory_feasible &&
                 !m.region_memory_feasible(regions))) {
            ++out.rejected_memory;
            return;
        }
        if (!estimate_region_ring_balance(m, regions, plan)) {
            ++out.rejected_profile;
            return;
        }
        ++out.cpu_optional_profiled;
        ++out.profiled;
        const bool cpu_free = std::none_of(regions.begin(), regions.end(),
            [](const llama_region_ring_region & r) {
                return r.device == device::CPU;
            });
        const double proxy = plan.coarse_ms;
        proposals.push_back({std::move(plan), proxy, cpu_free});
    };

    std::vector<size_t> order(out.top.size());
    for (size_t i = 0; i < order.size(); ++i) { order[i] = i; }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return out.top[a].wall_ms < out.top[b].wall_ms;
    });
    std::array<int, k_runtime_max_cycles + 1> anchors_per_cycle {};
    for (size_t idx : order) {
        const auto & base = out.top[idx];
        if (base.cycles < k_runtime_min_cycles ||
                base.cycles > k_runtime_max_cycles ||
                anchors_per_cycle[(size_t) base.cycles] >= k_anchors_per_cycles) {
            continue;
        }
        std::vector<llama_region_ring_region> rs;
        if (!make_regions(base, m.layers, rs) ||
                rs.size() != (size_t) (3 * base.cycles)) {
            continue;
        }
        bool all_gcp = true;
        for (int k = 0; k < base.cycles; ++k) {
            all_gcp = all_gcp &&
                rs[(size_t) k * 3].device == device::GPU &&
                rs[(size_t) k * 3 + 1].device == device::CPU &&
                rs[(size_t) k * 3 + 2].device == device::PHONE;
        }
        if (!all_gcp) { continue; }
        ++anchors_per_cycle[(size_t) base.cycles];
        int combinations = 1;
        for (int k = 0; k < base.cycles; ++k) { combinations *= 3; }
        // Digit 0 keeps C; 1 merges C into G; 2 merges C into P.
        for (int code = 1; code < combinations; ++code) {
            std::vector<llama_region_ring_region> variant;
            int layer = 0;
            int digits = code;
            for (int k = 0; k < base.cycles; ++k) {
                const int at = 3 * k;
                int g = rs[(size_t) at].layer_end - rs[(size_t) at].layer_begin;
                int c = rs[(size_t) at + 1].layer_end - rs[(size_t) at + 1].layer_begin;
                int p = rs[(size_t) at + 2].layer_end - rs[(size_t) at + 2].layer_begin;
                const int choice = digits % 3;
                digits /= 3;
                if (choice == 1) { g += c; c = 0; }
                if (choice == 2) { p += c; c = 0; }
                variant.emplace_back(device::GPU, layer, layer + g);
                layer += g;
                if (c > 0) {
                    variant.emplace_back(device::CPU, layer, layer + c);
                    layer += c;
                }
                variant.emplace_back(device::PHONE, layer, layer + p);
                layer += p;
            }
            candidate plan;
            plan.cycles = base.cycles;
            plan.xc = base.xc;
            plan.xg = base.xg;
            plan.xp = base.xp;
            plan.g = variant[0].layer_end;
            plan.c = variant[1].device == device::CPU ?
                variant[1].layer_end - variant[1].layer_begin : 0;
            plan.p = variant[(size_t) (plan.c > 0 ? 2 : 1)].layer_end -
                variant[(size_t) (plan.c > 0 ? 2 : 1)].layer_begin;
            consider(std::move(plan), variant);
        }
    }

    // Independent CPU-free seeds ensure G/P can win even if all three-lane
    // E-optimal anchors are poor G/P starting points. Limit geometry/chunks;
    // the exact DAG evaluates only a bounded, diverse shortlist below.
    for (int cycles = k_runtime_min_cycles; cycles <= k_runtime_max_cycles; ++cycles) {
        const int width = m.layers / cycles;
        if (width < 2) { continue; }
        for (int p = 1; p <= std::min(10, width - 1); ++p) {
            std::vector<llama_region_ring_region> rs;
            int layer = 0;
            for (int k = 0; k < cycles; ++k) {
                const int w = width + (k < m.layers % cycles ? 1 : 0);
                if (w <= p) { rs.clear(); break; }
                rs.emplace_back(device::GPU, layer, layer + w - p);
                layer += w - p;
                rs.emplace_back(device::PHONE, layer, layer + p);
                layer += p;
            }
            if (rs.empty() || layer != m.layers) { continue; }
            for (int xg : {32, 64, 128}) {
                for (int xp : {32, 64, 128}) {
                    candidate plan;
                    plan.cycles = cycles;
                    plan.g = rs[0].layer_end;
                    plan.p = p;
                    plan.c = 0;
                    plan.xc = 64; // Unused: this layout has no CPU task.
                    plan.xg = xg;
                    plan.xp = xp;
                    consider(std::move(plan), rs);
                }
            }
        }
    }

    std::sort(proposals.begin(), proposals.end(),
        [](const option & a, const option & b) {
            if (std::abs(a.proxy - b.proxy) > 0.05) {
                return a.proxy < b.proxy;
            }
            return a.value.ring_error_max < b.value.ring_error_max;
        });
    std::vector<size_t> chosen;
    std::vector<uint8_t> taken(proposals.size(), 0);
    auto take = [&](size_t i) {
        if (chosen.size() >= k_dag_cap || taken[i]) { return; }
        chosen.push_back(i);
        taken[i] = 1;
    };
    // Reserve coverage across Cycle counts and full-/partial-CPU removal.
    for (int cycles = k_runtime_min_cycles; cycles <= k_runtime_max_cycles; ++cycles) {
        for (int no_cpu = 0; no_cpu < 2; ++no_cpu) {
            for (size_t i = 0; i < proposals.size(); ++i) {
                if (proposals[i].value.cycles == cycles &&
                        proposals[i].cpu_free == (no_cpu != 0)) {
                    take(i);
                    break;
                }
            }
        }
    }
    for (size_t i = 0; i < proposals.size() &&
            chosen.size() < k_dag_cap; ++i) {
        take(i);
    }
    for (size_t i : chosen) {
        candidate plan = proposals[i].value;
        const auto & rs = plan.concrete_regions;
        std::string reason;
        if (!simulate(m, rs, plan, &reason)) {
            ++out.rejected_deadlock;
            continue;
        }
        const std::string key = llama_region_ring_layout_string(rs) + "/" +
            std::to_string(plan.xc) + "/" + std::to_string(plan.xg) + "/" +
            std::to_string(plan.xp);
        scored.insert(key);
        ++out.simulated;
        ++out.cpu_optional_simulated;
        ++out.shortlisted;
        out.top.push_back(std::move(plan));
    }
}

// Late-stage local CPU reduction. Never force C=0 or award a topology
// bonus: move one or two layers from one CPU Stage into its neighboring G
// or P Stage, then compare with the unchanged incumbent by the SAME full
// memory predicate, profiled service model, and complete event DAG.
// C1 -> G/P removes that CPU Stage entirely; C2 -> C1 is also eligible.
// Keep this pass bounded; it does not perform real inference or re-profile.
inline void refine_runtime_cpu_shrink(
        const model & m, result & out,
        std::unordered_set<std::string> & scored) {
    if (out.top.empty()) { return; }
    constexpr size_t k_anchor_cap = 16;
    constexpr size_t k_dag_cap = 96;

    const auto key_for = [](const candidate & c,
                            const std::vector<llama_region_ring_region> & rs) {
        return llama_region_ring_layout_string(rs) + "/" +
               std::to_string(c.xc) + "/" + std::to_string(c.xg) + "/" +
               std::to_string(c.xp);
    };
    std::vector<size_t> order(out.top.size());
    for (size_t i = 0; i < order.size(); ++i) { order[i] = i; }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return out.top[a].wall_ms < out.top[b].wall_ms;
    });
    std::unordered_set<std::string> seen_anchor_layouts;
    std::vector<candidate> anchors;
    anchors.reserve(k_anchor_cap);
    double incumbent_ms = std::numeric_limits<double>::infinity();
    for (const auto & c : out.top) {
        incumbent_ms = std::min(incumbent_ms, c.wall_ms);
    }
    out.cpu_shrink_before_ms = incumbent_ms;
    // Unlike topology preservation, this is a local search about CPU-bearing
    // survivors only; the final rank still compares every original candidate.
    for (size_t index : order) {
        const auto & plan = out.top[index];
        std::vector<llama_region_ring_region> rs;
        if (!make_regions(plan, m.layers, rs) ||
                std::none_of(rs.begin(), rs.end(), [](const auto & r) {
                    return r.device == device::CPU;
                })) {
            continue;
        }
        if (!seen_anchor_layouts.insert(
                llama_region_ring_layout_string(rs)).second) {
            continue;
        }
        anchors.push_back(plan);
        if (anchors.size() >= k_anchor_cap) { break; }
    }
    out.cpu_shrink_anchors = anchors.size();

    struct proposal {
        candidate plan;
        double proxy_ms = 0.0;
        size_t anchor = 0;
    };
    std::vector<proposal> proposals;
    std::unordered_set<std::string> generated;
    for (size_t ai = 0; ai < anchors.size(); ++ai) {
        const auto & source = anchors[ai];
        std::vector<llama_region_ring_region> original;
        if (!make_regions(source, m.layers, original)) { continue; }
        for (size_t ci = 1; ci + 1 < original.size(); ++ci) {
            if (original[ci].device != device::CPU ||
                    original[ci - 1].device != device::GPU ||
                    original[ci + 1].device != device::PHONE) {
                continue;
            }
            const int depth =
                original[ci].layer_end - original[ci].layer_begin;
            for (int take = 1; take <= std::min(2, depth); ++take) {
                for (int to_gpu = 0; to_gpu <= 1; ++to_gpu) {
                    auto rs = original;
                    if (to_gpu) {
                        rs[ci - 1].layer_end += take;
                        rs[ci].layer_begin += take;
                    } else {
                        rs[ci].layer_end -= take;
                        rs[ci + 1].layer_begin -= take;
                    }
                    if (take == depth) {
                        rs.erase(rs.begin() + ci);
                    }
                    if (!llama_region_ring_apply_topology_compatible(
                            rs, m.layers) ||
                            !runtime_cycle_micro_adjusted(rs)) {
                        continue;
                    }
                    candidate trial = source;
                    trial.concrete_regions = rs;
                    trial.local_refined = true;
                    trial.cpu_optional_seed = true;
                    trial.prefix_cycles = 0;
                    trial.throughput_seed = false;
                    trial.g = rs[0].layer_end - rs[0].layer_begin;
                    trial.c = rs[1].device == device::CPU ?
                        rs[1].layer_end - rs[1].layer_begin : 0;
                    const size_t pi = trial.c > 0 ? 2 : 1;
                    trial.p = rs[pi].layer_end - rs[pi].layer_begin;
                    const std::string key = key_for(trial, rs);
                    if (scored.count(key) ||
                            !generated.insert(key).second) {
                        continue;
                    }
                    ++out.cpu_shrink_generated;
                    if ((m.memory_feasible &&
                            !m.memory_feasible(trial)) ||
                            (m.region_memory_feasible &&
                             !m.region_memory_feasible(rs))) {
                        ++out.cpu_shrink_memory_rejected;
                        ++out.rejected_memory;
                        continue;
                    }
                    if (!estimate_region_ring_balance(m, rs, trial)) {
                        ++out.cpu_shrink_profile_rejected;
                        ++out.rejected_profile;
                        continue;
                    }
                    ++out.cpu_shrink_profiled;
                    ++out.profiled;
                    const double proxy = trial.coarse_ms;
                    proposals.push_back({std::move(trial), proxy, ai});
                }
            }
        }
    }
    std::sort(proposals.begin(), proposals.end(),
        [](const proposal & a, const proposal & b) {
            if (std::abs(a.proxy_ms - b.proxy_ms) > 0.05) {
                return a.proxy_ms < b.proxy_ms;
            }
            return a.plan.ring_error_max < b.plan.ring_error_max;
        });
    std::vector<size_t> selected;
    selected.reserve(std::min(k_dag_cap, proposals.size()));
    std::vector<bool> chosen(proposals.size(), false);
    std::vector<bool> anchor_covered(anchors.size(), false);
    for (size_t i = 0; i < proposals.size() &&
            selected.size() < k_dag_cap; ++i) {
        if (!anchor_covered[proposals[i].anchor]) {
            anchor_covered[proposals[i].anchor] = true;
            chosen[i] = true;
            selected.push_back(i);
        }
    }
    for (size_t i = 0; i < proposals.size() &&
            selected.size() < k_dag_cap; ++i) {
        if (!chosen[i]) { selected.push_back(i); }
    }
    for (size_t index : selected) {
        auto trial = std::move(proposals[index].plan);
        const std::string key = key_for(trial, trial.concrete_regions);
        if (!scored.insert(key).second) { continue; }
        ++out.cpu_shrink_shortlisted;
        std::string reason;
        if (!simulate(m, trial.concrete_regions, trial, &reason)) {
            ++out.cpu_shrink_dag_rejected;
            ++out.rejected_deadlock;
            continue;
        }
        ++out.cpu_shrink_simulated;
        ++out.simulated;
        ++out.shortlisted;
        if (trial.wall_ms + 0.05 < incumbent_ms) {
            incumbent_ms = trial.wall_ms;
            ++out.cpu_shrink_improved;
        }
        out.top.push_back(std::move(trial));
    }
    out.cpu_shrink_after_ms = incumbent_ms;
}

// Post-GPU-tail one-layer CPU elimination. The ordinary CPU-shrink pass
// runs before the HTP-only GPU tail is constructed and cannot visit its
// terminal G,C1,G shape. Explore local CPU1 removals only AFTER that tail
// exists, including G,C1,G -> G,P1,G (new HTP layer) or one merged GPU
// Region. The latter is often rejected by the existing 50-60% region cap.
// Every candidate is checked against the same A/B GPU, PC and HTP memory
// callback and against the full request event DAG. No unsafe direct G,G
// topology is ever submitted to a runtime.
struct final_cpu1_refine_stats {
    size_t anchors = 0;
    size_t generated = 0;
    size_t rejected_memory = 0;
    size_t rejected_profile = 0;
    size_t rejected_dag = 0;
    size_t simulated = 0;
    size_t cpu1_before = 0;
    size_t cpu1_after = 0;
    size_t cpu_free_candidates = 0;
    double best_zero_cpu_ms = std::numeric_limits<double>::infinity();
    std::string best_zero_cpu_layout;
    double before_ms = std::numeric_limits<double>::infinity();
    double after_ms = std::numeric_limits<double>::infinity();
};

inline size_t count_single_layer_cpu_regions(
        const std::vector<llama_region_ring_region> & regions) {
    return (size_t) std::count_if(regions.begin(), regions.end(),
        [](const auto & r) {
            return r.device == device::CPU &&
                   r.layer_end - r.layer_begin == 1;
        });
}

inline void refine_runtime_final_cpu1(
        const model & m,
        const std::vector<candidate> & verified_gpu_tail_seeds,
        candidate & winner,
        std::vector<llama_region_ring_region> & winner_regions,
        final_cpu1_refine_stats & stats) {
    if (verified_gpu_tail_seeds.empty() || winner_regions.empty()) {
        return;
    }
    constexpr size_t k_seed_cap = 12;
    constexpr size_t k_beam_cap = 16;
    constexpr int k_max_steps = 6;
    stats.before_ms = winner.wall_ms;
    stats.after_ms = winner.wall_ms;
    stats.cpu1_before = count_single_layer_cpu_regions(winner_regions);
    stats.cpu1_after = stats.cpu1_before;

    std::vector<candidate> beam;
    std::unordered_set<std::string> seen;
    const auto plan_key = [](const candidate & plan,
                             const std::vector<llama_region_ring_region> & rs) {
        return llama_region_ring_layout_string(rs) + "/" +
            std::to_string(plan.xc) + "/" +
            std::to_string(plan.xg) + "/" +
            std::to_string(plan.xp);
    };
    for (const auto & seed : verified_gpu_tail_seeds) {
        std::vector<llama_region_ring_region> rs;
        if (!make_regions(seed, m.layers, rs) ||
                rs.back().device != device::GPU ||
                !seen.insert(plan_key(seed, rs)).second) {
            continue;
        }
        beam.push_back(seed);
        if (beam.size() >= k_seed_cap) { break; }
    }
    stats.anchors = beam.size();
    for (int step = 0; step < k_max_steps && !beam.empty(); ++step) {
        std::vector<candidate> next;
        for (const auto & source : beam) {
            std::vector<llama_region_ring_region> rs;
            if (!make_regions(source, m.layers, rs)) { continue; }
            for (size_t ci = 1; ci + 1 < rs.size(); ++ci) {
                if (rs[ci].device != device::CPU ||
                        rs[ci].layer_end - rs[ci].layer_begin != 1 ||
                        rs[ci - 1].device != device::GPU) {
                    continue;
                }
                const bool before_phone = rs[ci + 1].device == device::PHONE;
                const bool before_gpu_tail =
                    ci + 2 == rs.size() &&
                    rs[ci + 1].device == device::GPU;
                if (!before_phone && !before_gpu_tail) { continue; }
                // C1 between G/P: give it to the preceding G or following P.
                // C1 between G/G-tail: merging G/C1/G is valid but may
                // overflow one GPU weight Bank; replacing C1 with P1
                // preserves two smaller GPU Regions and Phone returns.
                for (int mode = 0; mode < 2; ++mode) {
                    auto changed = rs;
                    if (before_phone && mode == 0) {
                        changed[ci - 1].layer_end = changed[ci].layer_end;
                        changed.erase(changed.begin() + ci);
                    } else if (before_phone && mode == 1) {
                        changed[ci + 1].layer_begin = changed[ci].layer_begin;
                        changed.erase(changed.begin() + ci);
                    } else if (before_gpu_tail && mode == 0) {
                        changed[ci - 1].layer_end = changed[ci + 1].layer_end;
                        changed.erase(changed.begin() + ci,
                                      changed.begin() + ci + 2);
                    } else {
                        changed[ci] = llama_region_ring_region(
                            device::PHONE, changed[ci].layer_begin,
                            changed[ci].layer_end);
                    }
                    if (!llama_region_ring_apply_topology_compatible(
                            changed, m.layers) ||
                            changed.back().device != device::GPU ||
                            std::none_of(changed.begin(), changed.end(),
                                [](const auto & r) {
                                    return r.device == device::PHONE;
                                })) {
                        continue;
                    }
                    candidate trial = source;
                    trial.concrete_regions = changed;
                    trial.cpu_optional_seed = true;
                    trial.local_refined = true;
                    trial.prefix_cycles = 0;
                    trial.throughput_seed = false;
                    const std::string key = plan_key(trial, changed);
                    if (!seen.insert(key).second) { continue; }
                    ++stats.generated;
                    if ((m.memory_feasible && !m.memory_feasible(trial)) ||
                            (m.region_memory_feasible &&
                             !m.region_memory_feasible(changed))) {
                        ++stats.rejected_memory;
                        continue;
                    }
                    if (!estimate_region_ring_balance(m, changed, trial)) {
                        ++stats.rejected_profile;
                        continue;
                    }
                    std::string why;
                    if (!simulate(m, changed, trial, &why)) {
                        ++stats.rejected_dag;
                        continue;
                    }
                    ++stats.simulated;
                    const size_t cpu1 = count_single_layer_cpu_regions(changed);
                    if (cpu1 == 0) {
                        ++stats.cpu_free_candidates;
                        if (trial.wall_ms < stats.best_zero_cpu_ms) {
                            stats.best_zero_cpu_ms = trial.wall_ms;
                            stats.best_zero_cpu_layout =
                                llama_region_ring_layout_string(changed);
                        }
                    }
                    // The existing wall-time objective is authoritative.
                    // Only an effectively equal wall (<0.05 ms) prefers
                    // fewer small CPU stages.
                    if (trial.wall_ms + 0.05 < winner.wall_ms ||
                            (std::abs(trial.wall_ms - winner.wall_ms) <= 0.05 &&
                             cpu1 < count_single_layer_cpu_regions(winner_regions))) {
                        winner = trial;
                        winner_regions = changed;
                        stats.after_ms = trial.wall_ms;
                        stats.cpu1_after = cpu1;
                    }
                    next.push_back(std::move(trial));
                }
            }
        }
        // Keep low-CPU candidates in the exploration Beam even when their
        // intermediate predicted wall is slightly worse; only the global
        // winner is allowed to replace the incumbent runtime layout.
        std::sort(next.begin(), next.end(), [&](const candidate & a,
                                                 const candidate & b) {
            const size_t ca =
                count_single_layer_cpu_regions(a.concrete_regions);
            const size_t cb =
                count_single_layer_cpu_regions(b.concrete_regions);
            if (ca != cb) { return ca < cb; }
            return a.wall_ms < b.wall_ms;
        });
        if (next.size() > k_beam_cap) { next.resize(k_beam_cap); }
        beam = std::move(next);
    }
}

// Refine complete, already simulated uniform/prefix plans using their
// neighboring layer boundaries and Chunk choices. This is read-only:
// no model execution, no additional device profiling, no live FIFO changes.
// Keep only a small number of promising neighbors for full DAG simulation;
// E remains diagnostic, never an eligibility threshold in this phase.
inline void refine_runtime_local_candidates(
        const model & m, result & out,
        std::unordered_set<std::string> & scored) {
    if (out.top.empty()) {
        return;
    }
    constexpr int k_rounds = 2;
    constexpr size_t k_simulated_per_round = 24;
    const auto key_for = [&](const candidate & c) {
        std::vector<llama_region_ring_region> rs;
        if (!make_regions(c, m.layers, rs)) {
            return std::string();
        }
        return llama_region_ring_layout_string(rs) + "/" +
            std::to_string(c.xc) + "/" + std::to_string(c.xg) + "/" +
            std::to_string(c.xp);
    };
    const auto shift_gpu_phone = [](
            std::vector<llama_region_ring_region> & rs,
            int cycle, int delta) {
        const size_t g = (size_t) cycle * 3;
        if (g + 2 >= rs.size()) {
            return false;
        }
        const int gw = rs[g].layer_end - rs[g].layer_begin;
        const int pw = rs[g + 2].layer_end - rs[g + 2].layer_begin;
        if (gw + delta < 1 || pw - delta < 1) {
            return false;
        }
        // Shift BOTH internal boundaries, leaving the CPU layer count fixed.
        rs[g].layer_end += delta;
        rs[g + 1].layer_begin += delta;
        rs[g + 1].layer_end += delta;
        rs[g + 2].layer_begin += delta;
        return true;
    };

    for (int round = 0; round < k_rounds; ++round) {
        std::vector<size_t> order(out.top.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) {
                return out.top[a].wall_ms < out.top[b].wall_ms;
            });
        double best_seen_ms = out.top[order.front()].wall_ms;

        // Retain at least one competitive complete layout per Cycle count
        // and per search origin. Also keep a few different Chunk triples.
        std::vector<candidate> anchors;
        std::unordered_set<std::string> anchor_keys;
        std::array<std::array<bool, 4>, k_runtime_max_cycles + 1> covered {};
        const auto family = [](const candidate & c) {
            return c.local_refined ? 3 :
                c.prefix_cycles > 0 ? 2 :
                c.throughput_seed ? 1 : 0;
        };
        const auto add_anchor = [&](const candidate & c) {
            const std::string key = key_for(c);
            if (!key.empty() && anchor_keys.insert(key).second) {
                anchors.push_back(c);
            }
        };
        for (size_t idx : order) {
            const auto & c = out.top[idx];
            if (c.cycles < k_runtime_min_cycles ||
                    c.cycles > k_runtime_max_cycles ||
                    !std::isfinite(c.wall_ms)) {
                continue;
            }
            const int f = family(c);
            if (!covered[(size_t) c.cycles][(size_t) f]) {
                covered[(size_t) c.cycles][(size_t) f] = true;
                add_anchor(c);
            }
        }
        std::unordered_set<std::string> covered_chunks;
        for (const auto & c : anchors) {
            covered_chunks.insert(std::to_string(c.xc) + "/" +
                std::to_string(c.xg) + "/" + std::to_string(c.xp));
        }
        for (size_t idx : order) {
            if (anchors.size() >= 12) {
                break;
            }
            const auto & c = out.top[idx];
            if (c.cycles < k_runtime_min_cycles ||
                    c.cycles > k_runtime_max_cycles) {
                continue;
            }
            const std::string chunk_key = std::to_string(c.xc) + "/" +
                std::to_string(c.xg) + "/" + std::to_string(c.xp);
            if (covered_chunks.insert(chunk_key).second) {
                add_anchor(c);
            }
        }
        out.local_anchors += anchors.size();

        struct local_proposal {
            candidate plan;
            double proxy_ms = 0.0;
            size_t anchor_id = 0;
        };
        std::vector<local_proposal> neighbors;
        std::unordered_set<std::string> generated_keys;
        const auto consider = [&](const candidate & from,
                                  size_t anchor_id,
                                  const std::vector<llama_region_ring_region> & rs,
                                  int xc, int xg, int xp) {
            if (xc <= 0 || xg <= 0 || xp <= 0 ||
                    rs.empty() || rs.size() % 3 != 0 ||
                    !llama_region_ring_apply_topology_compatible(
                        rs, m.layers) ||
                    !runtime_cycle_micro_adjusted(rs)) {
                return;
            }
            candidate plan;
            plan.concrete_regions = rs;
            plan.cycles = (int) rs.size() / 3;
            plan.g = rs[0].layer_end - rs[0].layer_begin;
            plan.c = rs[1].layer_end - rs[1].layer_begin;
            plan.p = rs[2].layer_end - rs[2].layer_begin;
            plan.xc = xc;
            plan.xg = xg;
            plan.xp = xp;
            plan.local_refined = true;
            plan.local_from_prefix = from.local_refined ?
                from.local_from_prefix : from.prefix_cycles > 0;
            plan.local_from_throughput = from.local_refined ?
                from.local_from_throughput : from.throughput_seed;
            const std::string key = key_for(plan);
            if (key.empty() || scored.count(key) ||
                    !generated_keys.insert(key).second) {
                return;
            }
            ++out.local_generated;
            if (!gpu_prefix_memory_feasible(
                    m, rs, plan.cycles, xg) ||
                    (m.memory_feasible && !m.memory_feasible(plan)) ||
                    (m.region_memory_feasible &&
                     !m.region_memory_feasible(rs))) {
                ++out.local_memory_rejected;
                return;
            }
            if (!estimate_region_ring_balance(m, rs, plan)) {
                ++out.local_profile_rejected;
                return;
            }
            ++out.local_profiled;
            // Absolute resource demand + a small fill cost. This heuristic
            // ranks local finalists cheaply; the full simulator decides.
            const double cycles = (double) plan.cycles;
            const double tokens = (double) m.tokens;
            const auto & w = plan.ring_stage_ms_per_token;
            const double cpu_ms = tokens * cycles *
                w[(size_t) device::CPU];
            const double gpu_ms = tokens * cycles *
                w[(size_t) device::GPU];
            const double phone_ms = tokens * cycles *
                w[(size_t) device::PHONE];
            const double pc_ms = m.pc_compute_gate ?
                cpu_ms + gpu_ms : std::max(cpu_ms, gpu_ms);
            const double phone_link_ms = tokens *
                (cycles * plan.ring_c2p_ms_per_token +
                 (cycles - 1.0) * plan.ring_p2c_ms_per_token);
            const double bottleneck_ms = std::max({
                pc_ms, phone_ms, phone_link_ms, plan.weight_h2d_busy_ms
            });
            const double first_chunk_ms =
                w[(size_t) device::CPU] * std::min(m.tokens, xc) +
                w[(size_t) device::GPU] * std::min(m.tokens, xg) +
                w[(size_t) device::PHONE] * std::min(m.tokens, xp);
            const double proxy = bottleneck_ms + 0.15 * first_chunk_ms +
                0.02 * plan.weight_h2d_busy_ms;
            if (!std::isfinite(proxy)) {
                ++out.local_profile_rejected;
                return;
            }
            plan.coarse_ms = proxy;
            neighbors.push_back({std::move(plan), proxy, anchor_id});
        };

        for (size_t ai = 0; ai < anchors.size(); ++ai) {
            const auto & from = anchors[ai];
            std::vector<llama_region_ring_region> rs;
            if (!make_regions(from, m.layers, rs)) {
                continue;
            }
            // Moving an adjacent boundary includes P(i)->G(i+1), which
            // changes Cycle widths without altering the model's layer count.
            for (size_t edge = 0; edge + 1 < rs.size(); ++edge) {
                const int left = rs[edge].layer_end -
                    rs[edge].layer_begin;
                const int right = rs[edge + 1].layer_end -
                    rs[edge + 1].layer_begin;
                for (int delta : {-2, -1, 1, 2}) {
                    if (left + delta < 1 || right - delta < 1) {
                        continue;
                    }
                    auto moved = rs;
                    moved[edge].layer_end += delta;
                    moved[edge + 1].layer_begin += delta;
                    consider(from, ai, moved,
                        from.xc, from.xg, from.xp);
                }
            }
            const int n_cycles = (int) rs.size() / 3;
            for (int i = 0; i < n_cycles; ++i) {
                for (int delta : {-2, -1, 1, 2}) {
                    auto moved = rs;
                    if (shift_gpu_phone(moved, i, delta)) {
                        consider(from, ai, moved,
                            from.xc, from.xg, from.xp);
                    }
                }
                // Shift GPU/Phone work in opposite directions across two
                // Cycles; useful for different per-Bank GPU weight peaks.
                for (int j = i + 1; j < n_cycles; ++j) {
                    for (int delta : {-1, 1}) {
                        auto moved = rs;
                        if (shift_gpu_phone(moved, i, delta) &&
                                shift_gpu_phone(moved, j, -delta)) {
                            consider(from, ai, moved,
                                from.xc, from.xg, from.xp);
                        }
                    }
                }
            }
            // Change one device Chunk size by one supported grid step.
            for (int d = 0; d < 3; ++d) {
                const int old_x = d == 0 ? from.xc :
                    d == 1 ? from.xg : from.xp;
                const auto it = std::find(
                    first_cycle_chunk_candidates.begin(),
                    first_cycle_chunk_candidates.end(), old_x);
                if (it == first_cycle_chunk_candidates.end()) {
                    continue;
                }
                const int pos = (int) (it -
                    first_cycle_chunk_candidates.begin());
                for (int step : {-1, 1}) {
                    const int next = pos + step;
                    if (next < 0 ||
                            next >= (int) first_cycle_chunk_candidates.size()) {
                        continue;
                    }
                    const int x = first_cycle_chunk_candidates[(size_t) next];
                    consider(from, ai, rs,
                        d == 0 ? x : from.xc,
                        d == 1 ? x : from.xg,
                        d == 2 ? x : from.xp);
                }
            }
        }
        if (neighbors.empty()) {
            break;
        }
        std::sort(neighbors.begin(), neighbors.end(),
            [](const local_proposal & a, const local_proposal & b) {
                if (a.proxy_ms != b.proxy_ms) {
                    return a.proxy_ms < b.proxy_ms;
                }
                return a.plan.ring_error_max < b.plan.ring_error_max;
            });
        std::vector<size_t> shortlist;
        std::vector<bool> picked(neighbors.size(), false);
        std::vector<bool> covered_anchor(anchors.size(), false);
        // Preserve one neighbor from each anchor before filling the rest
        // with the lowest absolute-work proxy score.
        for (size_t i = 0; i < neighbors.size() &&
                shortlist.size() < k_simulated_per_round; ++i) {
            if (!covered_anchor[neighbors[i].anchor_id]) {
                covered_anchor[neighbors[i].anchor_id] = true;
                picked[i] = true;
                shortlist.push_back(i);
            }
        }
        for (size_t i = 0; i < neighbors.size() &&
                shortlist.size() < k_simulated_per_round; ++i) {
            if (!picked[i]) {
                shortlist.push_back(i);
            }
        }
        for (size_t idx : shortlist) {
            candidate plan = std::move(neighbors[idx].plan);
            const std::string key = key_for(plan);
            if (key.empty() || !scored.insert(key).second) {
                continue;
            }
            ++out.local_shortlisted;
            std::string reason;
            if (!simulate(m, plan.concrete_regions, plan, &reason)) {
                ++out.rejected_deadlock;
                continue;
            }
            if (plan.wall_ms + 0.05 < best_seen_ms) {
                best_seen_ms = plan.wall_ms;
                ++out.local_improved;
            }
            ++out.local_simulated;
            ++out.simulated;
            ++out.shortlisted;
            out.top.push_back(std::move(plan));
        }
    }
}

// Approximate the total resource demand of a completed (G,C,P)*N layout.
// estimate_region_ring_balance() reports the mean per-Cycle service; unlike
// the E mismatch, the throughput proxy must charge EVERY Cycle and boundary.
// Used for Uniform candidates with non-divisible layer counts.
inline bool estimate_complete_cycle_coarse_ms(
        const model & m, candidate & plan) {
    if (plan.cycles <= 0 || m.tokens <= 0) {
        return false;
    }
    const double n = (double) plan.cycles;
    const auto & w = plan.ring_stage_ms_per_token;
    const double cpu_total = n * w[(size_t) device::CPU];
    const double gpu_total = n * w[(size_t) device::GPU];
    const double phone_total = n * w[(size_t) device::PHONE];
    double gc_link = 0.0;
    if (!region_ring_handoff_ms_per_token(
            m, device::GPU, device::CPU,
            plan.xg, plan.xc, gc_link)) {
        return false;
    }
    const double phone_links =
        n * plan.ring_c2p_ms_per_token +
        (n - 1.0) * plan.ring_p2c_ms_per_token;
    const double pc_local_links = n * gc_link;
    const double pc_total = m.pc_compute_gate ?
        cpu_total + gpu_total : std::max(cpu_total, gpu_total);
    plan.service_ms_per_token = {cpu_total, gpu_total, phone_total};
    plan.phone_link_ms_per_token = phone_links;
    plan.pc_local_link_ms_per_token = pc_local_links;
    plan.coarse_ms = std::max(
        m.tokens * std::max({
            pc_total, phone_total, phone_links, pc_local_links
        }),
        plan.weight_h2d_busy_ms);
    return std::isfinite(plan.coarse_ms) && plan.coarse_ms >= 0.0;
}

// Cheap throughput-oriented proxy for complete Prefix load vectors. For the
// first Cycle, callers deliberately project the one-Cycle load across N
// Cycles; this is an ordering heuristic, NOT a rigorous remaining-work bound.
// The full event DAG remains the only final selection metric.
inline double region_ring_absolute_service_proxy_ms(
        const model & m, int cycles,
        const std::array<double, 3> & total_service_mspt,
        const std::array<double, 3> & links_mspt) {
    if (m.tokens <= 0 || cycles <= 0) {
        return std::numeric_limits<double>::infinity();
    }
    for (double v : total_service_mspt) {
        if (!std::isfinite(v) || v < 0.0) {
            return std::numeric_limits<double>::infinity();
        }
    }
    for (double v : links_mspt) {
        if (!std::isfinite(v) || v < 0.0) {
            return std::numeric_limits<double>::infinity();
        }
    }
    const double cpu = total_service_mspt[(size_t) device::CPU];
    const double gpu = total_service_mspt[(size_t) device::GPU];
    const double phone = total_service_mspt[(size_t) device::PHONE];
    const double pc = m.pc_compute_gate ? cpu + gpu : std::max(cpu, gpu);
    const double c2p = (double) cycles * links_mspt[2];
    const double p2g = (double) (cycles - 1) * links_mspt[0];
    const double phone_link = m.shared_phone_link ?
        c2p + p2g : std::max(c2p, p2g);
    const double gpu_to_cpu = (double) cycles * links_mspt[1];
    return (double) m.tokens *
        std::max({pc, phone, phone_link, gpu_to_cpu});
}

// E and absolute-service values use different units. Normalize them within
// an eligible candidate pool using the best and 90th-percentile anchors, so
// isolated slow outliers do not flatten all useful throughput differences.
inline double region_ring_e_absolute_score(
        double e, double absolute_ms,
        double best_e, double e_p90,
        double best_absolute_ms, double absolute_p90_ms) {
    if (!std::isfinite(e) || !std::isfinite(absolute_ms) ||
            !std::isfinite(best_e) || !std::isfinite(e_p90) ||
            !std::isfinite(best_absolute_ms) ||
            !std::isfinite(absolute_p90_ms)) {
        return std::numeric_limits<double>::infinity();
    }
    const double e_scale = std::max(0.02, e_p90 - best_e);
    const double abs_scale = std::max(1.0, absolute_p90_ms - best_absolute_ms);
    const double e_norm = std::clamp((e - best_e) / e_scale, 0.0, 1.0);
    const double abs_norm =
        std::clamp((absolute_ms - best_absolute_ms) / abs_scale, 0.0, 1.0);
    return 0.35 * e_norm + 0.65 * abs_norm;
}

// Runtime-applicable wide search. Unlike WIDE_PREVIEW, every candidate
// ends on Phone and has no tail, so the selected topology can be loaded and
// executed by the current canonical final-output path. C/G/P and XC/XG/XP
// remain free planner variables.
// The wider interpolated first-Cycle grid is deliberately separate from
// the legacy 4-point uniform control search. Later prefix cycles do not
// enumerate X again; every selected first-Cycle seed fixes XC/XG/XP.
inline result search_runtime_applicable(
        const model & m,
        const std::vector<llama_region_ring_region> & baseline_regions,
        int baseline_chunk,
        int max_simulations = 256,
        double e_margin = 0.08,
        int min_simulations = 32) {
    result out;
    if (m.layers < 6 || m.tokens <= 0 || m.hidden <= 0 ||
            !m.compute_ms || !m.transfer_ms ||
            baseline_chunk <= 0 || max_simulations <= 0 ||
            min_simulations < 0 || !std::isfinite(e_margin) ||
            e_margin < 0.0 || baseline_regions.empty() ||
            baseline_regions.back().device != device::PHONE) {
        return out;
    }

    out.baseline.xc = baseline_chunk;
    out.baseline.xg = baseline_chunk;
    out.baseline.xp = baseline_chunk;
    out.baseline_valid =
        estimate_region_ring_balance(
            m, baseline_regions, out.baseline) &&
        simulate(m, baseline_regions, out.baseline);

    const std::array<int,10> x_cpu {32,48,64,80,96,112,128,160,192,256};
    const std::array<int,10> x_gpu {32,48,64,80,96,112,128,160,192,256};
    const std::array<int,10> x_phone {32,48,64,80,96,112,128,160,192,256};
    std::vector<candidate> coarse;

    for (int cycles = k_runtime_min_cycles; cycles <= k_runtime_max_cycles; ++cycles) {
        const int width = m.layers / cycles;
        const int remainder = m.layers % cycles;
        if (width < 4) {
            continue;
        }
        for (int p = 2; p <= std::min(8, width - 2); ++p) {
            for (int g = 1; g <= width - p - 1; ++g) {
                const int c = width - p - g;
                if (c < 1) {
                    continue;
                }
                // A non-dividing model still has 2/3/4 Cycle candidates.
                // Put the extra layers on G, C, or P in the early Cycles;
                // full boundary refinement may subsequently move *every*
                // boundary to any legal position, so these are only seeds.
                const int variations = remainder == 0 ? 1 : 3;
                for (int extra_owner = 0;
                        extra_owner < variations; ++extra_owner) {
                    for (int xc : x_cpu) {
                        if (m.fixed_planner_chunk > 0 &&
                                xc != m.fixed_planner_chunk) { continue; }
                        for (int xg : x_gpu) {
                            if (m.fixed_planner_chunk > 0 &&
                                    xg != m.fixed_planner_chunk) { continue; }
                            for (int xp : x_phone) {
                                if (m.fixed_planner_chunk > 0 &&
                                        xp != m.fixed_planner_chunk) { continue; }
                                candidate plan;
                                plan.cycles = cycles;
                                plan.c = c;
                                plan.g = g;
                                plan.p = p;
                                plan.tail_c = 0;
                                plan.tail_g = 0;
                                plan.xc = xc;
                                plan.xg = xg;
                                plan.xp = xp;
                                ++out.enumerated;

                                std::vector<llama_region_ring_region> regions;
                                if (remainder == 0) {
                                    if (!make_regions(
                                            plan, m.layers, regions)) {
                                        continue;
                                    }
                                } else {
                                    int layer = 0;
                                    for (int n = 0; n < cycles; ++n) {
                                        const int extra =
                                            n < remainder ? 1 : 0;
                                        const int gg = g +
                                            (extra_owner == 0 ? extra : 0);
                                        const int cc = c +
                                            (extra_owner == 1 ? extra : 0);
                                        const int pp = p +
                                            (extra_owner == 2 ? extra : 0);
                                        regions.emplace_back(
                                            device::GPU, layer, layer + gg);
                                        layer += gg;
                                        regions.emplace_back(
                                            device::CPU, layer, layer + cc);
                                        layer += cc;
                                        regions.emplace_back(
                                            device::PHONE, layer, layer + pp);
                                        layer += pp;
                                    }
                                    plan.concrete_regions = regions;
                                }
                                if (!llama_region_ring_apply_topology_compatible(
                                        regions, m.layers) ||
                                        regions.back().device !=
                                            device::PHONE) {
                                    continue;
                                }
                                if ((m.memory_feasible &&
                                        !m.memory_feasible(plan)) ||
                                        (m.region_memory_feasible &&
                                         !m.region_memory_feasible(regions))) {
                                    ++out.rejected_memory;
                                    continue;
                                }
                                const bool profiled = remainder == 0 ?
                                    estimate_balance(m, plan) :
                                    estimate_region_ring_balance(
                                        m, regions, plan);
                                if (!profiled) {
                                    ++out.rejected_profile;
                                    continue;
                                }
                                if (remainder != 0 &&
                                        !estimate_complete_cycle_coarse_ms(
                                            m, plan)) {
                                    ++out.rejected_profile;
                                    continue;
                                }
                                ++out.profiled;
                                coarse.push_back(std::move(plan));
                            }
                        }
                    }
                }
            }
        }
    }

    // Uniform control candidates may all violate memory, yet a
    // prefix-compensated nonuniform layout can still fit. Continue into
    // first-Cycle E search instead of returning an empty result.
    if (!coarse.empty()) {
    // The minimax ring error is the first-stage physical filter.  Do not
    // let a lower-bound wall estimate or topology-family quota override it:
    // every profile-feasible candidate inside the E window is cheap enough to
    // run through the full prompt event simulator.
    out.coarse_e_min = std::numeric_limits<double>::infinity();
    for (const auto & plan : coarse) {
        out.coarse_e_min =
            std::min(out.coarse_e_min, plan.ring_error_max);
    }
    out.coarse_e_limit =
        std::min(1.0, out.coarse_e_min + e_margin);

    std::sort(
        coarse.begin(), coarse.end(),
        [](const candidate & a, const candidate & b) {
            if (std::abs(a.ring_error_max -
                         b.ring_error_max) > 1e-12) {
                return a.ring_error_max < b.ring_error_max;
            }
            if (std::abs(a.coarse_ms - b.coarse_ms) > 1e-9) {
                return a.coarse_ms < b.coarse_ms;
            }
            return a.ring_error_mean < b.ring_error_mean;
        });

    std::vector<candidate> shortlist;
    shortlist.reserve(coarse.size());
    for (const auto & plan : coarse) {
        if (plan.ring_error_max >
                out.coarse_e_limit + 1e-12) {
            break;
        }
        shortlist.push_back(plan);
    }

    // E remains the primary physical filter, but a very sharp minimum can
    // otherwise leave the full-prompt simulator with almost nothing to rank.
    // If the natural E window is smaller than min_simulations, extend the
    // already E-sorted prefix until the requested floor is reached.  This is
    // not a topology quota and coarse_ms is only a tie-breaker within equal E.
    out.e_window_shortlisted = shortlist.size();
    const size_t floor_count = std::min(
        coarse.size(), (size_t) std::max(0, min_simulations));
    for (size_t i = shortlist.size(); i < floor_count; ++i) {
        shortlist.push_back(coarse[i]);
    }

    out.shortlisted = shortlist.size();
    out.shortlist_e_limit = shortlist.empty() ?
        out.coarse_e_limit : shortlist.back().ring_error_max;
    for (auto plan : shortlist) {
        std::vector<llama_region_ring_region> regions;
        if (!make_regions(plan, m.layers, regions) ||
                regions.empty() ||
                regions.back().device != device::PHONE ||
                !runtime_cycle_micro_adjusted(regions)) {
            continue;
        }
        std::string reason;
        if (!simulate(m, regions, plan, &reason)) {
            ++out.rejected_deadlock;
            continue;
        }
        ++out.simulated;
        out.top.push_back(std::move(plan));
    }

    // Full-layout throughput anchors: E is a relative mismatch and can
    // discard a much faster plan with a less balanced first Cycle. Preserve
    // just two memory-feasible low-absolute-work layouts per Cycle count
    // outside the existing E shortlist. They reuse the SAME Profile and
    // data-only event simulator; this does not launch model inference.
    std::vector<size_t> throughput_order(coarse.size());
    for (size_t i = 0; i < coarse.size(); ++i) {
        throughput_order[i] = i;
    }
    std::sort(throughput_order.begin(), throughput_order.end(),
        [&](size_t a, size_t b) {
            if (coarse[a].coarse_ms != coarse[b].coarse_ms) {
                return coarse[a].coarse_ms < coarse[b].coarse_ms;
            }
            return coarse[a].ring_error_max < coarse[b].ring_error_max;
        });
    const auto throughput_key = [&](const candidate & c) {
        std::vector<llama_region_ring_region> rs;
        if (!make_regions(c, m.layers, rs)) {
            return std::string();
        }
        return llama_region_ring_layout_string(rs) + "/" +
            std::to_string(c.xc) + "/" + std::to_string(c.xg) + "/" +
            std::to_string(c.xp);
    };
    std::unordered_set<std::string> throughput_seen;
    // Do not retry candidates already tested in the E window, even when
    // their DAG simulation failed.
    for (const auto & c : shortlist) {
        const std::string key = throughput_key(c);
        if (!key.empty()) {
            throughput_seen.insert(key);
        }
    }
    for (const auto & c : out.top) {
        const std::string key = throughput_key(c);
        if (!key.empty()) {
            throughput_seen.insert(key);
        }
    }
    for (int n_cycles = k_runtime_min_cycles; n_cycles <= k_runtime_max_cycles; ++n_cycles) {
        size_t attempted = 0;
        std::unordered_set<std::string> chosen_chunks;
        for (size_t i : throughput_order) {
            if (attempted >= 2) {
                break;
            }
            if (coarse[i].cycles != n_cycles) {
                continue;
            }
            const auto & source = coarse[i];
            const std::string chunk_key =
                std::to_string(source.xc) + "/" +
                std::to_string(source.xg) + "/" +
                std::to_string(source.xp);
            if (chosen_chunks.count(chunk_key)) {
                continue;
            }
            const std::string key = throughput_key(source);
            if (key.empty() || !throughput_seen.insert(key).second) {
                continue;
            }
            chosen_chunks.insert(chunk_key);
            candidate plan = source;
            plan.throughput_seed = true;
            std::vector<llama_region_ring_region> rs;
            if (!make_regions(plan, m.layers, rs) ||
                    !runtime_cycle_micro_adjusted(rs)) {
                continue;
            }
            // Failed DAG evaluations still consume the two-attempt budget.
            ++attempted;
            ++out.throughput_shortlisted;
            ++out.shortlisted;
            if (!simulate(m, rs, plan)) {
                ++out.rejected_deadlock;
                continue;
            }
            ++out.throughput_simulated;
            ++out.simulated;
            out.top.push_back(std::move(plan));
        }
    }

    } // Optional uniform control candidates

    // Two-level nonuniform construction:
    //  1) Optimize the first Cycle with the unchanged minimax E equation;
    //     retain a handful of low-E geometries per Cycle count.
    //  2) For EACH first-Cycle seed, extend the next Cycle according to the
    //     cumulative CPU/GPU/Phone load of the preceding Cycles.
    //  3) Score only *complete* layouts with the original memory guards,
    //     exact full-Prompt DAG simulator and subsequent optional Tensor pass.
    // The old equal-width candidates above remain explicit A/B baselines.
    //
    // A one-Cycle E estimate does not determine the final wall time:
    // independent per-device Chunk FIFOs, stage PREPARE, network contention
    // and GPU two-Bank rolling loads are all charged in simulate().
    const auto wall_less = [](const candidate & a, const candidate & b) {
        if (std::abs(a.wall_ms - b.wall_ms) > 0.05) {
            return a.wall_ms < b.wall_ms;
        }
        if (std::abs(a.ring_error_max - b.ring_error_max) > 1e-9) {
            return a.ring_error_max < b.ring_error_max;
        }
        return a.ring_error_mean < b.ring_error_mean;
    };
    const auto key_for = [](const candidate & v,
                            const std::vector<llama_region_ring_region> & rs) {
        return llama_region_ring_layout_string(rs) + "/" +
            std::to_string(v.xc) + "/" + std::to_string(v.xg) + "/" +
            std::to_string(v.xp);
    };
    std::unordered_set<std::string> scored;
    for (const auto & v : out.top) {
        std::vector<llama_region_ring_region> rs;
        if (make_regions(v, m.layers, rs)) {
            scored.insert(key_for(v, rs));
        }
    }

    // Only the first Cycle expands its six-dimensional (G,C,P,XC,XG,XP)
    // search. Later cycles inherit these X values and modify G/C/P only.
    const auto & chunks = first_cycle_chunk_candidates;
    const double invalid = std::numeric_limits<double>::infinity();
    // Profile interpolation is cached once per (device, depth, X); the
    // prefix beam never re-profiles or re-enumerates Chunk sizes.
    std::array<std::vector<std::vector<double>>, 3> service;
    const int kv = m.kv_start + m.tokens / 2;
    for (int dev = 0; dev < 3; ++dev) {
        service[(size_t) dev].resize(chunks.size());
        for (size_t xi = 0; xi < chunks.size(); ++xi) {
            service[(size_t) dev][xi].assign(
                (size_t) m.layers + 1, invalid);
            const int x = chunks[xi];
            if (m.fixed_planner_chunk > 0 &&
                    x != m.fixed_planner_chunk) { continue; }
            if (x > m.tokens) {
                continue; // one effective Chunk; larger X is redundant
            }
            for (int layers = 1; layers <= m.layers; ++layers) {
                double duration_ms = 0.0;
                if (!m.compute_ms((device) dev, layers, x, kv,
                                 duration_ms) ||
                        !std::isfinite(duration_ms) ||
                        duration_ms < 0.0) {
                    continue;
                }
                if (dev == (int) device::PHONE) {
                    double reg_ms = 0.0;
                    if (!phone_registration_cost(
                            m, llama_region_ring_stage_kind::PHONE,
                            layers, x, false, reg_ms)) {
                        continue;
                    }
                    if (!m.phone_autonomous_prebuild) {
                        duration_ms += reg_ms;
                    }
                }
                service[(size_t) dev][xi][(size_t) layers] =
                    duration_ms / x;
            }
        }
    }

    // For non-multiple Chunk sizes each physical boundary may cross multiple
    // producer/consumer intervals. Cache its measured/interpolated cost for
    // each pair of X values, including per-edge startup/serialization.
    // This is the same overlap accounting used by simulate(), not a
    // per-producer-Chunk approximation.
    const auto link_matrix = [&](device src, device dst) {
        std::vector<std::vector<double>> link(
            chunks.size(), std::vector<double>(chunks.size(), invalid));
        for (size_t si = 0; si < chunks.size(); ++si) {
            for (size_t di = 0; di < chunks.size(); ++di) {
                if (chunks[si] > m.tokens || chunks[di] > m.tokens) {
                    continue;
                }
                double cost = 0.0;
                if (region_ring_handoff_ms_per_token(
                        m, src, dst, chunks[si], chunks[di], cost)) {
                    link[si][di] = cost;
                }
            }
        }
        return link;
    };
    const auto pg = link_matrix(device::PHONE, device::GPU);
    const auto gc = link_matrix(device::GPU, device::CPU);
    const auto cp = link_matrix(device::CPU, device::PHONE);

    struct first_cycle_seed {
        int cycles = 0;
        int g = 0;
        int c = 0;
        int p = 0;
        int width = 0;
        int width_slack = 0;
        size_t ci = 0;
        size_t gi = 0;
        size_t pi = 0;
        double first_e = std::numeric_limits<double>::infinity();
        double absolute_proxy_ms = std::numeric_limits<double>::infinity();
        double joint_score = std::numeric_limits<double>::infinity();
        std::array<double, 3> load {};
        std::array<double, 3> links {};
    };
    struct prefix_state {
        std::vector<llama_region_ring_region> regions;
        std::array<double, 3> load {};
        std::array<double, k_runtime_max_cycles> prefix_error {};
        std::array<std::array<double, 3>, k_runtime_max_cycles> prefix_service {};
        double prefix_e_sum = 0.0;
        double width_variance = 0.0;
        double absolute_proxy_ms = std::numeric_limits<double>::infinity();
        double rank = 0.0;
        int min_width = 0;
        int max_width = 0;
    };
    // First Cycle is close to L/N. Subsequent Cycles may differ, but the
    // maximum spread across Cycles is about 25% of average length. The
    // squared-length term below is a *soft* preference inside that range.
    // A wide E-first pool is ranked again by absolute service demand before
    // entering the nonuniform search. No additional device Profile is run.
    // More surviving geometries, Chunk triples and prefix compensations.
    // All are data-only scoring: no additional CPU/CUDA/HTP calibration.
    constexpr size_t k_first_cycle_e_pool_total = 640;
    constexpr size_t k_first_seeds_total = 256;
    constexpr size_t k_seed_geometry_diversity_per_n = 16;
    constexpr size_t k_seed_chunk_diversity = 48;
    constexpr size_t k_prefix_beam_per_seed = 24;
    constexpr size_t k_final_beam_per_seed = 32;

    const auto first_seed_less = [](const first_cycle_seed & a,
                                    const first_cycle_seed & b) {
        return std::tie(a.first_e, a.cycles, a.g, a.c, a.p,
                        a.ci, a.gi, a.pi) <
               std::tie(b.first_e, b.cycles, b.g, b.c, b.p,
                        b.ci, b.gi, b.pi);
    };
    const auto prefix_less = [](const prefix_state & a,
                                const prefix_state & b) {
        // lower_bound requires a strict ordering for the bounded Beam.
        if (a.rank != b.rank) {
            return a.rank < b.rank;
        }
        return a.prefix_e_sum < b.prefix_e_sum;
    };
    std::vector<first_cycle_seed> all_first_cycle_seeds;

    for (int n_cycles = k_runtime_min_cycles; n_cycles <= k_runtime_max_cycles; ++n_cycles) {
        const int avg_low = m.layers / n_cycles;
        const int avg_high =
            (m.layers + n_cycles - 1) / n_cycles;
        if (avg_low < 4) {
            continue;
        }
        const int spread = std::max(2, (avg_high + 3) / 4);
        const int width_low = std::max(4, avg_low - spread);
        const int width_high =
            std::min(avg_high + spread,
                     m.layers - (n_cycles - 1) * 4);
        struct first_geometry {
            int width = 0;
            int g = 0;
            int c = 0;
            int p = 0;
        };
        std::vector<first_geometry> geometries;
        for (int width = width_low; width <= width_high; ++width) {
            const int remaining = m.layers - width;
            const int min_other = std::max(
                width_low, width - spread);
            const int max_other = std::min(
                width_high, width + spread);
            if (remaining < (n_cycles - 1) * min_other ||
                remaining > (n_cycles - 1) * max_other ||
                remaining < (n_cycles - 1) *
                    (width - k_runtime_later_width_delta_layers) ||
                remaining > (n_cycles - 1) *
                    (width + k_runtime_later_width_delta_layers)) {
                continue;
            }
            for (int p = 1; p <= width - 2; ++p) {
                for (int g = 1; g < width - p; ++g) {
                    geometries.push_back(
                        {width, g, width - p - g, p});
                }
            }
        }
        if (geometries.empty()) {
            continue;
        }

        // Memory-first E search: a legal later-width completion must exist
        // whose alternating GPU Bank maxima plus KV fit the GPU budget.
        // For GPU memory, G=1 for all later Cycles is always optimal; find
        // the minimum over the SAME width limits used by the real Beam.
        // No six-dimensional E candidate is scored until this GPU check.
        const size_t n_x = chunks.size();
        std::vector<uint8_t> first_gpu_ok(
            geometries.size() * n_x, (uint8_t) 0);
        for (size_t si = 0; si < geometries.size(); ++si) {
            const auto & shape = geometries[si];
            gpu_prefix_memory_bound min_full_gpu;
            const bool gpu_continuation_possible =
                gpu_minimum_complete_first_cycle_memory(
                    m, shape.g, shape.c, shape.p, n_cycles,
                    width_low, width_high, spread, min_full_gpu);
            // G1 runs in Bank A. The first later GPU Region starts at
            // shape.width and must occupy Bank B. Reserve at least THAT
            // layer's weight for B before testing Bank A's headroom.
            // The completed full-Plan gate checks BOTH exact Bank peaks.
            size_t first_gpu_weight = 0;
            size_t future_bank_min_weight = 0;
            const bool first_weight_known =
                !m.gpu_weight_streaming ||
                (m.gpu_region_weight_bytes &&
                 shape.width < m.layers &&
                 m.gpu_region_weight_bytes(
                     0, shape.g, first_gpu_weight) &&
                 first_gpu_weight > 0 &&
                 m.gpu_region_weight_bytes(
                     shape.width, shape.width + 1,
                     future_bank_min_weight) &&
                 future_bank_min_weight > 0);
            bool any_gpu_xg = false;
            for (size_t gi = 0; gi < n_x; ++gi) {
                if (chunks[gi] > m.tokens) {
                    continue;
                }
                const long double scratch =
                    m.slot_pool > 0 ?
                    (long double) m.slot_pool * chunks[gi] *
                        m.hidden * sizeof(float) * 3 : 0.0L;
                const long double one_bank_capacity =
                    m.gpu_weight_streaming ?
                    gpu_streamed_single_bank_capacity_bytes(
                        m, shape.g + n_cycles - 1, chunks[gi],
                        (long double) future_bank_min_weight) : 0.0L;
                const bool first_bank_ok =
                    !m.gpu_weight_streaming ||
                    (first_weight_known && one_bank_capacity > 0.0L &&
                     (long double) first_gpu_weight < one_bank_capacity);
                if (!first_bank_ok) {
                    ++out.first_cycle_single_bank_pruned;
                }
                const long double cuda_extra =
                    m.gpu_weight_streaming ?
                    gpu_cuda_additional_reserve_bytes(
                        m, chunks[gi]) : 0.0L;
                const bool fits =
                    first_bank_ok && gpu_continuation_possible &&
                    (m.gpu_memory_budget_bytes <= 0.0L ||
                     min_full_gpu.total_min_bytes + scratch + cuda_extra <=
                         m.gpu_memory_budget_bytes);
                if (fits) {
                    first_gpu_ok[si * n_x + gi] = 1;
                    any_gpu_xg = true;
                } else {
                    ++out.first_cycle_gpu_pairs_pruned;
                }
            }
            if (!any_gpu_xg) {
                ++out.first_cycle_gpu_shapes_pruned;
            }
        }

        // A 4-point anchor search supplies a *safe* initial E cutoff:
        // the dense grid contains every anchor, hence its minimum E cannot
        // be greater than the anchor minimum. No seed in the final
        // (E_min + margin) window can be pruned by this preliminary bound.
        std::vector<size_t> anchors;
        for (int x : {32, 64, 96, 128}) {
            if (m.fixed_planner_chunk > 0 &&
                    x != m.fixed_planner_chunk) { continue; }
            const auto it = std::find(
                chunks.begin(), chunks.end(), x);
            if (it != chunks.end() && x <= m.tokens) {
                anchors.push_back((size_t) (it - chunks.begin()));
            }
        }
        double anchor_min_e = invalid;
        for (size_t si = 0; si < geometries.size(); ++si) {
            const auto & shape = geometries[si];
            for (size_t ci : anchors) {
                const double A =
                    service[(size_t) device::CPU][ci][(size_t) shape.c];
                if (!std::isfinite(A)) { continue; }
                for (size_t gi : anchors) {
                    if (!first_gpu_ok[si * n_x + gi]) {
                        continue;
                    }
                    const double B =
                        service[(size_t) device::GPU][gi][(size_t) shape.g];
                    if (!std::isfinite(B)) { continue; }
                    for (size_t pi : anchors) {
                        const double D =
                            service[(size_t) device::PHONE][pi][(size_t) shape.p];
                        const std::array<double, 3> load {A, B, D};
                        const std::array<double, 3> links {
                            pg[pi][gi], gc[gi][ci], cp[ci][pi]
                        };
                        const double E =
                            prefix_cycle_max_error(load, links, 1);
                        if (std::isfinite(E)) {
                            anchor_min_e = std::min(anchor_min_e, E);
                        }
                    }
                }
            }
        }
        const double initial_e_limit = std::isfinite(anchor_min_e) ?
            std::min(1.0, anchor_min_e + e_margin) : 1.0;

        // E1 couples XG/XP, E2 couples XC/XG, E3 couples XP/XC.
        // Precompute E1/E3 bitsets and intersect them only after E2 passes.
        // With 17 X choices this fits in one 64-bit word and avoids
        // materializing thousands of doomed six-dimensional candidates.
        // Bounded streaming summaries, not early per-shape Top-3 pruning.
        // Every E-admissible six-dimensional combination is inspected.
        std::vector<first_cycle_seed> best_by_geometry(geometries.size());
        std::vector<first_cycle_seed> best_by_chunk(n_x * n_x * n_x);
        std::priority_queue<first_cycle_seed,
                            std::vector<first_cycle_seed>,
                            decltype(first_seed_less)> best_by_e(first_seed_less);
        double cycle_e_min = invalid;

        for (size_t si = 0; si < geometries.size(); ++si) {
            const auto & shape = geometries[si];
            std::vector<uint64_t> e1_mask(n_x, 0);
            std::vector<uint64_t> e3_mask(n_x, 0);

            for (size_t gi = 0; gi < n_x; ++gi) {
                if (!first_gpu_ok[si * n_x + gi]) {
                    continue;
                }
                const double B =
                    service[(size_t) device::GPU][gi][(size_t) shape.g];
                if (!std::isfinite(B)) { continue; }
                for (size_t pi = 0; pi < n_x; ++pi) {
                    const double D =
                        service[(size_t) device::PHONE][pi][(size_t) shape.p];
                    if (std::isfinite(D) && std::isfinite(pg[pi][gi]) &&
                        relative_ring_mismatch(
                            B, D + pg[pi][gi]) <= initial_e_limit) {
                        e1_mask[gi] |= (uint64_t) 1 << pi;
                    }
                }
            }
            for (size_t ci = 0; ci < n_x; ++ci) {
                const double A =
                    service[(size_t) device::CPU][ci][(size_t) shape.c];
                if (!std::isfinite(A)) { continue; }
                for (size_t pi = 0; pi < n_x; ++pi) {
                    const double D =
                        service[(size_t) device::PHONE][pi][(size_t) shape.p];
                    if (std::isfinite(D) && std::isfinite(cp[ci][pi]) &&
                        relative_ring_mismatch(
                            D, A + cp[ci][pi]) <= initial_e_limit) {
                        e3_mask[ci] |= (uint64_t) 1 << pi;
                    }
                }
            }

            for (size_t ci = 0; ci < n_x; ++ci) {
                const double A =
                    service[(size_t) device::CPU][ci][(size_t) shape.c];
                if (!std::isfinite(A) || e3_mask[ci] == 0) {
                    continue;
                }
                for (size_t gi = 0; gi < n_x; ++gi) {
                    if (!first_gpu_ok[si * n_x + gi]) {
                        continue;
                    }
                    const double B =
                        service[(size_t) device::GPU][gi][(size_t) shape.g];
                    if (!std::isfinite(B) || e1_mask[gi] == 0 ||
                        !std::isfinite(gc[gi][ci])) {
                        continue;
                    }
                    const double e2 = relative_ring_mismatch(
                        A, B + gc[gi][ci]);
                    if (e2 > initial_e_limit) {
                        continue;
                    }
                    const uint64_t eligible =
                        e1_mask[gi] & e3_mask[ci];
                    if (!eligible) {
                        continue;
                    }

                    for (size_t pi = 0; pi < n_x; ++pi) {
                        if ((eligible & ((uint64_t) 1 << pi)) == 0) {
                            continue;
                        }
                        const double D =
                            service[(size_t) device::PHONE][pi][(size_t) shape.p];
                        first_cycle_seed seed;
                        seed.cycles = n_cycles;
                        seed.g = shape.g;
                        seed.c = shape.c;
                        seed.p = shape.p;
                        seed.width = shape.width;
                        seed.width_slack = spread;
                        seed.ci = ci;
                        seed.gi = gi;
                        seed.pi = pi;
                        seed.load = {A, B, D};
                        seed.links = {pg[pi][gi], gc[gi][ci], cp[ci][pi]};
                        seed.first_e = prefix_cycle_max_error(
                            seed.load, seed.links, 1);
                        if (!std::isfinite(seed.first_e)) {
                            continue;
                        }
                        ++out.first_cycle_profiled;
                        cycle_e_min = std::min(cycle_e_min, seed.first_e);
                        if (first_seed_less(seed, best_by_geometry[si])) {
                            best_by_geometry[si] = seed;
                        }
                        const size_t xkey = (ci * n_x + gi) * n_x + pi;
                        if (first_seed_less(seed, best_by_chunk[xkey])) {
                            best_by_chunk[xkey] = seed;
                        }
                        // Preserve the global lowest-E candidates as well
                        // as the best per geometry and per Chunk triple.
                        if (best_by_e.size() < k_first_cycle_e_pool_total) {
                            best_by_e.push(seed);
                        } else if (first_seed_less(seed, best_by_e.top())) {
                            best_by_e.pop();
                            best_by_e.push(seed);
                        }
                    }
                }
            }
        }

        if (!std::isfinite(cycle_e_min)) {
            continue;
        }
        out.first_cycle_e_min =
            std::min(out.first_cycle_e_min, cycle_e_min);
        const double seed_e_limit = std::min(1.0, cycle_e_min + e_margin);
        std::unordered_set<std::string> seen_seed_keys;
        const auto remember = [&](const first_cycle_seed & seed) {
            if (!std::isfinite(seed.first_e) ||
                    seed.first_e > seed_e_limit + 1e-12) {
                return;
            }
            const std::string key =
                std::to_string(seed.cycles) + "/" +
                std::to_string(seed.g) + "/" +
                std::to_string(seed.c) + "/" +
                std::to_string(seed.p) + "/" +
                std::to_string(seed.ci) + "/" +
                std::to_string(seed.gi) + "/" +
                std::to_string(seed.pi);
            if (seen_seed_keys.insert(key).second) {
                all_first_cycle_seeds.push_back(seed);
            }
        };
        for (const auto & seed : best_by_geometry) {
            remember(seed);
        }
        for (const auto & seed : best_by_chunk) {
            remember(seed);
        }
        while (!best_by_e.empty()) {
            remember(best_by_e.top());
            best_by_e.pop();
        }
    }

    // Pass 1: E-first screening. Keep up to 640 seeds, with basic
    // coverage of Cycle counts, first-Cycle geometries and Chunk triples.
    // We do not materialize every six-dimensional candidate: the streaming
    // E window, per-geometry/per-Chunk representatives and bounded E heaps
    // above are still the inputs to this pool.
    std::sort(all_first_cycle_seeds.begin(),
              all_first_cycle_seeds.end(), first_seed_less);
    const auto shape_key = [](const first_cycle_seed & v) {
        return std::to_string(v.cycles) + "/" +
               std::to_string(v.g) + "/" +
               std::to_string(v.c) + "/" + std::to_string(v.p);
    };
    const auto chunk_key = [](const first_cycle_seed & v) {
        return std::to_string(v.ci) + "/" +
               std::to_string(v.gi) + "/" + std::to_string(v.pi);
    };
    std::vector<size_t> e_pool_indices;
    std::vector<uint8_t> e_pool_taken(
        all_first_cycle_seeds.size(), (uint8_t) 0);
    std::unordered_set<std::string> e_pool_shapes;
    std::unordered_set<std::string> e_pool_chunks;
    std::array<size_t, k_runtime_max_cycles + 1> e_pool_distinct_shapes {};
    const auto take_e_pool = [&](size_t index) {
        if (e_pool_indices.size() >= k_first_cycle_e_pool_total ||
                e_pool_taken[index]) {
            return;
        }
        e_pool_taken[index] = 1;
        e_pool_indices.push_back(index);
        const auto & v = all_first_cycle_seeds[index];
        if (e_pool_shapes.insert(shape_key(v)).second) {
            ++e_pool_distinct_shapes[(size_t) v.cycles];
        }
        e_pool_chunks.insert(chunk_key(v));
    };
    for (int n = k_runtime_min_cycles; n <= k_runtime_max_cycles; ++n) {
        for (size_t i = 0; i < all_first_cycle_seeds.size(); ++i) {
            if (all_first_cycle_seeds[i].cycles == n) {
                take_e_pool(i);
                break;
            }
        }
    }
    for (int n = k_runtime_min_cycles; n <= k_runtime_max_cycles; ++n) {
        for (size_t i = 0; i < all_first_cycle_seeds.size() &&
                e_pool_distinct_shapes[(size_t) n] <
                    k_seed_geometry_diversity_per_n; ++i) {
            const auto & v = all_first_cycle_seeds[i];
            if (v.cycles == n &&
                    e_pool_shapes.count(shape_key(v)) == 0) {
                take_e_pool(i);
            }
        }
    }
    for (size_t i = 0; i < all_first_cycle_seeds.size() &&
            e_pool_chunks.size() < k_seed_chunk_diversity; ++i) {
        if (e_pool_chunks.count(chunk_key(all_first_cycle_seeds[i])) == 0) {
            take_e_pool(i);
        }
    }
    for (size_t i = 0; i < all_first_cycle_seeds.size() &&
            e_pool_indices.size() < k_first_cycle_e_pool_total; ++i) {
        take_e_pool(i);
    }

    // Pass 2: each seed's first-Cycle service costs are projected across
    // its requested Cycle count, charging all required C2P/P2G and G2C
    // boundaries. This ABS value is a cheap proxy for sorting, not a
    // completed-layout prediction: later Cycles can compensate the first.
    std::vector<first_cycle_seed> e_pool;
    e_pool.reserve(e_pool_indices.size());
    for (size_t index : e_pool_indices) {
        first_cycle_seed seed = all_first_cycle_seeds[index];
        std::array<double, 3> projected = seed.load;
        for (double & v : projected) {
            v *= seed.cycles;
        }
        seed.absolute_proxy_ms = region_ring_absolute_service_proxy_ms(
            m, seed.cycles, projected, seed.links);
        if (std::isfinite(seed.absolute_proxy_ms)) {
            e_pool.push_back(std::move(seed));
        }
    }
    out.first_cycle_e_pool = e_pool.size();

    std::vector<size_t> chosen;
    std::vector<const char *> chosen_reasons;
    if (!e_pool.empty()) {
        std::vector<double> e_values, absolute_values;
        e_values.reserve(e_pool.size());
        absolute_values.reserve(e_pool.size());
        for (const auto & seed : e_pool) {
            e_values.push_back(seed.first_e);
            absolute_values.push_back(seed.absolute_proxy_ms);
        }
        std::sort(e_values.begin(), e_values.end());
        std::sort(absolute_values.begin(), absolute_values.end());
        const size_t p90 = 9 * (e_pool.size() - 1) / 10;
        for (auto & seed : e_pool) {
            seed.joint_score = region_ring_e_absolute_score(
                seed.first_e, seed.absolute_proxy_ms,
                e_values.front(), e_values[p90],
                absolute_values.front(), absolute_values[p90]);
        }

        std::vector<size_t> by_e, by_absolute, by_joint;
        for (size_t i = 0; i < e_pool.size(); ++i) {
            by_e.push_back(i);
        }
        by_absolute = by_e;
        by_joint = by_e;
        std::sort(by_e.begin(), by_e.end(),
            [&](size_t a, size_t b) {
                return first_seed_less(e_pool[a], e_pool[b]);
            });
        std::sort(by_absolute.begin(), by_absolute.end(),
            [&](size_t a, size_t b) {
                if (e_pool[a].absolute_proxy_ms !=
                        e_pool[b].absolute_proxy_ms) {
                    return e_pool[a].absolute_proxy_ms <
                           e_pool[b].absolute_proxy_ms;
                }
                return first_seed_less(e_pool[a], e_pool[b]);
            });
        std::sort(by_joint.begin(), by_joint.end(),
            [&](size_t a, size_t b) {
                if (e_pool[a].joint_score != e_pool[b].joint_score) {
                    return e_pool[a].joint_score < e_pool[b].joint_score;
                }
                return first_seed_less(e_pool[a], e_pool[b]);
            });

        std::unordered_set<size_t> chosen_indices;
        std::unordered_set<std::string> chosen_shapes;
        std::unordered_set<std::string> chosen_chunks;
        std::array<size_t, k_runtime_max_cycles + 1> distinct_shapes_per_cycle {};
        const auto choose = [&](size_t i, const char * reason) {
            if (chosen.size() >= k_first_seeds_total ||
                    !chosen_indices.insert(i).second) {
                return;
            }
            chosen.push_back(i);
            chosen_reasons.push_back(reason);
            const auto & v = e_pool[i];
            if (chosen_shapes.insert(shape_key(v)).second) {
                ++distinct_shapes_per_cycle[(size_t) v.cycles];
            }
            chosen_chunks.insert(chunk_key(v));
        };

        // Never lose the best-E and best-absolute seeds for a feasible Cycle
        // count, even when their combined score is mediocre.
        for (int n = k_runtime_min_cycles; n <= k_runtime_max_cycles; ++n) {
            for (size_t i : by_e) {
                if (e_pool[i].cycles == n) {
                    choose(i, "CYCLE_BEST_E");
                    break;
                }
            }
            for (size_t i : by_absolute) {
                if (e_pool[i].cycles == n) {
                    choose(i, "CYCLE_BEST_ABSOLUTE");
                    break;
                }
            }
        }
        for (int n = k_runtime_min_cycles; n <= k_runtime_max_cycles; ++n) {
            for (size_t i : by_joint) {
                if (chosen.size() >= k_first_seeds_total ||
                        distinct_shapes_per_cycle[(size_t) n] >=
                            k_seed_geometry_diversity_per_n) {
                    break;
                }
                const auto & v = e_pool[i];
                if (v.cycles == n &&
                        chosen_shapes.count(shape_key(v)) == 0) {
                    choose(i, "GEOMETRY_DIVERSITY");
                }
            }
        }
        for (size_t i : by_joint) {
            if (chosen.size() >= k_first_seeds_total ||
                    chosen_chunks.size() >= k_seed_chunk_diversity) {
                break;
            }
            if (chosen_chunks.count(chunk_key(e_pool[i])) == 0) {
                choose(i, "CHUNK_DIVERSITY");
            }
        }
        for (size_t i : by_joint) {
            if (chosen.size() >= k_first_seeds_total) {
                break;
            }
            choose(i, "E_ABSOLUTE_SCORE");
        }
    }
    out.first_cycle_selected = chosen.size();
    out.first_cycle_seeds.reserve(chosen.size());

    for (size_t selected_i = 0; selected_i < chosen.size(); ++selected_i) {
        const auto & seed = e_pool[chosen[selected_i]];
        auto & trace = out.first_cycle_seeds.emplace_back();
        trace.selection_rank = selected_i + 1;
        trace.selection_reason = chosen_reasons[selected_i];
        trace.cycles = seed.cycles;
        trace.g = seed.g;
        trace.c = seed.c;
        trace.p = seed.p;
        trace.width = seed.width;
        trace.xc = chunks[seed.ci];
        trace.xg = chunks[seed.gi];
        trace.xp = chunks[seed.pi];
        trace.first_e = seed.first_e;
        trace.first_absolute_proxy_ms = seed.absolute_proxy_ms;
        trace.first_joint_score = seed.joint_score;
        trace.first_service_mspt = seed.load;
        trace.first_handoff_mspt = seed.links;
        const int n_cycles = seed.cycles;
        const std::vector<llama_region_ring_region> first_regions {
            {device::GPU, 0, seed.g},
            {device::CPU, seed.g, seed.g + seed.c},
            {device::PHONE, seed.g + seed.c, seed.width}
        };
        gpu_prefix_memory_bound bound;
        if (gpu_prefix_memory_feasible(
                m, first_regions, n_cycles, chunks[seed.gi], &bound)) {
            trace.gpu_bank0_min_bytes = bound.bank0_bytes;
            trace.gpu_bank1_min_bytes = bound.bank1_bytes;
            trace.gpu_single_bank_capacity_bytes =
                bound.single_bank_capacity_bytes;
            trace.gpu_bank1_capacity_bytes =
                bound.bank1_capacity_bytes;
            trace.gpu_kv_min_bytes = bound.gpu_kv_min_bytes;
            trace.gpu_peak_min_bytes = bound.total_min_bytes;
            trace.gpu_budget_bytes = bound.budget_bytes;
            const int avg_low_for_gpu = m.layers / n_cycles;
            const int avg_high_for_gpu =
                (m.layers + n_cycles - 1) / n_cycles;
            const int width_low_for_gpu =
                std::max(4, avg_low_for_gpu - seed.width_slack);
            const int width_high_for_gpu =
                std::min(avg_high_for_gpu + seed.width_slack,
                         m.layers - (n_cycles - 1) * 4);
            gpu_prefix_memory_bound best_gpu_only;
            if (gpu_minimum_complete_first_cycle_memory(
                    m, seed.g, seed.c, seed.p, n_cycles,
                    width_low_for_gpu, width_high_for_gpu,
                    seed.width_slack, best_gpu_only)) {
                trace.gpu_full_possible_min_bytes =
                    best_gpu_only.total_min_bytes +
                    bound.scratch_bytes + bound.cuda_extra_bytes;
            }
        }
        const int avg_low = m.layers / n_cycles;
        const int avg_high = (m.layers + n_cycles - 1) / n_cycles;
        const int spread = std::max(2, (avg_high + 3) / 4);
        const int width_low = std::max(4, avg_low - spread);
        const int width_high =
            std::min(avg_high + spread, m.layers - (n_cycles - 1) * 4);
        prefix_state initial;
        initial.regions.emplace_back(
            device::GPU, 0, seed.g);
        initial.regions.emplace_back(
            device::CPU, seed.g, seed.g + seed.c);
        initial.regions.emplace_back(
            device::PHONE, seed.g + seed.c, seed.width);
        initial.load = seed.load;
        initial.prefix_error[0] = seed.first_e;
        initial.prefix_service[0] = seed.load;
        initial.prefix_e_sum = seed.first_e;
        initial.rank = prefix_balanced_rank(
            seed.load, seed.load, seed.links,
            1, n_cycles, 0.0);
        initial.min_width = seed.width;
        initial.max_width = seed.width;
        std::vector<prefix_state> beam { std::move(initial) };

        for (int completed = 1;
                completed < n_cycles && !beam.empty(); ++completed) {
            std::vector<prefix_state> expanded;
            for (const auto & state : beam) {
                const int begin = state.regions.back().layer_end;
                const int remain = m.layers - begin;
                const int later = n_cycles - completed - 1;
                const int next_min_width = std::max({
                    width_low, state.max_width - seed.width_slack,
                    seed.width - k_runtime_later_width_delta_layers
                });
                const int next_max_width = std::min({
                    width_high, state.min_width + seed.width_slack,
                    seed.width + k_runtime_later_width_delta_layers
                });
                for (int width = next_min_width;
                        width <= next_max_width; ++width) {
                    const int rest = remain - width;
                    if (rest < later * width_low ||
                            rest > later * width_high ||
                            (later == 0 && rest != 0)) {
                        continue;
                    }
                    const int new_min =
                        std::min(state.min_width, width);
                    const int new_max =
                        std::max(state.max_width, width);
                    if (new_max - new_min > seed.width_slack) {
                        continue;
                    }
                    const int later_min = std::max(
                        width_low,
                        new_max - seed.width_slack);
                    const int later_max = std::min(
                        width_high,
                        new_min + seed.width_slack);
                    if (rest < later * later_min ||
                            rest > later * later_max) {
                        continue;
                    }

                    for (int p = std::max(
                            1, seed.p - k_runtime_later_device_delta_layers);
                            p <= std::min(
                                width - 2,
                                seed.p + k_runtime_later_device_delta_layers);
                            ++p) {
                        for (int g = std::max(
                                1, seed.g - k_runtime_later_device_delta_layers);
                                g < width - p &&
                                g <= seed.g + k_runtime_later_device_delta_layers;
                                ++g) {
                            const int c = width - p - g;
                            if (std::abs(c - seed.c) >
                                    k_runtime_later_device_delta_layers) {
                                ++out.prefix_micro_pruned;
                                continue;
                            }
                            const std::array<double, 3> extra {{
                                service[(size_t) device::CPU][seed.ci][(size_t) c],
                                service[(size_t) device::GPU][seed.gi][(size_t) g],
                                service[(size_t) device::PHONE][seed.pi][(size_t) p]
                            }};
                            if (!std::isfinite(extra[0]) ||
                                    !std::isfinite(extra[1]) ||
                                    !std::isfinite(extra[2])) {
                                continue;
                            }
                            ++out.prefix_expanded;
                            prefix_state next = state;
                            for (size_t i = 0; i < 3; ++i) {
                                next.load[i] += extra[i];
                            }
                            const double prefix_e =
                                prefix_cycle_max_error(
                                    next.load, seed.links,
                                    completed + 1);
                            if (!std::isfinite(prefix_e)) {
                                continue;
                            }
                            next.prefix_e_sum += prefix_e;
                            next.prefix_error[(size_t) completed] =
                                prefix_e;
                            next.prefix_service[(size_t) completed] =
                                next.load;
                            const double relative_width =
                                (double) (width - seed.width) /
                                seed.width;
                            next.width_variance +=
                                relative_width * relative_width;
                            next.rank = prefix_balanced_rank(
                                extra, next.load, seed.links,
                                completed + 1, n_cycles,
                                next.width_variance);
                            if (!std::isfinite(next.rank)) {
                                continue;
                            }
                            next.min_width = new_min;
                            next.max_width = new_max;
                            next.regions.emplace_back(
                                device::GPU, begin, begin + g);
                            next.regions.emplace_back(
                                device::CPU,
                                begin + g, begin + g + c);
                            next.regions.emplace_back(
                                device::PHONE,
                                begin + g + c, begin + width);

                            // Re-evaluate the two CUDA Bank maxima on every
                            // prefix before E-ranking the next Beam.
                            if (!gpu_prefix_memory_feasible(
                                    m, next.regions, n_cycles,
                                    chunks[seed.gi])) {
                                ++out.prefix_gpu_memory_pruned;
                                ++trace.gpu_prefix_pruned;
                                continue;
                            }

                            // The terminal Cycle can be checked against the
                            // exact CPU/Phone/GPU memory budget BEFORE a
                            // low-E but impossible layout occupies the Beam.
                            if (completed == n_cycles - 1 &&
                                    (m.memory_feasible ||
                                     m.region_memory_feasible)) {
                                candidate full;
                                full.cycles = n_cycles;
                                full.g = seed.g;
                                full.c = seed.c;
                                full.p = seed.p;
                                full.xc = chunks[seed.ci];
                                full.xg = chunks[seed.gi];
                                full.xp = chunks[seed.pi];
                                full.concrete_regions = next.regions;
                                if ((m.memory_feasible &&
                                        !m.memory_feasible(full)) ||
                                        (m.region_memory_feasible &&
                                         !m.region_memory_feasible(
                                             next.regions))) {
                                    ++out.prefix_full_memory_pruned;
                                    ++trace.memory_prebeam_rejected;
                                    continue;
                                }
                            }

                            // Intermediate Cycles retain Beam=24 by the
                            // cumulative/stage E rank. The last Cycle is
                            // complete: allow a wider pool and rank by both
                            // absolute work and final accumulated E.
                            if (completed + 1 == n_cycles) {
                                next.absolute_proxy_ms =
                                    region_ring_absolute_service_proxy_ms(
                                        m, n_cycles, next.load, seed.links);
                                if (std::isfinite(next.absolute_proxy_ms)) {
                                    expanded.push_back(std::move(next));
                                }
                            } else if (expanded.size() < k_prefix_beam_per_seed ||
                                    prefix_less(next, expanded.back())) {
                                const auto pos = std::lower_bound(
                                    expanded.begin(), expanded.end(),
                                    next, prefix_less);
                                expanded.insert(pos, std::move(next));
                                if (expanded.size() > k_prefix_beam_per_seed) {
                                    expanded.pop_back();
                                }
                            }
                        }
                    }
                }
            }
            if (completed + 1 == n_cycles &&
                    expanded.size() > k_final_beam_per_seed) {
                std::vector<double> e_values, absolute_values;
                e_values.reserve(expanded.size());
                absolute_values.reserve(expanded.size());
                for (const auto & state : expanded) {
                    e_values.push_back(
                        state.prefix_error[(size_t) completed]);
                    absolute_values.push_back(state.absolute_proxy_ms);
                }
                std::sort(e_values.begin(), e_values.end());
                std::sort(absolute_values.begin(), absolute_values.end());
                const size_t p90 = 9 * (expanded.size() - 1) / 10;
                for (auto & state : expanded) {
                    state.rank = region_ring_e_absolute_score(
                        state.prefix_error[(size_t) completed],
                        state.absolute_proxy_ms,
                        e_values.front(), e_values[p90],
                        absolute_values.front(), absolute_values[p90]);
                }

                std::vector<size_t> by_joint;
                by_joint.reserve(expanded.size());
                size_t best_e = 0, best_absolute = 0;
                for (size_t i = 0; i < expanded.size(); ++i) {
                    by_joint.push_back(i);
                    if (expanded[i].prefix_error[(size_t) completed] <
                            expanded[best_e].prefix_error[(size_t) completed]) {
                        best_e = i;
                    }
                    if (expanded[i].absolute_proxy_ms <
                            expanded[best_absolute].absolute_proxy_ms) {
                        best_absolute = i;
                    }
                }
                std::stable_sort(by_joint.begin(), by_joint.end(),
                    [&](size_t a, size_t b) {
                        return prefix_less(expanded[a], expanded[b]);
                    });
                std::vector<size_t> keep {best_e};
                if (best_absolute != best_e) {
                    keep.push_back(best_absolute);
                }
                for (size_t index : by_joint) {
                    if (keep.size() >= k_final_beam_per_seed) {
                        break;
                    }
                    if (index != best_e && index != best_absolute) {
                        keep.push_back(index);
                    }
                }
                std::vector<prefix_state> finalists;
                finalists.reserve(keep.size());
                for (size_t index : keep) {
                    finalists.push_back(std::move(expanded[index]));
                }
                beam.swap(finalists);
            } else {
                beam.swap(expanded);
            }
        }

        for (const auto & state : beam) {
            if (state.regions.size() !=
                    (size_t) (3 * n_cycles) ||
                    state.regions.back().layer_end != m.layers ||
                    !llama_region_ring_apply_topology_compatible(
                        state.regions, m.layers)) {
                continue;
            }
            ++out.prefix_completed;
            ++trace.completed;
            candidate proposal;
            proposal.cycles = n_cycles;
            proposal.g = seed.g;
            proposal.c = seed.c;
            proposal.p = seed.p;
            proposal.xc = chunks[seed.ci];
            proposal.xg = chunks[seed.gi];
            proposal.xp = chunks[seed.pi];
            proposal.concrete_regions = state.regions;
            proposal.prefix_cycles = n_cycles;
            proposal.prefix_error = state.prefix_error;
            proposal.prefix_service = state.prefix_service;
            if (!scored.insert(
                    key_for(proposal, state.regions)).second) {
                ++trace.duplicates;
                continue;
            }
            ++out.enumerated;
            if ((m.memory_feasible &&
                    !m.memory_feasible(proposal)) ||
                    (m.region_memory_feasible &&
                     !m.region_memory_feasible(state.regions))) {
                ++out.rejected_memory;
                ++trace.rejected_memory;
                continue;
            }
            if (!estimate_region_ring_balance(
                    m, state.regions, proposal)) {
                ++out.rejected_profile;
                ++trace.rejected_profile;
                continue;
            }
            ++out.profiled;
            ++out.nonuniform_profiled;
            // Do not reject a compensated layout just because its
            // final E is a little worse than a uniform seed's E.
            // The complete DAG simulator is the final authority.
            std::string why;
            if (!simulate(
                    m, state.regions, proposal, &why)) {
                ++out.rejected_deadlock;
                ++trace.rejected_dag;
                continue;
            }
            ++out.simulated;
            ++out.nonuniform_simulated;
            ++out.shortlisted;
            ++trace.simulated;
            if (proposal.wall_ms < trace.best_predicted_ms) {
                trace.best_predicted_ms = proposal.wall_ms;
                trace.best_final_e = proposal.ring_error_max;
                trace.best_prefix_e =
                    proposal.prefix_error[(size_t) n_cycles - 1];
                trace.best_layout =
                    llama_region_ring_layout_string(state.regions);
                gpu_prefix_memory_bound full_gpu;
                if (gpu_prefix_memory_feasible(
                        m, state.regions, n_cycles,
                        chunks[seed.gi], &full_gpu)) {
                    trace.best_bank0_peak_bytes = full_gpu.bank0_bytes;
                    trace.best_bank1_peak_bytes = full_gpu.bank1_bytes;
                    trace.best_gpu_kv_bytes = full_gpu.gpu_kv_min_bytes;
                    trace.best_gpu_total_bytes = full_gpu.total_min_bytes;
                }
            }
            out.top.push_back(std::move(proposal));
        }
        }

    // Refine only full G/C/P layouts; existing boundary moves use 3*i.
    refine_runtime_local_candidates(m, out, scored);
    // CPU-optional candidates are introduced after that legacy local pass.
    search_runtime_cpu_optional(m, out, scored);
    // Final local optimization: try C -> C-1/C-2 (including C1 -> C0),
    // giving those layers to the neighboring GPU or HTP Phone. Original
    // candidates remain in the pool and still compete by full DAG wall.
    refine_runtime_cpu_shrink(m, out, scored);
    // Defensive final gate: no uniform/local/CPU-optional family is
    // exempt from later-Cycle micro-adjustment, even if it won by DAG.
    out.top.erase(
        std::remove_if(out.top.begin(), out.top.end(),
            [&](const candidate & c) {
                std::vector<llama_region_ring_region> rs;
                return !make_regions(c, m.layers, rs) ||
                    !runtime_cycle_micro_adjusted(rs);
            }),
        out.top.end());
    std::sort(out.top.begin(), out.top.end(), wall_less);
    if (!out.top.empty()) {
        out.selected = out.top.front();
        out.valid = true;
        // HTP-only GPU-tail refinement derives 1..8 tail layers from
        // these survivors. Keep more complete DAG-safe parents so an
        // individually fast Phone-final plan does not monopolize selection.
        if (out.top.size() > 24) {
            out.top.resize(24);
        }
    }
    return out;
}

// Phase-1 supported search: keep the model's exact Phone regions and
// original CUDA weight count, adjust only CUDA/CPU boundaries inside the
// three 11-layer PC windows. No changes to Chunk, KV, Phone graph UID
// location, final logits ownership, or live output-slot protocol.
struct supported_choice {
    std::vector<llama_region_ring_region> regions;
    candidate estimate;
    int gpu_shift = 0;
};

struct supported_result {
    bool valid = false;
    bool baseline_valid = false;
    supported_choice selected;
    supported_choice baseline;
    size_t enumerated = 0;
    size_t simulated = 0;
    size_t rejected_memory = 0;
    size_t rejected_profile = 0;
    std::vector<supported_choice> top;
};

inline supported_result search_supported_fixed_phone(
        const model & m,
        const std::vector<llama_region_ring_region> & baseline,
        int chunk_tokens) {
    supported_result result;
    if (!llama_region_ring_apply_safe_phone_shape(baseline) ||
            m.layers != 48 || m.tokens <= 0 || chunk_tokens != 64 ||
            m.slot_pool != (int) LLAMA_REGION_RING_SLOT_POOL_SIZE) {
        return result;
    }
    result.baseline.regions = baseline;
    result.baseline.estimate.xc = chunk_tokens;
    result.baseline.estimate.xg = chunk_tokens;
    result.baseline.estimate.xp = chunk_tokens;
    if (!simulate(m,baseline,result.baseline.estimate)) {
        return result;
    }
    result.baseline_valid = true;

    int pc_starts[3] = {};
    int pc_widths[3] = {};
    int baseline_g[3] = {};
    int gpu_total = 0;
    for (int i = 0; i < 3; ++i) {
        const int j = i * 3;
        pc_starts[i] = baseline[j].layer_begin;
        pc_widths[i] = baseline[j + 2].layer_begin - pc_starts[i];
        baseline_g[i] = baseline[j].layer_end -
                        baseline[j].layer_begin;
        gpu_total += baseline_g[i];
    }

    for (int g0 = 1; g0 < pc_widths[0]; ++g0) {
        for (int g1 = 1; g1 < pc_widths[1]; ++g1) {
            const int g2 = gpu_total - g0 - g1;
            if (g2 <= 0 || g2 >= pc_widths[2]) {
                continue;
            }
            const int gs[3] = {g0,g1,g2};
            supported_choice choice;
            choice.regions.reserve(baseline.size());
            for (int i = 0; i < 3; ++i) {
                const int begin = pc_starts[i];
                const int middle = begin + gs[i];
                const int end = begin + pc_widths[i];
                choice.regions.push_back({device::GPU, begin,middle});
                choice.regions.push_back({device::CPU,middle,end});
                choice.regions.push_back(baseline[i*3+2]);
                choice.gpu_shift += std::abs(gs[i]-baseline_g[i]);
            }
            ++result.enumerated;
            if (!llama_region_ring_apply_safe_compatible(
                    baseline,choice.regions)) {
                ++result.rejected_profile;
                continue;
            }
            if (m.region_memory_feasible &&
                    !m.region_memory_feasible(choice.regions)) {
                ++result.rejected_memory;
                continue;
            }
            choice.estimate.xc = chunk_tokens;
            choice.estimate.xg = chunk_tokens;
            choice.estimate.xp = chunk_tokens;
            if (!simulate(m,choice.regions,choice.estimate)) {
                ++result.rejected_profile;
                continue;
            }
            ++result.simulated;
            result.top.push_back(std::move(choice));
        }
    }
    std::sort(result.top.begin(),result.top.end(),
        [](const supported_choice &a,const supported_choice &b) {
            if (std::abs(a.estimate.wall_ms-b.estimate.wall_ms) > 0.05) {
                return a.estimate.wall_ms < b.estimate.wall_ms;
            }
            return a.gpu_shift < b.gpu_shift;
        });
    if (!result.top.empty()) {
        result.selected=result.top.front();
        result.valid=true;
        if (result.top.size()>5) result.top.resize(5);
    }
    return result;
}

// Executable free C/G/P search for the current three-cycle Ring. Each
// candidate first receives the handwritten minimax ring score
// E=max(e1,e2,e3), then all 70 geometries are still run through the exact
// FIFO/KV/dynamic-slot event simulation. This keeps Chunk64, G->C->P ordering
// and final Phone ownership fixed, but does NOT preserve P5 or the old
// CUDA/Phone totals.
// For a 48-layer model, C+G+P=16 and the current Phone contract allows P2..P8.
inline result search_three_cycle_cgp(
        const model & m,
        const std::vector<llama_region_ring_region> & baseline,
        int chunk_tokens) {
    result out;
    if (m.layers < 9 || m.layers % 3 != 0 || m.tokens <= 0 ||
            chunk_tokens != 64 ||
            m.slot_pool != (int) LLAMA_REGION_RING_SLOT_POOL_SIZE ||
            !m.memory_feasible) {
        return out;
    }

    out.baseline.xc = chunk_tokens;
    out.baseline.xg = chunk_tokens;
    out.baseline.xp = chunk_tokens;
    // Only 70 C/G/P geometries exist here, so compute the minimax equation
    // score for every candidate but do not prune any of them. The fixed
    // baseline is slightly non-uniform (C7/G4/P5, C7/G4/P5, C8/G3/P5), so
    // evaluate its concrete three-cycle layout instead of inventing one C/G.
    // Exact FIFO simulation remains exhaustive in APPLY_CGP.
    if (!estimate_region_ring_balance(m, baseline, out.baseline) ||
        !simulate(m, baseline, out.baseline)) {
        return out;
    }
    out.baseline_valid = true;

    const int cycle_width = m.layers / 3;
    const int max_phone = std::min(8, cycle_width - 2);
    for (int p = 2; p <= max_phone; ++p) {
        for (int g = 1; g < cycle_width - p; ++g) {
            const int c = cycle_width - g - p;
            if (c < 1) {
                continue;
            }

            candidate choice;
            choice.cycles = 3;
            choice.c = c;
            choice.g = g;
            choice.p = p;
            choice.tail_c = 0;
            choice.tail_g = 0;
            choice.xc = chunk_tokens;
            choice.xg = chunk_tokens;
            choice.xp = chunk_tokens;
            ++out.enumerated;

            if (!m.memory_feasible(choice)) {
                ++out.rejected_memory;
                continue;
            }

            std::vector<llama_region_ring_region> regions;
            if (!make_regions(choice, m.layers, regions) ||
                    regions.size() != 9 ||
                    !llama_region_ring_apply_topology_compatible(
                        regions, m.layers)) {
                ++out.rejected_profile;
                continue;
            }

            if (!estimate_balance(m, choice)) {
                ++out.rejected_profile;
                continue;
            }
            ++out.profiled;

            std::string reason;
            if (!simulate(m, regions, choice, &reason)) {
                if (reason == "COMPUTE_PROFILE_MISSING" ||
                        reason == "TRANSFER_PROFILE_MISSING" ||
                        reason == "INVALID_MODEL" ||
                        reason == "INVALID_CHUNK") {
                    ++out.rejected_profile;
                } else {
                    ++out.rejected_deadlock;
                }
                continue;
            }
            ++out.simulated;
            out.top.push_back(std::move(choice));
        }
    }

    std::sort(out.top.begin(), out.top.end(),
        [](const candidate & a, const candidate & b) {
            if (std::abs(a.wall_ms - b.wall_ms) > 0.05) {
                return a.wall_ms < b.wall_ms;
            }
            if (std::abs(a.ring_error_max - b.ring_error_max) > 1e-9) {
                return a.ring_error_max < b.ring_error_max;
            }
            if (a.p != b.p) {
                return a.p < b.p;
            }
            return a.g < b.g;
        });
    if (!out.top.empty()) {
        out.selected = out.top.front();
        out.valid = true;
        if (out.top.size() > 5) {
            out.top.resize(5);
        }
    }
    return out;
}

    
// Executable general-topology search. Unlike the research-only search(),
// every candidate uses the same fixed 64-token chunk and shared dynamic
// activation-slot pool as the runtime. Different CPU/CUDA/Phone counts and a PC tail are legal.
// Coarse filtering keeps measured profiling work bounded; selected candidates
// must also survive the exact FIFO/KV/slot event simulation.
inline result search_supported_topology(
        const model & m, int chunk_tokens, int max_simulations = 192) {
    result out;
    if (m.layers < 6 || m.tokens <= 0 || chunk_tokens != 64 ||
            m.slot_pool != (int) LLAMA_REGION_RING_SLOT_POOL_SIZE ||
            max_simulations <= 0) {
        return out;
    }
    std::vector<candidate> coarse;
    for (int cycles = 2; cycles <= 4; ++cycles) {
        for (int c = 2; c <= 12; ++c) {
            for (int g = 1; g <= m.layers - c - 2; ++g) {
                for (int p = 2; p <= 8; ++p) {
                    const int tail = m.layers - cycles * (c + g + p);
                    if (tail < 0 || tail > m.max_tail) {
                        continue;
                    }
                    for (int tail_g = 0; tail_g <= tail; ++tail_g) {
                        candidate choice;
                        choice.cycles = cycles;
                        choice.c = c;
                        choice.g = g;
                        choice.p = p;
                        choice.tail_c = tail - tail_g;
                        choice.tail_g = tail_g;
                        choice.xc = choice.xg = choice.xp = chunk_tokens;
                        std::vector<llama_region_ring_region> regions;
                        if (!make_regions(choice, m.layers, regions) ||
                                !llama_region_ring_apply_topology_compatible(
                                    regions, m.layers)) {
                            continue;
                        }
                        ++out.enumerated;
                        if ((m.memory_feasible && !m.memory_feasible(choice)) ||
                                (m.region_memory_feasible &&
                                 !m.region_memory_feasible(regions))) {
                            ++out.rejected_memory;
                            continue;
                        }
                        if (!estimate_balance(m, choice)) {
                            ++out.rejected_profile;
                            continue;
                        }
                        ++out.profiled;
                        coarse.push_back(std::move(choice));
                    }
                }
            }
        }
    }
    std::sort(coarse.begin(), coarse.end(), [](const candidate & a,
                                               const candidate & b) {
        if (std::abs(a.ring_error_max-b.ring_error_max) > 1e-12) {
            return a.ring_error_max < b.ring_error_max;
        }
        if (a.coarse_ms != b.coarse_ms) {
            return a.coarse_ms < b.coarse_ms;
        }
        return a.ring_error_mean < b.ring_error_mean;
    });
    // Sample different cycle/Phone geometries first, then use the remaining
    // budget for the best-scored layouts. This avoids concentrating all tests
    // in one family of equivalent layer totals.
    std::vector<candidate> shortlist;
    std::vector<std::pair<int,int>> families;
    for (const auto & choice : coarse) {
        const std::pair<int,int> key {choice.cycles, choice.p};
        if (std::find(families.begin(),families.end(),key) != families.end()) {
            continue;
        }
        families.push_back(key);
        shortlist.push_back(choice);
        if ((int) shortlist.size() >= max_simulations / 3) {
            break;
        }
    }
    for (const auto & choice : coarse) {
        if ((int) shortlist.size() >= max_simulations) {
            break;
        }
        const auto same = [&](const candidate & a) {
            return std::make_tuple(a.cycles,a.c,a.g,a.p,a.tail_c,a.tail_g) ==
                   std::make_tuple(choice.cycles,choice.c,choice.g,choice.p,
                                   choice.tail_c,choice.tail_g);
        };
        if (std::any_of(shortlist.begin(),shortlist.end(),same)) {
            continue;
        }
        shortlist.push_back(choice);
    }
    for (auto choice : shortlist) {
        std::vector<llama_region_ring_region> regions;
        if (!make_regions(choice, m.layers, regions)) {
            continue;
        }
        if (!simulate(m, regions, choice)) {
            ++out.rejected_deadlock;
            continue;
        }
        ++out.simulated;
        out.top.push_back(choice);
    }
    std::sort(out.top.begin(),out.top.end(),
              [](const candidate & a,const candidate & b) {
        if (std::abs(a.wall_ms-b.wall_ms) > 0.05) {
            return a.wall_ms < b.wall_ms;
        }
        return a.ring_error_max < b.ring_error_max;
    });
    if (!out.top.empty()) {
        out.selected = out.top.front();
        out.valid = true;
        if (out.top.size() > 5) {
            out.top.resize(5);
        }
    }
    return out;
}

} // namespace llama_ring_planner

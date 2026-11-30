#pragma once

// Experimental CUDA -> CPU -> Phone region ring.  This header is intentionally
// independent of GGML so its task dependencies can be tested in isolation.
#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

enum class llama_region_ring_device : uint8_t {
    CPU = 0,
    GPU = 1,
    PHONE = 2,
};

// Logical Region stage kind. C2P/P2C are boundary layers, not additional
// physical executors: both run through the existing Meta/Phone lane while
// reusing the directional Tensor implementation already present in Meta.
enum class llama_region_ring_stage_kind : uint8_t {
    CPU = 0,
    GPU = 1,
    PHONE = 2,
    C2P = 3,
    P2C = 4,
};

inline constexpr std::array<llama_region_ring_device, 3>
LLAMA_REGION_RING_CYCLE_ORDER = {
    llama_region_ring_device::GPU,
    llama_region_ring_device::CPU,
    llama_region_ring_device::PHONE,
};

// Region Ring production runtime uses one full-ubatch activation buffer per
// boundary and therefore has no producer-credit/slot-count backpressure.
// A value of 0 selects that unbounded mode. Explicit non-zero capacities are
// retained only for deterministic bounded-slot scheduler regression tests.
inline constexpr size_t LLAMA_REGION_RING_SLOT_POOL_SIZE = 0;

// The terminal autonomous Phone Region returns one hidden buffer per token,
// just like an intermediate Region. The legacy final Meta graph still writes
// logits directly and does not need a host output buffer.
// Full-model graph budgets are much larger than an isolated Phone Region.
// Every registered Chunk keeps its own Scheduler, whose metadata scratch
// allocation scales with max_nodes * GGML_SCHED_MAX_SPLIT_INPUTS. Reserve two
// virtual layers for stage inputs/outputs while scaling for Region depth.
// A 1024-node floor retained too much Scheduler scratch for 24 registered
// Graphs at XP=48, even though the individual 1/2-layer Qwen3 Graphs are
// much smaller. Keep a 640-node minimum and preserve depth scaling, rather
// than forcing a larger XP (which would bias the Planner's ranking).
// Only the opt-in autonomous-final Qwen3 runtime selects this budget.
inline size_t llama_region_ring_phone_autonomous_graph_max_nodes(
        size_t full_max_nodes, size_t model_layers, size_t stage_layers) {
    if (model_layers == 0 || stage_layers == 0 ||
            stage_layers >= model_layers) {
        return full_max_nodes;
    }
    const size_t weighted_layers = stage_layers +
        std::min<size_t>(2, model_layers - stage_layers);
    const size_t scaled = (full_max_nodes / model_layers) * weighted_layers +
        ((full_max_nodes % model_layers) * weighted_layers + model_layers - 1) /
            model_layers;
    return std::min(full_max_nodes, std::max<size_t>(640, scaled));
}

// Before any Phone input PUSH, reserve an exact P2C destination for each
// autonomous Chunk. The terminal Phone Region is a valid producer only when
// its final l_out is returned to the separate PC Head. Check both region
// indexing and token/host-buffer capacity without overflowing byte counts.
inline bool llama_region_ring_phone_auto_p2c_prebind_valid(
        size_t region, size_t n_regions, size_t n_output_buffers,
        bool phone_auto_final, size_t token_begin, size_t chunk_tokens,
        size_t total_tokens, size_t hidden_size, size_t buffer_floats) {
    if (n_regions == 0 || region >= n_regions ||
            region >= n_output_buffers ||
            (region + 1 == n_regions && !phone_auto_final) ||
            chunk_tokens == 0 || token_begin > total_tokens ||
            chunk_tokens > total_tokens - token_begin ||
            hidden_size == 0) {
        return false;
    }
    return token_begin + chunk_tokens <= buffer_floats / hidden_size;
}

inline size_t llama_region_ring_output_host_token_begin(
        bool last, bool phone_auto_final, size_t token_begin,
        int output_slot, size_t chunk_tokens, size_t slot_pool_size) {
    if (last) {
        return phone_auto_final ? token_begin : 0;
    }
    return slot_pool_size > 0 ?
        (size_t) output_slot * chunk_tokens : token_begin;
}

inline llama_region_ring_device llama_region_ring_stage_device(
        llama_region_ring_stage_kind kind) {
    switch (kind) {
        case llama_region_ring_stage_kind::CPU:
            return llama_region_ring_device::CPU;
        case llama_region_ring_stage_kind::GPU:
            return llama_region_ring_device::GPU;
        case llama_region_ring_stage_kind::PHONE:
        case llama_region_ring_stage_kind::C2P:
        case llama_region_ring_stage_kind::P2C:
            return llama_region_ring_device::PHONE;
    }
    throw std::runtime_error("invalid region ring stage kind");
}

inline llama_region_ring_stage_kind llama_region_ring_device_stage(
        llama_region_ring_device device) {
    switch (device) {
        case llama_region_ring_device::CPU:
            return llama_region_ring_stage_kind::CPU;
        case llama_region_ring_device::GPU:
            return llama_region_ring_stage_kind::GPU;
        case llama_region_ring_device::PHONE:
            return llama_region_ring_stage_kind::PHONE;
    }
    throw std::runtime_error("invalid region ring device");
}

inline const char * llama_region_ring_stage_name(
        llama_region_ring_stage_kind kind) {
    switch (kind) {
        case llama_region_ring_stage_kind::CPU:   return "CPU";
        case llama_region_ring_stage_kind::GPU:   return "GPU";
        case llama_region_ring_stage_kind::PHONE: return "PHONE";
        case llama_region_ring_stage_kind::C2P:   return "C2P";
        case llama_region_ring_stage_kind::P2C:   return "P2C";
    }
    return "UNKNOWN";
}

inline bool llama_region_ring_stage_is_directional(
        llama_region_ring_stage_kind kind) {
    return kind == llama_region_ring_stage_kind::C2P ||
           kind == llama_region_ring_stage_kind::P2C;
}

struct llama_region_ring_region {
    llama_region_ring_device device;
    int layer_begin;
    int layer_end; // exclusive
    llama_region_ring_stage_kind kind;

    llama_region_ring_region(
            llama_region_ring_device device_,
            int layer_begin_,
            int layer_end_) :
        device(device_),
        layer_begin(layer_begin_),
        layer_end(layer_end_),
        kind(llama_region_ring_device_stage(device_)) {
    }

    llama_region_ring_region(
            llama_region_ring_stage_kind kind_,
            int layer_begin_,
            int layer_end_) :
        device(llama_region_ring_stage_device(kind_)),
        layer_begin(layer_begin_),
        layer_end(layer_end_),
        kind(kind_) {
    }
};

// The outer Phone scheduler has one immutable graph per distinct
// (Region, Chunk width, output count). Only the terminal shape may own the
// canonical Graph Result used by the caller to read logits. All other shapes
// must have independent Scheduler allocations.
struct llama_region_ring_phone_static_shape {
    size_t region = 0;
    uint32_t tokens = 0;
    int32_t output_count = 0;
    uint32_t sample_begin = 0;
    bool canonical = false;
};

inline std::vector<llama_region_ring_phone_static_shape>
llama_region_ring_phone_static_shapes(
        const std::vector<llama_region_ring_region> & regions,
        const std::vector<int> & widths,
        uint32_t n_tokens,
        const int8_t * output_flags) {
    std::vector<llama_region_ring_phone_static_shape> result;
    if (regions.size() != widths.size() ||
        output_flags == nullptr || n_tokens == 0) {
        return result;
    }
    for (size_t r = 0; r < regions.size(); ++r) {
        if (regions[r].kind != llama_region_ring_stage_kind::PHONE) {
            continue;
        }
        if (widths[r] <= 0) {
            return {};
        }
        const uint32_t width = (uint32_t) widths[r];
        for (uint32_t begin = 0; begin < n_tokens; begin += width) {
            const uint32_t count = std::min(width, n_tokens - begin);
            int32_t outputs = 0;
            if (r + 1 == regions.size()) {
                for (uint32_t t = begin; t < begin + count; ++t) {
                    outputs += output_flags[t] != 0;
                }
            }
            const bool terminal = r + 1 == regions.size() &&
                begin + count == n_tokens;
            const auto it = std::find_if(result.begin(), result.end(),
                [&](const llama_region_ring_phone_static_shape & item) {
                    return item.region == r && item.tokens == count &&
                           item.output_count == outputs;
                });
            if (it == result.end()) {
                result.push_back({r, count, outputs, begin, terminal});
            } else if (terminal) {
                // Output masks other than the single-terminal-logit contract
                // are rejected by the caller. This defensive branch also
                // keeps the canonical graph's representative range correct.
                it->sample_begin = begin;
                it->canonical = true;
            }
        }
    }
    std::stable_sort(result.begin(), result.end(),
        [](const llama_region_ring_phone_static_shape & a,
           const llama_region_ring_phone_static_shape & b) {
            return !a.canonical && b.canonical;
        });
    return result;
}

// Keep the short-prefill Bank Mover decision separate from fixed Bank
// parity. Two actual GPU Chunks are enough: the second may be partial.
// No extra full Chunk is needed for the rank+2 prefetch of the next Region.
// Explicit experiments may waive this prefill-size gate; 1-token decode
// always retains its on-demand Bank path.
inline bool llama_region_ring_gpu_bank_mover_enabled(
        bool gpu_weight_streaming, size_t gpu_region_count,
        int ubatch_tokens, int gpu_chunk_tokens, bool force_small_batch) {
    if (!gpu_weight_streaming || gpu_region_count < 2 ||
            ubatch_tokens <= 1 || gpu_chunk_tokens <= 0) {
        return false;
    }
    return force_small_batch || ubatch_tokens > gpu_chunk_tokens;
}

// GPU weight streaming uses two fixed physical Banks. Keep Bank
// parity and rank+2 lookahead in one shared policy so runtime, planner and
// regression tests cannot silently drift.
inline size_t llama_region_ring_gpu_weight_bank_for_rank(size_t rank) {
    return rank & 1u;
}

// Only the first one or two GPU Regions need load-time residency. A
// single-Cycle forced layout has just Bank A; requiring Bank B to exist is
// an obsolete multi-Cycle assumption. Keep the same rule in the loader,
// runtime and Planner regression tests.
inline size_t llama_region_ring_gpu_initial_bank_count(
        size_t gpu_region_count) {
    return std::min<size_t>(gpu_region_count, 2);
}

// The Bank's actual resident Region is the source of truth at prefill
// entry. A preceding tiny/decode ubatch may populate each Bank on demand
// without going through load_initial_gpu_banks(), so an independent
// "preloaded" flag can be stale even though both Banks are ready.
// Conversely, a ready Bank bound to a later Region is NOT a valid initial
// Bank and must be reloaded before the next large prefill.
inline bool llama_region_ring_gpu_initial_banks_match(
        const std::vector<size_t> & gpu_regions,
        const std::array<bool, 2> & bank_ready,
        const std::array<size_t, 2> & bank_region) {
    const size_t initial =
        llama_region_ring_gpu_initial_bank_count(gpu_regions.size());
    if (initial == 0) {
        return false;
    }
    for (size_t rank = 0; rank < initial; ++rank) {
        if (!bank_ready[rank] || bank_region[rank] != gpu_regions[rank]) {
            return false;
        }
    }
    return true;
}

inline std::optional<size_t> llama_region_ring_gpu_weight_next_rank(
        size_t rank, size_t gpu_region_count) {
    if (rank > std::numeric_limits<size_t>::max() - 2) {
        return std::nullopt;
    }
    const size_t next = rank + 2;
    return next < gpu_region_count ?
        std::optional<size_t>(next) : std::nullopt;
}

// Exact intersection of disjoint PC execution intervals with disjoint
// Phone-compute intervals. Both vectors are written by their owner threads
// and inspected only AFTER all worker threads have joined.
inline int64_t llama_region_ring_interval_overlap_us(
        const std::vector<std::pair<int64_t, int64_t>> & pc,
        const std::vector<std::pair<int64_t, int64_t>> & phone) {
    int64_t overlap = 0;
    for (const auto & a : pc) {
        for (const auto & b : phone) {
            const int64_t lo = std::max(a.first, b.first);
            const int64_t hi = std::min(a.second, b.second);
            if (hi > lo) {
                overlap += hi - lo;
            }
        }
    }
    return overlap;
}

inline const char * llama_region_ring_device_name(llama_region_ring_device device) {
    switch (device) {
        case llama_region_ring_device::CPU:   return "CPU";
        case llama_region_ring_device::GPU:   return "GPU";
        case llama_region_ring_device::PHONE: return "PHONE";
    }
    return "UNKNOWN";
}

inline bool llama_region_ring_enabled() {
    const char * value = std::getenv("LLAMA_HYBRID_REGION_RING_V1");
    return value != nullptr && std::atoi(value) != 0;
}

inline bool llama_region_ring_directional_topology_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer) {
    if (regions.empty() || n_layer <= 0 ||
            regions.front().layer_begin != 0 ||
            regions.back().layer_end != n_layer) {
        return false;
    }

    size_t i = 0;
    int next_layer = 0;
    int cycles = 0;

    auto take_region = [&](llama_region_ring_stage_kind expected) {
        if (i >= regions.size()) {
            return false;
        }
        const auto & r = regions[i];
        if (r.kind != expected ||
                r.layer_begin != next_layer ||
                r.layer_end <= r.layer_begin ||
                r.layer_end > n_layer) {
            return false;
        }
        if (llama_region_ring_stage_is_directional(r.kind) &&
                r.layer_end - r.layer_begin != 1) {
            return false;
        }
        next_layer = r.layer_end;
        ++i;
        return true;
    };

    auto take_odd_handoff =
        [&](llama_region_ring_stage_kind first) {
            if (i >= regions.size() ||
                    regions[i].kind != first) {
                return true; // Direct Full -> Full handoff.
            }
            llama_region_ring_stage_kind expected = first;
            int directional_layers = 0;
            while (i < regions.size() &&
                    llama_region_ring_stage_is_directional(
                        regions[i].kind)) {
                if (!take_region(expected)) {
                    return false;
                }
                expected =
                    expected == llama_region_ring_stage_kind::C2P ?
                        llama_region_ring_stage_kind::P2C :
                        llama_region_ring_stage_kind::C2P;
                ++directional_layers;
            }
            // Every Tensor layer flips the activation owner. An odd chain is
            // therefore the only shape that completes one net handoff.
            return directional_layers > 0 &&
                (directional_layers & 1) != 0;
        };

    while (i < regions.size()) {
        if (!take_region(llama_region_ring_stage_kind::GPU) ||
                !take_region(llama_region_ring_stage_kind::CPU)) {
            return false;
        }

        // PC -> Phone: C2P, [P2C, C2P]...; width is 1,3,5,...
        if (!take_odd_handoff(llama_region_ring_stage_kind::C2P) ||
                !take_region(llama_region_ring_stage_kind::PHONE)) {
            return false;
        }
        ++cycles;

        if (i == regions.size()) {
            break;
        }

        // Phone -> PC/GPU: P2C, [C2P, P2C]...; width is 1,3,5,...
        if (!take_odd_handoff(llama_region_ring_stage_kind::P2C)) {
            return false;
        }
        // The next loop iteration consumes the GPU region.
    }

    return next_layer == n_layer &&
        cycles >= 2 && cycles <= 4;
}

inline bool llama_region_ring_has_directional_stages(
        const std::vector<llama_region_ring_region> & regions) {
    return std::any_of(
        regions.begin(), regions.end(),
        [](const llama_region_ring_region & r) {
            return llama_region_ring_stage_is_directional(r.kind);
        });
}

// Choose a model-depth-specific baseline, not a universal 48-layer layout.
// The Planner may replace this with a measured, memory-feasible candidate.
inline std::string llama_region_ring_default_layout(int n_layer) {
    if (n_layer == 48) {
        return "G4,C7,P5,G4,C7,P5,G3,C8,P5";
    }
    if (n_layer == 40) {
        return "G4,C10,C2P1,P8,P2C1,G4,C7,P5";
    }
    if (n_layer < 8) {
        throw std::runtime_error(
            "automatic region ring baseline requires at least eight layers");
    }

    // For uncalibrated model depths, produce only a conservative, structurally
    // legal G/C/P seed: 2-4 cycles, positive G/C, 2-8 Phone layers per cycle.
    // Model/profile memory constraints are still enforced by the Planner.
    const int cycles = n_layer >= 80 ? 4 : n_layer >= 18 ? 3 : 2;
    std::string layout;
    for (int i = 0; i < cycles; ++i) {
        const int width = n_layer / cycles + (i < n_layer % cycles ? 1 : 0);
        const int phone = std::clamp(width / 3, 2, 8);
        const int gpu = std::clamp(width / 4, 1, 4);
        const int cpu = width - gpu - phone;
        if (cpu < 1) {
            throw std::runtime_error(
                "automatic region ring baseline has no CPU layers");
        }
        if (!layout.empty()) {
            layout += ",";
        }
        layout += "G" + std::to_string(gpu) +
                  ",C" + std::to_string(cpu) +
                  ",P" + std::to_string(phone);
    }
    return layout;
}

inline std::vector<llama_region_ring_region> llama_region_ring_parse(
        const std::string & spec, int n_layer, bool allow_pc_tail = false) {
    // Explicit layouts stay strict; only an empty specification uses the
    // model-aware baseline and directional stages stay opt-in otherwise.
    const std::string layout = spec.empty() ?
        llama_region_ring_default_layout(n_layer) : spec;
    if (n_layer <= 0) {
        throw std::runtime_error("region ring requires a positive layer count");
    }

    std::vector<llama_region_ring_region> regions;
    size_t pos = 0;
    int layer = 0;
    while (pos < layout.size()) {
        while (pos < layout.size() &&
               std::isspace((unsigned char) layout[pos])) {
            ++pos;
        }
        if (pos == layout.size()) {
            break;
        }

        llama_region_ring_stage_kind kind;
        if (layout.compare(pos, 3, "C2P") == 0) {
            kind = llama_region_ring_stage_kind::C2P;
            pos += 3;
        } else if (layout.compare(pos, 3, "P2C") == 0) {
            kind = llama_region_ring_stage_kind::P2C;
            pos += 3;
        } else {
            const char letter = layout[pos++];
            if (letter == 'C') {
                kind = llama_region_ring_stage_kind::CPU;
            } else if (letter == 'G') {
                kind = llama_region_ring_stage_kind::GPU;
            } else if (letter == 'P') {
                kind = llama_region_ring_stage_kind::PHONE;
            } else {
                throw std::runtime_error(
                    "ring stages must be G, C, P, C2P or P2C");
            }
        }

        const size_t num_begin = pos;
        int count = 0;
        while (pos < layout.size() &&
               std::isdigit((unsigned char) layout[pos])) {
            count = count * 10 + (layout[pos++] - '0');
            if (count > n_layer) {
                throw std::runtime_error("region ring layer count overflow");
            }
        }
        if (num_begin == pos || count == 0 || layer + count > n_layer) {
            throw std::runtime_error("invalid region ring layer count");
        }
        if (llama_region_ring_stage_is_directional(kind) && count != 1) {
            throw std::runtime_error(
                "directional C2P/P2C stages must contain exactly one layer");
        }

        regions.emplace_back(kind, layer, layer + count);
        layer += count;

        while (pos < layout.size() &&
               std::isspace((unsigned char) layout[pos])) {
            ++pos;
        }
        if (pos == layout.size()) {
            break;
        }
        if (layout[pos] != ',') {
            throw std::runtime_error(
                "region ring stages must be comma-separated");
        }
        ++pos;
        while (pos < layout.size() &&
               std::isspace((unsigned char) layout[pos])) {
            ++pos;
        }
        if (pos == layout.size()) {
            throw std::runtime_error("trailing comma in region ring");
        }
    }

    if (layer != n_layer) {
        throw std::runtime_error(
            "region ring layout must cover every layer exactly once");
    }

    const bool directional =
        llama_region_ring_has_directional_stages(regions);
    if (directional) {
        if (allow_pc_tail ||
                !llama_region_ring_directional_topology_compatible(
                    regions, n_layer)) {
            throw std::runtime_error(
                "directional region topology must follow "
                "GPU -> CPU -> [odd alternating C2P/P2C] -> Phone -> "
                "[odd alternating P2C/C2P] -> GPU, end on Phone, "
                "and cover every layer");
        }
        return regions;
    }

    for (size_t i = 0; i < regions.size(); ++i) {
        const auto expected =
            LLAMA_REGION_RING_CYCLE_ORDER[i % 3];
        if (regions[i].device != expected) {
            throw std::runtime_error(
                "region ring must repeat GPU -> CPU -> Phone");
        }
    }

    const size_t full_cycles = regions.size() / 3;
    const size_t pc_tail_stages = regions.size() % 3;
    if (full_cycles < 2 ||
            (!allow_pc_tail && pc_tail_stages != 0) ||
            (allow_pc_tail && full_cycles > 4)) {
        throw std::runtime_error(
            allow_pc_tail ?
                "region topology requires 2-4 GPU/CPU/Phone cycles and "
                "an optional CPU/GPU tail covering every layer" :
                "region ring requires at least two GPU/CPU/Phone cycles "
                "covering every layer exactly once");
    }
    return regions;
}

// APPLY_WIDE forced A/B may deliberately test one non-repeating G/C/P pass.
// Keep the legacy parser strict for fixed layouts and automatic Planner
// candidates; only this helper accepts a single logical Cycle. Zero-count
// stages are syntax-only and are omitted from the executable Region list so
// no scheduler/profile path ever sees a zero-length Region.
inline std::vector<llama_region_ring_region>
llama_region_ring_parse_single_cycle_force(
        const std::string & spec, int n_layer) {
    if (n_layer <= 0) {
        throw std::runtime_error(
            "single-cycle region ring requires a positive layer count");
    }

    size_t pos = 0;
    int layer = 0;
    std::vector<llama_region_ring_region> regions;
    const std::array<std::pair<char, llama_region_ring_device>, 3> stages {{
        {'G', llama_region_ring_device::GPU},
        {'C', llama_region_ring_device::CPU},
        {'P', llama_region_ring_device::PHONE},
    }};

    auto skip_ws = [&]() {
        while (pos < spec.size() &&
               std::isspace((unsigned char) spec[pos])) {
            ++pos;
        }
    };

    for (size_t i = 0; i < stages.size(); ++i) {
        skip_ws();
        if (pos >= spec.size() || spec[pos] != stages[i].first) {
            throw std::runtime_error(
                "single-cycle force layout must be exactly G#,C#,P#");
        }
        ++pos;

        const size_t num_begin = pos;
        int count = 0;
        while (pos < spec.size() &&
               std::isdigit((unsigned char) spec[pos])) {
            count = count * 10 + (spec[pos++] - '0');
            if (count > n_layer) {
                throw std::runtime_error(
                    "single-cycle force layout layer count overflow");
            }
        }
        if (num_begin == pos || layer + count > n_layer) {
            throw std::runtime_error(
                "invalid single-cycle force layout layer count");
        }

        if (count > 0) {
            regions.emplace_back(
                stages[i].second, layer, layer + count);
        }
        layer += count;

        skip_ws();
        if (i + 1 < stages.size()) {
            if (pos >= spec.size() || spec[pos] != ',') {
                throw std::runtime_error(
                    "single-cycle force layout must be exactly G#,C#,P#");
            }
            ++pos;
        }
    }

    skip_ws();
    if (pos != spec.size()) {
        throw std::runtime_error(
            "single-cycle force layout must be exactly G#,C#,P#");
    }
    if (layer != n_layer || regions.empty()) {
        throw std::runtime_error(
            "single-cycle force layout must cover every layer exactly once");
    }
    return regions;
}

// Executable topology for a single logical G/C/P Cycle after zero-count
// stages have been omitted. The remaining devices must be an ordered
// subsequence of GPU -> CPU -> Phone and cover the model exactly once.
inline bool llama_region_ring_single_cycle_topology_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer) {
    if (regions.empty() || regions.size() > 3 ||
            n_layer <= 0 || regions.front().layer_begin != 0 ||
            regions.back().layer_end != n_layer ||
            llama_region_ring_has_directional_stages(regions)) {
        return false;
    }

    const std::array<llama_region_ring_device, 3> order = {
        llama_region_ring_device::GPU,
        llama_region_ring_device::CPU,
        llama_region_ring_device::PHONE,
    };
    int previous_rank = -1;
    int next_layer = 0;
    for (const auto & r : regions) {
        int rank = -1;
        for (size_t i = 0; i < order.size(); ++i) {
            if (r.device == order[i]) {
                rank = (int) i;
                break;
            }
        }
        if (rank <= previous_rank ||
                r.layer_begin != next_layer ||
                r.layer_end <= r.layer_begin ||
                r.layer_end > n_layer) {
            return false;
        }
        previous_rank = rank;
        next_layer = r.layer_end;
    }
    return next_layer == n_layer;
}

// Parse a model-owned APPLY_WIDE layout. Normal multi-Cycle layouts keep the
// legacy strict parser; only a failed strict parse gets the single-Cycle A/B
// fallback above.
inline bool llama_region_ring_single_cycle_force_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer) {
    if (!llama_region_ring_single_cycle_topology_compatible(
            regions, n_layer) ||
            regions.empty()) {
        return false;
    }
    std::array<int, 3> counts {};
    for (const auto & region : regions) {
        counts[(size_t) region.device] +=
            region.layer_end - region.layer_begin;
    }
    int active_devices = 0;
    for (int count : counts) {
        active_devices += count > 0 ? 1 : 0;
    }
    return active_devices >= 2;
}

// Forced APPLY_WIDE may use up to eight G -> [C] -> [P] cycles,
// including CPU-free G7,P1 x8 and PC-only G7,C1 x8 on Qwen3-32B.
// Legacy strict fixed layouts retain 2-4 cycles; APPLY_WIDE automatic Planner searches 2-5.
inline constexpr int LLAMA_REGION_RING_APPLY_MAX_CYCLES = 8;

// The wider APPLY mode accepts G,P cycles and explicitly omitted C0 stages.
// Ordinary fixed/legacy parsing stays strict and unchanged.
inline bool llama_region_ring_apply_topology_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer);

inline std::vector<llama_region_ring_region>
llama_region_ring_parse_optional_cpu_cycles(
        const std::string & spec, int n_layer) {
    if (n_layer <= 0 || spec.empty()) {
        throw std::runtime_error("invalid optional-CPU ring layout");
    }
    std::vector<llama_region_ring_region> regions;
    size_t pos = 0;
    int layer = 0;
    while (pos < spec.size()) {
        while (pos < spec.size() && std::isspace((unsigned char) spec[pos])) {
            ++pos;
        }
        if (pos == spec.size()) { break; }
        const char kind = spec[pos++];
        if (kind != 'G' && kind != 'C' && kind != 'P') {
            throw std::runtime_error("optional-CPU ring supports only G, C, P");
        }
        const size_t begin = pos;
        int depth = 0;
        while (pos < spec.size() && std::isdigit((unsigned char) spec[pos])) {
            depth = depth * 10 + (spec[pos++] - '0');
            if (depth > n_layer) {
                throw std::runtime_error("optional-CPU ring depth overflow");
            }
        }
        if (pos == begin || (depth == 0 && kind != 'C') ||
                layer + depth > n_layer) {
            throw std::runtime_error("invalid optional-CPU ring depth");
        }
        if (depth != 0) {
            regions.emplace_back(
                kind == 'G' ? llama_region_ring_device::GPU :
                kind == 'C' ? llama_region_ring_device::CPU :
                              llama_region_ring_device::PHONE,
                layer, layer + depth);
            layer += depth;
        }
        while (pos < spec.size() && std::isspace((unsigned char) spec[pos])) {
            ++pos;
        }
        if (pos == spec.size()) { break; }
        if (spec[pos++] != ',') {
            throw std::runtime_error("optional-CPU ring needs commas");
        }
        while (pos < spec.size() && std::isspace((unsigned char) spec[pos])) {
            ++pos;
        }
        if (pos == spec.size()) {
            throw std::runtime_error("trailing comma in optional-CPU ring");
        }
    }
    if (layer != n_layer || regions.empty() ||
            !llama_region_ring_apply_topology_compatible(regions, n_layer)) {
        throw std::runtime_error("invalid forced G,[C],[P] cycle topology");
    }
    return regions;
}

// Runtime-only w/o Multi-Cycle (32B) A/B. Keep ONE cross-device G->P->G
// traversal while retaining the six ORIGINAL physical 7/7/8/7/7/7 GPU
// weight windows. The first five windows form logical G36, then P21,
// then the last G7. The fixed-parity two-Bank mover continues to stream
// each GPU window exactly as in Full Cycle; no G36 weight allocation occurs.
inline bool llama_region_ring_gpg_ablation_enabled() {
    const char * value =
        std::getenv("LLAMA_REGION_RING_NO_MULTI_CYCLE_GPG");
    return value != nullptr && std::string(value) == "1";
}

// Separate system-level ablation: two unsplit GPU stages with native
// CUDA allocations (no application-managed weight windows or banks).
inline bool llama_region_ring_monolithic_gpg_enabled() {
    const char * value = std::getenv("LLAMA_REGION_RING_MONOLITHIC_GPG");
    return value != nullptr && std::string(value) == "1";
}

// The native fitter runs on the PC before the collaborative model loads.
// Its whole-layer CUDA count is mapped back-to-front across PC-owned
// layers, skipping the fixed Phone interval [36,57). No GPU weight Banks.
inline bool llama_region_ring_native_gpg_auto_enabled() {
    return std::getenv("LLAMA_REGION_RING_NATIVE_GPG_GPU_LAYERS") != nullptr;
}

inline int llama_region_ring_native_gpg_gpu_layers() {
    const char * raw = std::getenv("LLAMA_REGION_RING_NATIVE_GPG_GPU_LAYERS");
    if (!raw) { return 43; } // existing -ngl all mode
    char * end = nullptr;
    const long count = std::strtol(raw, &end, 10);
    return end != raw && *end == '\0' && count >= 1 && count <= 43 ?
        (int) count : -1;
}

// Opt-in only for the CPU-containing, non-streamed native Auto ablation.
// Keep ordinary Full Cycle, Bank GPG and native All behavior unchanged.
inline bool llama_region_ring_native_gpg_op_offload_enabled() {
    const char * raw = std::getenv("LLAMA_REGION_RING_NATIVE_GPG_OP_OFFLOAD");
    const int ngl = llama_region_ring_native_gpg_gpu_layers();
    return raw != nullptr && std::string(raw) == "1" &&
        llama_region_ring_monolithic_gpg_enabled() &&
        llama_region_ring_native_gpg_auto_enabled() &&
        ngl >= 1 && ngl < 43;
}

inline std::vector<llama_region_ring_region>
llama_region_ring_native_gpg_regions(int gpu_layers) {
    if (gpu_layers < 1 || gpu_layers > 43) { return {}; }
    const int g_tail = std::min(gpu_layers, 7);
    const int g_first = gpu_layers - g_tail;
    std::vector<llama_region_ring_region> regions;
    int layer = 0;
    const auto append = [&](llama_region_ring_device dev, int depth) {
        if (depth > 0) {
            regions.emplace_back(dev, layer, layer + depth);
            layer += depth;
        }
    };
    append(llama_region_ring_device::CPU, 36 - g_first);
    append(llama_region_ring_device::GPU, g_first);
    append(llama_region_ring_device::PHONE, 21);
    append(llama_region_ring_device::CPU, 7 - g_tail);
    append(llama_region_ring_device::GPU, g_tail);
    return regions;
}

inline std::string llama_region_ring_native_gpg_layout(int gpu_layers) {
    std::string layout;
    for (const auto & r : llama_region_ring_native_gpg_regions(gpu_layers)) {
        if (!layout.empty()) { layout += ","; }
        layout += r.device == llama_region_ring_device::CPU ? 'C' :
                  r.device == llama_region_ring_device::GPU ? 'G' : 'P';
        layout += std::to_string(r.layer_end - r.layer_begin);
    }
    return layout;
}

inline bool llama_region_ring_monolithic_gpg_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer) {
    const auto expected = llama_region_ring_native_gpg_regions(
        llama_region_ring_native_gpg_gpu_layers());
    if (n_layer != 64 || expected.empty() || regions.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < regions.size(); ++i) {
        if (regions[i].device != expected[i].device ||
                regions[i].kind != expected[i].kind ||
                regions[i].layer_begin != expected[i].layer_begin ||
                regions[i].layer_end != expected[i].layer_end) {
            return false;
        }
    }
    return true;
}

inline std::vector<llama_region_ring_region>
llama_region_ring_gpg_physical_regions() {
    constexpr std::array<int, 7> depths = { 7, 7, 8, 7, 7, 21, 7 };
    std::vector<llama_region_ring_region> regions;
    int layer = 0;
    for (size_t i = 0; i < depths.size(); ++i) {
        const auto device = i == 5 ?
            llama_region_ring_device::PHONE :
            llama_region_ring_device::GPU;
        regions.emplace_back(device, layer, layer + depths[i]);
        layer += depths[i];
    }
    return regions;
}

inline bool llama_region_ring_gpg_physical_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer) {
    if (n_layer != 64 || regions.size() != 7) {
        return false;
    }
    const auto expected = llama_region_ring_gpg_physical_regions();
    for (size_t i = 0; i < expected.size(); ++i) {
        if (regions[i].device != expected[i].device ||
                regions[i].kind != expected[i].kind ||
                regions[i].layer_begin != expected[i].layer_begin ||
                regions[i].layer_end != expected[i].layer_end) {
            return false;
        }
    }
    return true;
}

inline std::vector<llama_region_ring_region>
llama_region_ring_parse_apply_wide_layout(
        const std::string & spec, int n_layer) {
    if (llama_region_ring_monolithic_gpg_enabled()) {
        const int gpu_layers = llama_region_ring_native_gpg_gpu_layers();
        if (llama_region_ring_gpg_ablation_enabled() || n_layer != 64 ||
                gpu_layers < 1 ||
                spec != llama_region_ring_native_gpg_layout(gpu_layers)) {
            throw std::runtime_error(
                "monolithic GPG requires its exact fitted PC/Phone layout and no Bank GPG ablation");
        }
        return llama_region_ring_native_gpg_regions(gpu_layers);
    }
    if (llama_region_ring_gpg_ablation_enabled()) {
        // Accept the visible logical G-P-G name AND the canonical
        // physical spelling used by model-owned and per-request Plans.
        if (n_layer != 64 ||
                (spec != "G36,P21,G7" &&
                 spec != "G7,G7,G8,G7,G7,P21,G7")) {
            throw std::runtime_error(
                "w/o Multi-Cycle requires exact G36,P21,G7 logical "
                "layout and G7,G7,G8,G7,G7,P21,G7 physical windows");
        }
        return llama_region_ring_gpg_physical_regions();
    }
    try {
        return llama_region_ring_parse(spec, n_layer);
    } catch (const std::exception & strict_error) {
        try {
            return llama_region_ring_parse_optional_cpu_cycles(spec, n_layer);
        } catch (const std::exception & optional_error) {
            try {
                return llama_region_ring_parse_single_cycle_force(spec, n_layer);
            } catch (const std::exception & single_error) {
                throw std::runtime_error(
                    std::string(strict_error.what()) +
                    "; optional-CPU cycles: " + optional_error.what() +
                    "; single-cycle override: " + single_error.what());
            }
        }
    }
}

// Enforce the general Plan contract before allocating any weights. The
// legacy parser intentionally remains strict unless allow_pc_tail is set.
inline bool llama_region_ring_apply_topology_compatible(
        const std::vector<llama_region_ring_region> & regions,
        int n_layer) {
    if (llama_region_ring_monolithic_gpg_enabled() &&
            llama_region_ring_monolithic_gpg_compatible(regions, n_layer)) {
        return true; // native fitter may produce a CPU prefix
    }
    if (llama_region_ring_gpg_ablation_enabled() &&
            llama_region_ring_gpg_physical_compatible(regions, n_layer)) {
        return true; // only this explicit 32B G-P-G ablation may join G stages
    }
    if (regions.size() < 2 ||
            regions.size() > 3 * LLAMA_REGION_RING_APPLY_MAX_CYCLES ||
            n_layer <= 0 || regions.front().layer_begin != 0 ||
            regions.back().layer_end != n_layer) {
        return false;
    }
    // Forced APPLY_WIDE accepts G -> [C] -> [P] cycles, with a CPU or
    // Phone Region in each completed cycle. A final GPU-only tail is
    // permitted after at least one completed cycle. All intervals must
    // be exact, contiguous and nonempty.
    // The automatic APPLY_WIDE Planner searches 2..5 Phone-final cycles.
    size_t i = 0;
    int layer = 0;
    int cycles = 0;
    auto take = [&](llama_region_ring_device d) {
        if (i == regions.size() || regions[i].device != d ||
                regions[i].kind != llama_region_ring_device_stage(d) ||
                regions[i].layer_begin != layer ||
                regions[i].layer_end <= layer ||
                regions[i].layer_end > n_layer) {
            return false;
        }
        layer = regions[i++].layer_end;
        return true;
    };
    while (i < regions.size()) {
        if (!take(llama_region_ring_device::GPU)) {
            return false;
        }
        if (i == regions.size()) {
            // Reject a degenerate single-GPU layout.
            return cycles >= 1 && layer == n_layer;
        }
        const bool has_cpu =
            regions[i].device == llama_region_ring_device::CPU &&
            take(llama_region_ring_device::CPU);
        const bool has_phone =
            i < regions.size() &&
            regions[i].device == llama_region_ring_device::PHONE &&
            take(llama_region_ring_device::PHONE);
        if ((!has_cpu && !has_phone) ||
                ++cycles > LLAMA_REGION_RING_APPLY_MAX_CYCLES) {
            return false;
        }
    }
    return cycles >= 1 && layer == n_layer;
}

// Canonical Ring layout spelling, shared by the model loader, runtime
// scheduler and Planner. The selected Plan is stored on llama_model; this
// function is not a global mutable environment override.
inline std::string llama_region_ring_layout_string(
        const std::vector<llama_region_ring_region> & regions) {
    std::string out;
    for (const auto & r : regions) {
        if (!out.empty()) { out += ","; }
        switch (r.kind) {
            case llama_region_ring_stage_kind::CPU:   out += "C"; break;
            case llama_region_ring_stage_kind::GPU:   out += "G"; break;
            case llama_region_ring_stage_kind::PHONE: out += "P"; break;
            case llama_region_ring_stage_kind::C2P:   out += "C2P"; break;
            case llama_region_ring_stage_kind::P2C:   out += "P2C"; break;
        }
        out += std::to_string(r.layer_end - r.layer_begin);
    }
    return out;
}

// Phase-1 APPLY supports changing ONLY the CPU/CUDA boundary inside
// existing PC windows. Phone regions, their layers/KV, cycle count,
// total PC/CUDA weights and last-Phone logits owner must not change.
// No PC tail, nonuniform Chunk or new Phone graph shape is permitted.
inline bool llama_region_ring_apply_safe_compatible(
        const std::vector<llama_region_ring_region> & baseline,
        const std::vector<llama_region_ring_region> & proposed) {
    if (baseline.size() < 6 || baseline.size() != proposed.size() ||
            baseline.size() % 3 != 0 ||
            baseline.front().layer_begin != 0 ||
            proposed.front().layer_begin != 0) {
        return false;
    }
    int baseline_gpu_layers = 0;
    int proposed_gpu_layers = 0;
    for (size_t i = 0; i < baseline.size(); i += 3) {
        const auto & bg = baseline[i];
        const auto & bc = baseline[i + 1];
        const auto & bp = baseline[i + 2];
        const auto & g = proposed[i];
        const auto & c = proposed[i + 1];
        const auto & p = proposed[i + 2];
        if (bg.device != llama_region_ring_device::GPU ||
            bc.device != llama_region_ring_device::CPU ||
            bp.device != llama_region_ring_device::PHONE ||
            g.device != bg.device || c.device != bc.device ||
            p.device != bp.device ||
            bg.layer_end != bc.layer_begin ||
            bc.layer_end != bp.layer_begin ||
            g.layer_begin != bg.layer_begin ||
            g.layer_begin >= g.layer_end ||
            g.layer_end != c.layer_begin ||
            c.layer_begin >= c.layer_end ||
            c.layer_end != bp.layer_begin ||
            p.layer_begin != bp.layer_begin ||
            p.layer_end != bp.layer_end ||
            p.layer_begin >= p.layer_end ||
            (i > 0 && baseline[i - 1].layer_end != bg.layer_begin) ||
            (i > 0 && proposed[i - 1].layer_end != g.layer_begin)) {
            return false;
        }
        baseline_gpu_layers += bg.layer_end - bg.layer_begin;
        proposed_gpu_layers += g.layer_end - g.layer_begin;
    }
    return baseline_gpu_layers == proposed_gpu_layers &&
           baseline.back().layer_end == proposed.back().layer_end;
}

// Phone READY/Fusion/ownership on the current 48-layer Qwen3 MoE has
// only been exercised with these three exact five-layer Phone regions.
inline bool llama_region_ring_apply_safe_phone_shape(
        const std::vector<llama_region_ring_region> & regions) {
    if (regions.size() != 9 || regions.back().layer_end != 48) {
        return false;
    }
    const int begins[3] = {11, 27, 43};
    const int ends[3]   = {16, 32, 48};
    for (int i = 0; i < 3; ++i) {
        const auto & p = regions[3 * i + 2];
        if (p.device != llama_region_ring_device::PHONE ||
            p.layer_begin != begins[i] || p.layer_end != ends[i]) {
            return false;
        }
    }
    return true;
}

// Convert the implicit model-aware directional baseline into a pure Full
// G/C/P ring when Phone Full Arena Stream is enabled. C2P starts on the CPU
// and P2C starts on the Phone: assign those one-layer handoffs to their input
// owner, then merge adjoining Full stages. The original default remains
// unchanged for legacy GET and Tensor experiments.
inline std::vector<llama_region_ring_region>
llama_region_ring_full_only_baseline(
        const std::vector<llama_region_ring_region> & original,
        int n_layer) {
    if (!llama_region_ring_has_directional_stages(original)) {
        return original;
    }
    std::vector<llama_region_ring_region> full;
    for (const auto & region : original) {
        const auto owner =
            region.kind == llama_region_ring_stage_kind::C2P ?
                llama_region_ring_device::CPU :
            region.kind == llama_region_ring_stage_kind::P2C ?
                llama_region_ring_device::PHONE : region.device;
        if (!full.empty() && full.back().device == owner) {
            full.back().layer_end = region.layer_end;
        } else {
            full.emplace_back(owner, region.layer_begin, region.layer_end);
        }
    }
    if (!llama_region_ring_apply_topology_compatible(full, n_layer)) {
        throw std::runtime_error(
            "cannot convert directional baseline to a Full-only ring");
    }
    return full;
}

inline std::vector<llama_region_ring_region> llama_region_ring_from_env(
        int n_layer) {
    const char * spec = std::getenv("LLAMA_HYBRID_REGION_RING_LAYOUT");
    const bool explicit_layout = spec != nullptr && *spec != '\0';
    const auto regions = llama_region_ring_parse(
        explicit_layout ? spec : "", n_layer);
    // Only adapt the implicit default. Never silently change an explicit
    // directional layout chosen by the user.
    const char * stream = std::getenv(
        "LLAMA_HYBRID_REGION_RING_PHONE_RETURN_STREAM");
    if (!explicit_layout && stream != nullptr && std::atoi(stream) != 0 &&
            llama_region_ring_has_directional_stages(regions)) {
        return llama_region_ring_full_only_baseline(regions, n_layer);
    }
    return regions;
}

inline std::array<int, 3> llama_region_ring_layer_counts(
        const std::vector<llama_region_ring_region> & regions) {
    std::array<int, 3> counts = {};
    for (const auto & region : regions) {
        // Directional boundary layers are Tensor layers physically present on
        // both sides; do not misreport them as ordinary Phone-full layers.
        if (llama_region_ring_stage_is_directional(region.kind)) {
            continue;
        }
        counts[(size_t) region.device] +=
            region.layer_end - region.layer_begin;
    }
    return counts;
}

inline int llama_region_ring_directional_layer_count(
        const std::vector<llama_region_ring_region> & regions) {
    int count = 0;
    for (const auto & region : regions) {
        if (llama_region_ring_stage_is_directional(region.kind)) {
            count += region.layer_end - region.layer_begin;
        }
    }
    return count;
}

// Phone-owned Plan v2/v3 encodes one uniform Chunk width, so arbitrary
// last-Chunk merging would desynchronize PC/Phone (region, chunk) identities.
// Instead, if the tiny remainder is <= 1/4 of the requested width, widen
// the uniform width just enough to use one fewer Chunk. This redistributes
// the old last two Chunks without exceeding 1.25x the requested width.
// Example: tokens=513, X=128 => Xeff=129 => [129,129,129,126].
// All regions independently derive this using the actual UBatch token count.
inline int llama_region_ring_coalesced_chunk_width(
        int n_tokens, int chunk_tokens) {
    if (n_tokens <= 0 || chunk_tokens <= 0) {
        return chunk_tokens;
    }
    const int full = n_tokens / chunk_tokens;
    const int tail = n_tokens % chunk_tokens;
    const int threshold = chunk_tokens / 4;
    if (full == 0 || tail == 0 || tail > threshold) {
        return chunk_tokens;
    }
    const int effective_width = (n_tokens + full - 1) / full;
    return effective_width <= chunk_tokens + threshold ?
        effective_width : chunk_tokens;
}

struct llama_region_ring_task {
    size_t region = 0;
    size_t chunk = 0;
    int token_begin = 0;
    int n_tokens = 0;
    // Dynamic activation-slot leases. They are assigned only when the task is
    // claimed; READY queue entries are not tied to chunk % capacity.
    int input_slot = -1;
    int output_slot = -1;
};

// Optional observer: called with the READY mutex held. Callbacks MUST only
// perform bounded, non-blocking writes; no logging, I/O, or other lock acquisition.
enum class llama_region_ring_task_event : uint8_t {
    READY,
    CLAIM,
    DEFER,
    COMPLETE,
    FAIL,
};

// Cooperative, dependency-driven per-device FIFOs.  A region's (L,C) task
// becomes runnable only after its upstream region has completed that chunk AND
// the same region has completed chunk C-1 (KV-cache commit ordering).  Completion
// publishes downstream readiness; device execution is supplied by the caller.
class llama_region_ring_ready {
public:
    using task_event_observer = std::function<void(
        llama_region_ring_task_event, const llama_region_ring_task &)>;
    // Optional worker-local eligibility check (e.g. resident GPU Bank or
    // already staged Phone activation). Evaluated under the READY mutex.
    // It must not re-enter this scheduler, block, or perform RPC.
    using resource_ready_predicate =
        std::function<bool(const llama_region_ring_task &)>;

    llama_region_ring_ready(
            const std::vector<llama_region_ring_region> & regions,
            int n_tokens, int chunk_tokens,
            size_t slot_pool_size = 0,
            bool gpu_two_bank_lifetime = false,
            task_event_observer observer = {},
            bool track_phone_input_push = false,
            bool phone_input_stream = false) :
        llama_region_ring_ready(
            regions, n_tokens,
            std::vector<int>(regions.size(), chunk_tokens),
            slot_pool_size, gpu_two_bank_lifetime, std::move(observer),
            track_phone_input_push, phone_input_stream) {
    }

    llama_region_ring_ready(
            const std::vector<llama_region_ring_region> & regions,
            int n_tokens,
            const std::vector<int> & region_chunk_tokens,
            size_t slot_pool_size = 0,
            bool gpu_two_bank_lifetime = false,
            task_event_observer observer = {},
            bool track_phone_input_push = false,
            bool phone_input_stream = false) :
        regions_(regions),
        region_chunk_tokens_(region_chunk_tokens),
        slot_pool_size_(slot_pool_size),
        track_phone_input_push_(track_phone_input_push),
        phone_input_stream_(phone_input_stream),
        n_tokens_(n_tokens),
        gpu_two_bank_lifetime_(gpu_two_bank_lifetime),
        task_event_observer_(std::move(observer)) {
        if (regions_.empty() || n_tokens_ <= 0 ||
                region_chunk_tokens_.size() != regions_.size() ||
                std::any_of(
                    region_chunk_tokens_.begin(), region_chunk_tokens_.end(),
                    [](int x) { return x <= 0; })) {
            throw std::runtime_error(
                "invalid region ring scheduler dimensions");
        }

        const bool uniform_chunks =
            std::all_of(
                region_chunk_tokens_.begin() + 1,
                region_chunk_tokens_.end(),
                [&](int x) {
                    return x == region_chunk_tokens_.front();
                });
        if (slot_pool_size_ > 0 && !uniform_chunks) {
            throw std::runtime_error(
                "bounded legacy slots require uniform region chunks");
        }
        if (track_phone_input_push_ && slot_pool_size_ != 0) {
            throw std::runtime_error(
                "Phone input push requires full-batch activation storage");
        }

        chunk_begins_.resize(regions_.size());
        chunk_sizes_.resize(regions_.size());
        input_pending_.resize(regions_.size());
        state_.resize(regions_.size());
        if (track_phone_input_push_) {
            phone_push_state_.resize(regions_.size());
            phone_push_inflight_.assign(regions_.size(), 0);
        }

        for (size_t r = 0; r < regions_.size(); ++r) {
            const int x = region_chunk_tokens_[r];
            for (int begin = 0; begin < n_tokens_; begin += x) {
                chunk_begins_[r].push_back(begin);
                chunk_sizes_[r].push_back(
                    std::min(x, n_tokens_ - begin));
            }
            total_tasks_ += chunk_sizes_[r].size();
            input_pending_[r].assign(chunk_sizes_[r].size(), 0);
            state_[r].assign(chunk_sizes_[r].size(), 0);
            if (track_phone_input_push_) {
                phone_push_state_[r].assign(chunk_sizes_[r].size(), 0);
            }
        }

        // READY_V2 dependencies are token intervals, not equal chunk ids.
        // Each consumer records the number of overlapping producer intervals
        // that must complete before it can run.
        for (size_t r = 1; r < regions_.size(); ++r) {
            for (size_t dst = 0; dst < chunk_sizes_[r].size(); ++dst) {
                const int db = chunk_begins_[r][dst];
                const int de = db + chunk_sizes_[r][dst];
                int pending = 0;
                for (size_t src = 0;
                     src < chunk_sizes_[r - 1].size(); ++src) {
                    const int sb = chunk_begins_[r - 1][src];
                    const int se = sb + chunk_sizes_[r - 1][src];
                    if (std::min(se, de) > std::max(sb, db)) {
                        ++pending;
                    }
                }
                if (pending <= 0) {
                    throw std::runtime_error(
                        "region ring interval dependency gap");
                }
                input_pending_[r][dst] = pending;
            }
        }

        if (slot_pool_size_ > 0 && regions_.size() > 1) {
            output_slots_.assign(
                regions_.size() - 1,
                std::vector<output_slot>(slot_pool_size_));
        }

        offer_locked(0, 0);
    }

    bool has_ready() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            return false;
        }
        for (size_t dev = 0; dev < queues_.size(); ++dev) {
            if (has_claimable_locked(dev)) {
                return true;
            }
        }
        return false;
    }

    bool all_done() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return all_done_locked();
    }

    bool failed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return failed_;
    }

    // Compatibility for existing uniform-chunk tests/callers.
    size_t n_chunks() const {
        return chunk_sizes_.empty() ? 0 : chunk_sizes_.front().size();
    }

    size_t n_chunks(size_t region) const {
        if (region >= chunk_sizes_.size()) {
            throw std::runtime_error(
                "invalid region ring region index");
        }
        return chunk_sizes_[region].size();
    }

    size_t total_tasks() const {
        return total_tasks_;
    }

    int chunk_tokens(size_t region) const {
        if (region >= region_chunk_tokens_.size()) {
            throw std::runtime_error(
                "invalid region ring region index");
        }
        return region_chunk_tokens_[region];
    }

    size_t n_regions() const { return regions_.size(); }
    size_t slot_pool_size() const { return slot_pool_size_; }
    size_t output_window() const { return slot_pool_size_; }

    size_t live_output_slots() const {
        std::lock_guard<std::mutex> lock(mutex_);
        size_t count = 0;
        for (const auto & edge : output_slots_) {
            for (const auto & slot : edge) {
                count += slot.state != 0;
            }
        }
        return count;
    }

    size_t finished() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return finished_;
    }

    bool region_done(size_t region) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (region >= state_.size()) {
            throw std::runtime_error(
                "invalid region ring region index");
        }
        return std::all_of(
            state_[region].begin(), state_[region].end(),
            [](uint8_t state) { return state == 3; });
    }

    size_t queue_size(
            llama_region_ring_device device) const {
        const size_t dev = device_index(device);
        std::lock_guard<std::mutex> lock(mutex_);
        return queues_[dev].size();
    }

    std::optional<llama_region_ring_task> take() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            return std::nullopt;
        }
        for (size_t pass = 0; pass < queues_.size(); ++pass) {
            const size_t dev =
                (next_device_ + pass) % queues_.size();
            if (auto task = take_device_locked(dev)) {
                next_device_ = (dev + 1) % queues_.size();
                return task;
            }
        }
        return std::nullopt;
    }

    std::optional<llama_region_ring_task> try_take(
            llama_region_ring_device device) {
        const size_t dev = device_index(device);
        std::lock_guard<std::mutex> lock(mutex_);
        return failed_ ?
            std::nullopt : take_device_locked(dev);
    }

    // Select among tasks whose upstream Token intervals, KV predecessor,
    // Bank lifetime and external resources are ready. The optional drain-first
    // policy gives the earliest unfinished Region priority on THIS device,
    // without waiting for that Region when it cannot currently execute.
    // This preserves cross-device Chunk pipelining and avoids idle workers.
    // Legacy same-Phone-graph affinity takes precedence only when disabled.
    std::optional<llama_region_ring_task> wait_take(
            llama_region_ring_device device,
            size_t preferred_region = std::numeric_limits<size_t>::max(),
            int preferred_tokens = -1,
            const resource_ready_predicate & resource_ready = {},
            bool drain_first_region = false) {
        const size_t dev = device_index(device);
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] {
            return failed_ || all_done_locked() ||
                   has_claimable_locked(dev, resource_ready);
        });
        if (failed_ || all_done_locked()) {
            return std::nullopt;
        }
        return take_device_locked(
            dev, preferred_region, preferred_tokens, resource_ready,
            drain_first_region);
    }

    // An external Bank refill or Phone input PUSH became available. Acquire
    // READY mutex before notifying so that a state change cannot fall between
    // wait_take()'s predicate check and its atomic unlock-and-sleep. Call
    // after releasing the Bank/PUSH mutex to avoid inverted lock ordering.
    void notify_external_ready() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
        }
        cv_.notify_all();
    }

    // PC push is allowed as soon as ALL upstream token intervals are
    // available. Unlike Phone compute, it does not wait for the preceding
    // Phone chunk's KV commit. Each Phone region has two independent host
    // landing slots; claiming an input reserves one until release_input_push.
    std::optional<llama_region_ring_task> wait_take_input_push() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&]() {
            return failed_ || all_done_locked() ||
                std::any_of(phone_push_queue_.begin(), phone_push_queue_.end(),
                    [&](const auto & job) {
                        return (phone_input_stream_ || phone_push_inflight_[job.region] < 2);
                    });
        });
        if (failed_ || all_done_locked()) {
            return std::nullopt;
        }
        const auto it = std::find_if(
            phone_push_queue_.begin(), phone_push_queue_.end(),
            [&](const auto & job) {
                return (phone_input_stream_ || phone_push_inflight_[job.region] < 2);
            });
        if (it == phone_push_queue_.end()) {
            return std::nullopt;
        }
        const auto job = *it;
        phone_push_queue_.erase(it);
        if (phone_push_state_[job.region][job.chunk] != 1) {
            throw std::runtime_error("Phone input push task claimed twice");
        }
        phone_push_state_[job.region][job.chunk] = 2;
        ++phone_push_inflight_[job.region];
        return job;
    }

    std::optional<llama_region_ring_task> try_take_input_push() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) { return std::nullopt; }
        const auto it = std::find_if(
            phone_push_queue_.begin(), phone_push_queue_.end(),
            [&](const auto & job) {
                return (phone_input_stream_ || phone_push_inflight_[job.region] < 2);
            });
        if (it == phone_push_queue_.end()) { return std::nullopt; }
        const auto job = *it;
        phone_push_queue_.erase(it);
        if (phone_push_state_[job.region][job.chunk] != 1) {
            throw std::runtime_error("Phone input push task claimed twice");
        }
        phone_push_state_[job.region][job.chunk] = 2;
        ++phone_push_inflight_[job.region];
        return job;
    }

    void release_input_push(const llama_region_ring_task & job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!track_phone_input_push_ ||
                    job.region >= phone_push_state_.size() ||
                    job.chunk >= phone_push_state_[job.region].size() ||
                    phone_push_state_[job.region][job.chunk] != 2 ||
                    phone_push_inflight_[job.region] == 0) {
                throw std::runtime_error("invalid Phone input push release");
            }
            phone_push_state_[job.region][job.chunk] = 3;
            --phone_push_inflight_[job.region];
        }
        cv_.notify_all();
    }

    void complete(const llama_region_ring_task & task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!valid_running_locked(task)) {
                throw std::runtime_error(
                    "invalid region ring completion");
            }
            complete_locked(task);
        }
        cv_.notify_all();
    }

    // A directional Meta island may have completed every causal operation
    // required to start its next chunk while its final P2C payload is still in
    // flight. DEFERRED releases only the same-region sequence dependency.
    // Downstream interval dependencies remain blocked until
    // complete_deferred() publishes the actual stage output.
    void defer(const llama_region_ring_task & task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!valid_running_locked(task) || slot_pool_size_ > 0) {
                throw std::runtime_error(
                    "invalid region ring deferred completion");
            }
            state_[task.region][task.chunk] = 5;
            observe_locked(llama_region_ring_task_event::DEFER, task);
            if (!failed_) {
                offer_locked(task.region, task.chunk + 1);
            }
        }
        cv_.notify_all();
    }

    void complete_deferred(const llama_region_ring_task & task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!valid_deferred_locked(task)) {
                throw std::runtime_error(
                    "invalid region ring deferred join");
            }
            complete_locked(task);
        }
        cv_.notify_all();
    }

    void fail(const llama_region_ring_task & task) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!valid_running_locked(task) &&
                    !valid_deferred_locked(task)) {
                throw std::runtime_error(
                    "invalid region ring failure");
            }
            state_[task.region][task.chunk] = 4;
            observe_locked(llama_region_ring_task_event::FAIL, task);
            failed_ = true;
        }
        cv_.notify_all();
    }

    void cancel() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            failed_ = true;
        }
        cv_.notify_all();
    }

private:
    void observe_locked(
            llama_region_ring_task_event event,
            const llama_region_ring_task & task) const {
        if (task_event_observer_) {
            task_event_observer_(event, task);
        }
    }

    static size_t device_index(
            llama_region_ring_device device) {
        const size_t dev = (size_t) device;
        if (dev >= 3) {
            throw std::runtime_error(
                "invalid region ring device");
        }
        return dev;
    }

    bool all_done_locked() const {
        return finished_ == total_tasks_;
    }

    bool valid_running_locked(
            const llama_region_ring_task & task) const {
        return task.region < regions_.size() &&
               task.chunk < state_[task.region].size() &&
               state_[task.region][task.chunk] == 2;
    }

    bool valid_deferred_locked(
            const llama_region_ring_task & task) const {
        return task.region < regions_.size() &&
               task.chunk < state_[task.region].size() &&
               state_[task.region][task.chunk] == 5;
    }

    void complete_locked(const llama_region_ring_task & task) {
        if (slot_pool_size_ > 0) {
            // Legacy bounded-slot mode remains uniform-chunk only.
            if (task.region > 0) {
                if (task.input_slot < 0 ||
                        (size_t) task.input_slot >=
                            output_slots_[task.region - 1].size()) {
                    throw std::runtime_error(
                        "region ring task lost its input slot lease");
                }
                auto & input =
                    output_slots_[task.region - 1]
                                 [(size_t) task.input_slot];
                if (input.state != 3 ||
                        input.chunk != task.chunk) {
                    throw std::runtime_error(
                        "region ring input slot released before consumption");
                }
                input = {};
            }
            if (task.region + 1 < regions_.size()) {
                if (task.output_slot < 0 ||
                        (size_t) task.output_slot >=
                            output_slots_[task.region].size()) {
                    throw std::runtime_error(
                        "region ring task lost its output slot lease");
                }
                auto & output =
                    output_slots_[task.region]
                                 [(size_t) task.output_slot];
                if (output.state != 1 ||
                        output.chunk != task.chunk) {
                    throw std::runtime_error(
                        "region ring output slot was overwritten");
                }
                output.state = 2;
            }
        }

        state_[task.region][task.chunk] = 3;
        ++finished_;
        observe_locked(llama_region_ring_task_event::COMPLETE, task);

        if (failed_) {
            return;
        }

        if (task.region + 1 < regions_.size()) {
            const size_t next_region = task.region + 1;
            const int sb = task.token_begin;
            const int se = sb + task.n_tokens;
            for (size_t dst = 0;
                 dst < chunk_sizes_[next_region].size();
                 ++dst) {
                const int db =
                    chunk_begins_[next_region][dst];
                const int de =
                    db + chunk_sizes_[next_region][dst];
                if (std::min(se, de) <=
                        std::max(sb, db)) {
                    continue;
                }
                int & pending =
                    input_pending_[next_region][dst];
                if (pending <= 0) {
                    throw std::runtime_error(
                        "region ring interval dependency underflow");
                }
                --pending;
                if (pending == 0) {
                    offer_phone_input_push_locked(next_region, dst);
                    offer_locked(next_region, dst);
                }
            }
        }

        // Normal completion releases the next same-region chunk here.
        // Deferred completion already released it in defer(); offer_locked()
        // is idempotent because that task is no longer state 0.
        offer_locked(task.region, task.chunk + 1);
    }

    struct output_slot {
        size_t  chunk = 0;
        uint8_t state = 0;
    };

    int find_free_slot_locked(size_t edge) const {
        if (edge >= output_slots_.size()) {
            return -1;
        }
        const auto & slots = output_slots_[edge];
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].state == 0) {
                return (int) i;
            }
        }
        return -1;
    }

    int find_ready_slot_locked(
            size_t edge, size_t chunk) const {
        if (edge >= output_slots_.size()) {
            return -1;
        }
        const auto & slots = output_slots_[edge];
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].state == 2 &&
                    slots[i].chunk == chunk) {
                return (int) i;
            }
        }
        return -1;
    }

    bool claimable_locked(
            const llama_region_ring_task & task) const {
        // Adjacent streamed GPU Regions live in different Banks and may
        // interleave as soon as their token-interval dependencies become
        // READY. Only same-Bank reuse needs an extra lifetime constraint:
        //
        //   rank0 -> A, rank1 -> B, rank2 -> A, rank3 -> B, ...
        //
        // Therefore rank k>=2 waits only for rank k-2 to drain. The previous
        // "all earlier GPU Regions must finish" rule serialized the Ring.
        if (gpu_two_bank_lifetime_ &&
                regions_[task.region].device ==
                    llama_region_ring_device::GPU) {
            size_t gpu_rank = 0;
            for (size_t r = 0; r < task.region; ++r) {
                gpu_rank +=
                    regions_[r].device ==
                    llama_region_ring_device::GPU;
            }

            if (gpu_rank >= 2) {
                const size_t predecessor_rank = gpu_rank - 2;
                size_t seen_rank = 0;
                size_t predecessor_region = regions_.size();
                for (size_t r = 0; r < task.region; ++r) {
                    if (regions_[r].device !=
                            llama_region_ring_device::GPU) {
                        continue;
                    }
                    if (seen_rank == predecessor_rank) {
                        predecessor_region = r;
                        break;
                    }
                    ++seen_rank;
                }

                if (predecessor_region >= regions_.size() ||
                        std::any_of(
                            state_[predecessor_region].begin(),
                            state_[predecessor_region].end(),
                            [](uint8_t state) { return state != 3; })) {
                    return false;
                }
            }
        }

        if (slot_pool_size_ == 0) {
            return true;
        }
        if (task.region + 1 < regions_.size() &&
                find_free_slot_locked(task.region) < 0) {
            return false;
        }
        if (task.region > 0 &&
                find_ready_slot_locked(
                    task.region - 1, task.chunk) < 0) {
            return false;
        }
        return true;
    }

    bool resource_claimable_locked(
            const llama_region_ring_task & task,
            const resource_ready_predicate & resource_ready) const {
        return claimable_locked(task) &&
               (!resource_ready || resource_ready(task));
    }

    bool has_claimable_locked(
            size_t dev,
            const resource_ready_predicate & resource_ready = {}) const {
        const auto & queue = queues_[dev];
        return std::any_of(
            queue.begin(), queue.end(),
            [this, &resource_ready](const auto & task) {
                return resource_claimable_locked(task, resource_ready);
            });
    }

    std::optional<llama_region_ring_task>
    take_device_locked(
            size_t dev,
            size_t preferred_region = std::numeric_limits<size_t>::max(),
            int preferred_tokens = -1,
            const resource_ready_predicate & resource_ready = {},
            bool drain_first_region = false) {
        auto & queue = queues_[dev];
        auto it = queue.end();
        if (drain_first_region) {
            // Region order is the layer/Cycle order. A later READY Chunk
            // must not take GPU time away from an earlier executable Region:
            // draining the earlier Bank creates a longer H2D overlap window
            // for the next same-Bank Region (G0 -> G2 -> G4).
            // Critically, do not add a whole-Region completion barrier:
            // if the earliest Region is waiting for data, Bank or PUSH,
            // run another eligible Region to keep this worker productive.
            size_t earliest = regions_.size();
            for (auto candidate = queue.begin();
                 candidate != queue.end(); ++candidate) {
                if (candidate->region < earliest &&
                        resource_claimable_locked(*candidate, resource_ready)) {
                    it = candidate;
                    earliest = candidate->region;
                }
            }
        } else if (preferred_region < regions_.size() &&
                   preferred_tokens > 0) {
            it = std::find_if(
                queue.begin(), queue.end(),
                [this, preferred_region, preferred_tokens,
                 &resource_ready](const auto & task) {
                    return task.region == preferred_region &&
                           task.n_tokens == preferred_tokens &&
                           resource_claimable_locked(task, resource_ready);
                });
        }
        if (it == queue.end() && !drain_first_region) {
            it = std::find_if(
                queue.begin(), queue.end(),
                [this, &resource_ready](const auto & task) {
                    return resource_claimable_locked(task, resource_ready);
                });
        }
        if (it == queue.end()) {
            return std::nullopt;
        }

        auto task = *it;
        queue.erase(it);
        if (state_[task.region][task.chunk] != 1 ||
                (size_t) regions_[task.region].device != dev) {
            throw std::runtime_error(
                "region ring task was claimed twice or by wrong device");
        }

        if (slot_pool_size_ > 0) {
            if (task.region + 1 < regions_.size()) {
                task.output_slot =
                    find_free_slot_locked(task.region);
                if (task.output_slot < 0) {
                    throw std::runtime_error(
                        "region ring output slot disappeared while claiming");
                }
                auto & output =
                    output_slots_[task.region]
                                 [(size_t) task.output_slot];
                output = {task.chunk, 1};
            }
            if (task.region > 0) {
                task.input_slot =
                    find_ready_slot_locked(
                        task.region - 1, task.chunk);
                if (task.input_slot < 0) {
                    throw std::runtime_error(
                        "region ring input slot disappeared while claiming");
                }
                auto & input =
                    output_slots_[task.region - 1]
                                 [(size_t) task.input_slot];
                input.state = 3;
            }
        }

        state_[task.region][task.chunk] = 2;
        observe_locked(llama_region_ring_task_event::CLAIM, task);
        return task;
    }

    void offer_phone_input_push_locked(size_t region, size_t chunk) {
        if (!track_phone_input_push_ || region == 0 ||
                region >= regions_.size() ||
                regions_[region].device != llama_region_ring_device::PHONE ||
                chunk >= chunk_sizes_[region].size() ||
                input_pending_[region][chunk] != 0 ||
                phone_push_state_[region][chunk] != 0) {
            return;
        }
        phone_push_state_[region][chunk] = 1;
        phone_push_queue_.push_back({
            region, chunk,
            chunk_begins_[region][chunk], chunk_sizes_[region][chunk]
        });
    }

    void offer_locked(size_t region, size_t chunk) {
        if (region >= regions_.size() ||
                chunk >= chunk_sizes_[region].size() ||
                state_[region][chunk] != 0 ||
                input_pending_[region][chunk] != 0 ||
                (chunk > 0 &&
                 state_[region][chunk - 1] != 3 &&
                 state_[region][chunk - 1] != 5)) {
            return;
        }

        state_[region][chunk] = 1;
        auto & queue = queues_[(size_t) regions_[region].device];
        queue.push_back({
            region,
            chunk,
            chunk_begins_[region][chunk],
            chunk_sizes_[region][chunk]
        });
        observe_locked(llama_region_ring_task_event::READY, queue.back());
    }

    const std::vector<llama_region_ring_region> regions_;
    const std::vector<int> region_chunk_tokens_;
    const size_t slot_pool_size_ = 0;
    const bool track_phone_input_push_ = false;
    // Stream transport is bounded by the Phone's host byte budget/TCP backpressure,
    // not an RPC credit for each staged Chunk.
    const bool phone_input_stream_ = false;
    std::vector<std::vector<uint8_t>> phone_push_state_;
    std::vector<size_t> phone_push_inflight_;
    std::deque<llama_region_ring_task> phone_push_queue_;
    const int n_tokens_ = 0;
    const bool gpu_two_bank_lifetime_ = false;
    const task_event_observer task_event_observer_;
    std::vector<std::vector<output_slot>> output_slots_;
    std::vector<std::vector<int>> chunk_begins_;
    std::vector<std::vector<int>> chunk_sizes_;
    std::vector<std::vector<int>> input_pending_;
    std::vector<std::vector<uint8_t>> state_;
    std::array<std::deque<llama_region_ring_task>, 3> queues_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    size_t total_tasks_ = 0;
    size_t finished_ = 0;
    size_t next_device_ = 0;
    bool failed_ = false;
};

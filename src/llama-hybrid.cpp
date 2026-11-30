#include "llama-hybrid.h"
#include "llama-hybrid-arch.h"
#include "llama-hybrid-profile-cpu-threadpool.h"
#include "llama-region-ring.h"
#include "llama-region-ring-planner.h"
#include "llama-region-ring-htp-memory.h"
#include "llama-region-ring-real-profile.h"

#include "../ggml/src/ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-rpc.h"
#include "llama-impl.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <iterator>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

static constexpr int LLAMA_HYBRID_RPC_WARMUP_RUNS      = 2;
static constexpr int LLAMA_HYBRID_RPC_MEASURE_RUNS     = 5;
static constexpr int LLAMA_HYBRID_COMPUTE_WARMUP_RUNS  = 1;
static constexpr int LLAMA_HYBRID_COMPUTE_MEASURE_RUNS = 3;

static constexpr int                  LLAMA_HYBRID_PROFILE_TOKENS          = 16;
static constexpr int                  LLAMA_HYBRID_REFERENCE_TOKENS        = 128;
static constexpr int                  LLAMA_HYBRID_PROFILE_BLOCK_LAYERS    = 5;
static constexpr std::array<int, 13>  LLAMA_HYBRID_CHUNK_TOKEN_CANDIDATES = { 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256 };
static constexpr std::array<int, 8>   LLAMA_HYBRID_REGION_CHUNK_CANDIDATES = { 8, 16, 32, 64, 96, 128, 192, 256 };
static constexpr std::array<int, 11>  LLAMA_HYBRID_CPU_LAYER_TOKENS        = { 1, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256 };
static constexpr std::array<int, 11>  LLAMA_HYBRID_PHONE_LAYER_TOKENS      = { 1, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256 };
static constexpr std::array<int, 11>  LLAMA_HYBRID_GPU_LAYER_TOKENS        = { 1, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256 };
static constexpr int                  LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS       = 4;
static constexpr std::array<int, 4>   LLAMA_HYBRID_MOE_CPU_BLOCK_TOKENS       = { 1, 64, 128, 256 };
static constexpr std::array<int, 4>   LLAMA_HYBRID_LOW_TENSOR_ANCHORS          = { 1, 2, 4, 8 };
static constexpr size_t               LLAMA_HYBRID_TENSOR_DEPTH_BUCKETS         = 4;
static constexpr int                  LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS  = 4;
static constexpr std::array<float, 8> LLAMA_HYBRID_FFN_RATIO_PROBES        = { 0.05f, 0.20f, 0.35f, 0.50f, 0.65f, 0.80f, 0.95f, 1.00f };
static constexpr std::array<int, 4>   LLAMA_HYBRID_PREFILL_KV_ANCHORS     = { 128, 256, 1024, 4096 };
static constexpr std::array<int, 2>   LLAMA_HYBRID_PHONE_BLOCK_CANDIDATES = { 1, LLAMA_HYBRID_PROFILE_BLOCK_LAYERS };
static constexpr size_t               LLAMA_HYBRID_PHONE_PREFILL_ROUTE_LANES  = 4;
static constexpr size_t               LLAMA_HYBRID_PHONE_PREFILL_RETURN_LANES = 2;

static constexpr double LLAMA_HYBRID_PC_MEMORY_FRACTION            = 0.70;
static constexpr double LLAMA_HYBRID_PHONE_MEMORY_FRACTION_DEFAULT = 0.90;
static constexpr double LLAMA_HYBRID_GPU_MEMORY_FRACTION           = 0.90;
// APPLY_WIDE uses the backend-reported available memory for feasibility.
// GPU Bank/KV/scratch and HTP session mapping remain hard capacity checks.
static constexpr long double LLAMA_REGION_RING_PC_MEMORY_FRACTION  = 1.0L;
static constexpr long double LLAMA_REGION_RING_GPU_MEMORY_FRACTION = 0.97L;
static constexpr long double LLAMA_REGION_RING_PHONE_MEMORY_FRACTION = 1.0L;
static constexpr long double LLAMA_REGION_RING_HTP_SHARED_MEMORY_FRACTION = 1.0L;
static constexpr long double LLAMA_REGION_RING_HTP_SESSION_VMEM_MIB = 3200.0L;

static double llama_hybrid_phone_memory_fraction() {
    const char * value = std::getenv("LLAMA_HYBRID_PHONE_MEMORY_FRACTION");
    if (value == nullptr || *value == '\0') {
        return LLAMA_HYBRID_PHONE_MEMORY_FRACTION_DEFAULT;
    }

    char * end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' ||
        !std::isfinite(parsed) || parsed <= 0.0) {
        return LLAMA_HYBRID_PHONE_MEMORY_FRACTION_DEFAULT;
    }
    return std::min(parsed, 1.0);
}

// HYBRID_AUTO uses a two-level search.  The cheap pass ranks complete
// (topology, XT, R) candidates, while the expensive pass expands stage
// macro sizes (XG/XC/XP) and runs the full pipeline simulator.
static constexpr size_t LLAMA_HYBRID_COARSE_FAMILY_TOP_K = 24;
static constexpr size_t LLAMA_HYBRID_COARSE_GLOBAL_TOP_K = 64;
static constexpr size_t LLAMA_HYBRID_COARSE_MARGIN_POOL  = 256;
static constexpr double LLAMA_HYBRID_COARSE_MARGIN       = 1.20;

static std::mutex                              g_llama_hybrid_runtime_plan_mutex;
static std::optional<llama_hybrid_plan>        g_llama_hybrid_runtime_plan;
static std::optional<llama_hybrid_profile>     g_llama_hybrid_runtime_profile;
static std::optional<llama_hybrid_constraints> g_llama_hybrid_runtime_constraints;
static std::optional<llama_hybrid_wave_calibration> g_llama_hybrid_runtime_wave_calibration;

static bool llama_hybrid_select_tensor_chunks(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        int                          total_tokens,
        int                          chunk_tokens,
        int                          max_chunks,
        std::vector<int> &           result);
static bool llama_hybrid_select_tensor_phone_chunks(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        int                          total_tokens,
        int                          chunk_tokens,
        int                          max_chunks,
        std::vector<int> &           result);
static double llama_hybrid_tensor_depth_factor(int tensor_layers);

static bool llama_hybrid_runtime_plan_valid(const llama_hybrid_plan & plan) {
    return plan.tensor_layers >= 0 && plan.phone_layers >= 0 && plan.pc_layers >= 0 &&
           plan.tensor_layers + plan.phone_layers + plan.pc_layers > 0 && plan.tensor_pc_ratio > 0.0f &&
           plan.tensor_pc_ratio < 1.0f && plan.gpu_pc_layers >= 0 && plan.gpu_pc_layers <= plan.pc_layers &&
           plan.gpu_chunk_tokens > 0 && plan.cpu_chunk_tokens > 0 && plan.tensor_chunk_tokens > 0 &&
           plan.phone_chunk_tokens > 0;
}

static void llama_hybrid_runtime_set_dual_return(bool enabled) {
#ifdef _WIN32
    _putenv_s("GGML_META_PREFILL_DUAL_RETURN", enabled ? "1" : "");
#else
    if (enabled) {
        setenv("GGML_META_PREFILL_DUAL_RETURN", "1", 1);
    } else {
        unsetenv("GGML_META_PREFILL_DUAL_RETURN");
    }
#endif
}

bool llama_hybrid_runtime_plan_set(const llama_hybrid_plan & plan) {
    if (!llama_hybrid_runtime_plan_valid(plan)) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        g_llama_hybrid_runtime_plan = plan;
        g_llama_hybrid_runtime_wave_calibration.reset();
        llama_hybrid_runtime_set_dual_return(
            plan.tensor_layers > 0 && !plan.tensor_phone_primary);
    }

    LLAMA_LOG_INFO(
        "[HYBRID_RUNTIME] plan published T=%d primary=%s P=%d C=%d "
        "R=%.3f Rlow=%.3f Rhigh=%.3f Rhigh_layers=%d G=%d "
        "XG=%d XC=%d XT=%d XP=%d\n",
        plan.tensor_layers,
        plan.tensor_phone_primary ? "PHONE" : "PC",
        plan.phone_layers, plan.pc_layers, plan.tensor_pc_ratio,
        plan.tensor_pc_ratio_low,
        plan.tensor_pc_ratio_high,
        plan.tensor_pc_ratio_high_layers,
        plan.gpu_pc_layers, plan.gpu_chunk_tokens, plan.cpu_chunk_tokens,
        plan.tensor_chunk_tokens, plan.phone_chunk_tokens);
    return true;
}

bool llama_hybrid_runtime_plan_get(llama_hybrid_plan & plan) {
    std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
    if (!g_llama_hybrid_runtime_plan.has_value()) {
        return false;
    }
    plan = *g_llama_hybrid_runtime_plan;
    return true;
}

void llama_hybrid_runtime_wave_calibration_set(
        const llama_hybrid_wave_calibration & calibration) {
    std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
    g_llama_hybrid_runtime_wave_calibration = calibration;
}

bool llama_hybrid_runtime_wave_calibration_get(
        llama_hybrid_wave_calibration & calibration) {
    std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
    if (!g_llama_hybrid_runtime_wave_calibration.has_value()) {
        return false;
    }
    calibration = *g_llama_hybrid_runtime_wave_calibration;
    return true;
}

void llama_hybrid_runtime_plan_clear() {
    std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
    g_llama_hybrid_runtime_plan.reset();
    g_llama_hybrid_runtime_profile.reset();
    g_llama_hybrid_runtime_constraints.reset();
    g_llama_hybrid_runtime_wave_calibration.reset();
    llama_hybrid_runtime_set_dual_return(false);
}

int llama_hybrid_runtime_prefill_chunk_tokens() {
    std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
    return g_llama_hybrid_runtime_plan.has_value() ? g_llama_hybrid_runtime_plan->tensor_chunk_tokens : 0;
}

int llama_hybrid_runtime_prefill_attn_group_chunks() {
    const char * value = std::getenv("LLAMA_HYBRID_ATTN_GROUP_CHUNKS");
    if (value == nullptr) {
        return 1;
    }
    const int group = std::atoi(value);
    return group == 2 || group == 4 ? group : 1;
}

bool llama_hybrid_runtime_prefill_dag_enabled() {
    const char * value = std::getenv("LLAMA_HYBRID_PREFILL_DAG");
    return value != nullptr && std::atoi(value) != 0;
}

int llama_hybrid_runtime_prefill_dag_max_ahead() {
    const char * value = std::getenv("LLAMA_HYBRID_DAG_MAX_AHEAD");
    if (value == nullptr) {
        return 2;
    }
    return std::max(1, std::atoi(value));
}

bool llama_hybrid_runtime_prefill_dag_eligible(int layer_begin, int layer_end) {
    if (!llama_hybrid_runtime_prefill_dag_enabled()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
    if (!g_llama_hybrid_runtime_plan.has_value()) {
        return false;
    }

    const llama_hybrid_plan & plan = *g_llama_hybrid_runtime_plan;
    const int tensor_begin = plan.pc_layers;
    const int tensor_end   = tensor_begin + plan.tensor_layers;

    return plan.gpu_pc_layers > 0 &&
           plan.pc_layers == plan.gpu_pc_layers &&
           plan.tensor_layers > 0 &&
           plan.phone_layers == 0 &&
           layer_begin == tensor_begin &&
           layer_end == tensor_end;
}

std::vector<int> llama_hybrid_split_chunks(int tokens, int n_chunks) {
    if (tokens <= 0 || n_chunks <= 0 || n_chunks > tokens) {
        return {};
    }

    const int base      = tokens / n_chunks;
    const int remainder = tokens % n_chunks;

    std::vector<int> result(n_chunks, base);
    for (int i = 0; i < remainder; ++i) {
        ++result[i];
    }
    return result;
}

std::vector<int> llama_hybrid_split_by_chunk_size(int tokens, int chunk_tokens) {
    if (tokens <= 0 || chunk_tokens <= 0) {
        return {};
    }

    std::vector<int> result;
    result.reserve((tokens + chunk_tokens - 1) / chunk_tokens);
    while (tokens > 0) {
        const int current = std::min(tokens, chunk_tokens);
        result.push_back(current);
        tokens -= current;
    }
    return result;
}

std::vector<int> llama_hybrid_split_tensor_chunks(int tokens, int chunk_tokens) {
    std::vector<int> result = llama_hybrid_split_by_chunk_size(tokens, chunk_tokens);
    if (result.size() < 2 || chunk_tokens <= 0) {
        return result;
    }

    // Tiny Tensor tails still pay a complete RPC snapshot/return transaction
    // and run inefficient small kernels. Merge only tails <= 1/4 XT into the
    // previous full chunk, while bounding the merged chunk to <= 1.25 XT.
    const int tail          = result.back();
    const int threshold     = chunk_tokens / 4;
    const int merged_tokens = result[result.size() - 2] + tail;
    const int max_merged    = chunk_tokens + threshold;

    if (tail < chunk_tokens &&
        tail <= threshold &&
        merged_tokens <= max_merged) {
        result[result.size() - 2] = merged_tokens;
        result.pop_back();
    }

    return result;
}

static std::vector<std::vector<int>> llama_hybrid_tensor_chunk_layout_candidates(
        int tokens, int chunk_tokens) {
    std::vector<std::vector<int>> result;
    if (tokens <= 0 || chunk_tokens <= 0) {
        return result;
    }

    const auto add_unique = [&](std::vector<int> layout) {
        if (layout.empty()) {
            return;
        }
        if (std::find(result.begin(), result.end(), layout) == result.end()) {
            result.push_back(std::move(layout));
        }
    };

    const std::vector<int> raw =
        llama_hybrid_split_by_chunk_size(tokens, chunk_tokens);
    add_unique(raw);

    // Keep the previous tiny-tail merge as a candidate rather than a rule.
    add_unique(llama_hybrid_split_tensor_chunks(tokens, chunk_tokens));

    // XT is a nominal micro-batch scale, not a hard size. Search balanced
    // layouts down to the fewest chunks whose largest chunk stays <= 1.25 XT.
    // This lets the cost model trade fewer RPC waves against larger kernels and
    // naturally account for odd/even dual-return pairing.
    const int slack            = std::max(1, chunk_tokens / 4);
    const int max_chunk_tokens = chunk_tokens + slack;
    const int raw_chunks       = (int) raw.size();
    const int min_chunks       = std::max(
        1, (tokens + max_chunk_tokens - 1) / max_chunk_tokens);

    for (int n_chunks = raw_chunks; n_chunks >= min_chunks; --n_chunks) {
        std::vector<int> balanced =
            llama_hybrid_split_chunks(tokens, n_chunks);
        if (balanced.empty()) {
            continue;
        }
        if (*std::max_element(balanced.begin(), balanced.end()) <=
            max_chunk_tokens) {
            add_unique(std::move(balanced));
        }
    }

    return result;
}

std::vector<llama_hybrid_boundary_block> llama_hybrid_plan_boundary(
        int tokens, int upstream_chunk_tokens, int downstream_chunk_tokens) {
    if (tokens <= 0 || upstream_chunk_tokens <= 0 || downstream_chunk_tokens <= 0) {
        return {};
    }

    std::vector<llama_hybrid_boundary_block> blocks;
    for (int output_begin = 0; output_begin < tokens; output_begin += downstream_chunk_tokens) {
        llama_hybrid_boundary_block block;
        block.output.token_begin = output_begin;
        block.output.n_tokens    = std::min(downstream_chunk_tokens, tokens - output_begin);

        const int output_end = output_begin + block.output.n_tokens;
        int input_begin = output_begin - output_begin % upstream_chunk_tokens;
        while (input_begin < output_end) {
            const int input_end    = std::min(input_begin + upstream_chunk_tokens, tokens);
            const int overlap_begin = std::max(output_begin, input_begin);
            const int overlap_end   = std::min(output_end, input_end);
            if (overlap_begin < overlap_end) {
                block.inputs.push_back({ overlap_begin, overlap_end - overlap_begin });
            }
            input_begin = input_end;
        }

        GGML_ASSERT(!block.inputs.empty());
        if (block.inputs.size() > 1) {
            block.action = llama_hybrid_boundary_action::ACCUMULATE;
        } else {
            const int upstream_begin = output_begin - output_begin % upstream_chunk_tokens;
            const int upstream_size  = std::min(upstream_chunk_tokens, tokens - upstream_begin);
            block.action = output_begin == upstream_begin && block.output.n_tokens == upstream_size ?
                llama_hybrid_boundary_action::PASS : llama_hybrid_boundary_action::SPLIT;
        }

        blocks.push_back(std::move(block));
    }
    return blocks;
}

static std::vector<std::vector<int>> llama_hybrid_probe_chunk_layouts(const llama_hybrid_profile & profile) {
    std::vector<std::vector<int>> result;

    const int reference_tokens = profile.reference_tokens > 0 ? profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS;
    for (const int chunk_tokens : LLAMA_HYBRID_CHUNK_TOKEN_CANDIDATES) {
        std::vector<int> chunks = llama_hybrid_split_by_chunk_size(reference_tokens, chunk_tokens);
        if (chunks.empty() || *std::min_element(chunks.begin(), chunks.end()) < profile.probe_chunk_min_tokens) {
            continue;
        }
        result.push_back(std::move(chunks));
    }
    return result;
}

std::vector<int> llama_hybrid_probe_chunk_tokens(const llama_hybrid_profile & profile) {
    const auto layouts = llama_hybrid_probe_chunk_layouts(profile);

    std::vector<int> result;
    for (const auto & chunks : layouts) {
        result.insert(result.end(), chunks.begin(), chunks.end());
    }

    // The reference layout is intentionally small, but Tensor runtime can use
    // much larger XT values at the real ubatch.  Probe those anchors directly
    // instead of extrapolating 192/256-token GPU/RPC behavior from <=128.
    for (const int chunk_tokens : LLAMA_HYBRID_CHUNK_TOKEN_CANDIDATES) {
        if (chunk_tokens > 0) {
            result.push_back(chunk_tokens);
        }
    }

    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

static std::vector<int> llama_hybrid_probe_transfer_tokens(const llama_hybrid_profile & profile) {
    std::vector<int> result = llama_hybrid_probe_chunk_tokens(profile);
    const int reference_tokens = profile.reference_tokens > 0 ? profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS;
    if (profile.probe_tokens > 0) {
        result.push_back(profile.probe_tokens);
    }
    if (reference_tokens > 0) {
        result.push_back(reference_tokens);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

static std::vector<std::pair<int, int>> llama_hybrid_probe_dual_chunks(const llama_hybrid_profile & profile) {
    const auto                    layouts = llama_hybrid_probe_chunk_layouts(profile);
    std::set<std::pair<int, int>> pairs;

    for (const auto & chunks : layouts) {
        for (size_t i = 0; i + 1 < chunks.size(); i += 2) {
            pairs.emplace(chunks[i], chunks[i + 1]);
        }
    }

    // Large XT layouts (notably 192/256 for ubatch 512) do not appear in the
    // 128-token reference layout.  Measure their common paired return case so
    // Tensor scoring does not fall back to a single-transfer approximation.
    for (const int chunk_tokens : LLAMA_HYBRID_CHUNK_TOKEN_CANDIDATES) {
        if (chunk_tokens > 0) {
            pairs.emplace(chunk_tokens, chunk_tokens);
        }
    }
    return { pairs.begin(), pairs.end() };
}

template<size_t N>
static double llama_hybrid_rpc_median(std::array<double, N> samples) {
    static_assert(N > 0, "median needs at least one sample");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void llama_hybrid_update_weight_bytes(llama_hybrid_profile & profile) {
    profile.total_weight_bytes_per_layer = profile.attn_weight_bytes_per_layer + profile.ffn_weight_bytes_per_layer;
}

static void * llama_hybrid_rpc_get_proc_address(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) {
        return nullptr;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    return reg == nullptr ? nullptr : ggml_backend_reg_get_proc_address(reg, name);
}

// Synthetic HYBRID_PROFILE graphs allocate zero-filled weight storage instead
// of loading real model weights. That is sufficient for CPU/CUDA, but an
// OpenCL RPC server with GGML_OPENCL_SOA_Q must still run its quantized
// set_tensor path once so Q4_K/Q5_K/Q6_K/etc. receive their backend-private
// SoA sub-buffers/images. Keep this RPC-only: non-RPC CPU/CUDA profiling keeps
// the existing buffer_clear behavior unchanged.
static bool llama_hybrid_profile_init_rpc_quantized_leafs(
        ggml_backend_t backend,
        ggml_cgraph *  graph) {
    const auto init_zero =
        reinterpret_cast<ggml_backend_rpc_init_zero_tensor_t>(
            llama_hybrid_rpc_get_proc_address(
                backend,
                GGML_BACKEND_RPC_INIT_ZERO_TENSOR_PROC));

    if (init_zero == nullptr) {
        return true;
    }

    size_t initialized = 0;
    size_t initialized_bytes = 0;

    for (int i = 0; i < graph->n_leafs; ++i) {
        ggml_tensor * leaf = graph->leafs[i];
        if (leaf == nullptr ||
            leaf->buffer == nullptr ||
            !ggml_is_quantized(leaf->type)) {
            continue;
        }

        if (!init_zero(leaf)) {
            LLAMA_LOG_ERROR(
                "[HYBRID_PROFILE_RPC_QUANT_INIT] status=FAILED "
                "backend=%s leaf=%s type=%s bytes=%zu\n",
                ggml_backend_name(backend),
                leaf->name,
                ggml_type_name(leaf->type),
                ggml_nbytes(leaf));
            return false;
        }

        ++initialized;
        initialized_bytes += ggml_nbytes(leaf);
    }

    if (initialized > 0) {
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_RPC_QUANT_INIT] status=OK backend=%s "
            "tensors=%zu bytes=%zu\n",
            ggml_backend_name(backend),
            initialized,
            initialized_bytes);
    }

    return true;
}

static bool llama_hybrid_profile_rpc_fence(ggml_backend_t backend, double & result_ms) {
    const auto rpc_fence = reinterpret_cast<ggml_backend_rpc_fence_t>(
        llama_hybrid_rpc_get_proc_address(backend, GGML_BACKEND_RPC_FENCE_PROC));
    if (rpc_fence == nullptr) {
        LLAMA_LOG_ERROR("%s: backend %s does not support RPC fence\n", __func__, ggml_backend_name(backend));
        return false;
    }

    std::array<double, LLAMA_HYBRID_RPC_MEASURE_RUNS> samples;
    for (int run = 0; run < LLAMA_HYBRID_RPC_WARMUP_RUNS + LLAMA_HYBRID_RPC_MEASURE_RUNS; ++run) {
        const int64_t begin_us = ggml_time_us();
        rpc_fence(backend);
        const int64_t end_us = ggml_time_us();

        if (run >= LLAMA_HYBRID_RPC_WARMUP_RUNS) {
            samples[run - LLAMA_HYBRID_RPC_WARMUP_RUNS] = (end_us - begin_us) / 1000.0;
        }
    }

    result_ms = llama_hybrid_rpc_median(samples);
    return true;
}

// Mirror the RPC GRAPH_COMPUTE serialization footprint without sending a
// synthetic graph. rpc_tensor is packed in ggml-rpc.cpp; count every reachable
// tensor once, matching serialize_graph/add_tensor for profile-owned inputs.
static size_t llama_hybrid_rpc_graph_wire_bytes(
        const ggml_cgraph * graph) {
    if (graph == nullptr || graph->n_nodes <= 0) {
        return 0;
    }
    std::unordered_set<const ggml_tensor *> seen;
    std::function<void(const ggml_tensor *)> visit =
        [&](const ggml_tensor * tensor) {
            if (tensor == nullptr ||
                    !seen.insert(tensor).second) {
                return;
            }
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                visit(tensor->src[i]);
            }
            visit(tensor->view_src);
        };
    for (int i = 0; i < graph->n_nodes; ++i) {
        visit(graph->nodes[i]);
    }

    // Packed rpc_tensor fields: id/buffer/src/view_src/view_offs/data;
    // type/ne/nb/op/op_params/flags; name and four-byte padding.
    const size_t rpc_tensor_bytes =
        sizeof(uint64_t) * (5 + GGML_MAX_SRC) +
        sizeof(uint32_t) * (3 + 2 * GGML_MAX_DIMS) +
        GGML_MAX_OP_PARAMS + GGML_MAX_NAME + 4;
    return 2 * sizeof(uint32_t) + sizeof(uint64_t) +
           sizeof(uint32_t) +
           (size_t) graph->n_nodes * sizeof(uint64_t) +
           seen.size() * rpc_tensor_bytes;
}

struct llama_hybrid_graph_timing {
    double wall_ms        = 0.0;
    double compute_est_ms = 0.0;
    double prepare_ms     = 0.0;
    double phone_server_ms = 0.0;
    size_t rpc_graph_wire_bytes = 0;
    size_t runtime_bytes  = 0;
};

static bool llama_hybrid_profile_graph_timing(ggml_backend_t              backend,
                                              ggml_cgraph *               graph,
                                              llama_hybrid_graph_timing & result) {
    if (backend == nullptr || graph == nullptr) {
        return false;
    }

    result = {};

    if (!llama_hybrid_profile_init_rpc_quantized_leafs(
            backend, graph)) {
        return false;
    }

    // Measure the same scheduler-side preparation that Region Ring serializes
    // through its PREPARE gate.  Scheduler creation itself is intentionally
    // outside the timed interval, and lock wait does not exist in this
    // isolated profile.  The probe is advisory: if a backend cannot prepare
    // this synthetic graph through the scheduler, keep prepare_ms at zero
    // rather than breaking the existing compute profile.
    {
        // ggml_backend_sched_new() requires the final backend to be CPU.
        // Synthetic profile graphs are allocated on the target backend, so
        // non-CPU probes only need a CPU fallback to satisfy the scheduler
        // invariant; scheduler construction stays outside the timed interval.
        ggml_backend_ptr prepare_cpu_backend;
        std::array<ggml_backend_t, 2> prepare_backends = {
            backend, nullptr
        };
        std::array<ggml_backend_buffer_type_t, 2> prepare_bufts = {
            ggml_backend_get_default_buffer_type(backend), nullptr
        };
        int prepare_n_backends = 1;

        const bool prepare_target_is_cpu =
            ggml_backend_dev_type(
                ggml_backend_get_device(backend)) ==
            GGML_BACKEND_DEVICE_TYPE_CPU;
        if (!prepare_target_is_cpu) {
            prepare_cpu_backend.reset(
                ggml_backend_init_by_type(
                    GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
            if (prepare_cpu_backend) {
                prepare_backends[1] = prepare_cpu_backend.get();
                prepare_bufts[1] =
                    ggml_backend_get_default_buffer_type(
                        prepare_cpu_backend.get());
                prepare_n_backends = 2;
            } else {
                LLAMA_LOG_DEBUG(
                    "[HYBRID_PROFILE_PREPARE] backend=%s "
                    "status=SKIP reason=CPU_FALLBACK_INIT_FAILED\n",
                    ggml_backend_name(backend));
            }
        }

        if (prepare_target_is_cpu || prepare_n_backends == 2) {
            const size_t graph_capacity = std::max<size_t>(
                64,
                (size_t) graph->n_nodes +
                    (size_t) graph->n_leafs + 32);
            ggml_backend_sched_ptr prepare_sched(
                ggml_backend_sched_new(
                    prepare_backends.data(),
                    prepare_bufts.data(),
                    prepare_n_backends,
                    graph_capacity, false, false));
            if (prepare_sched) {
                const int64_t prepare_begin_us = ggml_time_us();
                bool prepare_ok =
                    ggml_backend_sched_alloc_graph(
                        prepare_sched.get(), graph);
                if (prepare_ok) {
                    const int n_splits =
                        ggml_backend_sched_get_n_splits(
                            prepare_sched.get());
                    for (int split = 0; split < n_splits; ++split) {
                        if (ggml_backend_sched_prepare_split(
                                prepare_sched.get(), split) !=
                                GGML_STATUS_SUCCESS) {
                            prepare_ok = false;
                            break;
                        }
                    }
                }
                ggml_backend_sched_synchronize(prepare_sched.get());
                const int64_t prepare_end_us = ggml_time_us();
                if (prepare_ok) {
                    result.prepare_ms =
                        (prepare_end_us - prepare_begin_us) / 1000.0;
                } else {
                    LLAMA_LOG_DEBUG(
                        "[HYBRID_PROFILE_PREPARE] backend=%s "
                        "status=SKIP\n",
                        ggml_backend_name(backend));
                }
            }
        }
    }

    const auto rpc_fence = reinterpret_cast<ggml_backend_rpc_fence_t>(
        llama_hybrid_rpc_get_proc_address(backend, GGML_BACKEND_RPC_FENCE_PROC));

    std::array<double, LLAMA_HYBRID_COMPUTE_MEASURE_RUNS> wall_samples;
    std::array<double, LLAMA_HYBRID_COMPUTE_MEASURE_RUNS> compute_samples;

    for (int run = 0; run < LLAMA_HYBRID_COMPUTE_WARMUP_RUNS + LLAMA_HYBRID_COMPUTE_MEASURE_RUNS; ++run) {
        double fence_before_ms = 0.0;
        double fence_after_ms  = 0.0;

        if (rpc_fence != nullptr) {
            const int64_t begin_us = ggml_time_us();
            rpc_fence(backend);
            const int64_t end_us = ggml_time_us();
            fence_before_ms      = (end_us - begin_us) / 1000.0;
        }

        const int64_t     begin_us = ggml_time_us();
        const ggml_status status   = ggml_backend_graph_compute_async(backend, graph);
        if (status != GGML_STATUS_SUCCESS) {
            return false;
        }

        if (rpc_fence != nullptr) {
            rpc_fence(backend);
        } else {
            ggml_backend_synchronize(backend);
        }
        const int64_t end_us = ggml_time_us();

        if (rpc_fence != nullptr) {
            const int64_t begin_us = ggml_time_us();
            rpc_fence(backend);
            const int64_t end_us = ggml_time_us();
            fence_after_ms       = (end_us - begin_us) / 1000.0;
        }

        if (run >= LLAMA_HYBRID_COMPUTE_WARMUP_RUNS) {
            const int    sample     = run - LLAMA_HYBRID_COMPUTE_WARMUP_RUNS;
            const double wall_ms    = (end_us - begin_us) / 1000.0;
            double       compute_ms = wall_ms;

            if (rpc_fence != nullptr) {
                compute_ms -= 0.5 * (fence_before_ms + fence_after_ms);
            }

            wall_samples[sample]    = wall_ms;
            compute_samples[sample] = compute_ms;
        }
    }

    result.wall_ms        = llama_hybrid_rpc_median(wall_samples);
    result.compute_est_ms = std::max(0.0, llama_hybrid_rpc_median(compute_samples));
    if (rpc_fence != nullptr) {
        result.rpc_graph_wire_bytes =
            llama_hybrid_rpc_graph_wire_bytes(graph);
        // This query happens AFTER the existing 1 warmup + 3 measured runs.
        // Their device-synchronized intervals were timestamped on the Phone.
        const auto getter = reinterpret_cast<ggml_backend_rpc_get_graph_profile_t>(
            llama_hybrid_rpc_get_proc_address(
                backend, GGML_BACKEND_RPC_GET_GRAPH_PROFILE_PROC));
        ggml_backend_rpc_graph_profile phone_profile {};
        if (getter != nullptr && graph->uid != 0 &&
                getter(backend, graph->uid, &phone_profile)) {
            result.phone_server_ms = phone_profile.server_median_us / 1000.0;
        }
    }
    return true;
}

static bool llama_hybrid_read_backend_memory(ggml_backend_t backend, size_t & free_mem, size_t & total_mem) {
    free_mem  = 0;
    total_mem = 0;
    if (backend == nullptr) {
        return false;
    }

    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    if (device == nullptr) {
        return false;
    }

    ggml_backend_dev_memory(device, &free_mem, &total_mem);
    return true;
}

bool llama_hybrid_profile_memory(llama_hybrid_profile & profile,
                                 ggml_backend_t         pc_backend,
                                 ggml_backend_t         phone_backend,
                                 ggml_backend_t         gpu_backend) {
    if (pc_backend == nullptr || phone_backend == nullptr) {
        return false;
    }

    if (!llama_hybrid_read_backend_memory(pc_backend, profile.pc_free_mem, profile.pc_total_mem)) {
        LLAMA_LOG_ERROR("%s: failed to query PC memory\n", __func__);
        return false;
    }
    if (!llama_hybrid_read_backend_memory(phone_backend, profile.phone_free_mem, profile.phone_total_mem)) {
        LLAMA_LOG_ERROR("%s: failed to query Phone memory\n", __func__);
        return false;
    }

    profile.gpu_free_mem  = 0;
    profile.gpu_total_mem = 0;
    if (gpu_backend != nullptr &&
        !llama_hybrid_read_backend_memory(gpu_backend, profile.gpu_free_mem, profile.gpu_total_mem)) {
        LLAMA_LOG_ERROR("%s: failed to query GPU memory\n", __func__);
        return false;
    }

    constexpr double mib = 1024.0 * 1024.0;
    LLAMA_LOG_DEBUG("[HYBRID_PROFILE_MEMORY] backend=%s free=%zu total=%zu free_mib=%.1f total_mib=%.1f\n",
                   ggml_backend_name(pc_backend), profile.pc_free_mem, profile.pc_total_mem, profile.pc_free_mem / mib,
                   profile.pc_total_mem / mib);
    LLAMA_LOG_INFO("[HYBRID_PROFILE_MEMORY] backend=%s free=%zu total=%zu free_mib=%.1f total_mib=%.1f\n",
                   ggml_backend_name(phone_backend), profile.phone_free_mem, profile.phone_total_mem,
                   profile.phone_free_mem / mib, profile.phone_total_mem / mib);

    const size_t phone_default_budget =
        (size_t) ((long double) profile.phone_free_mem * llama_hybrid_phone_memory_fraction());
    LLAMA_LOG_ERROR(
        "[HYBRID_PHONE_MEMORY] source=backend_device_report backend=%s "
        "free_mib=%.1f total_mib=%.1f fraction=%.2f default_budget_mib=%.1f\n",
        ggml_backend_name(phone_backend),
        profile.phone_free_mem / mib,
        profile.phone_total_mem / mib,
        llama_hybrid_phone_memory_fraction(),
        phone_default_budget / mib);

    if (gpu_backend != nullptr) {
        LLAMA_LOG_INFO("[HYBRID_PROFILE_MEMORY] backend=%s free=%zu total=%zu free_mib=%.1f total_mib=%.1f\n",
                       ggml_backend_name(gpu_backend), profile.gpu_free_mem, profile.gpu_total_mem,
                       profile.gpu_free_mem / mib, profile.gpu_total_mem / mib);
    }

    return true;
}

static void llama_hybrid_transfer_print(const char * label, const std::vector<llama_hybrid_transfer_point> & points) {
    for (const auto & point : points) {
        LLAMA_LOG_INFO("[HYBRID_PROFILE] %s bytes=%zu ms=%.3f confirmed_wall_ms=%.3f\n", label, point.bytes, point.ms,
                       point.confirmed_wall_ms);
    }
}

void llama_hybrid_profile_print(const llama_hybrid_profile & profile) {
    LLAMA_LOG_INFO(
        "[HYBRID_PROFILE] probe_tokens=%d reference_tokens=%d probe_chunk_min_tokens=%d block_layers=%d\n",
        profile.probe_tokens, profile.reference_tokens, profile.probe_chunk_min_tokens, profile.profile_block_layers);
    LLAMA_LOG_INFO("[HYBRID_PROFILE] n_layer=%d n_embd=%d n_ff=%d ffn_granularity=%" PRId64 "\n",
                   profile.n_layer, profile.n_embd, profile.n_ff, profile.ffn_shard_granularity);
    for (const auto & point : profile.cpu_ffn) {
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=CPU kind=ffn tokens=%d local_ratio=%.5f local_ff=%" PRId64
            " ms=%.3f runtime_bytes=%zu\n",
            point.tokens, point.local_ratio, point.local_ff, point.ms, point.runtime_bytes);
    }
    for (const auto & point : profile.phone_ffn) {
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=PHONE kind=ffn tokens=%d local_ratio=%.5f local_ff=%" PRId64
            " ms=%.3f runtime_bytes=%zu\n",
            point.tokens, point.local_ratio, point.local_ff, point.ms, point.runtime_bytes);
    }
    for (const auto & point : profile.cpu_attn) {
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=CPU kind=attention tokens=%d kv_tokens=%d ms=%.3f "
            "runtime_bytes=%zu\n",
            point.tokens, point.kv_tokens, point.ms, point.runtime_bytes);
    }
    for (const auto & point : profile.phone_attn) {
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=PHONE kind=attention tokens=%d kv_tokens=%d ms=%.3f "
            "runtime_bytes=%zu\n",
            point.tokens, point.kv_tokens, point.ms, point.runtime_bytes);
    }
    for (const auto & point : profile.gpu_attn) {
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=GPU kind=attention tokens=%d kv_tokens=%d ms=%.3f "
            "runtime_bytes=%zu\n",
            point.tokens, point.kv_tokens, point.ms, point.runtime_bytes);
    }
    const auto print_layer_blocks = [](const char * backend,
                                      const std::vector<llama_hybrid_layer_compute_point> & points) {
        for (const auto & point : points) {
            const double wall_per_layer = point.layers > 0 ? point.wall_ms / point.layers : 0.0;
            const double compute_per_layer = point.layers > 0 ? point.compute_est_ms / point.layers : 0.0;
            LLAMA_LOG_INFO(
                "[HYBRID_PROFILE_COMPUTE] backend=%s kind=layer_block tokens=%d layers=%d "
                "wall_ms=%.3f compute_est_ms=%.3f phone_server_ms=%.3f "
                "wall_per_layer_ms=%.3f compute_per_layer_ms=%.3f\n",
                backend, point.tokens, point.layers, point.wall_ms,
                point.compute_est_ms, point.phone_server_ms,
                wall_per_layer, compute_per_layer);
        }
    };
    print_layer_blocks("CPU", profile.cpu_layer_blocks);
    print_layer_blocks("PHONE", profile.phone_layer_blocks);
    print_layer_blocks("GPU", profile.gpu_layer_blocks);
    for (const auto & point : profile.phone_blocks) {
        const double per_layer_est_ms = point.layers > 0 ? point.compute_est_ms / point.layers : 0.0;
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=PHONE kind=phone_block layers=%d tokens=%d kv_tokens=%d "
            "wall_ms=%.3f compute_est_ms=%.3f phone_server_ms=%.3f per_layer_est_ms=%.3f\n",
            point.layers, point.tokens, point.kv_tokens, point.wall_ms,
            point.compute_est_ms, point.phone_server_ms, per_layer_est_ms);
    }
    LLAMA_LOG_INFO("[HYBRID_PROFILE] cpu attn_ms=%.3f full_layer_ms=%.3f\n", profile.cpu_attn_ms,
                   profile.cpu_full_layer_ms);
    LLAMA_LOG_INFO("[HYBRID_PROFILE] phone attn_ms=%.3f full_layer_ms=%.3f full_layer_compute_est_ms=%.3f\n",
                   profile.phone_attn_ms, profile.phone_full_layer_ms, profile.phone_full_layer_compute_est_ms);
    LLAMA_LOG_INFO("[HYBRID_PROFILE] gpu full_layer_ms=%.3f\n", profile.gpu_full_layer_ms);
    LLAMA_LOG_DEBUG(
        "[HYBRID_PROFILE_DECODE_TAIL_SUMMARY] norm_ms=%.3f "
        "lm_head_ms=%.3f total_ms=%.3f\n",
        profile.decode_tail_norm_ms,
        profile.decode_tail_lm_head_ms,
        profile.decode_tail_ms);

    llama_hybrid_transfer_print("gpu_to_pc", profile.gpu_to_pc);
    llama_hybrid_transfer_print(
        "gpu_weight_h2d", profile.gpu_weight_h2d);
    llama_hybrid_transfer_print("pc_to_phone", profile.pc_to_phone);
    llama_hybrid_transfer_print("snapshot_phone_to_pc", profile.snapshot_phone_to_pc);
    llama_hybrid_transfer_print("phone_to_pc", profile.phone_to_pc);

    for (const auto & point : profile.dual_phone_to_pc) {
        LLAMA_LOG_INFO("[HYBRID_PROFILE] dual_phone_to_pc bytes0=%zu bytes1=%zu wall_ms=%.3f\n", point.bytes0,
                       point.bytes1, point.wall_ms);
    }

    LLAMA_LOG_INFO("[HYBRID_PROFILE] reduce_ms=%.3f rpc_submit_ms=%.3f rpc_fence_ms=%.3f\n", profile.reduce_ms,
                   profile.rpc_submit_ms, profile.rpc_fence_ms);
    LLAMA_LOG_INFO(
        "[HYBRID_PROFILE] pc_memory free=%zu total=%zu phone_memory free=%zu total=%zu "
        "gpu_memory free=%zu total=%zu\n",
        profile.pc_free_mem, profile.pc_total_mem, profile.phone_free_mem, profile.phone_total_mem,
        profile.gpu_free_mem, profile.gpu_total_mem);
    LLAMA_LOG_INFO(
        "[HYBRID_PROFILE] attn_weight_bytes_per_layer=%zu ffn_weight_bytes_per_layer=%zu "
        "total_weight_bytes_per_layer=%zu\n",
        profile.attn_weight_bytes_per_layer, profile.ffn_weight_bytes_per_layer, profile.total_weight_bytes_per_layer);
    LLAMA_LOG_INFO("[HYBRID_PROFILE] model_weight_bytes=%zu non_layer_weight_bytes=%zu\n", profile.model_weight_bytes,
                   profile.non_layer_weight_bytes);

    if (!profile.layer_weight_bytes.empty()) {
        const auto     mm = std::minmax_element(profile.layer_weight_bytes.begin(), profile.layer_weight_bytes.end());
        const uint64_t layer_sum =
            std::accumulate(profile.layer_weight_bytes.begin(), profile.layer_weight_bytes.end(), uint64_t(0));
        const double layer_avg = (double) layer_sum / profile.layer_weight_bytes.size();
        LLAMA_LOG_INFO("[HYBRID_PROFILE] layer_weight_bytes count=%zu min=%zu max=%zu avg=%.1f\n",
                       profile.layer_weight_bytes.size(), *mm.first, *mm.second, layer_avg);
    }
}

void llama_hybrid_plan_print(const llama_hybrid_plan & plan) {
    const double additive_ms = plan.predicted_tensor_ms + plan.predicted_phone_ms +
        plan.predicted_pc_cpu_ms + plan.predicted_pc_gpu_ms + plan.predicted_handoff_ms;
    LLAMA_LOG_INFO(
        "[HYBRID_PLAN] tensor_layers=%d tensor_primary=%s phone_layers=%d pc_layers=%d "
        "tensor_pc_ratio=%.3f gpu_pc_layers=%d gpu_chunk_tokens=%d cpu_chunk_tokens=%d "
        "tensor_chunk_tokens=%d phone_chunk_tokens=%d predicted_ms=%.3f\n",
        plan.tensor_layers, plan.tensor_phone_primary ? "PHONE" : "PC",
        plan.phone_layers, plan.pc_layers, plan.tensor_pc_ratio, plan.gpu_pc_layers,
        plan.gpu_chunk_tokens, plan.cpu_chunk_tokens, plan.tensor_chunk_tokens, plan.phone_chunk_tokens,
        plan.predicted_ms);
    LLAMA_LOG_ERROR("[HYBRID_PLAN_MEMORY] pc_required=%zu phone_required=%zu gpu_required=%zu\n", plan.pc_memory,
                   plan.phone_memory, plan.gpu_memory);
    LLAMA_LOG_INFO(
        "[HYBRID_PLAN_COST] tensor=%.3f phone=%.3f pc_cpu=%.3f pc_gpu=%.3f handoff=%.3f "
        "tensor_depth_factor=%.3f additive=%.3f makespan=%.3f\n",
                   plan.predicted_tensor_ms, plan.predicted_phone_ms, plan.predicted_pc_cpu_ms,
                   plan.predicted_pc_gpu_ms, plan.predicted_handoff_ms,
                   llama_hybrid_tensor_depth_factor(plan.tensor_layers),
                   additive_ms, plan.predicted_ms);
    LLAMA_LOG_INFO(
        "[HYBRID_PLAN_PIPE] gpu_busy=%.3f downstream=%.3f gpu_wait=%.3f tensor_peak_mib=%.2f "
        "phone_peak_mib=%.2f\n",
        plan.predicted_gpu_busy_ms, plan.predicted_downstream_ms, plan.predicted_gpu_wait_ms,
        plan.predicted_tensor_peak_bytes / 1048576.0, plan.predicted_phone_peak_bytes / 1048576.0);
}

static size_t llama_hybrid_effective_budget(size_t requested, size_t free_mem, double default_fraction) {
    if (requested > 0) {
        return free_mem > 0 ? std::min(requested, free_mem) : requested;
    }
    if (free_mem == 0) {
        return 0;
    }
    return (size_t) ((long double) free_mem * default_fraction);
}

static bool llama_hybrid_add_bytes(size_t & dst, size_t value) {
    if (value > std::numeric_limits<size_t>::max() - dst) {
        return false;
    }
    dst += value;
    return true;
}

static size_t llama_hybrid_ratio_bytes(size_t bytes, float ratio) {
    if (ratio <= 0.0f) {
        return 0;
    }
    if (ratio >= 1.0f) {
        return bytes;
    }
    const long double value = (long double) bytes * (long double) ratio;
    return std::min(bytes, (size_t) std::ceil(value));
}

static bool llama_hybrid_ffn_runtime_bytes_at_ratio(
    const std::vector<llama_hybrid_ffn_compute_point> & points,
    int                                                   tokens,
    float                                                 ratio,
    size_t &                                              result) {
    const llama_hybrid_ffn_compute_point * exact = nullptr;
    const llama_hybrid_ffn_compute_point * lower = nullptr;
    const llama_hybrid_ffn_compute_point * upper = nullptr;

    for (const auto & point : points) {
        if (std::fabs(point.local_ratio - ratio) >= 1e-4f) {
            continue;
        }
        if (point.tokens == tokens) {
            exact = &point;
            break;
        }
        if (point.tokens < tokens && (lower == nullptr || point.tokens > lower->tokens)) {
            lower = &point;
        }
        if (point.tokens > tokens && (upper == nullptr || point.tokens < upper->tokens)) {
            upper = &point;
        }
    }

    if (exact != nullptr) {
        result = exact->runtime_bytes;
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        result = upper->runtime_bytes;
        return true;
    }
    if (upper == nullptr) {
        const long double scaled = (long double) lower->runtime_bytes * tokens / std::max(1, lower->tokens);
        if (scaled > std::numeric_limits<size_t>::max()) {
            return false;
        }
        result = (size_t) std::ceil(scaled);
        return true;
    }

    const long double t = (long double) (tokens - lower->tokens) / (upper->tokens - lower->tokens);
    const long double interpolated =
        (long double) lower->runtime_bytes +
        t * ((long double) upper->runtime_bytes - (long double) lower->runtime_bytes);
    result = (size_t) std::ceil(std::max<long double>(0.0L, interpolated));
    return true;
}

static bool llama_hybrid_ffn_runtime_bytes(const std::vector<llama_hybrid_ffn_compute_point> & points,
                                           int                                                 tokens,
                                           float                                               ratio,
                                           size_t &                                            result) {
    if (points.empty() || tokens <= 0 || ratio <= 0.0f || ratio > 1.0f) {
        return false;
    }

    std::vector<float> ratios;
    ratios.reserve(points.size());
    for (const auto & point : points) {
        if (point.local_ratio > 0.0f && point.local_ratio <= 1.0f) {
            ratios.push_back(point.local_ratio);
        }
    }
    std::sort(ratios.begin(), ratios.end());
    ratios.erase(std::unique(ratios.begin(), ratios.end(), [](float a, float b) {
        return std::fabs(a - b) < 1e-4f;
    }), ratios.end());
    if (ratios.empty()) {
        return false;
    }

    float lower_ratio = -1.0f;
    float upper_ratio = -1.0f;
    for (const float r : ratios) {
        if (std::fabs(r - ratio) < 1e-4f) {
            return llama_hybrid_ffn_runtime_bytes_at_ratio(points, tokens, r, result);
        }
        if (r < ratio) {
            lower_ratio = r;
        } else if (r > ratio && upper_ratio < 0.0f) {
            upper_ratio = r;
        }
    }

    if (lower_ratio < 0.0f) {
        return llama_hybrid_ffn_runtime_bytes_at_ratio(points, tokens, ratios.front(), result);
    }
    if (upper_ratio < 0.0f) {
        return llama_hybrid_ffn_runtime_bytes_at_ratio(points, tokens, ratios.back(), result);
    }

    size_t lower_value = 0;
    size_t upper_value = 0;
    if (!llama_hybrid_ffn_runtime_bytes_at_ratio(points, tokens, lower_ratio, lower_value) ||
        !llama_hybrid_ffn_runtime_bytes_at_ratio(points, tokens, upper_ratio, upper_value)) {
        return false;
    }

    const long double t = (long double) (ratio - lower_ratio) / (upper_ratio - lower_ratio);
    const long double value = (long double) lower_value + t * ((long double) upper_value - lower_value);
    if (value > std::numeric_limits<size_t>::max()) {
        return false;
    }
    result = (size_t) std::ceil(std::max<long double>(0.0L, value));
    return true;
}

static bool llama_hybrid_attn_runtime_bytes_at_query(
    const std::vector<llama_hybrid_attn_compute_point> & points,
    int                                                   query_tokens,
    int                                                   kv_tokens,
    size_t &                                              result) {
    const llama_hybrid_attn_compute_point * exact = nullptr;
    const llama_hybrid_attn_compute_point * lower = nullptr;
    const llama_hybrid_attn_compute_point * upper = nullptr;
    for (const auto & point : points) {
        if (point.tokens != query_tokens) {
            continue;
        }
        if (point.kv_tokens == kv_tokens) {
            exact = &point;
            break;
        }
        if (point.kv_tokens < kv_tokens && (lower == nullptr || point.kv_tokens > lower->kv_tokens)) {
            lower = &point;
        }
        if (point.kv_tokens > kv_tokens && (upper == nullptr || point.kv_tokens < upper->kv_tokens)) {
            upper = &point;
        }
    }

    if (exact != nullptr) {
        result = exact->runtime_bytes;
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        result = upper->runtime_bytes;
        return true;
    }
    if (upper == nullptr) {
        // Conservatively scale the last measured runtime with KV length.
        const long double value = (long double) lower->runtime_bytes * kv_tokens /
                                  std::max(1, lower->kv_tokens);
        if (value > std::numeric_limits<size_t>::max()) {
            return false;
        }
        result = (size_t) std::ceil(value);
        return true;
    }

    const long double t = (long double) (kv_tokens - lower->kv_tokens) /
                          (upper->kv_tokens - lower->kv_tokens);
    const long double value = (long double) lower->runtime_bytes +
                              t * ((long double) upper->runtime_bytes - lower->runtime_bytes);
    if (value > std::numeric_limits<size_t>::max()) {
        return false;
    }
    result = (size_t) std::ceil(std::max<long double>(0.0L, value));
    return true;
}

static bool llama_hybrid_attn_runtime_bytes(const std::vector<llama_hybrid_attn_compute_point> & points,
                                            int                                                  query_tokens,
                                            int                                                  kv_tokens,
                                            size_t &                                             result) {
    if (points.empty() || query_tokens <= 0 || kv_tokens <= 0) {
        return false;
    }

    std::vector<int> queries;
    for (const auto & point : points) {
        if (point.tokens > 0) {
            queries.push_back(point.tokens);
        }
    }
    std::sort(queries.begin(), queries.end());
    queries.erase(std::unique(queries.begin(), queries.end()), queries.end());
    if (queries.empty()) {
        return false;
    }

    int lower_query = -1;
    int upper_query = -1;
    for (const int q : queries) {
        if (q == query_tokens) {
            return llama_hybrid_attn_runtime_bytes_at_query(points, q, std::max(kv_tokens, q), result);
        }
        if (q < query_tokens) {
            lower_query = q;
        } else if (q > query_tokens && upper_query < 0) {
            upper_query = q;
        }
    }

    if (lower_query < 0) {
        return llama_hybrid_attn_runtime_bytes_at_query(points, queries.front(),
                                                        std::max(kv_tokens, queries.front()), result);
    }
    if (upper_query < 0) {
        size_t base = 0;
        if (!llama_hybrid_attn_runtime_bytes_at_query(points, lower_query,
                                                       std::max(kv_tokens, lower_query), base)) {
            return false;
        }
        const long double scaled = (long double) base * query_tokens / lower_query;
        if (scaled > std::numeric_limits<size_t>::max()) {
            return false;
        }
        result = (size_t) std::ceil(scaled);
        return true;
    }

    size_t lower_value = 0;
    size_t upper_value = 0;
    if (!llama_hybrid_attn_runtime_bytes_at_query(points, lower_query, std::max(kv_tokens, lower_query), lower_value) ||
        !llama_hybrid_attn_runtime_bytes_at_query(points, upper_query, std::max(kv_tokens, upper_query), upper_value)) {
        return false;
    }
    const long double t = (long double) (query_tokens - lower_query) / (upper_query - lower_query);
    const long double value = (long double) lower_value + t * ((long double) upper_value - lower_value);
    if (value > std::numeric_limits<size_t>::max()) {
        return false;
    }
    result = (size_t) std::ceil(std::max<long double>(0.0L, value));
    return true;
}

struct llama_hybrid_mixed_ratio_layout {
    float low_ratio      = 0.0f;
    float high_ratio     = 0.0f;
    float effective_ratio = 0.0f;
    int   low_layers     = 0;
    int   high_layers    = 0;
};

static bool llama_hybrid_mixed_ratio_layout_for_profile(
        const llama_hybrid_profile & profile,
        float                        target_pc_ratio,
        int                          tensor_layers,
        llama_hybrid_mixed_ratio_layout & layout) {
    if (profile.n_ff <= 0 ||
        profile.ffn_shard_granularity <= 0 ||
        tensor_layers <= 0 ||
        target_pc_ratio <= 0.0f ||
        target_pc_ratio >= 1.0f) {
        return false;
    }

    const int64_t granularity = profile.ffn_shard_granularity;
    const int64_t n_ff        = profile.n_ff;
    const int64_t max_width =
        std::max<int64_t>(
            granularity,
            (n_ff / granularity - 1) * granularity);
    if (max_width < granularity) {
        return false;
    }

    const double raw_width = std::clamp(
        (double) n_ff * target_pc_ratio,
        (double) granularity,
        (double) max_width);

    int64_t low_width =
        (int64_t) std::floor(raw_width / granularity) *
        granularity;
    int64_t high_width =
        (int64_t) std::ceil(raw_width / granularity) *
        granularity;
    low_width = std::clamp<int64_t>(
        low_width, granularity, max_width);
    high_width = std::clamp<int64_t>(
        high_width, granularity, max_width);

    layout.low_ratio =
        (float) ((double) low_width / (double) n_ff);
    layout.high_ratio =
        (float) ((double) high_width / (double) n_ff);

    if (low_width == high_width) {
        layout.low_layers = tensor_layers;
        layout.high_layers = 0;
        layout.effective_ratio = layout.low_ratio;
        return true;
    }

    const double high_fraction = std::clamp(
        (raw_width - low_width) /
            (double) (high_width - low_width),
        0.0, 1.0);
    layout.high_layers = std::clamp(
        (int) std::llround(
            high_fraction * tensor_layers),
        0, tensor_layers);
    layout.low_layers =
        tensor_layers - layout.high_layers;
    layout.effective_ratio =
        (float) (
            ((double) layout.low_layers * layout.low_ratio +
             (double) layout.high_layers * layout.high_ratio) /
            tensor_layers);
    return true;
}

static float llama_hybrid_mixed_profile_ratio_for_layer(
        const llama_hybrid_profile & profile,
        float                        target_pc_ratio,
        int                          tensor_layer_index,
        int                          tensor_layers) {
    llama_hybrid_mixed_ratio_layout layout;
    if (!llama_hybrid_mixed_ratio_layout_for_profile(
            profile, target_pc_ratio, tensor_layers, layout) ||
        tensor_layer_index < 0 ||
        tensor_layer_index >= tensor_layers) {
        return target_pc_ratio;
    }

    if (layout.high_layers <= 0 ||
        std::fabs(layout.high_ratio - layout.low_ratio) < 1e-6f) {
        return layout.low_ratio;
    }
    if (layout.low_layers <= 0) {
        return layout.high_ratio;
    }

    // Evenly distribute the high-ratio layers using a Bresenham-style
    // cumulative count.  This avoids long Phone-heavy/PC-heavy runs while
    // realizing exactly high_layers of the requested physical shard.
    const int high_before =
        (tensor_layer_index * layout.high_layers) /
        tensor_layers;
    const int high_after =
        ((tensor_layer_index + 1) * layout.high_layers) /
        tensor_layers;
    return high_after > high_before ?
        layout.high_ratio : layout.low_ratio;
}

static bool llama_hybrid_estimate_plan_memory(const llama_hybrid_profile &     profile,
                                              const llama_hybrid_constraints & constraints,
                                              llama_hybrid_plan &              plan) {
    const int   n_layer       = profile.n_layer;
    const int   tensor_layers = plan.tensor_layers;
    const int   phone_layers  = plan.phone_layers;
    const int   pc_layers     = plan.pc_layers;
    const int   gpu_layers    = plan.gpu_pc_layers;
    const float pc_ratio      = plan.tensor_pc_ratio;

    if (tensor_layers < 0 || phone_layers < 0 || pc_layers < 0 || tensor_layers + phone_layers + pc_layers != n_layer ||
        gpu_layers < 0 || gpu_layers > pc_layers || pc_ratio <= 0.0f || pc_ratio >= 1.0f) {
        return false;
    }

    const size_t n = (size_t) n_layer;
    if (profile.layer_weight_bytes.size() != n || profile.layer_attn_forced_bytes.size() != n ||
        profile.layer_ffn_split_bytes.size() != n || profile.layer_mirrored_bytes.size() != n) {
        return false;
    }

    size_t pc_memory    = 0;
    size_t phone_memory = 0;
    size_t gpu_memory   = 0;
    if (!llama_hybrid_add_bytes(pc_memory, profile.non_layer_weight_bytes)) {
        return false;
    }

    int ctx = constraints.target_ctx;
    if (ctx <= 0) {
        ctx = profile.n_ctx_train;
    }
    if (ctx <= 0 || profile.kv_bytes_per_token_per_layer > std::numeric_limits<size_t>::max() / (size_t) ctx) {
        return false;
    }
    const size_t kv_per_layer = profile.kv_bytes_per_token_per_layer * (size_t) ctx;

    const int gpu_end    = gpu_layers;
    const int cpu_end    = pc_layers;
    const int tensor_end = pc_layers + tensor_layers;

    for (int il = 0; il < n_layer; ++il) {
        const size_t i        = (size_t) il;
        const size_t total    = profile.layer_weight_bytes[i];
        const size_t attn     = profile.layer_attn_forced_bytes[i];
        const size_t ffn      = profile.layer_ffn_split_bytes[i];
        const size_t mirrored = profile.layer_mirrored_bytes[i];

        if (il < gpu_end) {
            if (!llama_hybrid_add_bytes(gpu_memory, total) || !llama_hybrid_add_bytes(gpu_memory, kv_per_layer)) {
                return false;
            }
        } else if (il < cpu_end) {
            if (!llama_hybrid_add_bytes(pc_memory, total) || !llama_hybrid_add_bytes(pc_memory, kv_per_layer)) {
                return false;
            }
        } else if (il < tensor_end) {
            const int tensor_layer_index = il - cpu_end;
            const float layer_pc_ratio =
                plan.tensor_phone_primary ?
                    llama_hybrid_mixed_profile_ratio_for_layer(
                        profile, pc_ratio,
                        tensor_layer_index, tensor_layers) :
                    pc_ratio;
            const size_t pc_ffn =
                llama_hybrid_ratio_bytes(ffn, layer_pc_ratio);
            const size_t phone_ffn = ffn - pc_ffn;
            if (plan.tensor_phone_primary) {
                if (!llama_hybrid_add_bytes(pc_memory, pc_ffn) ||
                    !llama_hybrid_add_bytes(pc_memory, mirrored) ||
                    !llama_hybrid_add_bytes(phone_memory, attn) ||
                    !llama_hybrid_add_bytes(phone_memory, phone_ffn) ||
                    !llama_hybrid_add_bytes(phone_memory, mirrored) ||
                    !llama_hybrid_add_bytes(phone_memory, kv_per_layer)) {
                    return false;
                }
            } else {
                if (!llama_hybrid_add_bytes(pc_memory, attn) ||
                    !llama_hybrid_add_bytes(pc_memory, pc_ffn) ||
                    !llama_hybrid_add_bytes(pc_memory, mirrored) ||
                    !llama_hybrid_add_bytes(pc_memory, kv_per_layer) ||
                    !llama_hybrid_add_bytes(phone_memory, phone_ffn) ||
                    !llama_hybrid_add_bytes(phone_memory, mirrored)) {
                    return false;
                }
            }
        } else {
            if (!llama_hybrid_add_bytes(phone_memory, attn) || !llama_hybrid_add_bytes(phone_memory, ffn) ||
                !llama_hybrid_add_bytes(phone_memory, mirrored) ||
                !llama_hybrid_add_bytes(phone_memory, kv_per_layer) || !llama_hybrid_add_bytes(pc_memory, mirrored)) {
                return false;
            }
        }
    }

    if (gpu_memory > 0 && !llama_hybrid_add_bytes(gpu_memory, constraints.gpu_runtime_reserve_bytes)) {
        return false;
    }

    const int cpu_pc_layers = pc_layers - gpu_layers;
    if (tensor_layers > 0 || cpu_pc_layers > 0 || phone_layers > 0) {
        const int work_tokens = constraints.target_ubatch_tokens > 0 ?
            constraints.target_ubatch_tokens : profile.probe_tokens;
        if (work_tokens <= 0) {
            return false;
        }

        int attn_kv_tokens = constraints.score_kv_tokens;
        if (attn_kv_tokens <= 0) {
            attn_kv_tokens = constraints.target_ctx > 0 ? constraints.target_ctx : profile.n_ctx_train;
        }
        attn_kv_tokens = std::max(attn_kv_tokens, work_tokens);

        size_t pc_runtime_peak    = 0;
        size_t phone_runtime_peak = 0;

        if (cpu_pc_layers > 0) {
            const int cpu_tokens = std::min(work_tokens, plan.cpu_chunk_tokens);
            if (cpu_tokens <= 0) {
                return false;
            }

            size_t pc_cpu_attn_runtime = 0;
            size_t pc_full_ffn_runtime = 0;
            if (!llama_hybrid_attn_runtime_bytes(
                    profile.cpu_attn, cpu_tokens, attn_kv_tokens,
                    pc_cpu_attn_runtime) ||
                !llama_hybrid_ffn_runtime_bytes(
                    profile.cpu_ffn, cpu_tokens, 1.0f,
                    pc_full_ffn_runtime)) {
                return false;
            }
            pc_runtime_peak = std::max(
                pc_runtime_peak,
                std::max(pc_cpu_attn_runtime, pc_full_ffn_runtime));
        }

        if (tensor_layers > 0) {
            int tensor_macro_tokens = work_tokens;
            if (cpu_pc_layers > 0) {
                tensor_macro_tokens =
                    std::min(work_tokens, plan.cpu_chunk_tokens);
            } else if (gpu_layers > 0) {
                tensor_macro_tokens =
                    std::min(work_tokens, plan.gpu_chunk_tokens);
            }
            if (tensor_macro_tokens <= 0) {
                return false;
            }

            size_t tensor_attn_runtime = 0;
            const auto & tensor_attn_points =
                plan.tensor_phone_primary ? profile.phone_attn : profile.cpu_attn;
            if (!llama_hybrid_attn_runtime_bytes(
                    tensor_attn_points, tensor_macro_tokens,
                    attn_kv_tokens, tensor_attn_runtime)) {
                return false;
            }

            std::vector<int> tensor_chunks;
            const bool selected_chunks = plan.tensor_phone_primary ?
                llama_hybrid_select_tensor_phone_chunks(
                    profile, pc_ratio, tensor_macro_tokens,
                    plan.tensor_chunk_tokens,
                    constraints.max_tensor_chunks,
                    tensor_chunks) :
                llama_hybrid_select_tensor_chunks(
                    profile, pc_ratio, tensor_macro_tokens,
                    plan.tensor_chunk_tokens,
                    constraints.max_tensor_chunks,
                    tensor_chunks);
            if (!selected_chunks) {
                // Memory estimation must remain usable before/without timing
                // profiles. The legacy tiny-tail layout is a safe fallback;
                // profiled planning/runtime will use the cost-selected layout.
                tensor_chunks = llama_hybrid_split_tensor_chunks(
                    tensor_macro_tokens, plan.tensor_chunk_tokens);
            }
            if (tensor_chunks.empty()) {
                return false;
            }

            const int chunk_tokens =
                *std::max_element(
                    tensor_chunks.begin(), tensor_chunks.end());

            size_t pc_ffn_runtime    = 0;
            size_t phone_ffn_runtime = 0;
            if (!llama_hybrid_ffn_runtime_bytes(
                    profile.cpu_ffn, chunk_tokens, pc_ratio,
                    pc_ffn_runtime) ||
                !llama_hybrid_ffn_runtime_bytes(
                    profile.phone_ffn, chunk_tokens,
                    1.0f - pc_ratio, phone_ffn_runtime)) {
                return false;
            }

            std::vector<int> largest_chunks = tensor_chunks;
            std::sort(
                largest_chunks.begin(), largest_chunks.end(),
                [](int a, int b) { return a > b; });
            size_t transfer_tokens =
                (size_t) largest_chunks[0];
            if (largest_chunks.size() > 1) {
                transfer_tokens += (size_t) largest_chunks[1];
            }
            if (profile.n_embd <= 0 || transfer_tokens == 0 ||
                (size_t) profile.n_embd >
                    std::numeric_limits<size_t>::max() /
                    transfer_tokens / sizeof(float)) {
                return false;
            }
            const size_t transfer_runtime =
                (size_t) profile.n_embd *
                transfer_tokens *
                sizeof(float);

            size_t pc_ffn_stage = 0;
            size_t phone_ffn_stage = 0;
            if (!llama_hybrid_add_bytes(
                    pc_ffn_stage, pc_ffn_runtime) ||
                !llama_hybrid_add_bytes(
                    pc_ffn_stage, transfer_runtime) ||
                !llama_hybrid_add_bytes(
                    phone_ffn_stage, phone_ffn_runtime) ||
                !llama_hybrid_add_bytes(
                    phone_ffn_stage, transfer_runtime)) {
                return false;
            }

            if (plan.tensor_phone_primary) {
                pc_runtime_peak =
                    std::max(pc_runtime_peak, pc_ffn_stage);
                phone_runtime_peak =
                    std::max(
                        phone_runtime_peak,
                        std::max(tensor_attn_runtime, phone_ffn_stage));
            } else {
                const size_t tensor_pc_peak =
                    std::max(tensor_attn_runtime, pc_ffn_stage);
                pc_runtime_peak =
                    std::max(pc_runtime_peak, tensor_pc_peak);
                phone_runtime_peak =
                    std::max(phone_runtime_peak, phone_ffn_stage);
            }
        }

        if (phone_layers > 0) {
            const int phone_tokens =
                std::min(work_tokens, plan.phone_chunk_tokens);
            if (phone_tokens <= 0) {
                return false;
            }

            size_t phone_attn_runtime = 0;
            size_t phone_full_ffn_runtime = 0;
            if (!llama_hybrid_attn_runtime_bytes(
                    profile.phone_attn, phone_tokens,
                    attn_kv_tokens, phone_attn_runtime) ||
                !llama_hybrid_ffn_runtime_bytes(
                    profile.phone_ffn, phone_tokens, 1.0f,
                    phone_full_ffn_runtime)) {
                return false;
            }
            const size_t phone_stage_peak =
                std::max(phone_attn_runtime, phone_full_ffn_runtime);
            phone_runtime_peak =
                std::max(phone_runtime_peak, phone_stage_peak);
        }

        if (!llama_hybrid_add_bytes(pc_memory, pc_runtime_peak) ||
            !llama_hybrid_add_bytes(phone_memory, phone_runtime_peak)) {
            return false;
        }
    }

    plan.pc_memory    = pc_memory;
    plan.phone_memory = phone_memory;
    plan.gpu_memory   = gpu_memory;
    return true;
}

static bool llama_hybrid_attn_cost_at_query(const std::vector<llama_hybrid_attn_compute_point> & points,
                                            int                                                  query_tokens,
                                            int                                                  kv_tokens,
                                            double &                                             result_ms) {
    const llama_hybrid_attn_compute_point * exact = nullptr;
    const llama_hybrid_attn_compute_point * lower = nullptr;
    const llama_hybrid_attn_compute_point * upper = nullptr;

    for (const auto & point : points) {
        if (point.tokens != query_tokens) {
            continue;
        }
        if (point.kv_tokens == kv_tokens) {
            exact = &point;
            break;
        }
        if (point.kv_tokens < kv_tokens && (lower == nullptr || point.kv_tokens > lower->kv_tokens)) {
            lower = &point;
        }
        if (point.kv_tokens > kv_tokens && (upper == nullptr || point.kv_tokens < upper->kv_tokens)) {
            upper = &point;
        }
    }

    if (exact != nullptr) {
        result_ms = exact->ms;
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        result_ms = upper->ms;
        return true;
    }
    if (upper == nullptr) {
        const llama_hybrid_attn_compute_point * prev = nullptr;
        for (const auto & point : points) {
            if (point.tokens == query_tokens && point.kv_tokens < lower->kv_tokens &&
                (prev == nullptr || point.kv_tokens > prev->kv_tokens)) {
                prev = &point;
            }
        }
        if (prev == nullptr || lower->kv_tokens == prev->kv_tokens) {
            result_ms = lower->ms;
            return true;
        }
        const double slope = std::max(0.0, (lower->ms - prev->ms) /
                                               (double) (lower->kv_tokens - prev->kv_tokens));
        result_ms = lower->ms + slope * (kv_tokens - lower->kv_tokens);
        return true;
    }

    const double t = (double) (kv_tokens - lower->kv_tokens) / (upper->kv_tokens - lower->kv_tokens);
    result_ms      = lower->ms + t * (upper->ms - lower->ms);
    return true;
}

static bool llama_hybrid_attn_cost(const std::vector<llama_hybrid_attn_compute_point> & points,
                                   int                                                  query_tokens,
                                   int                                                  kv_tokens,
                                   double &                                             result_ms) {
    if (points.empty() || query_tokens <= 0 || kv_tokens <= 0) {
        return false;
    }

    std::vector<int> queries;
    queries.reserve(points.size());
    for (const auto & point : points) {
        if (point.tokens > 0) {
            queries.push_back(point.tokens);
        }
    }
    std::sort(queries.begin(), queries.end());
    queries.erase(std::unique(queries.begin(), queries.end()), queries.end());
    if (queries.empty()) {
        return false;
    }

    int lower_query = -1;
    int upper_query = -1;
    for (const int q : queries) {
        if (q == query_tokens) {
            return llama_hybrid_attn_cost_at_query(points, q, std::max(kv_tokens, q), result_ms);
        }
        if (q < query_tokens) {
            lower_query = q;
        } else if (q > query_tokens && upper_query < 0) {
            upper_query = q;
        }
    }

    if (lower_query < 0) {
        return llama_hybrid_attn_cost_at_query(points, queries.front(), std::max(kv_tokens, queries.front()), result_ms);
    }
    if (upper_query < 0) {
        // Extrapolate query-token cost from the last two measured query sizes. This is safer
        // than assuming perfect proportionality while still allowing a larger reference chunk.
        if (queries.size() < 2) {
            return llama_hybrid_attn_cost_at_query(points, lower_query, std::max(kv_tokens, lower_query), result_ms);
        }
        const int prev_query = queries[queries.size() - 2];
        double prev_ms = 0.0;
        double lower_ms = 0.0;
        if (!llama_hybrid_attn_cost_at_query(points, prev_query, std::max(kv_tokens, prev_query), prev_ms) ||
            !llama_hybrid_attn_cost_at_query(points, lower_query, std::max(kv_tokens, lower_query), lower_ms)) {
            return false;
        }
        const double slope = std::max(0.0, (lower_ms - prev_ms) / (double) (lower_query - prev_query));
        result_ms = lower_ms + slope * (query_tokens - lower_query);
        return true;
    }

    double lower_ms = 0.0;
    double upper_ms = 0.0;
    if (!llama_hybrid_attn_cost_at_query(points, lower_query, std::max(kv_tokens, lower_query), lower_ms) ||
        !llama_hybrid_attn_cost_at_query(points, upper_query, std::max(kv_tokens, upper_query), upper_ms)) {
        return false;
    }
    const double t = (double) (query_tokens - lower_query) / (upper_query - lower_query);
    result_ms      = lower_ms + t * (upper_ms - lower_ms);
    return true;
}

static bool llama_hybrid_ffn_cost_at_ratio(const std::vector<llama_hybrid_ffn_compute_point> & points,
                                           int                                                 tokens,
                                           float                                               ratio,
                                           double &                                            result_ms) {
    const llama_hybrid_ffn_compute_point * exact = nullptr;
    const llama_hybrid_ffn_compute_point * lower = nullptr;
    const llama_hybrid_ffn_compute_point * upper = nullptr;

    for (const auto & point : points) {
        if (std::fabs(point.local_ratio - ratio) >= 1e-4f) {
            continue;
        }
        if (point.tokens == tokens) {
            exact = &point;
            break;
        }
        if (point.tokens < tokens && (lower == nullptr || point.tokens > lower->tokens)) {
            lower = &point;
        }
        if (point.tokens > tokens && (upper == nullptr || point.tokens < upper->tokens)) {
            upper = &point;
        }
    }

    if (exact != nullptr) {
        result_ms = exact->ms;
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        result_ms = upper->ms;
        return true;
    }
    if (upper == nullptr) {
        result_ms = lower->tokens > 0 ? lower->ms * (double) tokens / lower->tokens : lower->ms;
        return true;
    }

    const double t = (double) (tokens - lower->tokens) / (double) (upper->tokens - lower->tokens);
    result_ms      = lower->ms + t * (upper->ms - lower->ms);
    return true;
}

static bool llama_hybrid_ffn_cost(const std::vector<llama_hybrid_ffn_compute_point> & points,
                                  int                                                 tokens,
                                  float                                               ratio,
                                  double &                                            result_ms) {
    if (points.empty() || tokens <= 0 || ratio <= 0.0f || ratio > 1.0f) {
        return false;
    }

    std::vector<float> ratios;
    ratios.reserve(points.size());
    for (const auto & point : points) {
        if (point.local_ratio > 0.0f && point.local_ratio <= 1.0f) {
            ratios.push_back(point.local_ratio);
        }
    }
    std::sort(ratios.begin(), ratios.end());
    ratios.erase(std::unique(ratios.begin(), ratios.end(), [](float a, float b) {
        return std::fabs(a - b) < 1e-4f;
    }), ratios.end());
    if (ratios.empty()) {
        return false;
    }

    float lower_ratio = -1.0f;
    float upper_ratio = -1.0f;
    for (const float r : ratios) {
        if (std::fabs(r - ratio) < 1e-4f) {
            return llama_hybrid_ffn_cost_at_ratio(points, tokens, r, result_ms);
        }
        if (r < ratio) {
            lower_ratio = r;
        } else if (r > ratio && upper_ratio < 0.0f) {
            upper_ratio = r;
        }
    }

    if (lower_ratio < 0.0f) {
        return llama_hybrid_ffn_cost_at_ratio(points, tokens, ratios.front(), result_ms);
    }
    if (upper_ratio < 0.0f) {
        return llama_hybrid_ffn_cost_at_ratio(points, tokens, ratios.back(), result_ms);
    }

    double lower_ms = 0.0;
    double upper_ms = 0.0;
    if (!llama_hybrid_ffn_cost_at_ratio(points, tokens, lower_ratio, lower_ms) ||
        !llama_hybrid_ffn_cost_at_ratio(points, tokens, upper_ratio, upper_ms)) {
        return false;
    }

    const double t = (double) (ratio - lower_ratio) / (double) (upper_ratio - lower_ratio);
    result_ms      = lower_ms + t * (upper_ms - lower_ms);
    return true;
}


static bool llama_hybrid_attn_prepare_cost(
        const std::vector<llama_hybrid_attn_compute_point> & points,
        int query_tokens,
        double & result_ms) {
    if (points.empty() || query_tokens <= 0) {
        return false;
    }

    const llama_hybrid_attn_compute_point * exact = nullptr;
    const llama_hybrid_attn_compute_point * lower = nullptr;
    const llama_hybrid_attn_compute_point * upper = nullptr;
    for (const auto & point : points) {
        // Use the full-attention anchor (kv == query).  KV expansion changes
        // compute cost but does not materially change the host prepare shape.
        if (point.tokens <= 0 || point.kv_tokens != point.tokens) {
            continue;
        }
        if (point.tokens == query_tokens) {
            exact = &point;
            break;
        }
        if (point.tokens < query_tokens &&
                (lower == nullptr || point.tokens > lower->tokens)) {
            lower = &point;
        }
        if (point.tokens > query_tokens &&
                (upper == nullptr || point.tokens < upper->tokens)) {
            upper = &point;
        }
    }

    if (exact != nullptr) {
        result_ms = std::max(0.0, exact->prepare_ms);
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        result_ms = std::max(0.0, upper->prepare_ms);
        return true;
    }
    if (upper == nullptr) {
        result_ms = std::max(0.0, lower->prepare_ms);
        return true;
    }

    const double t =
        (double) (query_tokens - lower->tokens) /
        (double) (upper->tokens - lower->tokens);
    result_ms = std::max(
        0.0,
        lower->prepare_ms +
            t * (upper->prepare_ms - lower->prepare_ms));
    return std::isfinite(result_ms);
}

static bool llama_hybrid_ffn_prepare_cost_at_ratio(
        const std::vector<llama_hybrid_ffn_compute_point> & points,
        int tokens,
        float ratio,
        double & result_ms) {
    const llama_hybrid_ffn_compute_point * exact = nullptr;
    const llama_hybrid_ffn_compute_point * lower = nullptr;
    const llama_hybrid_ffn_compute_point * upper = nullptr;

    for (const auto & point : points) {
        if (std::fabs(point.local_ratio - ratio) >= 1e-4f) {
            continue;
        }
        if (point.tokens == tokens) {
            exact = &point;
            break;
        }
        if (point.tokens < tokens &&
                (lower == nullptr || point.tokens > lower->tokens)) {
            lower = &point;
        }
        if (point.tokens > tokens &&
                (upper == nullptr || point.tokens < upper->tokens)) {
            upper = &point;
        }
    }

    if (exact != nullptr) {
        result_ms = std::max(0.0, exact->prepare_ms);
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        result_ms = std::max(0.0, upper->prepare_ms);
        return true;
    }
    if (upper == nullptr) {
        result_ms = std::max(0.0, lower->prepare_ms);
        return true;
    }

    const double t =
        (double) (tokens - lower->tokens) /
        (double) (upper->tokens - lower->tokens);
    result_ms = std::max(
        0.0,
        lower->prepare_ms +
            t * (upper->prepare_ms - lower->prepare_ms));
    return std::isfinite(result_ms);
}

static bool llama_hybrid_ffn_prepare_cost(
        const std::vector<llama_hybrid_ffn_compute_point> & points,
        int tokens,
        float ratio,
        double & result_ms) {
    if (points.empty() || tokens <= 0 || ratio <= 0.0f || ratio > 1.0f) {
        return false;
    }

    std::vector<float> ratios;
    ratios.reserve(points.size());
    for (const auto & point : points) {
        if (point.local_ratio > 0.0f && point.local_ratio <= 1.0f) {
            ratios.push_back(point.local_ratio);
        }
    }
    std::sort(ratios.begin(), ratios.end());
    ratios.erase(
        std::unique(
            ratios.begin(), ratios.end(),
            [](float a, float b) {
                return std::fabs(a - b) < 1e-4f;
            }),
        ratios.end());
    if (ratios.empty()) {
        return false;
    }

    float lower_ratio = -1.0f;
    float upper_ratio = -1.0f;
    for (const float r : ratios) {
        if (std::fabs(r - ratio) < 1e-4f) {
            return llama_hybrid_ffn_prepare_cost_at_ratio(
                points, tokens, r, result_ms);
        }
        if (r < ratio) {
            lower_ratio = r;
        } else if (r > ratio && upper_ratio < 0.0f) {
            upper_ratio = r;
        }
    }

    if (lower_ratio < 0.0f) {
        return llama_hybrid_ffn_prepare_cost_at_ratio(
            points, tokens, ratios.front(), result_ms);
    }
    if (upper_ratio < 0.0f) {
        return llama_hybrid_ffn_prepare_cost_at_ratio(
            points, tokens, ratios.back(), result_ms);
    }

    double lower_ms = 0.0;
    double upper_ms = 0.0;
    if (!llama_hybrid_ffn_prepare_cost_at_ratio(
            points, tokens, lower_ratio, lower_ms) ||
        !llama_hybrid_ffn_prepare_cost_at_ratio(
            points, tokens, upper_ratio, upper_ms)) {
        return false;
    }

    const double t =
        (double) (ratio - lower_ratio) /
        (double) (upper_ratio - lower_ratio);
    result_ms = std::max(
        0.0, lower_ms + t * (upper_ms - lower_ms));
    return std::isfinite(result_ms);
}

static bool llama_hybrid_transfer_cost(const std::vector<llama_hybrid_transfer_point> & points,
                                       size_t                                           bytes,
                                       double &                                         result_ms,
                                       bool                                             use_confirmed_wall = false) {
    if (bytes == 0) {
        result_ms = 0.0;
        return true;
    }
    if (points.empty()) {
        return false;
    }

    const auto value = [&](const llama_hybrid_transfer_point * point) {
        if (use_confirmed_wall && point->confirmed_wall_ms > 0.0) {
            return point->confirmed_wall_ms;
        }
        return point->ms;
    };

    const llama_hybrid_transfer_point * lower = nullptr;
    const llama_hybrid_transfer_point * upper = nullptr;
    for (const auto & point : points) {
        if (point.bytes == bytes) {
            result_ms = value(&point);
            return true;
        }
        if (point.bytes < bytes && (lower == nullptr || point.bytes > lower->bytes)) {
            lower = &point;
        }
        if (point.bytes > bytes && (upper == nullptr || point.bytes < upper->bytes)) {
            upper = &point;
        }
    }

    if (lower == nullptr) {
        result_ms = value(upper);
        return true;
    }
    if (upper == nullptr) {
        const llama_hybrid_transfer_point * prev = nullptr;
        for (const auto & point : points) {
            if (point.bytes < lower->bytes && (prev == nullptr || point.bytes > prev->bytes)) {
                prev = &point;
            }
        }
        if (prev == nullptr || lower->bytes == prev->bytes) {
            result_ms = value(lower);
            return true;
        }
        const double lower_ms = value(lower);
        const double prev_ms  = value(prev);
        const double slope = std::max(
            0.0,
            (lower_ms - prev_ms) /
                (double) (lower->bytes - prev->bytes));
        result_ms =
            lower_ms + slope * (double) (bytes - lower->bytes);
        return true;
    }

    const double lower_ms = value(lower);
    const double upper_ms = value(upper);
    const double t =
        (double) (bytes - lower->bytes) /
        (double) (upper->bytes - lower->bytes);
    result_ms = lower_ms + t * (upper_ms - lower_ms);
    return true;
}

static bool llama_hybrid_dual_transfer_cost(const llama_hybrid_profile & profile,
                                            size_t                       bytes0,
                                            size_t                       bytes1,
                                            double &                     result_ms) {
    for (const auto & point : profile.dual_phone_to_pc) {
        if ((point.bytes0 == bytes0 && point.bytes1 == bytes1) || (point.bytes0 == bytes1 && point.bytes1 == bytes0)) {
            result_ms = point.wall_ms;
            return true;
        }
    }
    return false;
}

static bool llama_hybrid_layer_block_cost_at_depth(
        const std::vector<llama_hybrid_layer_compute_point> & points,
        int tokens,
        int profile_layers,
        bool use_compute_est,
        double & per_layer_ms) {
    if (points.empty() || tokens <= 0 || profile_layers <= 0) {
        return false;
    }

    const llama_hybrid_layer_compute_point * exact = nullptr;
    const llama_hybrid_layer_compute_point * lower = nullptr;
    const llama_hybrid_layer_compute_point * upper = nullptr;
    for (const auto & point : points) {
        if (point.layers != profile_layers) {
            continue;
        }
        if (point.tokens == tokens) {
            exact = &point;
            break;
        }
        if (point.tokens < tokens &&
            (lower == nullptr || point.tokens > lower->tokens)) {
            lower = &point;
        }
        if (point.tokens > tokens &&
            (upper == nullptr || point.tokens < upper->tokens)) {
            upper = &point;
        }
    }

    const auto value = [&](const llama_hybrid_layer_compute_point * point) {
        const double total =
            use_compute_est ? point->compute_est_ms : point->wall_ms;
        return total / point->layers;
    };

    if (exact != nullptr) {
        per_layer_ms = value(exact);
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        per_layer_ms = value(upper);
        return true;
    }
    if (upper == nullptr) {
        const llama_hybrid_layer_compute_point * prev = nullptr;
        for (const auto & point : points) {
            if (point.layers == profile_layers &&
                point.tokens < lower->tokens &&
                (prev == nullptr || point.tokens > prev->tokens)) {
                prev = &point;
            }
        }
        if (prev == nullptr || lower->tokens == prev->tokens) {
            per_layer_ms = value(lower);
            return true;
        }
        const double lower_ms = value(lower);
        const double prev_ms  = value(prev);
        const double slope = std::max(
            0.0,
            (lower_ms - prev_ms) /
                (double) (lower->tokens - prev->tokens));
        per_layer_ms =
            lower_ms + slope * (tokens - lower->tokens);
        return true;
    }

    const double lower_ms = value(lower);
    const double upper_ms = value(upper);
    const double t =
        (double) (tokens - lower->tokens) /
        (double) (upper->tokens - lower->tokens);
    per_layer_ms = lower_ms + t * (upper_ms - lower_ms);
    return true;
}

static bool llama_hybrid_layer_block_prepare_cost_at_depth(
        const std::vector<llama_hybrid_layer_compute_point> & points,
        int tokens,
        int profile_layers,
        double & per_layer_ms) {
    if (points.empty() || tokens <= 0 || profile_layers <= 0) {
        return false;
    }

    const llama_hybrid_layer_compute_point * exact = nullptr;
    const llama_hybrid_layer_compute_point * lower = nullptr;
    const llama_hybrid_layer_compute_point * upper = nullptr;
    for (const auto & point : points) {
        if (point.layers != profile_layers) {
            continue;
        }
        if (point.tokens == tokens) {
            exact = &point;
            break;
        }
        if (point.tokens < tokens &&
                (lower == nullptr || point.tokens > lower->tokens)) {
            lower = &point;
        }
        if (point.tokens > tokens &&
                (upper == nullptr || point.tokens < upper->tokens)) {
            upper = &point;
        }
    }

    const auto value =
        [](const llama_hybrid_layer_compute_point * point) {
            return std::max(0.0, point->prepare_ms) /
                std::max(point->layers, 1);
        };

    if (exact != nullptr) {
        per_layer_ms = value(exact);
        return true;
    }
    if (lower == nullptr && upper == nullptr) {
        return false;
    }
    if (lower == nullptr) {
        per_layer_ms = value(upper);
        return true;
    }
    if (upper == nullptr) {
        per_layer_ms = value(lower);
        return true;
    }

    const double t =
        (double) (tokens - lower->tokens) /
        (double) (upper->tokens - lower->tokens);
    per_layer_ms =
        value(lower) + t * (value(upper) - value(lower));
    return std::isfinite(per_layer_ms);
}

static bool llama_hybrid_layer_block_prepare_total_cost(
        const std::vector<llama_hybrid_layer_compute_point> & points,
        int tokens,
        int target_layers,
        double & total_ms) {
    total_ms = 0.0;
    if (target_layers == 0) {
        return true;
    }
    if (points.empty() || tokens <= 0 || target_layers < 0) {
        return false;
    }

    std::vector<std::pair<int, double>> depth_costs;
    std::set<int> seen_layers;
    for (const auto & point : points) {
        if (point.layers <= 0 ||
                !seen_layers.insert(point.layers).second) {
            continue;
        }
        double per_layer_ms = 0.0;
        if (llama_hybrid_layer_block_prepare_cost_at_depth(
                points, tokens, point.layers, per_layer_ms)) {
            depth_costs.emplace_back(
                point.layers, per_layer_ms);
        }
    }
    if (depth_costs.empty()) {
        return false;
    }
    std::sort(depth_costs.begin(), depth_costs.end());

    double per_layer_ms = depth_costs.front().second;
    if (target_layers <= depth_costs.front().first) {
        per_layer_ms = depth_costs.front().second;
    } else if (target_layers >= depth_costs.back().first) {
        per_layer_ms = depth_costs.back().second;
    } else {
        for (size_t i = 0; i + 1 < depth_costs.size(); ++i) {
            if (target_layers < depth_costs[i].first ||
                    target_layers > depth_costs[i + 1].first) {
                continue;
            }
            const double t =
                (double) (target_layers - depth_costs[i].first) /
                (double) (depth_costs[i + 1].first -
                          depth_costs[i].first);
            per_layer_ms =
                depth_costs[i].second +
                t * (depth_costs[i + 1].second -
                     depth_costs[i].second);
            break;
        }
    }

    total_ms =
        target_layers * std::max(0.0, per_layer_ms);
    return std::isfinite(total_ms);
}

static bool llama_hybrid_layer_block_cost(
        const std::vector<llama_hybrid_layer_compute_point> & points,
        int tokens,
        bool use_compute_est,
        double & per_layer_ms) {
    int min_layers = std::numeric_limits<int>::max();
    for (const auto & point : points) {
        if (point.layers > 0) {
            min_layers = std::min(min_layers, point.layers);
        }
    }
    if (min_layers == std::numeric_limits<int>::max()) {
        return false;
    }
    return llama_hybrid_layer_block_cost_at_depth(
        points, tokens, min_layers, use_compute_est, per_layer_ms);
}

static bool llama_hybrid_layer_block_total_cost(
        const std::vector<llama_hybrid_layer_compute_point> & points,
        int tokens,
        int target_layers,
        bool use_compute_est,
        double & total_ms) {
    total_ms = 0.0;
    if (target_layers == 0) {
        return true;
    }
    if (points.empty() || tokens <= 0 || target_layers < 0) {
        return false;
    }

    std::vector<std::pair<int, double>> depth_costs;
    std::set<int> seen_layers;
    for (const auto & point : points) {
        if (point.layers <= 0 || !seen_layers.insert(point.layers).second) {
            continue;
        }
        double per_layer_ms = 0.0;
        if (llama_hybrid_layer_block_cost_at_depth(
                points, tokens, point.layers, use_compute_est,
                per_layer_ms)) {
            depth_costs.emplace_back(point.layers, per_layer_ms);
        }
    }
    if (depth_costs.empty()) {
        return false;
    }
    std::sort(depth_costs.begin(), depth_costs.end());

    double per_layer_ms = depth_costs.front().second;
    if (target_layers <= depth_costs.front().first) {
        per_layer_ms = depth_costs.front().second;
    } else if (target_layers >= depth_costs.back().first) {
        // A measured multi-layer block represents the sustained regime. Once
        // the requested stage is deeper than the largest probe, clamp to that
        // sustained per-layer rate rather than extrapolating a 1-layer rate.
        per_layer_ms = depth_costs.back().second;
    } else {
        for (size_t i = 0; i + 1 < depth_costs.size(); ++i) {
            if (target_layers < depth_costs[i].first ||
                target_layers > depth_costs[i + 1].first) {
                continue;
            }
            const double t =
                (double) (target_layers - depth_costs[i].first) /
                (double) (depth_costs[i + 1].first -
                          depth_costs[i].first);
            per_layer_ms =
                depth_costs[i].second +
                t * (depth_costs[i + 1].second -
                     depth_costs[i].second);
            break;
        }
    }

    total_ms = target_layers * std::max(0.0, per_layer_ms);
    return std::isfinite(total_ms);
}

static bool llama_hybrid_phone_block_cost(const llama_hybrid_profile & profile, int layers, double & result_ms) {
    if (layers == 0) {
        result_ms = 0.0;
        return true;
    }
    if (profile.phone_blocks.empty()) {
        return false;
    }

    const llama_hybrid_phone_block_point * lower = nullptr;
    const llama_hybrid_phone_block_point * upper = nullptr;
    for (const auto & point : profile.phone_blocks) {
        if (point.layers == layers) {
            result_ms = point.compute_est_ms;
            return true;
        }
        if (point.layers < layers && (lower == nullptr || point.layers > lower->layers)) {
            lower = &point;
        }
        if (point.layers > layers && (upper == nullptr || point.layers < upper->layers)) {
            upper = &point;
        }
    }

    if (lower == nullptr) {
        result_ms = upper->compute_est_ms;
        return true;
    }
    if (upper == nullptr) {
        const double per_layer = lower->compute_est_ms / lower->layers;
        result_ms              = lower->compute_est_ms + (layers - lower->layers) * per_layer;
        return true;
    }

    const double t = (double) (layers - lower->layers) / (double) (upper->layers - lower->layers);
    result_ms      = lower->compute_est_ms + t * (upper->compute_est_ms - lower->compute_est_ms);
    return true;
}

struct llama_hybrid_tensor_ffn_detail {
    int    chunks            = 0;
    double h2d_sum_ms        = 0.0;
    double pc_ffn_sum_ms     = 0.0;
    double phone_sum_ms      = 0.0;
    double phone_start_ms    = 0.0;
    double d2h_sum_ms        = 0.0;
    double h2d_finish_ms     = 0.0;
    double pc_finish_ms      = 0.0;
    double phone_finish_ms   = 0.0;
    double return_finish_ms  = 0.0;
    double reduce_tail_ms    = 0.0;
    double done_ms           = 0.0;
    double overlap_saved_ms  = 0.0;
};

static bool llama_hybrid_tensor_phone_ffn_cost_for_chunks(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        const std::vector<int> &     chunks,
        double &                     result_ms,
        llama_hybrid_tensor_ffn_detail * detail = nullptr) {
    if (chunks.empty()) {
        return false;
    }

    const size_t n = chunks.size();
    std::vector<double> route_issue(n, 0.0);
    std::vector<double> route_ready(n, 0.0);
    std::vector<double> pc_ready(n, 0.0);
    std::vector<double> phone_ready(n, 0.0);
    std::vector<double> return_single(n, 0.0);
    std::vector<double> return_ready(n, 0.0);

    // Match the current Phone-primary runtime:
    //   - four route snapshot workers/sockets, chunk-index round robin;
    //   - local Phone FFN executes inline for each chunk after its route
    //     handoff is posted;
    //   - one serial PC FFN worker;
    //   - two return workers/sockets, also chunk-index round robin;
    //   - return lane 0 is fully eager;
    //   - return lane 1 is released when the final route of the layer has
    //     been handed off (soft gate), not when that route finishes.
    std::array<double, LLAMA_HYBRID_PHONE_PREFILL_ROUTE_LANES>
        route_lane_available {};
    std::array<double, LLAMA_HYBRID_PHONE_PREFILL_RETURN_LANES>
        return_lane_available {};

    double phone_available = 0.0;
    double pc_available    = 0.0;

    double route_sum_ms  = 0.0;
    double pc_sum_ms     = 0.0;
    double phone_sum_ms  = 0.0;
    double return_sum_ms = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const int tokens = chunks[i];
        const size_t bytes =
            (size_t) profile.n_embd *
            (size_t) tokens *
            sizeof(float);

        double route_ms  = 0.0;
        double pc_ms     = 0.0;
        double phone_ms  = 0.0;
        double return_ms = 0.0;

        // Route snapshots use the snapshot RPC path.  The return partial uses
        // the normal PC->Phone transfer profile.
        if (!llama_hybrid_transfer_cost(
                profile.snapshot_phone_to_pc, bytes, route_ms) ||
            !llama_hybrid_transfer_cost(
                profile.pc_to_phone, bytes, return_ms) ||
            !llama_hybrid_ffn_cost(
                profile.cpu_ffn, tokens, pc_ratio, pc_ms) ||
            !llama_hybrid_ffn_cost(
                profile.phone_ffn, tokens, 1.0f - pc_ratio,
                phone_ms)) {
            return false;
        }

        route_sum_ms  += route_ms;
        pc_sum_ms     += pc_ms;
        phone_sum_ms  += phone_ms;
        return_sum_ms += return_ms;
        return_single[i] = return_ms;

        const size_t route_lane =
            i % LLAMA_HYBRID_PHONE_PREFILL_ROUTE_LANES;

        // The Meta thread can post the next route after the previous chunk's
        // local Phone FFN has been issued/completed.  If a layer has more
        // chunks than route lanes, reusing a lane also waits for its previous
        // snapshot task to finish.
        const double issue =
            std::max(
                phone_available,
                route_lane_available[route_lane]);
        route_issue[i] = issue;

        route_ready[i] = issue + route_ms;
        route_lane_available[route_lane] = route_ready[i];

        // Phone FFN is no longer deferred to a layer-tail wave.  It runs
        // inline after this chunk's route handoff has been posted.
        phone_available = issue + phone_ms;
        phone_ready[i] = phone_available;

        // The PC branch remains one serial worker.
        pc_available = std::max(pc_available, route_ready[i]);
        pc_available += pc_ms;
        pc_ready[i] = pc_available;
    }

    // Soft gate opens at the handoff/post time of the final route, not at the
    // route completion time.
    const double lane1_gate_open = route_issue.back();

    for (size_t i = 0; i < n; ++i) {
        const size_t return_lane =
            i % LLAMA_HYBRID_PHONE_PREFILL_RETURN_LANES;

        double start =
            std::max(
                return_lane_available[return_lane],
                pc_ready[i]);

        if (return_lane == 1) {
            start = std::max(start, lane1_gate_open);
        }

        const double end = start + return_single[i];
        return_ready[i] = end;
        return_lane_available[return_lane] = end;
    }

    const double route_finish =
        *std::max_element(
            route_lane_available.begin(),
            route_lane_available.end());
    const double return_finish =
        *std::max_element(
            return_lane_available.begin(),
            return_lane_available.end());

    // Per-chunk ADDs are cheap and are represented by the existing reduce
    // tail.  Layer completion still requires both the inline Phone path and
    // both return lanes to be drained.
    const double done_ms =
        std::max(phone_available, return_finish) +
        profile.reduce_ms;

    result_ms = done_ms;

    if (detail != nullptr) {
        detail->chunks            = (int) n;
        detail->h2d_sum_ms        = route_sum_ms;
        detail->pc_ffn_sum_ms     = pc_sum_ms;
        detail->phone_sum_ms      = phone_sum_ms;
        detail->phone_start_ms    = route_issue.front();
        detail->d2h_sum_ms        = return_sum_ms;
        detail->h2d_finish_ms     = route_finish;
        detail->pc_finish_ms      = pc_available;
        detail->phone_finish_ms   = phone_available;
        detail->return_finish_ms  = return_finish;
        detail->reduce_tail_ms    = profile.reduce_ms;
        detail->done_ms           = done_ms;

        const double serial_ms =
            route_sum_ms +
            pc_sum_ms +
            phone_sum_ms +
            return_sum_ms +
            profile.reduce_ms;
        detail->overlap_saved_ms =
            std::max(0.0, serial_ms - done_ms);
    }

    return true;
}

static bool llama_hybrid_tensor_ffn_cost_for_chunks(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        const std::vector<int> &     chunks,
        double &                     result_ms,
        llama_hybrid_tensor_ffn_detail * detail = nullptr) {
    if (chunks.empty()) {
        return false;
    }

    std::vector<double> cpu_ready(chunks.size(), 0.0);
    std::vector<double> phone_ready(chunks.size(), 0.0);
    std::vector<double> return_single(chunks.size(), 0.0);
    std::vector<size_t> return_bytes(chunks.size(), 0);

    double h2d_available   = 0.0;
    double cpu_available   = 0.0;
    double phone_available = 0.0;

    double h2d_sum_ms    = 0.0;
    double cpu_sum_ms    = 0.0;
    double phone_sum_ms  = 0.0;
    double d2h_sum_ms    = 0.0;

    for (size_t i = 0; i < chunks.size(); ++i) {
        const int    tokens        = chunks[i];
        const size_t bytes         = (size_t) profile.n_embd * (size_t) tokens * sizeof(float);
        double       h2d_ms        = 0.0;
        double       cpu_ms        = 0.0;
        double       phone_ms      = 0.0;
        double       d2h_single_ms = 0.0;

        if (!llama_hybrid_transfer_cost(profile.pc_to_phone, bytes, h2d_ms) ||
            !llama_hybrid_transfer_cost(profile.snapshot_phone_to_pc, bytes, d2h_single_ms) ||
            !llama_hybrid_ffn_cost(profile.cpu_ffn, tokens, pc_ratio, cpu_ms) ||
            !llama_hybrid_ffn_cost(profile.phone_ffn, tokens, 1.0f - pc_ratio, phone_ms)) {
            return false;
        }

        h2d_sum_ms   += h2d_ms;
        cpu_sum_ms   += cpu_ms;
        phone_sum_ms += phone_ms;
        d2h_sum_ms   += d2h_single_ms;

        h2d_available += h2d_ms;
        cpu_available += cpu_ms;
        cpu_ready[i] = cpu_available;

        phone_available = std::max(phone_available, h2d_available);
        phone_available += phone_ms;
        phone_ready[i]   = phone_available;
        return_single[i] = d2h_single_ms;
        return_bytes[i]  = bytes;
    }

    double return_wave_available = 0.0;
    double done_ms               = 0.0;
    for (size_t i = 0; i < chunks.size(); i += 2) {
        if (i + 1 >= chunks.size()) {
            const double start    = std::max(return_wave_available, phone_ready[i]);
            const double end      = start + return_single[i];
            done_ms               = std::max(done_ms, std::max(cpu_ready[i], end) + profile.reduce_ms);
            return_wave_available = end;
            continue;
        }

        double dual_ms = 0.0;
        if (!llama_hybrid_dual_transfer_cost(profile, return_bytes[i], return_bytes[i + 1], dual_ms)) {
            dual_ms = std::max(return_single[i], return_single[i + 1]);
        }

        const double first_start  = std::max(return_wave_available, phone_ready[i]);
        const double second_start = std::max(return_wave_available, phone_ready[i + 1]);
        const double delta        = std::max(0.0, second_start - first_start);
        const double normal_end   = std::max(first_start + return_single[i], second_start + return_single[i + 1]);
        double       pair_end     = normal_end;

        if (delta < return_single[i] && return_single[i] > 0.0) {
            const double overlap_fraction = std::clamp((return_single[i] - delta) / return_single[i], 0.0, 1.0);
            const double dual_penalty     = std::max(0.0, dual_ms - std::max(return_single[i], return_single[i + 1]));
            pair_end += dual_penalty * overlap_fraction;
        }

        done_ms = std::max(done_ms, std::max(std::max(cpu_ready[i], cpu_ready[i + 1]), pair_end) + profile.reduce_ms);
        return_wave_available = pair_end;
    }

    result_ms = done_ms;

    if (detail != nullptr) {
        detail->chunks            = (int) chunks.size();
        detail->h2d_sum_ms        = h2d_sum_ms;
        detail->pc_ffn_sum_ms     = cpu_sum_ms;
        detail->phone_sum_ms      = phone_sum_ms;
        detail->d2h_sum_ms        = d2h_sum_ms;
        detail->h2d_finish_ms     = h2d_available;
        detail->pc_finish_ms      = cpu_available;
        detail->phone_finish_ms   = phone_available;
        detail->return_finish_ms  = return_wave_available;
        detail->reduce_tail_ms    = profile.reduce_ms;
        detail->done_ms           = done_ms;

        const double serial_ms =
            h2d_sum_ms + cpu_sum_ms + phone_sum_ms + d2h_sum_ms + profile.reduce_ms;
        detail->overlap_saved_ms = std::max(0.0, serial_ms - done_ms);
    }

    return true;
}

static bool llama_hybrid_select_tensor_chunks(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        int                          total_tokens,
        int                          chunk_tokens,
        int                          max_chunks,
        std::vector<int> &           result) {
    result.clear();
    if (total_tokens <= 0 || chunk_tokens <= 0 ||
        pc_ratio <= 0.0f || pc_ratio >= 1.0f) {
        return false;
    }

    const auto candidates =
        llama_hybrid_tensor_chunk_layout_candidates(
            total_tokens, chunk_tokens);
    if (candidates.empty()) {
        return false;
    }

    double best_ms = std::numeric_limits<double>::infinity();
    bool found = false;

    // Prefer layouts covered by the profiled token range. If none survive,
    // fall back to all legal layouts so runtime graph construction still has
    // a deterministic answer.
    for (int pass = 0; pass < 2 && !found; ++pass) {
        const bool enforce_profile_min =
            pass == 0 && profile.probe_chunk_min_tokens > 0;

        for (const auto & chunks : candidates) {
            if (max_chunks > 0 &&
                chunks.size() > (size_t) max_chunks) {
                continue;
            }
            if (enforce_profile_min &&
                *std::min_element(chunks.begin(), chunks.end()) <
                    profile.probe_chunk_min_tokens) {
                continue;
            }

            double candidate_ms = 0.0;
            if (!llama_hybrid_tensor_ffn_cost_for_chunks(
                    profile, pc_ratio, chunks, candidate_ms)) {
                continue;
            }

            const bool better =
                !found ||
                candidate_ms < best_ms - 1e-9 ||
                (std::fabs(candidate_ms - best_ms) <= 1e-9 &&
                 chunks.size() < result.size());
            if (better) {
                best_ms = candidate_ms;
                result = chunks;
                found = true;
            }
        }
    }

    return found;
}

static bool llama_hybrid_select_tensor_phone_chunks(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        int                          total_tokens,
        int                          chunk_tokens,
        int                          max_chunks,
        std::vector<int> &           result) {
    result.clear();
    if (total_tokens <= 0 || chunk_tokens <= 0 ||
        pc_ratio <= 0.0f || pc_ratio >= 1.0f) {
        return false;
    }

    const auto candidates =
        llama_hybrid_tensor_chunk_layout_candidates(
            total_tokens, chunk_tokens);
    if (candidates.empty()) {
        return false;
    }

    double best_ms = std::numeric_limits<double>::infinity();
    bool found = false;
    for (int pass = 0; pass < 2 && !found; ++pass) {
        const bool enforce_profile_min =
            pass == 0 && profile.probe_chunk_min_tokens > 0;

        for (const auto & chunks : candidates) {
            if (max_chunks > 0 &&
                chunks.size() > (size_t) max_chunks) {
                continue;
            }
            if (enforce_profile_min &&
                *std::min_element(chunks.begin(), chunks.end()) <
                    profile.probe_chunk_min_tokens) {
                continue;
            }

            double candidate_ms = 0.0;
            if (!llama_hybrid_tensor_phone_ffn_cost_for_chunks(
                    profile, pc_ratio, chunks, candidate_ms)) {
                continue;
            }

            const bool better =
                !found ||
                candidate_ms < best_ms - 1e-9 ||
                (std::fabs(candidate_ms - best_ms) <= 1e-9 &&
                 chunks.size() < result.size());
            if (better) {
                best_ms = candidate_ms;
                result = chunks;
                found = true;
            }
        }
    }

    return found;
}

static bool llama_hybrid_tensor_ffn_cost(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        int                          total_tokens,
        int                          chunk_tokens,
        double &                     result_ms,
        llama_hybrid_tensor_ffn_detail * detail = nullptr,
        int                          max_chunks = 0) {
    std::vector<int> chunks;
    if (!llama_hybrid_select_tensor_chunks(
            profile, pc_ratio, total_tokens, chunk_tokens,
            max_chunks, chunks)) {
        return false;
    }
    return llama_hybrid_tensor_ffn_cost_for_chunks(
        profile, pc_ratio, chunks, result_ms, detail);
}

static bool llama_hybrid_tensor_phone_ffn_cost(
        const llama_hybrid_profile & profile,
        float                        pc_ratio,
        int                          total_tokens,
        int                          chunk_tokens,
        double &                     result_ms,
        llama_hybrid_tensor_ffn_detail * detail = nullptr,
        int                          max_chunks = 0) {
    std::vector<int> chunks;
    if (!llama_hybrid_select_tensor_phone_chunks(
            profile, pc_ratio, total_tokens, chunk_tokens,
            max_chunks, chunks)) {
        return false;
    }
    return llama_hybrid_tensor_phone_ffn_cost_for_chunks(
        profile, pc_ratio, chunks, result_ms, detail);
}

static bool llama_hybrid_tensor_phone_mixed_ffn_total_cost(
        const llama_hybrid_profile & profile,
        float                        target_pc_ratio,
        int                          tensor_layers,
        int                          total_tokens,
        int                          chunk_tokens,
        double &                     total_ms,
        int                          max_chunks = 0) {
    if (tensor_layers <= 0) {
        return false;
    }

    std::vector<int> chunks;
    if (!llama_hybrid_select_tensor_phone_chunks(
            profile, target_pc_ratio, total_tokens,
            chunk_tokens, max_chunks, chunks)) {
        return false;
    }

    llama_hybrid_mixed_ratio_layout layout;
    if (!llama_hybrid_mixed_ratio_layout_for_profile(
            profile, target_pc_ratio, tensor_layers, layout)) {
        return false;
    }

    double low_ms = 0.0;
    if (!llama_hybrid_tensor_phone_ffn_cost_for_chunks(
            profile, layout.low_ratio, chunks, low_ms)) {
        return false;
    }

    double high_ms = low_ms;
    if (layout.high_layers > 0 &&
        std::fabs(layout.high_ratio - layout.low_ratio) >= 1e-6f &&
        !llama_hybrid_tensor_phone_ffn_cost_for_chunks(
            profile, layout.high_ratio, chunks, high_ms)) {
        return false;
    }

    total_ms =
        layout.low_layers * low_ms +
        layout.high_layers * high_ms;
    return std::isfinite(total_ms);
}

std::vector<int> llama_hybrid_runtime_tensor_chunks(
        int tokens, int chunk_tokens) {
    if (tokens <= 0 || chunk_tokens <= 0) {
        return {};
    }

    llama_hybrid_plan plan;
    llama_hybrid_profile profile;
    llama_hybrid_constraints constraints;
    bool have_runtime_profile = false;
    {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        if (g_llama_hybrid_runtime_plan.has_value() &&
            g_llama_hybrid_runtime_profile.has_value() &&
            g_llama_hybrid_runtime_constraints.has_value()) {
            plan        = *g_llama_hybrid_runtime_plan;
            profile     = *g_llama_hybrid_runtime_profile;
            constraints = *g_llama_hybrid_runtime_constraints;
            have_runtime_profile = true;
        }
    }

    if (have_runtime_profile) {
        std::vector<int> chunks;
        const bool selected = plan.tensor_phone_primary ?
            llama_hybrid_select_tensor_phone_chunks(
                profile, plan.tensor_pc_ratio, tokens, chunk_tokens,
                constraints.max_tensor_chunks, chunks) :
            llama_hybrid_select_tensor_chunks(
                profile, plan.tensor_pc_ratio, tokens, chunk_tokens,
                constraints.max_tensor_chunks, chunks);
        if (selected) {
            return chunks;
        }
    }

    return llama_hybrid_split_tensor_chunks(tokens, chunk_tokens);
}

static double llama_hybrid_tensor_misc_cost(const llama_hybrid_profile & profile,
                                             int                          tokens,
                                             double                       cpu_layer_base_ms,
                                             double                       cpu_attn_base_ms) {
    double full_ffn_ms = 0.0;
    if (!llama_hybrid_ffn_cost(profile.cpu_ffn, tokens, 1.0f, full_ffn_ms)) {
        return 0.0;
    }
    return std::max(0.0, cpu_layer_base_ms - cpu_attn_base_ms - full_ffn_ms);
}

static double llama_hybrid_tensor_phone_misc_cost(
        const llama_hybrid_profile & profile,
        int                          tokens,
        double                       phone_layer_base_ms,
        double                       phone_attn_base_ms) {
    double full_ffn_ms = 0.0;
    if (!llama_hybrid_ffn_cost(
            profile.phone_ffn, tokens, 1.0f, full_ffn_ms)) {
        return 0.0;
    }
    return std::max(
        0.0,
        phone_layer_base_ms - phone_attn_base_ms - full_ffn_ms);
}

bool llama_hybrid_runtime_predict_tensor_compute(
        int tokens, llama_hybrid_tensor_compute_prediction & prediction) {
    prediction = {};
    if (tokens <= 0) {
        return false;
    }

    llama_hybrid_plan plan;
    llama_hybrid_profile profile;
    llama_hybrid_constraints constraints;
    {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        if (!g_llama_hybrid_runtime_plan.has_value() ||
            !g_llama_hybrid_runtime_profile.has_value() ||
            !g_llama_hybrid_runtime_constraints.has_value()) {
            return false;
        }
        plan        = *g_llama_hybrid_runtime_plan;
        profile     = *g_llama_hybrid_runtime_profile;
        constraints = *g_llama_hybrid_runtime_constraints;
    }

    if (plan.tensor_layers <= 0 || plan.tensor_chunk_tokens <= 0) {
        return false;
    }

    const bool phone_primary = plan.tensor_phone_primary;

    int kv_tokens = constraints.score_kv_tokens;
    if (kv_tokens <= 0) {
        kv_tokens = constraints.target_ctx > 0 ? constraints.target_ctx : profile.n_ctx_train;
    }
    kv_tokens = std::max(kv_tokens, tokens);
    if (profile.n_ctx_train > 0) {
        kv_tokens = std::min(kv_tokens, profile.n_ctx_train);
    }

    std::vector<int> chunks;
    const bool chunks_ok = phone_primary ?
        llama_hybrid_select_tensor_phone_chunks(
            profile, plan.tensor_pc_ratio, tokens,
            plan.tensor_chunk_tokens, constraints.max_tensor_chunks,
            chunks) :
        llama_hybrid_select_tensor_chunks(
            profile, plan.tensor_pc_ratio, tokens,
            plan.tensor_chunk_tokens, constraints.max_tensor_chunks,
            chunks);
    if (!chunks_ok) {
        return false;
    }

    const auto & attn_points = phone_primary ?
        profile.phone_attn : profile.cpu_attn;
    const auto & layer_points = phone_primary ?
        profile.phone_layer_blocks : profile.cpu_layer_blocks;

    int attn_group_chunks = llama_hybrid_runtime_prefill_attn_group_chunks();
    double per_layer_attn_misc = 0.0;
    double per_layer_pc_ffn    = 0.0;

    if (profile.is_moe) {
        // Qwen3-MoE stage execution computes Attention and FFN norm once
        // for the whole stage macro, then runs Router/Top-K/experts per XT.
        // Keep the diagnostic predictor aligned with the selected primary.
        double macro_attn_ms   = 0.0;
        double macro_layer_base = 0.0;
        double macro_attn_base  = 0.0;
        if (!llama_hybrid_attn_cost(
                attn_points, tokens, kv_tokens, macro_attn_ms) ||
            !llama_hybrid_layer_block_cost(
                layer_points, tokens, phone_primary,
                macro_layer_base) ||
            !llama_hybrid_attn_cost(
                attn_points, tokens, tokens,
                macro_attn_base)) {
            return false;
        }

        per_layer_attn_misc =
            macro_attn_ms +
            (phone_primary ?
                llama_hybrid_tensor_phone_misc_cost(
                    profile, tokens,
                    macro_layer_base, macro_attn_base) :
                llama_hybrid_tensor_misc_cost(
                    profile, tokens,
                    macro_layer_base, macro_attn_base));

        for (const int chunk_tokens : chunks) {
            double chunk_pc_ffn = 0.0;
            if (!llama_hybrid_ffn_cost(
                    profile.cpu_ffn, chunk_tokens,
                    plan.tensor_pc_ratio,
                    chunk_pc_ffn)) {
                return false;
            }
            per_layer_pc_ffn += chunk_pc_ffn;
        }

        // Attention is not XT-grouped in the Qwen3-MoE staged graph.
        attn_group_chunks = (int) chunks.size();
    } else {
        // Dense Qwen2 keeps its existing attention-group / XT-granular
        // accounting, but Attention/misc run on the selected primary.
        for (size_t group_begin = 0; group_begin < chunks.size();
             group_begin += (size_t) attn_group_chunks) {
            const size_t group_end = std::min(
                chunks.size(), group_begin + (size_t) attn_group_chunks);
            int group_tokens = 0;
            for (size_t ci = group_begin; ci < group_end; ++ci) {
                group_tokens += chunks[ci];
            }

            double group_attn_ms = 0.0;
            if (!llama_hybrid_attn_cost(
                    attn_points, group_tokens, kv_tokens,
                    group_attn_ms)) {
                return false;
            }
            per_layer_attn_misc += group_attn_ms;

            for (size_t ci = group_begin; ci < group_end; ++ci) {
                const int chunk_tokens = chunks[ci];
                double layer_base  = 0.0;
                double attn_base   = 0.0;
                double chunk_pc_ffn = 0.0;
                if (!llama_hybrid_layer_block_cost(
                        layer_points, chunk_tokens, phone_primary,
                        layer_base) ||
                    !llama_hybrid_attn_cost(
                        attn_points,
                        chunk_tokens, chunk_tokens,
                        attn_base) ||
                    !llama_hybrid_ffn_cost(
                        profile.cpu_ffn, chunk_tokens,
                        plan.tensor_pc_ratio,
                        chunk_pc_ffn)) {
                    return false;
                }

                per_layer_attn_misc +=
                    phone_primary ?
                        llama_hybrid_tensor_phone_misc_cost(
                            profile, chunk_tokens,
                            layer_base, attn_base) :
                        llama_hybrid_tensor_misc_cost(
                            profile, chunk_tokens,
                            layer_base, attn_base);
                per_layer_pc_ffn += chunk_pc_ffn;
            }
        }
    }

    double per_layer_tensor_pipeline = 0.0;
    llama_hybrid_tensor_ffn_detail pipeline_detail;
    const bool pipeline_ok = phone_primary ?
        llama_hybrid_tensor_phone_ffn_cost(
            profile, plan.tensor_pc_ratio, tokens, plan.tensor_chunk_tokens,
            per_layer_tensor_pipeline, &pipeline_detail,
            constraints.max_tensor_chunks) :
        llama_hybrid_tensor_ffn_cost(
            profile, plan.tensor_pc_ratio, tokens, plan.tensor_chunk_tokens,
            per_layer_tensor_pipeline, &pipeline_detail,
            constraints.max_tensor_chunks);
    if (!pipeline_ok) {
        return false;
    }

    prediction.tokens               = tokens;
    prediction.kv_tokens            = kv_tokens;
    prediction.tensor_layers        = plan.tensor_layers;
    prediction.tensor_chunk_tokens  = plan.tensor_chunk_tokens;
    prediction.attn_group_chunks    = attn_group_chunks;
    prediction.attn_chunk_tokens    = profile.is_moe ?
        tokens : plan.tensor_chunk_tokens * attn_group_chunks;
    prediction.tensor_pc_ratio      = plan.tensor_pc_ratio;
    prediction.tensor_phone_primary = phone_primary;
    prediction.attn_misc_ms         = plan.tensor_layers * per_layer_attn_misc;
    prediction.pc_ffn_ms            = plan.tensor_layers * per_layer_pc_ffn;
    prediction.pc_compute_ms        =
        prediction.pc_ffn_ms +
        (phone_primary ? 0.0 : prediction.attn_misc_ms);
    prediction.tensor_total_ms      =
        plan.tensor_layers *
        (per_layer_attn_misc + per_layer_tensor_pipeline);

    const double tensor_layers = (double) plan.tensor_layers;
    prediction.tensor_chunks             = pipeline_detail.chunks;
    prediction.pipeline_h2d_sum_ms       = tensor_layers * pipeline_detail.h2d_sum_ms;
    prediction.pipeline_pc_ffn_sum_ms    = tensor_layers * pipeline_detail.pc_ffn_sum_ms;
    prediction.pipeline_phone_sum_ms     = tensor_layers * pipeline_detail.phone_sum_ms;
    prediction.pipeline_phone_start_ms   = tensor_layers * pipeline_detail.phone_start_ms;
    prediction.pipeline_d2h_sum_ms       = tensor_layers * pipeline_detail.d2h_sum_ms;
    prediction.pipeline_h2d_finish_ms    = tensor_layers * pipeline_detail.h2d_finish_ms;
    prediction.pipeline_pc_finish_ms     = tensor_layers * pipeline_detail.pc_finish_ms;
    prediction.pipeline_phone_finish_ms  = tensor_layers * pipeline_detail.phone_finish_ms;
    prediction.pipeline_return_finish_ms = tensor_layers * pipeline_detail.return_finish_ms;
    prediction.pipeline_reduce_tail_ms   = tensor_layers * pipeline_detail.reduce_tail_ms;
    prediction.pipeline_done_ms          = tensor_layers * pipeline_detail.done_ms;
    prediction.pipeline_overlap_saved_ms = tensor_layers * pipeline_detail.overlap_saved_ms;

    return std::isfinite(prediction.attn_misc_ms) &&
           std::isfinite(prediction.pc_ffn_ms) &&
           std::isfinite(prediction.pc_compute_ms) &&
           std::isfinite(prediction.tensor_total_ms);
}

static bool llama_hybrid_layer_region_cost(
        const llama_hybrid_profile &                            profile,
        const std::vector<llama_hybrid_layer_compute_point> & layer_points,
        const std::vector<llama_hybrid_attn_compute_point> &  attn_points,
        int                                                    layers,
        int                                                    total_tokens,
        int                                                    chunk_tokens,
        int                                                    kv_tokens,
        bool                                                   use_compute_est,
        double &                                               result_ms);

bool llama_hybrid_runtime_predict_full_prefill(
        int tokens, llama_hybrid_full_prefill_prediction & prediction) {
    prediction = {};
    if (tokens <= 0) {
        return false;
    }

    llama_hybrid_tensor_compute_prediction tensor_prediction;
    if (!llama_hybrid_runtime_predict_tensor_compute(tokens, tensor_prediction)) {
        return false;
    }

    llama_hybrid_plan plan;
    llama_hybrid_profile profile;
    {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        if (!g_llama_hybrid_runtime_plan.has_value() ||
            !g_llama_hybrid_runtime_profile.has_value()) {
            return false;
        }
        plan    = *g_llama_hybrid_runtime_plan;
        profile = *g_llama_hybrid_runtime_profile;
    }

    // This diagnostic intentionally matches the current full-graph override
    // topology only: a GPU prefix followed by a Tensor-split suffix.
    if (plan.gpu_pc_layers <= 0 ||
        plan.tensor_layers <= 0 ||
        plan.phone_layers != 0 ||
        plan.pc_layers != plan.gpu_pc_layers) {
        return false;
    }

    double gpu_compute_ms = 0.0;
    if (!llama_hybrid_layer_region_cost(
            profile, profile.gpu_layer_blocks, profile.gpu_attn,
            plan.gpu_pc_layers, tokens, tokens,
            tensor_prediction.kv_tokens, false, gpu_compute_ms)) {
        return false;
    }

    const size_t boundary_bytes =
        (size_t) profile.n_embd * (size_t) tokens * sizeof(float);
    double gpu_to_pc_ms = 0.0;
    if (!llama_hybrid_transfer_cost(
            profile.gpu_to_pc, boundary_bytes, gpu_to_pc_ms)) {
        return false;
    }

    prediction.tokens              = tokens;
    prediction.kv_tokens           = tensor_prediction.kv_tokens;
    prediction.tensor_layers       = tensor_prediction.tensor_layers;
    prediction.tensor_chunk_tokens = tensor_prediction.tensor_chunk_tokens;
    prediction.attn_group_chunks   = tensor_prediction.attn_group_chunks;
    prediction.attn_chunk_tokens   = tensor_prediction.attn_chunk_tokens;
    prediction.tensor_pc_ratio     = tensor_prediction.tensor_pc_ratio;
    prediction.gpu_ms              = gpu_compute_ms + gpu_to_pc_ms;
    prediction.tensor_ms           = tensor_prediction.tensor_total_ms;
    prediction.total_ms            = prediction.gpu_ms + prediction.tensor_ms;

    return std::isfinite(prediction.gpu_ms) &&
           std::isfinite(prediction.tensor_ms) &&
           std::isfinite(prediction.total_ms);
}

static float llama_hybrid_align_pc_ratio(const llama_hybrid_profile & profile, float ratio) {
    if (profile.n_ff <= 0 || profile.ffn_shard_granularity <= 0) {
        return std::clamp(ratio, 0.01f, 0.99f);
    }

    const int64_t granularity = profile.ffn_shard_granularity;
    const int64_t max_width   = std::max<int64_t>(granularity,
        ((int64_t) profile.n_ff / granularity - 1) * granularity);
    int64_t width             = (int64_t) std::floor((double) profile.n_ff * ratio);
    width -= width % granularity;
    width = std::clamp<int64_t>(width, granularity, max_width);
    return (float) ((double) width / (double) profile.n_ff);
}

static bool llama_hybrid_tensor_balance_diff(const llama_hybrid_profile & profile,
                                             int                          chunk_tokens,
                                             float                        pc_ratio,
                                             double &                     diff_ms) {
    if (profile.n_embd <= 0 || chunk_tokens <= 0) {
        return false;
    }

    double pc_ms    = 0.0;
    double phone_ms = 0.0;
    if (!llama_hybrid_ffn_cost(
            profile.cpu_ffn, chunk_tokens, pc_ratio, pc_ms) ||
        !llama_hybrid_ffn_cost(
            profile.phone_ffn, chunk_tokens, 1.0f - pc_ratio,
            phone_ms)) {
        return false;
    }

    // Route and return payload sizes do not depend on R.  They belong in the
    // full pipeline simulator, not in the ratio-center equation; charging the
    // route to the Phone branch biases candidate generation toward an
    // unnecessarily large PC shard.
    diff_ms = pc_ms - phone_ms;
    return true;
}

static std::vector<float> llama_hybrid_plan_ratio_candidates(
        const llama_hybrid_profile & profile,
        int                          chunk_tokens,
        bool                         allow_mixed_phone_ratio) {
    std::vector<float> anchors;
    for (const auto & point : profile.cpu_ffn) {
        if (point.local_ratio > 0.0f && point.local_ratio < 1.0f) {
            anchors.push_back(point.local_ratio);
        }
    }
    std::sort(anchors.begin(), anchors.end());
    anchors.erase(std::unique(anchors.begin(), anchors.end(), [](float a, float b) {
        return std::fabs(a - b) < 1e-4f;
    }), anchors.end());
    if (anchors.empty() || chunk_tokens <= 0) {
        return {};
    }

    float center = anchors.front();
    double best_abs_diff = std::numeric_limits<double>::infinity();
    bool found_crossing = false;

    for (size_t i = 0; i < anchors.size(); ++i) {
        double diff = 0.0;
        if (llama_hybrid_tensor_balance_diff(profile, chunk_tokens, anchors[i], diff) &&
            std::fabs(diff) < best_abs_diff) {
            best_abs_diff = std::fabs(diff);
            center = anchors[i];
        }
    }

    for (size_t i = 0; i + 1 < anchors.size(); ++i) {
        const float q0 = anchors[i];
        const float q1 = anchors[i + 1];
        double d0 = 0.0;
        double d1 = 0.0;
        if (!llama_hybrid_tensor_balance_diff(profile, chunk_tokens, q0, d0) ||
            !llama_hybrid_tensor_balance_diff(profile, chunk_tokens, q1, d1)) {
            continue;
        }
        if (d0 == 0.0) {
            center = q0;
            found_crossing = true;
            break;
        }
        if (d1 == 0.0) {
            center = q1;
            found_crossing = true;
            break;
        }
        if ((d0 < 0.0) == (d1 < 0.0)) {
            continue;
        }

        const double t = std::clamp(-d0 / (d1 - d0), 0.0, 1.0);
        const float crossing =
            (float) (q0 + t * (q1 - q0));
        center = allow_mixed_phone_ratio ?
            crossing :
            llama_hybrid_align_pc_ratio(profile, crossing);
        found_crossing = true;
        break;
    }

    std::vector<float> result;
    const float ratio_step = profile.n_ff > 0 && profile.ffn_shard_granularity > 0 ?
        (float) ((double) profile.ffn_shard_granularity / (double) profile.n_ff) : 0.0f;
    const auto add = [&](float q) {
        if (allow_mixed_phone_ratio) {
            q = std::clamp(q, anchors.front(), anchors.back());
        } else {
            q = llama_hybrid_align_pc_ratio(profile, q);
        }
        if (q > 0.0f && q < 1.0f) {
            result.push_back(q);
        }
    };

    add(center);
    if (ratio_step > 0.0f) {
        add(center - ratio_step);
        add(center + ratio_step);
    }
    if (profile.is_moe) {
        // Phone-primary mixed-R can realize continuous effective ratios by
        // distributing adjacent legal quantized shards across Tensor layers.
        // Keep a denser set around the interesting 1/3..2/3 interval.
        if (allow_mixed_phone_ratio) {
            add(0.35f);
            add(0.40f);
            add(0.45f);
            add(0.50f);
            add(0.55f);
            add(0.60f);
            add(0.65f);
        } else {
            add(0.20f);
            add(0.35f);
            add(0.50f);
            add(0.65f);
            add(0.80f);
        }
    }

    auto upper = std::lower_bound(anchors.begin(), anchors.end(), center);
    if (upper != anchors.end()) {
        add(*upper);
    }
    if (upper != anchors.begin()) {
        add(*std::prev(upper));
    }

    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end(), [](float a, float b) {
        return std::fabs(a - b) < 1e-4f;
    }), result.end());

    if (!found_crossing &&
        result.size() > (allow_mixed_phone_ratio ? 9u : 5u)) {
        std::stable_sort(result.begin(), result.end(), [center](float a, float b) {
            return std::fabs(a - center) < std::fabs(b - center);
        });
        result.resize(allow_mixed_phone_ratio ? 9u : 5u);
        std::sort(result.begin(), result.end());
    }
    return result;
}



static bool llama_hybrid_profile_decode_tail(
        llama_hybrid_profile &           profile,
        const llama_hybrid_output_desc & desc,
        float                            rms_eps,
        ggml_backend_t                   cpu_backend) {
    profile.decode_tail_norm_ms = 0.0;
    profile.decode_tail_lm_head_ms = 0.0;
    profile.decode_tail_ms = 0.0;

    if (cpu_backend == nullptr ||
        desc.n_embd <= 0 || desc.n_vocab <= 0 ||
        desc.norm_type < 0 || desc.norm_type >= GGML_TYPE_COUNT ||
        desc.output_type < 0 || desc.output_type >= GGML_TYPE_COUNT ||
        rms_eps <= 0.0f) {
        return false;
    }

    static constexpr size_t graph_size = 16;
    const ggml_init_params params = {
        /*.mem_size   =*/48 * ggml_tensor_overhead() +
                         2 * ggml_graph_overhead_custom(
                             graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * input =
        ggml_new_tensor_2d(
            ctx.get(), GGML_TYPE_F32, desc.n_embd, 1);
    ggml_tensor * norm_w =
        ggml_new_tensor_1d(
            ctx.get(), desc.norm_type, desc.n_embd);
    ggml_tensor * output_w =
        ggml_new_tensor_2d(
            ctx.get(), desc.output_type,
            desc.n_embd, desc.n_vocab);

    ggml_tensor * norm =
        ggml_rms_norm(ctx.get(), input, rms_eps);
    norm = ggml_mul(ctx.get(), norm, norm_w);
    ggml_tensor * logits =
        ggml_mul_mat(ctx.get(), output_w, norm);

    ggml_cgraph * graph_norm =
        ggml_new_graph_custom(ctx.get(), graph_size, false);
    ggml_cgraph * graph_full =
        ggml_new_graph_custom(ctx.get(), graph_size, false);

    static std::atomic<uint64_t> next_tail_uid{
        (uint64_t(1) << 62) | (uint64_t(1) << 53)
    };
    graph_norm->uid =
        next_tail_uid.fetch_add(1, std::memory_order_relaxed);
    graph_full->uid =
        next_tail_uid.fetch_add(1, std::memory_order_relaxed);

    ggml_build_forward_expand(graph_norm, norm);
    ggml_build_forward_expand(graph_full, logits);

    for (int i = 0; i < graph_full->n_nodes; ++i) {
        ggml_tensor * node = graph_full->nodes[i];
        if (!ggml_backend_supports_op(cpu_backend, node)) {
            LLAMA_LOG_ERROR(
                "%s: CPU does not support output-tail op=%s node=%s "
                "output_type=%s\n",
                __func__,
                ggml_op_name(node->op),
                node->name,
                ggml_type_name(desc.output_type));
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), cpu_backend));
    if (!buffer) {
        LLAMA_LOG_ERROR(
            "%s: failed to allocate output-tail probe "
            "n_embd=%" PRId64 " n_vocab=%" PRId64 "\n",
            __func__, desc.n_embd, desc.n_vocab);
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    llama_hybrid_graph_timing norm_timing;
    llama_hybrid_graph_timing full_timing;
    if (!llama_hybrid_profile_graph_timing(
            cpu_backend, graph_norm, norm_timing) ||
        !llama_hybrid_profile_graph_timing(
            cpu_backend, graph_full, full_timing)) {
        LLAMA_LOG_ERROR(
            "%s: output-tail graph execution failed\n", __func__);
        return false;
    }

    profile.decode_tail_norm_ms =
        std::max(0.0, norm_timing.wall_ms);
    profile.decode_tail_ms =
        std::max(profile.decode_tail_norm_ms, full_timing.wall_ms);
    profile.decode_tail_lm_head_ms =
        std::max(
            0.0,
            profile.decode_tail_ms -
                profile.decode_tail_norm_ms);

    LLAMA_LOG_DEBUG(
        "[HYBRID_PROFILE_DECODE_TAIL] placement=CPU_PRIMARY "
        "tokens=1 n_embd=%" PRId64 " n_vocab=%" PRId64
        " norm_type=%s output_type=%s tied=%d "
        "norm_ms=%.3f lm_head_ms=%.3f total_ms=%.3f\n",
        desc.n_embd,
        desc.n_vocab,
        ggml_type_name(desc.norm_type),
        ggml_type_name(desc.output_type),
        desc.tied_output ? 1 : 0,
        profile.decode_tail_norm_ms,
        profile.decode_tail_lm_head_ms,
        profile.decode_tail_ms);

    return std::isfinite(profile.decode_tail_ms);
}


struct llama_hybrid_decode_tensor_cost {
    double total_ms     = 0.0;
    double base_ms      = 0.0;
    double pc_ffn_ms    = 0.0;
    double phone_ffn_ms = 0.0;
    double h2d_ms       = 0.0;
    double d2h_ms       = 0.0;
    double reduce_ms    = 0.0;

    int  ratio_profile_layers = 1;
    bool phone_wall_fallback  = false;
};

static bool llama_hybrid_decode_region_cost(
        const std::vector<llama_hybrid_layer_compute_point> & layer_points,
        const std::vector<llama_hybrid_attn_compute_point> & attn_points,
        int kv_tokens,
        int target_layers,
        bool use_compute_est,
        double & result_ms) {
    result_ms = 0.0;
    if (target_layers == 0) {
        return true;
    }
    if (target_layers < 0) {
        return false;
    }

    double layer_total = 0.0;
    double attn_base   = 0.0;
    double attn_kv     = 0.0;
    if (!llama_hybrid_layer_block_total_cost(
            layer_points, 1, target_layers,
            use_compute_est, layer_total) ||
        !llama_hybrid_attn_cost(
            attn_points, 1, 1, attn_base) ||
        !llama_hybrid_attn_cost(
            attn_points, 1, kv_tokens, attn_kv)) {
        return false;
    }

    // layer_total is measured/calibrated at token=1, kv=1.  Decode keeps one
    // query token but attends over the target KV context, so add only the
    // per-layer attention delta while preserving the measured depth effect
    // for the rest of the CPU layer.
    result_ms = std::max(
        0.0,
        layer_total +
        target_layers * (attn_kv - attn_base));
    return std::isfinite(result_ms);
}

static bool llama_hybrid_decode_layer_cost(
        const std::vector<llama_hybrid_layer_compute_point> & layer_points,
        const std::vector<llama_hybrid_attn_compute_point> & attn_points,
        int kv_tokens,
        bool use_compute_est,
        double & result_ms) {
    return llama_hybrid_decode_region_cost(
        layer_points, attn_points,
        kv_tokens, 1, use_compute_est, result_ms);
}

static const llama_hybrid_decode_ratio_block_point *
llama_hybrid_decode_ratio_block_find(
        const llama_hybrid_profile & profile,
        float pc_ratio) {
    for (const auto & point : profile.decode_ratio_blocks) {
        if (point.layers > 0 &&
            std::fabs(point.pc_ratio - pc_ratio) < 1e-4f) {
            return &point;
        }
    }
    return nullptr;
}

static bool llama_hybrid_decode_tensor_layer_cost(
        const llama_hybrid_profile & profile,
        int kv_tokens,
        float pc_ratio,
        llama_hybrid_decode_tensor_cost & cost) {
    cost = {};
    if (profile.n_embd <= 0 || pc_ratio <= 0.0f || pc_ratio >= 1.0f) {
        return false;
    }

    double cpu_layer_base = 0.0;
    double cpu_attn_base  = 0.0;
    double cpu_attn_kv    = 0.0;
    double cpu_ffn_full   = 0.0;
    if (!llama_hybrid_layer_block_cost(
            profile.cpu_layer_blocks, 1, false, cpu_layer_base) ||
        !llama_hybrid_attn_cost(profile.cpu_attn, 1, 1, cpu_attn_base) ||
        !llama_hybrid_attn_cost(profile.cpu_attn, 1, kv_tokens, cpu_attn_kv) ||
        !llama_hybrid_ffn_cost(profile.cpu_ffn, 1, 1.0f, cpu_ffn_full) ||
        !llama_hybrid_ffn_cost(profile.cpu_ffn, 1, pc_ratio, cost.pc_ffn_ms) ||
        !llama_hybrid_ffn_cost(profile.phone_ffn, 1, 1.0f - pc_ratio, cost.phone_ffn_ms)) {
        return false;
    }

    if (const auto * block =
            llama_hybrid_decode_ratio_block_find(profile, pc_ratio)) {
        cost.ratio_profile_layers = block->layers;
        cost.pc_ffn_ms =
            block->cpu_wall_ms / block->layers;

        const double phone_compute_per_layer =
            block->phone_compute_est_ms / block->layers;
        const double phone_wall_per_layer =
            block->phone_wall_ms / block->layers;
        if (phone_compute_per_layer > 0.0) {
            cost.phone_ffn_ms = phone_compute_per_layer;
        } else {
            cost.phone_ffn_ms = phone_wall_per_layer;
            cost.phone_wall_fallback = true;
        }
    }

    const size_t hidden_bytes =
        (size_t) profile.n_embd * sizeof(float);
    if (!llama_hybrid_transfer_cost(
            profile.pc_to_phone, hidden_bytes,
            cost.h2d_ms, true) ||
        !llama_hybrid_transfer_cost(
            profile.phone_to_pc, hidden_bytes,
            cost.d2h_ms)) {
        return false;
    }

    // Reuse the measured full CPU layer for attention/norm/router-independent
    // work, replacing only the full local FFN branch with the split branches.
    cost.base_ms = std::max(
        0.0,
        cpu_layer_base - cpu_ffn_full + (cpu_attn_kv - cpu_attn_base));

    // Decode has no cross-layer stage pipeline today. Within a tensor layer the
    // local PC branch can overlap the H2D + phone branch; the returned partial
    // result and reduction are on the critical path afterwards.
    cost.reduce_ms = std::max(0.0, profile.reduce_ms);
    const double branch_ms = std::max(
        cost.pc_ffn_ms,
        cost.h2d_ms + cost.phone_ffn_ms);
    cost.total_ms =
        cost.base_ms + branch_ms + cost.d2h_ms + cost.reduce_ms;
    return std::isfinite(cost.total_ms);
}

static std::vector<float> llama_hybrid_decode_ratio_candidates(
        const llama_hybrid_profile & profile) {
    std::vector<float> result;
    for (const auto & point : profile.cpu_ffn) {
        if (point.tokens != 1 ||
            point.local_ratio <= 0.0f ||
            point.local_ratio >= 1.0f) {
            continue;
        }
        result.push_back(
            llama_hybrid_align_pc_ratio(profile, point.local_ratio));
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end(), [](float a, float b) {
        return std::fabs(a - b) < 1e-4f;
    }), result.end());
    return result;
}

void llama_hybrid_decode_plan_print(
        const llama_hybrid_decode_plan & plan) {
    const double tps =
        plan.predicted_ms > 0.0 ? 1000.0 / plan.predicted_ms : 0.0;
    LLAMA_LOG_ERROR(
        "[DECODE_PLAN] T=%d P=%d C=%d G=%d R=%.3f LLAMA_CHUNKS=%d "
        "kv_tokens=%d predicted_ms=%.3f predicted_tps=%.3f "
        "gpu_ms=%.3f cpu_ms=%.3f tensor_ms=%.3f phone_ms=%.3f "
        "boundary_ms=%.3f tail_ms=%.3f "
        "pc_mib=%.1f phone_mib=%.1f gpu_mib=%.1f "
        "mode=PREDICT_ONLY applied=0\n",
        plan.tensor_layers,
        plan.phone_layers,
        plan.cpu_layers,
        plan.gpu_layers,
        plan.tensor_pc_ratio,
        plan.llama_chunks,
        plan.kv_tokens,
        plan.predicted_ms,
        tps,
        plan.predicted_gpu_ms,
        plan.predicted_cpu_ms,
        plan.predicted_tensor_ms,
        plan.predicted_phone_ms,
        plan.predicted_boundary_ms,
        plan.predicted_tail_ms,
        plan.pc_memory / 1048576.0,
        plan.phone_memory / 1048576.0,
        plan.gpu_memory / 1048576.0);
}

bool llama_hybrid_predict_decode_plan(
        const llama_hybrid_profile & profile,
        const llama_hybrid_constraints & constraints,
        llama_hybrid_decode_plan & best_plan) {
    best_plan = {};
    if (profile.n_layer <= 0 || profile.n_embd <= 0) {
        return false;
    }

    int kv_tokens = constraints.score_kv_tokens;
    if (kv_tokens <= 0) {
        kv_tokens = constraints.target_ctx > 0 ?
            constraints.target_ctx : profile.n_ctx_train;
    }
    kv_tokens = std::max(1, kv_tokens);
    if (profile.n_ctx_train > 0) {
        kv_tokens = std::min(kv_tokens, profile.n_ctx_train);
    }

    double gpu_layer_ms = 0.0;
    double phone_layer_ms = 0.0;
    if (!llama_hybrid_decode_layer_cost(
            profile.phone_layer_blocks, profile.phone_attn,
            kv_tokens, true, phone_layer_ms)) {
        LLAMA_LOG_ERROR(
            "[DECODE_PLAN] unavailable reason=missing_phone_decode_profile kv_tokens=%d\n",
            kv_tokens);
        return false;
    }

    const bool have_gpu =
        !profile.gpu_layer_blocks.empty() && !profile.gpu_attn.empty() &&
        llama_hybrid_decode_layer_cost(
            profile.gpu_layer_blocks, profile.gpu_attn,
            kv_tokens, false, gpu_layer_ms);

    std::vector<double> cpu_decode_region_ms(
        (size_t) profile.n_layer + 1, 0.0);
    for (int layers = 1; layers <= profile.n_layer; ++layers) {
        if (!llama_hybrid_decode_region_cost(
                profile.cpu_layer_blocks,
                profile.cpu_attn,
                kv_tokens,
                layers,
                false,
                cpu_decode_region_ms[(size_t) layers])) {
            LLAMA_LOG_ERROR(
                "[DECODE_PLAN] unavailable reason=missing_cpu_depth_profile "
                "layers=%d kv_tokens=%d\n",
                layers, kv_tokens);
            return false;
        }
    }

    if (profile.is_moe &&
        profile.n_layer >= LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS) {
        double token1_one_layer_ms = 0.0;
        double token1_sustained_per_layer_ms = 0.0;
        const bool have_one_layer =
            llama_hybrid_layer_block_cost_at_depth(
                profile.cpu_layer_blocks,
                1,
                1,
                false,
                token1_one_layer_ms);
        const bool have_sustained =
            llama_hybrid_layer_block_cost_at_depth(
                profile.cpu_layer_blocks,
                1,
                LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS,
                false,
                token1_sustained_per_layer_ms);
        if (have_one_layer && have_sustained) {
            const int deep_layers = profile.n_layer;
            LLAMA_LOG_DEBUG(
                "[DECODE_CPU_DEPTH] tokens=1 kv_tokens=%d "
                "probe_layers=%d one_layer_base_ms=%.3f "
                "sustained_per_layer_base_ms=%.3f sustained_over_one=%.3f "
                "C1_ms=%.3f C%d_ms=%.3f C%d_ms=%.3f\n",
                kv_tokens,
                LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS,
                token1_one_layer_ms,
                token1_sustained_per_layer_ms,
                token1_one_layer_ms > 0.0 ?
                    token1_sustained_per_layer_ms / token1_one_layer_ms : 0.0,
                cpu_decode_region_ms[1],
                LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS,
                cpu_decode_region_ms[
                    (size_t) LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS],
                deep_layers,
                cpu_decode_region_ms[(size_t) deep_layers]);
        }
    }

    const auto ratios = llama_hybrid_decode_ratio_candidates(profile);
    if (ratios.empty()) {
        LLAMA_LOG_ERROR(
            "[DECODE_PLAN] unavailable reason=missing_token1_tensor_ratio_profile\n");
        return false;
    }

    bool ratio_found = false;
    float best_ratio = 0.5f;
    llama_hybrid_decode_tensor_cost best_tensor_cost;
    for (const float ratio : ratios) {
        llama_hybrid_decode_tensor_cost tensor_cost;
        if (!llama_hybrid_decode_tensor_layer_cost(
                profile, kv_tokens, ratio, tensor_cost)) {
            continue;
        }
        LLAMA_LOG_ERROR(
            "[DECODE_RATIO] R=%.5f layer_ms=%.3f base_ms=%.3f "
            "pc_ffn_ms=%.3f phone_ffn_ms=%.3f h2d_wall_ms=%.3f "
            "d2h_ms=%.3f reduce_ms=%.3f profile_layers=%d "
            "phone_wall_fallback=%d\n",
            ratio,
            tensor_cost.total_ms,
            tensor_cost.base_ms,
            tensor_cost.pc_ffn_ms,
            tensor_cost.phone_ffn_ms,
            tensor_cost.h2d_ms,
            tensor_cost.d2h_ms,
            tensor_cost.reduce_ms,
            tensor_cost.ratio_profile_layers,
            tensor_cost.phone_wall_fallback ? 1 : 0);
        if (!ratio_found || tensor_cost.total_ms < best_tensor_cost.total_ms) {
            ratio_found = true;
            best_ratio = ratio;
            best_tensor_cost = tensor_cost;
        }
    }
    if (!ratio_found) {
        return false;
    }

    LLAMA_LOG_ERROR(
        "[DECODE_RATIO_BEST] R=%.5f tensor_layer_ms=%.3f kv_tokens=%d\n",
        best_ratio, best_tensor_cost.total_ms, kv_tokens);

    const size_t hidden_bytes =
        (size_t) profile.n_embd * sizeof(float);
    double gpu_to_pc_ms = 0.0;
    double pc_to_phone_ms = 0.0;
    double phone_to_pc_ms = 0.0;
    if (!llama_hybrid_transfer_cost(
            profile.pc_to_phone, hidden_bytes,
            pc_to_phone_ms, true) ||
        !llama_hybrid_transfer_cost(
            profile.phone_to_pc, hidden_bytes,
            phone_to_pc_ms)) {
        return false;
    }
    if (have_gpu &&
        !llama_hybrid_transfer_cost(
            profile.gpu_to_pc, hidden_bytes, gpu_to_pc_ms)) {
        return false;
    }

    llama_hybrid_constraints decode_constraints = constraints;
    decode_constraints.target_ubatch_tokens = 1;
    decode_constraints.max_tensor_chunks = 1;

    const size_t pc_budget = llama_hybrid_effective_budget(
        decode_constraints.pc_memory_budget,
        profile.pc_free_mem,
        LLAMA_HYBRID_PC_MEMORY_FRACTION);
    const size_t phone_budget = llama_hybrid_effective_budget(
        decode_constraints.phone_memory_budget,
        profile.phone_free_mem,
        llama_hybrid_phone_memory_fraction());
    const size_t gpu_budget = llama_hybrid_effective_budget(
        decode_constraints.gpu_memory_budget,
        profile.gpu_free_mem,
        LLAMA_HYBRID_GPU_MEMORY_FRACTION);

    struct ranked_decode_plan {
        llama_hybrid_decode_plan plan;
    };
    std::vector<ranked_decode_plan> top;
    bool found = false;

    for (int gpu_layers = 0; gpu_layers <= profile.n_layer; ++gpu_layers) {
        if (gpu_layers > 0 && !have_gpu) {
            break;
        }
        const int after_gpu = profile.n_layer - gpu_layers;
        for (int cpu_layers = 0; cpu_layers <= after_gpu; ++cpu_layers) {
            const int after_cpu = after_gpu - cpu_layers;
            for (int tensor_layers = 0; tensor_layers <= after_cpu; ++tensor_layers) {
                const int phone_layers = after_cpu - tensor_layers;

                llama_hybrid_plan memory_plan;
                memory_plan.tensor_layers = tensor_layers;
                memory_plan.phone_layers = phone_layers;
                memory_plan.pc_layers = gpu_layers + cpu_layers;
                memory_plan.gpu_pc_layers = gpu_layers;
                memory_plan.tensor_pc_ratio =
                    tensor_layers > 0 ? best_ratio : 0.5f;
                memory_plan.gpu_chunk_tokens = 1;
                memory_plan.cpu_chunk_tokens = 1;
                memory_plan.tensor_chunk_tokens = 1;
                memory_plan.phone_chunk_tokens = 1;
                if (!llama_hybrid_estimate_plan_memory(
                        profile, decode_constraints, memory_plan)) {
                    continue;
                }
                if (pc_budget > 0 && memory_plan.pc_memory > pc_budget) {
                    continue;
                }
                if (phone_budget > 0 && memory_plan.phone_memory > phone_budget) {
                    continue;
                }
                if (gpu_layers > 0 &&
                    (gpu_budget == 0 || memory_plan.gpu_memory > gpu_budget)) {
                    continue;
                }

                llama_hybrid_decode_plan plan;
                plan.tensor_layers = tensor_layers;
                plan.phone_layers  = phone_layers;
                plan.cpu_layers    = cpu_layers;
                plan.gpu_layers    = gpu_layers;
                plan.tensor_pc_ratio = tensor_layers > 0 ? best_ratio : 0.5f;
                // Current Qwen3-MoE measurements show LLAMA_CHUNKS=1 is the
                // fastest correct decode setting on the target platform. Keep
                // it fixed while the planner focuses on layer placement.
                plan.llama_chunks = 1;
                plan.kv_tokens = kv_tokens;

                plan.predicted_gpu_ms =
                    gpu_layers * gpu_layer_ms;
                plan.predicted_cpu_ms =
                    cpu_decode_region_ms[(size_t) cpu_layers];
                plan.predicted_tensor_ms =
                    tensor_layers * best_tensor_cost.total_ms;
                plan.predicted_phone_ms =
                    phone_layers * phone_layer_ms;
                plan.predicted_tail_ms =
                    std::max(0.0, profile.decode_tail_ms);

                if (gpu_layers > 0 && gpu_layers < profile.n_layer) {
                    plan.predicted_boundary_ms += gpu_to_pc_ms;
                }
                if (phone_layers > 0) {
                    // Hidden state enters the phone-only suffix once and the
                    // final result returns to the PC/output side once.
                    plan.predicted_boundary_ms +=
                        pc_to_phone_ms + phone_to_pc_ms;
                }

                plan.predicted_ms =
                    plan.predicted_gpu_ms +
                    plan.predicted_cpu_ms +
                    plan.predicted_tensor_ms +
                    plan.predicted_phone_ms +
                    plan.predicted_boundary_ms +
                    plan.predicted_tail_ms;
                plan.pc_memory    = memory_plan.pc_memory;
                plan.phone_memory = memory_plan.phone_memory;
                plan.gpu_memory   = memory_plan.gpu_memory;

                if (!std::isfinite(plan.predicted_ms)) {
                    continue;
                }

                if (!found || plan.predicted_ms < best_plan.predicted_ms) {
                    best_plan = plan;
                    found = true;
                }

                top.push_back({plan});
            }
        }
    }

    if (!found) {
        LLAMA_LOG_ERROR(
            "[DECODE_PLAN] unavailable reason=no_memory_feasible_layout\n");
        return false;
    }

    std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) {
        if (a.plan.predicted_ms != b.plan.predicted_ms) {
            return a.plan.predicted_ms < b.plan.predicted_ms;
        }
        return a.plan.gpu_memory < b.plan.gpu_memory;
    });
    if (top.size() > 5) {
        top.resize(5);
    }
    for (size_t i = 0; i < top.size(); ++i) {
        const auto & p = top[i].plan;
        LLAMA_LOG_ERROR(
            "[DECODE_TOP] rank=%zu T=%d P=%d C=%d G=%d R=%.3f "
            "predicted_ms=%.3f predicted_tps=%.3f\n",
            i + 1,
            p.tensor_layers, p.phone_layers, p.cpu_layers, p.gpu_layers,
            p.tensor_pc_ratio,
            p.predicted_ms,
            p.predicted_ms > 0.0 ? 1000.0 / p.predicted_ms : 0.0);
    }

    llama_hybrid_decode_plan_print(best_plan);
    if (profile.is_moe) {
        LLAMA_LOG_ERROR(
            "[DECODE_CHUNK] selected=1 mode=FIXED "
            "reason=measured_fastest_correct_qwen3moe\n");
    } else {
        LLAMA_LOG_ERROR(
            "[DECODE_CHUNK] selected=1 mode=BASELINE "
            "reason=decode_chunk_search_not_enabled\n");
    }
    return true;
}

struct llama_hybrid_lp_model {
    int layers = 0;

    double cpu_cost          = 0.0;
    double tensor_cost       = 0.0;
    double tensor_phone_cost = 0.0;
    double phone_cost        = 0.0;

    double pc_cpu_bytes    = 0.0;
    double pc_tensor_bytes = 0.0;
    double pc_phone_bytes  = 0.0;

    double phone_cpu_bytes    = 0.0;
    double phone_tensor_bytes = 0.0;
    double phone_phone_bytes  = 0.0;

    double pc_capacity_bytes    = std::numeric_limits<double>::infinity();
    double phone_capacity_bytes = std::numeric_limits<double>::infinity();
};

static bool llama_hybrid_coarse_lp_model(const llama_hybrid_profile &     profile,
                                         const llama_hybrid_constraints & constraints,
                                         int                              gpu_layers,
                                         int                              tensor_chunk_tokens,
                                         float                            pc_ratio,
                                         llama_hybrid_lp_model &          model) {
    if (profile.n_layer <= 0 || gpu_layers < 0 || gpu_layers > profile.n_layer ||
        tensor_chunk_tokens <= 0 || pc_ratio <= 0.0f || pc_ratio >= 1.0f) {
        return false;
    }

    model = {};
    model.layers = profile.n_layer - gpu_layers;
    if (model.layers < 0) {
        return false;
    }

    const int work_tokens = constraints.target_ubatch_tokens > 0 ?
        constraints.target_ubatch_tokens :
        (profile.reference_tokens > 0 ? profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS);
    const int probe_tokens = std::max(1, profile.probe_tokens);
    if (work_tokens <= 0) {
        return false;
    }

    const double token_scale = (double) work_tokens / probe_tokens;

    // CPU-only stages are allowed to use XC up to 256. Use the measured
    // large-token layer profile here as well as in the expensive scorer;
    // otherwise the coarse pass can prune plans using a probe-token linear
    // extrapolation before the accurate scorer ever sees them.
    model.cpu_cost = 1e12;
    {
        int coarse_kv_tokens = constraints.score_kv_tokens;
        if (coarse_kv_tokens <= 0) {
            coarse_kv_tokens = constraints.target_ctx > 0 ?
                constraints.target_ctx : profile.n_ctx_train;
        }
        coarse_kv_tokens = std::max(coarse_kv_tokens, work_tokens);
        if (profile.n_ctx_train > 0) {
            coarse_kv_tokens = std::min(coarse_kv_tokens, profile.n_ctx_train);
        }

        double cpu_layer_total = 0.0;
        double cpu_attn_base  = 0.0;
        double cpu_attn_kv    = 0.0;
        const int coarse_cpu_depth = std::max(1, model.layers);
        if (llama_hybrid_layer_block_total_cost(
                profile.cpu_layer_blocks, work_tokens,
                coarse_cpu_depth, false, cpu_layer_total) &&
            llama_hybrid_attn_cost(
                profile.cpu_attn, work_tokens, work_tokens, cpu_attn_base) &&
            llama_hybrid_attn_cost(
                profile.cpu_attn, work_tokens, coarse_kv_tokens, cpu_attn_kv)) {
            model.cpu_cost = std::max(
                0.0,
                cpu_layer_total / coarse_cpu_depth +
                cpu_attn_kv - cpu_attn_base);
        } else if (profile.cpu_full_layer_ms > 0.0) {
            model.cpu_cost = profile.cpu_full_layer_ms * token_scale;
        }
    }

    const double phone_base = profile.phone_full_layer_compute_est_ms > 0.0 ?
        profile.phone_full_layer_compute_est_ms : profile.phone_full_layer_ms;
    model.phone_cost = phone_base > 0.0 ? phone_base * token_scale : 1e12;

    // Tensor cost is optional at the coarse-model level.  Some XT/R pairs
    // cannot build a legal tensor chunk layout for the requested ubatch, but
    // tensor-free topologies (T=0) must still remain scoreable.  Mark Tensor
    // unavailable for this coarse model instead of rejecting every topology.
    model.tensor_cost = std::numeric_limits<double>::infinity();
    double tensor_pipeline_ms = 0.0;
    if (llama_hybrid_tensor_ffn_cost(
            profile, pc_ratio, work_tokens, tensor_chunk_tokens,
            tensor_pipeline_ms, nullptr,
            constraints.max_tensor_chunks)) {
        int tensor_kv_tokens = constraints.score_kv_tokens;
        if (tensor_kv_tokens <= 0) {
            tensor_kv_tokens = constraints.target_ctx > 0 ?
                constraints.target_ctx : profile.n_ctx_train;
        }
        tensor_kv_tokens = std::max(tensor_kv_tokens, work_tokens);
        if (profile.n_ctx_train > 0) {
            tensor_kv_tokens =
                std::min(tensor_kv_tokens, profile.n_ctx_train);
        }

        double cpu_layer_base = 0.0;
        double cpu_attn_base  = 0.0;
        double cpu_attn_kv    = 0.0;
        if (llama_hybrid_layer_block_cost(
                profile.cpu_layer_blocks, work_tokens, false,
                cpu_layer_base) &&
            llama_hybrid_attn_cost(
                profile.cpu_attn, work_tokens, work_tokens,
                cpu_attn_base) &&
            llama_hybrid_attn_cost(
                profile.cpu_attn, work_tokens, tensor_kv_tokens,
                cpu_attn_kv)) {
            model.tensor_cost =
                cpu_attn_kv +
                llama_hybrid_tensor_misc_cost(
                    profile, work_tokens,
                    cpu_layer_base, cpu_attn_base) +
                tensor_pipeline_ms;
        } else {
            const double tensor_attn =
                std::max(0.0, profile.cpu_attn_ms) * token_scale;
            model.tensor_cost = tensor_attn + tensor_pipeline_ms;
        }
    }

    model.tensor_phone_cost = std::numeric_limits<double>::infinity();
    double tensor_phone_pipeline_ms = 0.0;
    if (llama_hybrid_tensor_phone_ffn_cost(
            profile, pc_ratio, work_tokens, tensor_chunk_tokens,
            tensor_phone_pipeline_ms, nullptr,
            constraints.max_tensor_chunks)) {
        int tensor_kv_tokens = constraints.score_kv_tokens;
        if (tensor_kv_tokens <= 0) {
            tensor_kv_tokens = constraints.target_ctx > 0 ?
                constraints.target_ctx : profile.n_ctx_train;
        }
        tensor_kv_tokens = std::max(tensor_kv_tokens, work_tokens);
        if (profile.n_ctx_train > 0) {
            tensor_kv_tokens =
                std::min(tensor_kv_tokens, profile.n_ctx_train);
        }

        double phone_layer_base = 0.0;
        double phone_attn_base  = 0.0;
        double phone_attn_kv    = 0.0;
        if (llama_hybrid_layer_block_cost(
                profile.phone_layer_blocks, work_tokens, true,
                phone_layer_base) &&
            llama_hybrid_attn_cost(
                profile.phone_attn, work_tokens, work_tokens,
                phone_attn_base) &&
            llama_hybrid_attn_cost(
                profile.phone_attn, work_tokens, tensor_kv_tokens,
                phone_attn_kv)) {
            model.tensor_phone_cost =
                phone_attn_kv +
                llama_hybrid_tensor_phone_misc_cost(
                    profile, work_tokens,
                    phone_layer_base, phone_attn_base) +
                tensor_phone_pipeline_ms;
        } else if (profile.phone_attn_ms > 0.0) {
            const double tensor_attn =
                profile.phone_attn_ms * token_scale;
            model.tensor_phone_cost =
                tensor_attn + tensor_phone_pipeline_ms;
        }
    }

    if (profile.layer_weight_bytes.size() != (size_t) profile.n_layer ||
        profile.layer_attn_forced_bytes.size() != (size_t) profile.n_layer ||
        profile.layer_ffn_split_bytes.size() != (size_t) profile.n_layer ||
        profile.layer_mirrored_bytes.size() != (size_t) profile.n_layer) {
        return false;
    }

    int ctx = constraints.target_ctx > 0 ? constraints.target_ctx : profile.n_ctx_train;
    if (ctx <= 0) {
        return false;
    }
    const long double kv_value = (long double) profile.kv_bytes_per_token_per_layer * ctx;
    if (kv_value > std::numeric_limits<size_t>::max()) {
        return false;
    }
    const double kv_per_layer = (double) (size_t) kv_value;

    long double total_sum = 0.0;
    long double attn_sum = 0.0;
    long double ffn_sum = 0.0;
    long double mirrored_sum = 0.0;
    int count = 0;
    for (int il = gpu_layers; il < profile.n_layer; ++il) {
        const size_t i = (size_t) il;
        total_sum += profile.layer_weight_bytes[i];
        attn_sum += profile.layer_attn_forced_bytes[i];
        ffn_sum += profile.layer_ffn_split_bytes[i];
        mirrored_sum += profile.layer_mirrored_bytes[i];
        ++count;
    }
    if (count <= 0) {
        return true;
    }

    const double total_avg = (double) (total_sum / count);
    const double attn_avg = (double) (attn_sum / count);
    const double ffn_avg = (double) (ffn_sum / count);
    const double mirrored_avg = (double) (mirrored_sum / count);

    model.pc_cpu_bytes    = total_avg + kv_per_layer;
    model.pc_tensor_bytes = attn_avg + ffn_avg * pc_ratio + mirrored_avg + kv_per_layer;
    model.pc_phone_bytes  = mirrored_avg;

    model.phone_cpu_bytes    = 0.0;
    model.phone_tensor_bytes = ffn_avg * (1.0 - pc_ratio) + mirrored_avg;
    model.phone_phone_bytes  = attn_avg + ffn_avg + mirrored_avg + kv_per_layer;

    const size_t pc_budget = llama_hybrid_effective_budget(
        constraints.pc_memory_budget, profile.pc_free_mem, LLAMA_HYBRID_PC_MEMORY_FRACTION);
    const size_t phone_budget = llama_hybrid_effective_budget(
        constraints.phone_memory_budget, profile.phone_free_mem, llama_hybrid_phone_memory_fraction());

    if (pc_budget > 0) {
        const double base = (double) profile.non_layer_weight_bytes;
        model.pc_capacity_bytes = std::max(0.0, (double) pc_budget - base);
    }
    if (phone_budget > 0) {
        model.phone_capacity_bytes = (double) phone_budget;
    }
    return true;
}


struct llama_hybrid_coarse_candidate {
    llama_hybrid_plan plan;
    double            coarse_ms = std::numeric_limits<double>::infinity();
    int               family    = 0;
};

static int llama_hybrid_topology_family(const llama_hybrid_plan & plan) {
    const int cpu_layers = plan.pc_layers - plan.gpu_pc_layers;
    return (plan.tensor_phone_primary && plan.tensor_layers > 0 ? 16 : 0) |
           (plan.gpu_pc_layers > 0 ? 8 : 0) |
           (cpu_layers > 0 ? 4 : 0) |
           (plan.tensor_layers > 0 ? 2 : 0) |
           (plan.phone_layers > 0 ? 1 : 0);
}

static bool llama_hybrid_coarse_memory_possible(
        const llama_hybrid_profile &     profile,
        const llama_hybrid_constraints & constraints,
        const llama_hybrid_plan &        base_plan) {
    llama_hybrid_plan probe = base_plan;

    // Use the smallest stage macros as a lower-bound activation footprint.
    // If even this version does not fit, no later XG/XC/XP expansion can make
    // the topology feasible. Fixed chunk constraints must still be honored.
    probe.gpu_chunk_tokens =
        constraints.fixed_gpu_chunk_tokens.value_or(4);
    probe.cpu_chunk_tokens =
        constraints.fixed_cpu_chunk_tokens.value_or(4);
    probe.phone_chunk_tokens =
        constraints.fixed_phone_chunk_tokens.value_or(4);

    probe.predicted_tensor_peak_bytes = 0;
    probe.predicted_phone_peak_bytes  = 0;

    if (!llama_hybrid_estimate_plan_memory(profile, constraints, probe)) {
        return false;
    }

    const size_t pc_budget = llama_hybrid_effective_budget(
        constraints.pc_memory_budget, profile.pc_free_mem,
        LLAMA_HYBRID_PC_MEMORY_FRACTION);
    const size_t phone_budget = llama_hybrid_effective_budget(
        constraints.phone_memory_budget, profile.phone_free_mem,
        llama_hybrid_phone_memory_fraction());
    const size_t gpu_budget = llama_hybrid_effective_budget(
        constraints.gpu_memory_budget, profile.gpu_free_mem,
        LLAMA_HYBRID_GPU_MEMORY_FRACTION);

    if (pc_budget > 0 && probe.pc_memory > pc_budget) {
        return false;
    }
    if (phone_budget > 0 && probe.phone_memory > phone_budget) {
        return false;
    }
    if (probe.gpu_pc_layers > 0 &&
        (gpu_budget == 0 || probe.gpu_memory > gpu_budget)) {
        return false;
    }
    return true;
}

static double llama_hybrid_tensor_depth_factor(int tensor_layers) {
    (void) tensor_layers;

    // Coarse search should only rank candidates well enough to decide which
    // plans reach the full scorer.  The full pipeline simulator already models
    // repeated Tensor layer barriers, so applying an additional empirical
    // depth penalty here can prune good deep-T plans before they are simulated.
    return 1.0;
}

static bool llama_hybrid_coarse_plan_score(
        const llama_hybrid_lp_model & model,
        const llama_hybrid_plan &    plan,
        double                       gpu_lane_ms,
        double                       phone_boundary_ms,
        double &                     result_ms) {
    const int cpu_layers = plan.pc_layers - plan.gpu_pc_layers;
    if (cpu_layers < 0 || plan.tensor_layers < 0 || plan.phone_layers < 0) {
        return false;
    }

    double downstream_ms =
        cpu_layers * model.cpu_cost +
        plan.phone_layers * model.phone_cost;

    // Do not evaluate Tensor terms for T=0.  In particular, 0 * infinity is
    // NaN, which would incorrectly reject a valid tensor-free plan when this
    // XT/R pair has no usable Tensor cost model.
    if (plan.tensor_layers > 0) {
        const double tensor_cost = plan.tensor_phone_primary ?
            model.tensor_phone_cost : model.tensor_cost;
        if (!std::isfinite(tensor_cost)) {
            return false;
        }
        downstream_ms +=
            plan.tensor_layers * tensor_cost *
            llama_hybrid_tensor_depth_factor(plan.tensor_layers);
    }

    if (plan.phone_layers > 0 ||
        (plan.tensor_layers > 0 && plan.tensor_phone_primary)) {
        if (!std::isfinite(phone_boundary_ms)) {
            return false;
        }
        downstream_ms += phone_boundary_ms;
    }

    if (plan.gpu_pc_layers > 0 && downstream_ms > 0.0) {
        result_ms = std::max(gpu_lane_ms, downstream_ms);
    } else {
        result_ms = gpu_lane_ms + downstream_ms;
    }
    return std::isfinite(result_ms);
}

static bool llama_hybrid_coarse_candidate_less(
        const llama_hybrid_coarse_candidate & a,
        const llama_hybrid_coarse_candidate & b) {
    if (a.coarse_ms != b.coarse_ms) {
        return a.coarse_ms < b.coarse_ms;
    }
    if (a.plan.gpu_pc_layers != b.plan.gpu_pc_layers) {
        return a.plan.gpu_pc_layers > b.plan.gpu_pc_layers;
    }
    if (a.plan.tensor_layers != b.plan.tensor_layers) {
        return a.plan.tensor_layers > b.plan.tensor_layers;
    }
    return a.plan.tensor_chunk_tokens > b.plan.tensor_chunk_tokens;
}

static void llama_hybrid_coarse_insert_top(
        std::vector<llama_hybrid_coarse_candidate> & bucket,
        const llama_hybrid_coarse_candidate &        candidate,
        size_t                                       limit) {
    if (limit == 0) {
        return;
    }
    if (bucket.size() == limit &&
        !llama_hybrid_coarse_candidate_less(candidate, bucket.back())) {
        return;
    }

    const auto it = std::lower_bound(
        bucket.begin(), bucket.end(), candidate,
        [](const auto & a, const auto & b) {
            return llama_hybrid_coarse_candidate_less(a, b);
        });
    bucket.insert(it, candidate);
    if (bucket.size() > limit) {
        bucket.pop_back();
    }
}

std::vector<llama_hybrid_plan> llama_hybrid_enumerate_feasible_plans(const llama_hybrid_profile &     profile,
                                                                     const llama_hybrid_constraints & constraints) {
    std::vector<llama_hybrid_plan> result;
    if (profile.n_layer <= 0) {
        return result;
    }

    const size_t pc_budget = llama_hybrid_effective_budget(
        constraints.pc_memory_budget, profile.pc_free_mem, LLAMA_HYBRID_PC_MEMORY_FRACTION);
    const size_t phone_budget = llama_hybrid_effective_budget(
        constraints.phone_memory_budget, profile.phone_free_mem, llama_hybrid_phone_memory_fraction());
    const size_t gpu_budget = llama_hybrid_effective_budget(
        constraints.gpu_memory_budget, profile.gpu_free_mem, LLAMA_HYBRID_GPU_MEMORY_FRACTION);

    std::vector<int> chunk_token_candidates;
    if (constraints.fixed_tensor_chunk_tokens) {
        chunk_token_candidates.push_back(*constraints.fixed_tensor_chunk_tokens);
    } else {
        chunk_token_candidates.assign(LLAMA_HYBRID_CHUNK_TOKEN_CANDIDATES.begin(),
                                      LLAMA_HYBRID_CHUNK_TOKEN_CANDIDATES.end());
    }

    std::vector<int> gpu_candidates;
    if (constraints.fixed_gpu_pc_layers) {
        gpu_candidates.push_back(*constraints.fixed_gpu_pc_layers);
    } else if (gpu_budget == 0) {
        gpu_candidates.push_back(0);
    } else {
        for (int g = 0; g <= profile.n_layer; ++g) {
            gpu_candidates.push_back(g);
        }
    }

    const bool topology_fixed = constraints.fixed_tensor_layers.has_value() ||
                                constraints.fixed_phone_layers.has_value() ||
                                constraints.fixed_pc_layers.has_value();

    const int score_tokens = constraints.target_ubatch_tokens > 0 ?
        constraints.target_ubatch_tokens :
        (profile.reference_tokens > 0 ? profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS);

    bool allow_tensor_pc_primary = true;
    // V1 Phone-primary Tensor runtime is being introduced for MoE first.
    // Other architectures keep the legacy Tensor path until their graph
    // ownership rules are validated explicitly.
    bool allow_tensor_phone_primary = profile.is_moe;
    if (const char * primary = std::getenv("LLAMA_HYBRID_TENSOR_PRIMARY")) {
        if (std::strcmp(primary, "pc") == 0) {
            allow_tensor_phone_primary = false;
        } else if (std::strcmp(primary, "phone") == 0) {
            allow_tensor_pc_primary = false;
        }
    }
    const bool allow_mixed_phone_ratio =
        allow_tensor_phone_primary && profile.is_moe;

    std::array<std::vector<llama_hybrid_coarse_candidate>, 32> family_top;
    std::array<std::vector<llama_hybrid_coarse_candidate>, LLAMA_HYBRID_LOW_TENSOR_ANCHORS.size()> low_tensor_top;
    std::array<std::vector<llama_hybrid_coarse_candidate>, LLAMA_HYBRID_TENSOR_DEPTH_BUCKETS> tensor_depth_top;
    std::vector<llama_hybrid_coarse_candidate> global_top;
    std::vector<llama_hybrid_coarse_candidate> margin_pool;

    double best_coarse = std::numeric_limits<double>::infinity();
    size_t total_candidates      = 0;
    size_t coarse_scoreable       = 0;
    size_t reject_chunks          = 0;
    size_t reject_coarse_memory   = 0;
    size_t ratio_evals            = 0;

    for (const int chunk_tokens : chunk_token_candidates) {
        if (chunk_tokens <= 0 || chunk_tokens > score_tokens) {
            continue;
        }
        const auto chunk_layouts =
            llama_hybrid_tensor_chunk_layout_candidates(
                score_tokens, chunk_tokens);
        const bool tensor_chunk_valid =
            std::any_of(
                chunk_layouts.begin(), chunk_layouts.end(),
                [&](const std::vector<int> & chunks) {
                    return !chunks.empty() &&
                        *std::min_element(
                            chunks.begin(), chunks.end()) >=
                            profile.probe_chunk_min_tokens &&
                        (constraints.max_tensor_chunks <= 0 ||
                         chunks.size() <=
                            (size_t) constraints.max_tensor_chunks);
                });
        if (!tensor_chunk_valid) {
            ++reject_chunks;
        }

        std::vector<float> ratios;
        if (constraints.fixed_tensor_layers && *constraints.fixed_tensor_layers == 0) {
            ratios.push_back(0.50f);
        } else if (constraints.fixed_tensor_pc_ratio) {
            const float ratio = *constraints.fixed_tensor_pc_ratio;
            if (ratio <= 0.0f || ratio >= 1.0f) {
                continue;
            }
            ratios.push_back(
                allow_mixed_phone_ratio ?
                    ratio :
                    llama_hybrid_align_pc_ratio(profile, ratio));
        } else {
            ratios = llama_hybrid_plan_ratio_candidates(
                profile, chunk_tokens,
                allow_mixed_phone_ratio);
            if (ratios.empty()) {
                continue;
            }
        }
        ratio_evals += ratios.size();

        for (const int gpu_layers : gpu_candidates) {
            if (gpu_layers < 0 || gpu_layers > profile.n_layer) {
                continue;
            }
            const int remaining = profile.n_layer - gpu_layers;

            for (size_t ir = 0; ir < ratios.size(); ++ir) {
                const float ratio = ratios[ir];

                llama_hybrid_lp_model coarse_model;
                if (!llama_hybrid_coarse_lp_model(
                        profile, constraints, gpu_layers, chunk_tokens, ratio, coarse_model)) {
                    continue;
                }

                double gpu_lane_ms = 0.0;
                if (gpu_layers > 0) {
                    if (profile.gpu_full_layer_ms <= 0.0 || profile.probe_tokens <= 0) {
                        continue;
                    }
                    const double token_scale =
                        (double) score_tokens / (double) profile.probe_tokens;
                    gpu_lane_ms =
                        gpu_layers * profile.gpu_full_layer_ms * token_scale;

                    if (remaining > 0) {
                        const size_t bytes =
                            (size_t) profile.n_embd * (size_t) score_tokens * sizeof(float);
                        double transfer_ms = 0.0;
                        if (!llama_hybrid_transfer_cost(
                                profile.gpu_to_pc, bytes, transfer_ms)) {
                            continue;
                        }
                        gpu_lane_ms += transfer_ms;
                    }
                }

                double phone_boundary_ms = 0.0;
                {
                    const size_t bytes =
                        (size_t) profile.n_embd * (size_t) score_tokens * sizeof(float);
                    double enter_ms = 0.0;
                    double exit_ms  = 0.0;
                    if (!llama_hybrid_transfer_cost(
                            profile.pc_to_phone, bytes, enter_ms) ||
                        !llama_hybrid_transfer_cost(
                            profile.phone_to_pc, bytes, exit_ms)) {
                        phone_boundary_ms =
                            std::numeric_limits<double>::infinity();
                    } else {
                        phone_boundary_ms = enter_ms + exit_ms;
                    }
                }

                for (int cpu_layers = 0; cpu_layers <= remaining; ++cpu_layers) {
                    for (int tensor_layers = 0;
                         tensor_layers <= remaining - cpu_layers;
                         ++tensor_layers) {
                        const int phone_layers =
                            remaining - cpu_layers - tensor_layers;
                        const int pc_layers = gpu_layers + cpu_layers;

                        if (topology_fixed) {
                            if (constraints.fixed_tensor_layers &&
                                tensor_layers != *constraints.fixed_tensor_layers) {
                                continue;
                            }
                            if (constraints.fixed_phone_layers &&
                                phone_layers != *constraints.fixed_phone_layers) {
                                continue;
                            }
                            if (constraints.fixed_pc_layers &&
                                pc_layers != *constraints.fixed_pc_layers) {
                                continue;
                            }
                        }

                        if (tensor_layers > 0 && !tensor_chunk_valid) {
                            continue;
                        }

                        // Tensor-free layouts are independent of XT/R.  Keep one
                        // representative unless the user explicitly fixed them.
                        if (tensor_layers == 0) {
                            if (!constraints.fixed_tensor_chunk_tokens &&
                                chunk_tokens != chunk_token_candidates.front()) {
                                continue;
                            }
                            if (!constraints.fixed_tensor_pc_ratio && ir != 0) {
                                continue;
                            }
                        }

                        const int primary_modes =
                            tensor_layers > 0 ? 2 : 1;
                        for (int primary_mode = 0;
                             primary_mode < primary_modes;
                             ++primary_mode) {
                            const bool tensor_phone_primary =
                                tensor_layers > 0 && primary_mode == 1;
                            if (tensor_layers > 0 &&
                                ((!tensor_phone_primary &&
                                  !allow_tensor_pc_primary) ||
                                 (tensor_phone_primary &&
                                  !allow_tensor_phone_primary))) {
                                continue;
                            }

                            if (tensor_layers > 0 &&
                                !tensor_phone_primary) {
                                const float physical_ratio =
                                    llama_hybrid_align_pc_ratio(
                                        profile, ratio);
                                if (std::fabs(
                                        physical_ratio - ratio) >
                                    1e-4f) {
                                    continue;
                                }
                            }

                            ++total_candidates;
                            llama_hybrid_plan plan;
                            plan.tensor_layers          = tensor_layers;
                            plan.phone_layers           = phone_layers;
                            plan.pc_layers              = pc_layers;
                            plan.tensor_phone_primary   = tensor_phone_primary;
                            plan.tensor_pc_ratio        =
                                tensor_layers > 0 ? ratio : 0.50f;
                            plan.tensor_pc_ratio_low    =
                                plan.tensor_pc_ratio;
                            plan.tensor_pc_ratio_high   =
                                plan.tensor_pc_ratio;
                            plan.tensor_pc_ratio_high_layers = 0;
                            if (tensor_layers > 0 &&
                                tensor_phone_primary &&
                                allow_mixed_phone_ratio) {
                                llama_hybrid_mixed_ratio_layout mixed_layout;
                                if (!llama_hybrid_mixed_ratio_layout_for_profile(
                                        profile, ratio, tensor_layers,
                                        mixed_layout)) {
                                    continue;
                                }
                                plan.tensor_pc_ratio_low =
                                    mixed_layout.low_ratio;
                                plan.tensor_pc_ratio_high =
                                    mixed_layout.high_ratio;
                                plan.tensor_pc_ratio_high_layers =
                                    mixed_layout.high_layers;
                            }
                            plan.gpu_pc_layers          = gpu_layers;
                            plan.tensor_chunk_tokens    = chunk_tokens;

                            if (!llama_hybrid_coarse_memory_possible(
                                    profile, constraints, plan)) {
                                ++reject_coarse_memory;
                                continue;
                            }

                            double coarse_ms = 0.0;
                            if (!llama_hybrid_coarse_plan_score(
                                    coarse_model, plan, gpu_lane_ms,
                                    phone_boundary_ms, coarse_ms)) {
                                continue;
                            }
                            ++coarse_scoreable;
                            best_coarse = std::min(best_coarse, coarse_ms);

                            llama_hybrid_coarse_candidate candidate;
                            candidate.plan      = plan;
                            candidate.coarse_ms = coarse_ms;
                            candidate.family    =
                                llama_hybrid_topology_family(plan);

                            llama_hybrid_coarse_insert_top(
                                family_top[(size_t) candidate.family], candidate,
                                LLAMA_HYBRID_COARSE_FAMILY_TOP_K);
                            for (size_t ia = 0;
                                 ia < LLAMA_HYBRID_LOW_TENSOR_ANCHORS.size();
                                 ++ia) {
                                if (plan.tensor_layers ==
                                    LLAMA_HYBRID_LOW_TENSOR_ANCHORS[ia]) {
                                    llama_hybrid_coarse_insert_top(
                                        low_tensor_top[ia], candidate,
                                        LLAMA_HYBRID_COARSE_FAMILY_TOP_K);
                                    break;
                                }
                            }
                            if (plan.tensor_layers > 0) {
                                const size_t depth_bucket =
                                    std::min<size_t>(
                                        LLAMA_HYBRID_TENSOR_DEPTH_BUCKETS - 1,
                                        (size_t) (plan.tensor_layers - 1) *
                                            LLAMA_HYBRID_TENSOR_DEPTH_BUCKETS /
                                            (size_t) profile.n_layer);
                                llama_hybrid_coarse_insert_top(
                                    tensor_depth_top[depth_bucket], candidate,
                                    LLAMA_HYBRID_COARSE_FAMILY_TOP_K);
                            }
                            llama_hybrid_coarse_insert_top(
                                global_top, candidate,
                                LLAMA_HYBRID_COARSE_GLOBAL_TOP_K);
                            llama_hybrid_coarse_insert_top(
                                margin_pool, candidate,
                                LLAMA_HYBRID_COARSE_MARGIN_POOL);
                        }
                    }
                }
            }
        }
    }

    const auto same_base_candidate = [](const llama_hybrid_plan & a, const llama_hybrid_plan & b) {
        return a.tensor_layers == b.tensor_layers &&
               a.tensor_phone_primary == b.tensor_phone_primary &&
               a.phone_layers == b.phone_layers &&
               a.pc_layers == b.pc_layers &&
               a.gpu_pc_layers == b.gpu_pc_layers &&
               a.tensor_chunk_tokens == b.tensor_chunk_tokens &&
               std::fabs(a.tensor_pc_ratio - b.tensor_pc_ratio) < 1e-6f;
    };

    const auto keep_unique = [&](const llama_hybrid_coarse_candidate & candidate) {
        const bool duplicate = std::any_of(result.begin(), result.end(), [&](const llama_hybrid_plan & plan) {
            return same_base_candidate(plan, candidate.plan);
        });
        if (!duplicate) {
            result.push_back(candidate.plan);
        }
    };

    for (const auto & bucket : family_top) {
        for (const auto & candidate : bucket) {
            keep_unique(candidate);
        }
    }
    for (const auto & bucket : low_tensor_top) {
        for (const auto & candidate : bucket) {
            keep_unique(candidate);
        }
    }
    for (const auto & bucket : tensor_depth_top) {
        for (const auto & candidate : bucket) {
            keep_unique(candidate);
        }
    }
    for (const auto & candidate : global_top) {
        keep_unique(candidate);
    }
    if (std::isfinite(best_coarse)) {
        const double margin_limit = best_coarse * LLAMA_HYBRID_COARSE_MARGIN;
        for (const auto & candidate : margin_pool) {
            if (candidate.coarse_ms <= margin_limit) {
                keep_unique(candidate);
            }
        }
    }

    LLAMA_LOG_ERROR(
        "[HYBRID_PLAN_ENUM] ctx=%d ubatch=%d reference_tokens=%d max_tensor_chunks=%d pc_budget=%zu "
        "phone_budget=%zu gpu_budget=%zu gpu_runtime_reserve=%zu total=%zu coarse_scoreable=%zu kept=%zu "
        "reject_chunks=%zu reject_coarse_memory=%zu ratio_evals=%zu best_coarse_ms=%.3f "
        "family_top_k=%zu low_tensor_anchors=1,2,4,8 tensor_depth_buckets=%zu "
        "global_top_k=%zu margin_pool=%zu margin=%.2f tensor_primary=%s\n",
        constraints.target_ctx > 0 ? constraints.target_ctx : profile.n_ctx_train,
        constraints.target_ubatch_tokens > 0 ? constraints.target_ubatch_tokens : profile.probe_tokens,
        profile.reference_tokens > 0 ? profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS,
        constraints.max_tensor_chunks, pc_budget, phone_budget, gpu_budget, constraints.gpu_runtime_reserve_bytes,
        total_candidates, coarse_scoreable, result.size(), reject_chunks,
        reject_coarse_memory, ratio_evals,
        std::isfinite(best_coarse) ? best_coarse : 0.0,
        LLAMA_HYBRID_COARSE_FAMILY_TOP_K, LLAMA_HYBRID_TENSOR_DEPTH_BUCKETS,
        LLAMA_HYBRID_COARSE_GLOBAL_TOP_K,
        LLAMA_HYBRID_COARSE_MARGIN_POOL, LLAMA_HYBRID_COARSE_MARGIN,
        allow_tensor_pc_primary && allow_tensor_phone_primary ? "both" :
            (allow_tensor_phone_primary ? "phone" : "pc"));

    return result;
}

static std::vector<int> llama_hybrid_plan_chunk_candidates(
        const llama_hybrid_profile & profile,
        int                          total_tokens,
        const std::optional<int> &   fixed) {
    std::vector<int> candidates;
    if (fixed) {
        candidates.push_back(*fixed);
    } else {
        candidates.assign(LLAMA_HYBRID_REGION_CHUNK_CANDIDATES.begin(),
                          LLAMA_HYBRID_REGION_CHUNK_CANDIDATES.end());
    }

    candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](int chunk_tokens) {
        if (chunk_tokens <= 0 || chunk_tokens > total_tokens) {
            return true;
        }
        const std::vector<int> chunks = llama_hybrid_split_by_chunk_size(total_tokens, chunk_tokens);
        return chunks.empty() ||
               *std::min_element(chunks.begin(), chunks.end()) < profile.probe_chunk_min_tokens;
    }), candidates.end());
    return candidates;
}

static bool llama_hybrid_layer_region_cost(
        const llama_hybrid_profile &                            profile,
        const std::vector<llama_hybrid_layer_compute_point> & layer_points,
        const std::vector<llama_hybrid_attn_compute_point> &  attn_points,
        int                                                    layers,
        int                                                    total_tokens,
        int                                                    chunk_tokens,
        int                                                    kv_tokens,
        bool                                                   use_compute_est,
        double &                                               result_ms) {
    result_ms = 0.0;
    if (layers == 0) {
        return true;
    }

    const std::vector<int> chunks = llama_hybrid_split_by_chunk_size(total_tokens, chunk_tokens);
    if (chunks.empty()) {
        return false;
    }

    for (const int tokens : chunks) {
        double layer_block_total = 0.0;
        double attn_base         = 0.0;
        double attn_kv           = 0.0;
        if (!llama_hybrid_layer_block_total_cost(
                layer_points, tokens, layers, use_compute_est,
                layer_block_total) ||
            !llama_hybrid_attn_cost(
                attn_points, tokens, tokens, attn_base) ||
            !llama_hybrid_attn_cost(
                attn_points, tokens, kv_tokens, attn_kv)) {
            return false;
        }
        result_ms += std::max(
            0.0,
            layer_block_total +
            layers * (attn_kv - attn_base));
    }
    return std::isfinite(result_ms);
}

bool llama_hybrid_runtime_predict_cpu_compute(
        int tokens, llama_hybrid_cpu_compute_prediction & prediction) {
    prediction = {};
    if (tokens <= 0) {
        return false;
    }

    llama_hybrid_plan plan;
    llama_hybrid_profile profile;
    llama_hybrid_constraints constraints;
    {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        if (!g_llama_hybrid_runtime_plan.has_value() ||
            !g_llama_hybrid_runtime_profile.has_value() ||
            !g_llama_hybrid_runtime_constraints.has_value()) {
            return false;
        }
        plan        = *g_llama_hybrid_runtime_plan;
        profile     = *g_llama_hybrid_runtime_profile;
        constraints = *g_llama_hybrid_runtime_constraints;
    }

    const int cpu_layers = plan.pc_layers - plan.gpu_pc_layers;
    if (cpu_layers <= 0 || plan.cpu_chunk_tokens <= 0 ||
        profile.cpu_layer_blocks.empty()) {
        return false;
    }

    int kv_tokens = constraints.score_kv_tokens;
    if (kv_tokens <= 0) {
        kv_tokens = constraints.target_ctx > 0 ?
            constraints.target_ctx : profile.n_ctx_train;
    }
    kv_tokens = std::max(kv_tokens, tokens);
    if (profile.n_ctx_train > 0) {
        kv_tokens = std::min(kv_tokens, profile.n_ctx_train);
    }

    double total_ms = 0.0;
    if (!llama_hybrid_layer_region_cost(
            profile, profile.cpu_layer_blocks, profile.cpu_attn,
            cpu_layers, tokens, plan.cpu_chunk_tokens, kv_tokens,
            false, total_ms)) {
        return false;
    }

    int profile_min_tokens = std::numeric_limits<int>::max();
    int profile_max_tokens = 0;
    int profile_min_layers = std::numeric_limits<int>::max();
    int profile_max_layers = 0;
    std::set<int> profile_tokens;
    std::set<int> profile_layers;
    for (const auto & point : profile.cpu_layer_blocks) {
        if (point.layers <= 0 || point.tokens <= 0) {
            continue;
        }
        profile_tokens.insert(point.tokens);
        profile_layers.insert(point.layers);
        profile_min_tokens = std::min(profile_min_tokens, point.tokens);
        profile_max_tokens = std::max(profile_max_tokens, point.tokens);
        profile_min_layers = std::min(profile_min_layers, point.layers);
        profile_max_layers = std::max(profile_max_layers, point.layers);
    }
    if (profile_tokens.empty() || profile_layers.empty()) {
        return false;
    }

    const auto chunks =
        llama_hybrid_split_by_chunk_size(tokens, plan.cpu_chunk_tokens);
    if (chunks.empty()) {
        return false;
    }

    int exact_chunks = 0;
    int interpolated_chunks = 0;
    int extrapolated_chunks = 0;
    for (const int chunk_tokens : chunks) {
        if (profile_tokens.count(chunk_tokens) != 0) {
            ++exact_chunks;
        } else if (chunk_tokens < profile_min_tokens ||
                   chunk_tokens > profile_max_tokens) {
            ++extrapolated_chunks;
        } else {
            ++interpolated_chunks;
        }
    }

    prediction.tokens                      = tokens;
    prediction.kv_tokens                   = kv_tokens;
    prediction.cpu_layers                  = cpu_layers;
    prediction.cpu_chunk_tokens            = plan.cpu_chunk_tokens;
    prediction.profile_min_tokens           = profile_min_tokens;
    prediction.profile_max_tokens           = profile_max_tokens;
    prediction.profile_exact_chunks         = exact_chunks;
    prediction.profile_interpolated_chunks  = interpolated_chunks;
    prediction.profile_extrapolated_chunks  = extrapolated_chunks;
    prediction.profile_min_layers           = profile_min_layers;
    prediction.profile_max_layers           = profile_max_layers;
    prediction.profile_layer_exact          =
        profile_layers.count(cpu_layers) != 0;
    prediction.profile_layer_saturated      =
        cpu_layers > profile_max_layers;
    prediction.total_ms                     = total_ms;
    prediction.per_layer_ms                 =
        cpu_layers > 0 ? total_ms / cpu_layers : 0.0;

    return std::isfinite(prediction.total_ms) &&
           std::isfinite(prediction.per_layer_ms);
}

enum class llama_hybrid_sim_stage_kind {
    GPU,
    CPU,
    TENSOR,
    PHONE,
};

struct llama_hybrid_sim_stage {
    llama_hybrid_sim_stage_kind kind;
    int                         layers;
    int                         macro_tokens;
};

struct llama_hybrid_sim_job {
    int    id          = -1;
    int    tokens      = 0;
    size_t stage_index = 1;
    size_t bytes       = 0;
};

struct llama_hybrid_sim_result {
    double makespan_ms   = 0.0;
    double gpu_busy_ms   = 0.0;
    double downstream_ms = 0.0;
    double gpu_wait_ms   = 0.0;

    size_t tensor_peak_bytes = 0;
    size_t phone_peak_bytes  = 0;

    std::string schedule;
};

static std::vector<llama_hybrid_sim_stage> llama_hybrid_sim_stages(const llama_hybrid_plan & plan) {
    std::vector<llama_hybrid_sim_stage> stages;
    const int cpu_layers = plan.pc_layers - plan.gpu_pc_layers;

    if (plan.gpu_pc_layers <= 0 || plan.tensor_layers <= 0) {
        return stages;
    }

    int upstream_macro = plan.gpu_chunk_tokens;
    stages.push_back({ llama_hybrid_sim_stage_kind::GPU, plan.gpu_pc_layers, upstream_macro });
    if (cpu_layers > 0) {
        upstream_macro = plan.cpu_chunk_tokens;
        stages.push_back({ llama_hybrid_sim_stage_kind::CPU, cpu_layers, upstream_macro });
    }
    stages.push_back({ llama_hybrid_sim_stage_kind::TENSOR, plan.tensor_layers, upstream_macro });
    if (plan.phone_layers > 0) {
        stages.push_back({ llama_hybrid_sim_stage_kind::PHONE, plan.phone_layers, plan.phone_chunk_tokens });
    }
    return stages;
}

static bool llama_hybrid_sim_stage_cost(
        const llama_hybrid_profile &                profile,
        const llama_hybrid_plan &                   plan,
        const std::vector<llama_hybrid_sim_stage> & stages,
        size_t                                      stage_index,
        int                                         job_tokens,
        int                                         kv_tokens,
        int                                         max_tensor_chunks,
        double &                                    result_ms) {
    if (stage_index >= stages.size() || job_tokens <= 0) {
        return false;
    }

    const auto & stage = stages[stage_index];
    std::vector<llama_hybrid_boundary_block> blocks;
    if (stage_index == 0) {
        llama_hybrid_boundary_block block;
        block.output = { 0, job_tokens };
        blocks.push_back(std::move(block));
    } else {
        blocks = llama_hybrid_plan_boundary(
            job_tokens, stages[stage_index - 1].macro_tokens, stage.macro_tokens);
        if (blocks.empty() || std::any_of(
                blocks.begin(), blocks.end(), [](const llama_hybrid_boundary_block & block) {
                    return block.action == llama_hybrid_boundary_action::ACCUMULATE;
                })) {
            return false;
        }
    }

    result_ms = 0.0;
    for (const auto & block : blocks) {
        const int tokens = block.output.n_tokens;
        double block_ms = 0.0;

        switch (stage.kind) {
            case llama_hybrid_sim_stage_kind::GPU:
                {
                    if (!llama_hybrid_layer_region_cost(
                            profile, profile.gpu_layer_blocks, profile.gpu_attn, stage.layers,
                            tokens, tokens, kv_tokens, false, block_ms)) {
                        return false;
                    }
                    const size_t bytes = (size_t) profile.n_embd * tokens * sizeof(float);
                    double transfer_ms = 0.0;
                    if (!llama_hybrid_transfer_cost(profile.gpu_to_pc, bytes, transfer_ms)) {
                        return false;
                    }
                    block_ms += transfer_ms;
                }
                break;
            case llama_hybrid_sim_stage_kind::CPU:
                if (!llama_hybrid_layer_region_cost(
                        profile, profile.cpu_layer_blocks, profile.cpu_attn, stage.layers,
                        tokens, tokens, kv_tokens, false, block_ms)) {
                    return false;
                }
                break;
            case llama_hybrid_sim_stage_kind::TENSOR:
                {
                    double tensor_ffn_ms = 0.0;
                    double cpu_layer_base = 0.0;
                    double cpu_attn_base = 0.0;
                    double cpu_attn_kv = 0.0;
                    if (!llama_hybrid_tensor_ffn_cost(
                            profile, plan.tensor_pc_ratio, tokens,
                            plan.tensor_chunk_tokens, tensor_ffn_ms,
                            nullptr, max_tensor_chunks) ||
                        !llama_hybrid_layer_block_cost(
                            profile.cpu_layer_blocks, tokens, false, cpu_layer_base) ||
                        !llama_hybrid_attn_cost(profile.cpu_attn, tokens, tokens, cpu_attn_base) ||
                        !llama_hybrid_attn_cost(profile.cpu_attn, tokens, kv_tokens, cpu_attn_kv)) {
                        return false;
                    }
                    block_ms = stage.layers * (
                        cpu_attn_kv + llama_hybrid_tensor_misc_cost(
                            profile, tokens, cpu_layer_base, cpu_attn_base) + tensor_ffn_ms);
                    block_ms *= llama_hybrid_tensor_depth_factor(stage.layers);
                }
                break;
            case llama_hybrid_sim_stage_kind::PHONE:
                {
                    if (!llama_hybrid_layer_region_cost(
                            profile, profile.phone_layer_blocks, profile.phone_attn, stage.layers,
                            tokens, tokens, kv_tokens, true, block_ms)) {
                        return false;
                    }
                    const size_t bytes = (size_t) profile.n_embd * tokens * sizeof(float);
                    double enter_ms = 0.0;
                    double exit_ms = 0.0;
                    if (!llama_hybrid_transfer_cost(profile.pc_to_phone, bytes, enter_ms) ||
                        !llama_hybrid_transfer_cost(profile.phone_to_pc, bytes, exit_ms)) {
                        return false;
                    }
                    block_ms += enter_ms + exit_ms;
                }
                break;
        }

        result_ms += block_ms;
    }
    return std::isfinite(result_ms);
}

static size_t llama_hybrid_sim_queue_limit(const char * name) {
    size_t result = 16ull * 1024 * 1024;
    if (const char * env = std::getenv(name)) {
        const long long mb = std::atoll(env);
        if (mb > 0) {
            result = (size_t) mb * 1024ull * 1024ull;
        }
    }
    return result;
}

static bool llama_hybrid_simulate_prefill(
        const llama_hybrid_profile &     profile,
        const llama_hybrid_constraints & constraints,
        const llama_hybrid_plan &        plan,
        int                              tokens,
        bool                             capture_schedule,
        llama_hybrid_sim_result &        result) {
    const auto stages = llama_hybrid_sim_stages(plan);
    if (stages.size() < 2 || stages.front().kind != llama_hybrid_sim_stage_kind::GPU ||
        (stages.back().kind != llama_hybrid_sim_stage_kind::TENSOR &&
         stages.back().kind != llama_hybrid_sim_stage_kind::PHONE) ||
        tokens <= 0 || profile.n_embd <= 0) {
        return false;
    }

    int kv_tokens = constraints.score_kv_tokens;
    if (kv_tokens <= 0) {
        kv_tokens = constraints.target_ctx > 0 ? constraints.target_ctx : profile.n_ctx_train;
    }
    kv_tokens = std::max(kv_tokens, tokens);
    if (profile.n_ctx_train > 0) {
        kv_tokens = std::min(kv_tokens, profile.n_ctx_train);
    }

    const auto macro_jobs = llama_hybrid_split_by_chunk_size(tokens, plan.gpu_chunk_tokens);
    if (macro_jobs.empty()) {
        return false;
    }

    const size_t tensor_limit = llama_hybrid_sim_queue_limit("LLAMA_HYBRID_TENSOR_QUEUE_MB");
    const size_t phone_limit = llama_hybrid_sim_queue_limit("LLAMA_HYBRID_PHONE_QUEUE_MB");
    size_t cpu_ready_max = 2;
    if (const char * env = std::getenv("LLAMA_HYBRID_CPU_READY_MAX")) {
        const long long value = std::atoll(env);
        if (value > 0) {
            cpu_ready_max = (size_t) value;
        }
    }

    double host_ms = 0.0;
    double gpu_finish_ms = 0.0;
    bool gpu_pending = false;
    llama_hybrid_sim_job gpu_job;
    std::deque<llama_hybrid_sim_job> cpu_q;
    std::deque<llama_hybrid_sim_job> tensor_q;
    std::deque<llama_hybrid_sim_job> phone_q;
    size_t tensor_bytes = 0;
    size_t phone_bytes = 0;
    result = {};

    const auto append_event = [&](char kind, int id) {
        if (!capture_schedule) {
            return;
        }
        if (!result.schedule.empty()) {
            result.schedule += ',';
        }
        result.schedule += kind;
        result.schedule += std::to_string(id);
    };

    const auto enqueue_ready = [&](llama_hybrid_sim_job && job) {
        if (job.stage_index >= stages.size()) {
            return false;
        }
        switch (stages[job.stage_index].kind) {
            case llama_hybrid_sim_stage_kind::CPU:
                cpu_q.push_back(std::move(job));
                break;
            case llama_hybrid_sim_stage_kind::TENSOR:
                tensor_bytes += job.bytes;
                result.tensor_peak_bytes = std::max(result.tensor_peak_bytes, tensor_bytes);
                tensor_q.push_back(std::move(job));
                break;
            case llama_hybrid_sim_stage_kind::PHONE:
                phone_bytes += job.bytes;
                result.phone_peak_bytes = std::max(result.phone_peak_bytes, phone_bytes);
                phone_q.push_back(std::move(job));
                break;
            case llama_hybrid_sim_stage_kind::GPU:
                return false;
        }
        return true;
    };

    const auto has_ready = [&]() {
        return !cpu_q.empty() || !tensor_q.empty() || !phone_q.empty();
    };

    const auto run_stage = [&](llama_hybrid_sim_job job, llama_hybrid_sim_stage_kind kind) {
        double stage_ms = 0.0;
        if (!llama_hybrid_sim_stage_cost(
                profile, plan, stages, job.stage_index,
                job.tokens, kv_tokens,
                constraints.max_tensor_chunks, stage_ms)) {
            return false;
        }
        host_ms += stage_ms;
        result.downstream_ms += stage_ms;
        append_event(kind == llama_hybrid_sim_stage_kind::CPU ? 'C' :
                     kind == llama_hybrid_sim_stage_kind::TENSOR ? 'T' : 'P', job.id);
        job.stage_index++;
        return job.stage_index == stages.size() || enqueue_ready(std::move(job));
    };

    const auto run_ready_one = [&]() {
        if (!has_ready()) {
            return true;
        }

        if (phone_bytes >= phone_limit && !phone_q.empty()) {
            auto job = std::move(phone_q.front());
            phone_q.pop_front();
            phone_bytes -= job.bytes;
            return run_stage(std::move(job), llama_hybrid_sim_stage_kind::PHONE);
        }
        if (tensor_bytes >= tensor_limit && !tensor_q.empty()) {
            auto job = std::move(tensor_q.front());
            tensor_q.pop_front();
            tensor_bytes -= job.bytes;
            return run_stage(std::move(job), llama_hybrid_sim_stage_kind::TENSOR);
        }
        if (!cpu_q.empty()) {
            auto job = std::move(cpu_q.front());
            cpu_q.pop_front();
            return run_stage(std::move(job), llama_hybrid_sim_stage_kind::CPU);
        }
        if (!tensor_q.empty()) {
            auto job = std::move(tensor_q.front());
            tensor_q.pop_front();
            tensor_bytes -= job.bytes;
            return run_stage(std::move(job), llama_hybrid_sim_stage_kind::TENSOR);
        }

        auto job = std::move(phone_q.front());
        phone_q.pop_front();
        phone_bytes -= job.bytes;
        return run_stage(std::move(job), llama_hybrid_sim_stage_kind::PHONE);
    };

    const auto harvest_gpu = [&]() {
        if (!gpu_pending) {
            return false;
        }
        result.gpu_wait_ms += std::max(0.0, gpu_finish_ms - host_ms);
        host_ms = std::max(host_ms, gpu_finish_ms);
        gpu_pending = false;
        return enqueue_ready(std::move(gpu_job));
    };

    for (size_t i = 0; i < macro_jobs.size(); ++i) {
        if (gpu_pending) {
            while (cpu_q.size() >= cpu_ready_max) {
                if (!run_ready_one()) {
                    return false;
                }
            }
            if (!harvest_gpu()) {
                return false;
            }
        }

        const int job_tokens = macro_jobs[i];
        double gpu_ms = 0.0;
        if (!llama_hybrid_sim_stage_cost(
                profile, plan, stages, 0, job_tokens, kv_tokens,
                constraints.max_tensor_chunks, gpu_ms)) {
            return false;
        }
        gpu_job = {
            (int) i,
            job_tokens,
            1,
            (size_t) profile.n_embd * (size_t) job_tokens * sizeof(float),
        };
        gpu_finish_ms = std::max(host_ms, gpu_finish_ms) + gpu_ms;
        result.gpu_busy_ms += gpu_ms;
        gpu_pending = true;
        append_event('G', (int) i);

        if (has_ready() && !run_ready_one()) {
            return false;
        }

        if (i + 1 == macro_jobs.size()) {
            if (!harvest_gpu()) {
                return false;
            }
            while (has_ready()) {
                if (!run_ready_one()) {
                    return false;
                }
            }
        }
    }

    result.makespan_ms = host_ms;
    return std::isfinite(result.makespan_ms);
}

bool llama_hybrid_score_plan(const llama_hybrid_profile &     profile,
                             const llama_hybrid_constraints & constraints,
                             llama_hybrid_plan &              plan) {
    if (plan.tensor_layers < 0 || plan.phone_layers < 0 || plan.pc_layers < 0 ||
        plan.tensor_layers + plan.phone_layers + plan.pc_layers != profile.n_layer || plan.gpu_pc_layers < 0 ||
        plan.gpu_pc_layers > plan.pc_layers) {
        return false;
    }

    const int reference_tokens =
        profile.reference_tokens > 0 ? profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS;
    const int work_tokens =
        constraints.target_ubatch_tokens > 0 ? constraints.target_ubatch_tokens : reference_tokens;
    const bool debug_search = std::getenv("LLAMA_HYBRID_PLAN_DEBUG") != nullptr;
    if (work_tokens <= 0) {
        return false;
    }

    int kv_tokens = constraints.score_kv_tokens;
    if (kv_tokens <= 0) {
        kv_tokens = constraints.target_ctx > 0 ? constraints.target_ctx : profile.n_ctx_train;
    }
    kv_tokens = std::max(kv_tokens, work_tokens);
    if (profile.n_ctx_train > 0) {
        kv_tokens = std::min(kv_tokens, profile.n_ctx_train);
    }

    const int cpu_layers = plan.pc_layers - plan.gpu_pc_layers;

    struct llama_hybrid_stage_choice {
        int    chunk_tokens = 4;
        double compute_ms   = 0.0;
        double handoff_ms   = 0.0;
    };

    std::vector<llama_hybrid_stage_choice> cpu_choices;
    if (cpu_layers > 0) {
        const auto chunks = llama_hybrid_plan_chunk_candidates(
            profile, work_tokens, constraints.fixed_cpu_chunk_tokens);
        for (const int chunk_tokens : chunks) {
            double cost = 0.0;
            if (!llama_hybrid_layer_region_cost(
                    profile, profile.cpu_layer_blocks, profile.cpu_attn, cpu_layers,
                    work_tokens, chunk_tokens, kv_tokens, false, cost)) {
                continue;
            }
            cpu_choices.push_back({ chunk_tokens, cost, 0.0 });
        }
        if (cpu_choices.empty()) {
            return false;
        }
    } else {
        cpu_choices.push_back({ plan.cpu_chunk_tokens, 0.0, 0.0 });
    }

    std::vector<llama_hybrid_stage_choice> phone_choices;
    if (plan.phone_layers > 0) {
        const auto chunks = llama_hybrid_plan_chunk_candidates(
            profile, work_tokens, constraints.fixed_phone_chunk_tokens);
        for (const int chunk_tokens : chunks) {
            double compute_ms = 0.0;
            if (!llama_hybrid_layer_region_cost(
                    profile, profile.phone_layer_blocks, profile.phone_attn,
                    plan.phone_layers, work_tokens, chunk_tokens, kv_tokens, true, compute_ms)) {
                continue;
            }

            double handoff_ms = 0.0;
            const auto parts = llama_hybrid_split_by_chunk_size(work_tokens, chunk_tokens);
            bool ok = true;
            for (const int tokens : parts) {
                const size_t bytes = (size_t) profile.n_embd * (size_t) tokens * sizeof(float);
                double enter_ms = 0.0;
                double exit_ms  = 0.0;
                if (!llama_hybrid_transfer_cost(profile.pc_to_phone, bytes, enter_ms) ||
                    !llama_hybrid_transfer_cost(profile.phone_to_pc, bytes, exit_ms)) {
                    ok = false;
                    break;
                }
                handoff_ms += enter_ms + exit_ms;
            }
            if (ok) {
                phone_choices.push_back({ chunk_tokens, compute_ms, handoff_ms });
            }
        }
        if (phone_choices.empty()) {
            return false;
        }
    } else {
        phone_choices.push_back({ plan.phone_chunk_tokens, 0.0, 0.0 });
    }

    std::vector<llama_hybrid_stage_choice> gpu_choices;
    if (plan.gpu_pc_layers > 0) {
        const auto chunks = llama_hybrid_plan_chunk_candidates(
            profile, work_tokens, constraints.fixed_gpu_chunk_tokens);
        for (const int chunk_tokens : chunks) {
            double compute_ms = 0.0;
            if (!llama_hybrid_layer_region_cost(
                    profile, profile.gpu_layer_blocks, profile.gpu_attn,
                    plan.gpu_pc_layers, work_tokens, chunk_tokens, kv_tokens, false, compute_ms)) {
                continue;
            }

            double transfer_ms = 0.0;
            const auto parts = llama_hybrid_split_by_chunk_size(work_tokens, chunk_tokens);
            bool ok = true;
            for (const int tokens : parts) {
                const size_t bytes = (size_t) profile.n_embd * (size_t) tokens * sizeof(float);
                double chunk_transfer_ms = 0.0;
                if (!llama_hybrid_transfer_cost(profile.gpu_to_pc, bytes, chunk_transfer_ms)) {
                    ok = false;
                    break;
                }
                transfer_ms += chunk_transfer_ms;
            }
            if (ok) {
                gpu_choices.push_back({ chunk_tokens, compute_ms + transfer_ms, 0.0 });
            }
        }
        if (gpu_choices.empty()) {
            return false;
        }
    } else {
        gpu_choices.push_back({ plan.gpu_chunk_tokens, 0.0, 0.0 });
    }

    const auto score_tensor = [&](llama_hybrid_plan & candidate) {
        candidate.predicted_tensor_ms = 0.0;
        if (candidate.tensor_layers <= 0) {
            return true;
        }

        // The legacy PC-primary Tensor path may be sliced by an upstream
        // GPU/CPU stage macro. Phone-primary Tensor deliberately runs as one
        // full Meta graph in V1 so its Phone-owned Attention/residual state is
        // preserved across layers without applying the PC-primary stage queue
        // assumptions.
        int macro_chunk_tokens = work_tokens;
        if (!candidate.tensor_phone_primary) {
            if (cpu_layers > 0) {
                macro_chunk_tokens = candidate.cpu_chunk_tokens;
            } else if (candidate.gpu_pc_layers > 0) {
                macro_chunk_tokens = candidate.gpu_chunk_tokens;
            }
        }

        const auto macro_chunks =
            llama_hybrid_split_by_chunk_size(
                work_tokens, macro_chunk_tokens);
        if (macro_chunks.empty()) {
            return false;
        }

        double tensor_total_ms = 0.0;
        double tensor_layer_ms = 0.0;
        for (const int macro_tokens : macro_chunks) {
            if (candidate.tensor_phone_primary) {
                double tensor_ffn_total_ms = 0.0;
                double phone_layer_base = 0.0;
                double phone_attn_base  = 0.0;
                double phone_attn_kv    = 0.0;
                if (!llama_hybrid_tensor_phone_mixed_ffn_total_cost(
                        profile, candidate.tensor_pc_ratio,
                        candidate.tensor_layers, macro_tokens,
                        candidate.tensor_chunk_tokens,
                        tensor_ffn_total_ms,
                        constraints.max_tensor_chunks) ||
                    !llama_hybrid_layer_block_cost(
                        profile.phone_layer_blocks, macro_tokens, true,
                        phone_layer_base) ||
                    !llama_hybrid_attn_cost(
                        profile.phone_attn, macro_tokens, macro_tokens,
                        phone_attn_base) ||
                    !llama_hybrid_attn_cost(
                        profile.phone_attn, macro_tokens, kv_tokens,
                        phone_attn_kv)) {
                    return false;
                }

                const double common_layer_ms =
                    phone_attn_kv +
                    llama_hybrid_tensor_phone_misc_cost(
                        profile, macro_tokens,
                        phone_layer_base, phone_attn_base);
                tensor_total_ms +=
                    candidate.tensor_layers * common_layer_ms +
                    tensor_ffn_total_ms;
            } else {
                double tensor_ffn_ms = 0.0;
                double cpu_layer_base = 0.0;
                double cpu_attn_base  = 0.0;
                double cpu_attn_kv    = 0.0;
                if (!llama_hybrid_tensor_ffn_cost(
                        profile, candidate.tensor_pc_ratio, macro_tokens,
                        candidate.tensor_chunk_tokens, tensor_ffn_ms,
                        nullptr, constraints.max_tensor_chunks) ||
                    !llama_hybrid_layer_block_cost(
                        profile.cpu_layer_blocks, macro_tokens, false,
                        cpu_layer_base) ||
                    !llama_hybrid_attn_cost(
                        profile.cpu_attn, macro_tokens, macro_tokens,
                        cpu_attn_base) ||
                    !llama_hybrid_attn_cost(
                        profile.cpu_attn, macro_tokens, kv_tokens,
                        cpu_attn_kv)) {
                    return false;
                }

                tensor_layer_ms +=
                    cpu_attn_kv +
                    llama_hybrid_tensor_misc_cost(
                        profile, macro_tokens,
                        cpu_layer_base, cpu_attn_base) +
                    tensor_ffn_ms;
            }
        }

        candidate.predicted_tensor_ms =
            candidate.tensor_phone_primary ?
                tensor_total_ms :
                candidate.tensor_layers * tensor_layer_ms;
        return true;
    };

    const auto finalize_score = [&](llama_hybrid_plan & candidate) {
        candidate.predicted_ms =
            candidate.predicted_tensor_ms +
            candidate.predicted_phone_ms +
            candidate.predicted_pc_cpu_ms +
            candidate.predicted_pc_gpu_ms +
            candidate.predicted_handoff_ms;

        candidate.predicted_gpu_busy_ms = 0.0;
        candidate.predicted_downstream_ms = 0.0;
        candidate.predicted_gpu_wait_ms = 0.0;
        candidate.predicted_tensor_peak_bytes = 0;
        candidate.predicted_phone_peak_bytes = 0;

        if (!candidate.tensor_phone_primary &&
            !llama_hybrid_sim_stages(candidate).empty()) {
            llama_hybrid_sim_result sim;
            if (!llama_hybrid_simulate_prefill(
                    profile, constraints, candidate, work_tokens, false, sim)) {
                return false;
            }
            candidate.predicted_ms = sim.makespan_ms;
            candidate.predicted_gpu_busy_ms = sim.gpu_busy_ms;
            candidate.predicted_downstream_ms = sim.downstream_ms;
            candidate.predicted_gpu_wait_ms = sim.gpu_wait_ms;
            candidate.predicted_tensor_peak_bytes = sim.tensor_peak_bytes;
            candidate.predicted_phone_peak_bytes = sim.phone_peak_bytes;
        }
        return std::isfinite(candidate.predicted_ms);
    };

    const size_t pc_budget = llama_hybrid_effective_budget(
        constraints.pc_memory_budget, profile.pc_free_mem, LLAMA_HYBRID_PC_MEMORY_FRACTION);
    const size_t phone_budget = llama_hybrid_effective_budget(
        constraints.phone_memory_budget, profile.phone_free_mem, llama_hybrid_phone_memory_fraction());
    const size_t gpu_budget = llama_hybrid_effective_budget(
        constraints.gpu_memory_budget, profile.gpu_free_mem, LLAMA_HYBRID_GPU_MEMORY_FRACTION);

    const auto memory_feasible = [&](llama_hybrid_plan & candidate) {
        if (!llama_hybrid_estimate_plan_memory(profile, constraints, candidate)) {
            return false;
        }
        if (pc_budget > 0 && candidate.pc_memory > pc_budget) {
            return false;
        }
        if (phone_budget > 0 && candidate.phone_memory > phone_budget) {
            return false;
        }
        if (candidate.gpu_pc_layers > 0 &&
            (gpu_budget == 0 || candidate.gpu_memory > gpu_budget)) {
            return false;
        }
        return true;
    };

    bool found = false;
    llama_hybrid_plan best_plan;

    for (const auto & gpu : gpu_choices) {
        for (const auto & cpu : cpu_choices) {
            for (const auto & phone : phone_choices) {
                llama_hybrid_plan candidate = plan;
                candidate.gpu_chunk_tokens   = gpu.chunk_tokens;
                candidate.cpu_chunk_tokens   = cpu.chunk_tokens;
                candidate.phone_chunk_tokens = phone.chunk_tokens;

                candidate.predicted_pc_gpu_ms = gpu.compute_ms;
                candidate.predicted_pc_cpu_ms = cpu.compute_ms;
                candidate.predicted_phone_ms  = phone.compute_ms;
                candidate.predicted_handoff_ms = phone.handoff_ms;

                if (candidate.tensor_phone_primary &&
                    candidate.tensor_layers > 0) {
                    // V1 TP stays Phone-primary through its Tensor region and
                    // any following PHONE_ONLY suffix. Enter the phone state
                    // once, then return once for the PC-owned output head.
                    const size_t bytes =
                        (size_t) profile.n_embd *
                        (size_t) work_tokens * sizeof(float);
                    double enter_phone_ms = 0.0;
                    double exit_phone_ms  = 0.0;
                    if (!llama_hybrid_transfer_cost(
                            profile.pc_to_phone, bytes,
                            enter_phone_ms) ||
                        !llama_hybrid_transfer_cost(
                            profile.phone_to_pc, bytes,
                            exit_phone_ms)) {
                        continue;
                    }
                    candidate.predicted_handoff_ms =
                        enter_phone_ms + exit_phone_ms;
                }

                if (!score_tensor(candidate) ||
                    !finalize_score(candidate) ||
                    !memory_feasible(candidate)) {
                    continue;
                }

                if (debug_search) {
                    LLAMA_LOG_INFO(
                        "[HYBRID_STAGE_SEARCH] T=%d primary=%s P=%d C=%d G=%d R=%.3f XT=%d "
                        "XG=%d XC=%d XP=%d gpu=%.3f cpu=%.3f tensor=%.3f phone=%.3f "
                        "handoff=%.3f sim=%.3f gpu_wait=%.3f pc_mib=%.2f phone_mib=%.2f gpu_mib=%.2f\n",
                        candidate.tensor_layers,
                        candidate.tensor_phone_primary ? "PHONE" : "PC",
                        candidate.phone_layers, candidate.pc_layers,
                        candidate.gpu_pc_layers, candidate.tensor_pc_ratio,
                        candidate.tensor_chunk_tokens, candidate.gpu_chunk_tokens,
                        candidate.cpu_chunk_tokens, candidate.phone_chunk_tokens,
                        candidate.predicted_pc_gpu_ms, candidate.predicted_pc_cpu_ms,
                        candidate.predicted_tensor_ms, candidate.predicted_phone_ms,
                        candidate.predicted_handoff_ms, candidate.predicted_ms,
                        candidate.predicted_gpu_wait_ms,
                        candidate.pc_memory / 1048576.0,
                        candidate.phone_memory / 1048576.0,
                        candidate.gpu_memory / 1048576.0);
                }

                const bool better =
                    !found ||
                    candidate.predicted_ms < best_plan.predicted_ms ||
                    (candidate.predicted_ms == best_plan.predicted_ms &&
                     candidate.gpu_chunk_tokens > best_plan.gpu_chunk_tokens) ||
                    (candidate.predicted_ms == best_plan.predicted_ms &&
                     candidate.gpu_chunk_tokens == best_plan.gpu_chunk_tokens &&
                     candidate.cpu_chunk_tokens > best_plan.cpu_chunk_tokens) ||
                    (candidate.predicted_ms == best_plan.predicted_ms &&
                     candidate.gpu_chunk_tokens == best_plan.gpu_chunk_tokens &&
                     candidate.cpu_chunk_tokens == best_plan.cpu_chunk_tokens &&
                     candidate.phone_chunk_tokens > best_plan.phone_chunk_tokens);

                if (better) {
                    best_plan = std::move(candidate);
                    found = true;
                }
            }
        }
    }

    if (!found) {
        return false;
    }

    plan = std::move(best_plan);
    return true;
}

bool llama_hybrid_profile_gpu_transfer(llama_hybrid_profile & profile,
                                               ggml_backend_t         gpu_backend,
                                               ggml_backend_t         pc_backend) {
    profile.gpu_to_pc.clear();
    profile.gpu_weight_h2d.clear();
    if (gpu_backend == nullptr) {
        return true;
    }
    if (pc_backend == nullptr || profile.n_embd <= 0) {
        return false;
    }

    const std::vector<int> token_sizes =
        llama_hybrid_probe_transfer_tokens(profile);
    if (token_sizes.empty()) {
        return false;
    }

    const size_t ctx_size = token_sizes.size() * ggml_tensor_overhead();
    const ggml_init_params params = {
        /*.mem_size   =*/ctx_size,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr gpu_ctx(ggml_init(params));
    ggml_context_ptr pc_ctx(ggml_init(params));
    if (!gpu_ctx || !pc_ctx) {
        return false;
    }

    std::vector<ggml_tensor *> gpu_tensors;
    std::vector<ggml_tensor *> pc_tensors;
    gpu_tensors.reserve(token_sizes.size());
    pc_tensors.reserve(token_sizes.size());
    for (const int tokens : token_sizes) {
        gpu_tensors.push_back(
            ggml_new_tensor_2d(
                gpu_ctx.get(), GGML_TYPE_F32,
                profile.n_embd, tokens));
        pc_tensors.push_back(
            ggml_new_tensor_2d(
                pc_ctx.get(), GGML_TYPE_F32,
                profile.n_embd, tokens));
    }

    ggml_backend_buffer_ptr gpu_buffer(
        ggml_backend_alloc_ctx_tensors(
            gpu_ctx.get(), gpu_backend));
    ggml_backend_buffer_ptr pc_buffer(
        ggml_backend_alloc_ctx_tensors(
            pc_ctx.get(), pc_backend));
    if (!gpu_buffer || !pc_buffer) {
        LLAMA_LOG_ERROR(
            "%s: failed to allocate GPU/PC transfer probe buffers\n",
            __func__);
        return false;
    }

    const size_t max_bytes = ggml_nbytes(gpu_tensors.back());
    std::vector<uint8_t> source_data(max_bytes, 0x5a);

    for (size_t i = 0; i < token_sizes.size(); ++i) {
        ggml_tensor * src = gpu_tensors[i];
        ggml_tensor * dst = pc_tensors[i];
        const size_t bytes = ggml_nbytes(src);
        std::array<double,
            LLAMA_HYBRID_COMPUTE_MEASURE_RUNS> samples;

        for (int run = 0;
                run < LLAMA_HYBRID_COMPUTE_WARMUP_RUNS +
                    LLAMA_HYBRID_COMPUTE_MEASURE_RUNS;
                ++run) {
            ggml_backend_tensor_set(
                src, source_data.data(), 0, bytes);
            ggml_backend_synchronize(gpu_backend);

            const int64_t begin_us = ggml_time_us();
            ggml_backend_tensor_copy(src, dst);
            ggml_backend_synchronize(gpu_backend);
            ggml_backend_synchronize(pc_backend);
            const int64_t end_us = ggml_time_us();

            if (run >= LLAMA_HYBRID_COMPUTE_WARMUP_RUNS) {
                samples[run -
                    LLAMA_HYBRID_COMPUTE_WARMUP_RUNS] =
                    (end_us - begin_us) / 1000.0;
            }
        }

        const double ms = llama_hybrid_rpc_median(samples);
        profile.gpu_to_pc.push_back({ bytes, ms, ms });
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_TRANSFER] kind=gpu_to_pc "
            "tokens=%d bytes=%zu ms=%.3f\n",
            token_sizes[i], bytes, ms);
    }

    const char * stream_env =
        std::getenv(
            "LLAMA_HYBRID_REGION_RING_GPU_WEIGHT_STREAM");
    const char * exec_env =
        std::getenv("LLAMA_HYBRID_REGION_RING_EXEC");
    const bool measure_weight_h2d =
        stream_env != nullptr &&
        std::atoi(stream_env) != 0 &&
        exec_env != nullptr &&
        std::strcmp(exec_env, "fifo-pc-phone") == 0;
    if (!measure_weight_h2d) {
        return true;
    }

    ggml_backend_dev_t gpu_dev =
        ggml_backend_get_device(gpu_backend);
    if (gpu_dev == nullptr) {
        LLAMA_LOG_ERROR(
            "[HYBRID_PROFILE_WEIGHT_H2D] status=FAIL "
            "reason=NO_GPU_DEVICE\n");
        return false;
    }

    ggml_backend_ptr transfer_backend(
        ggml_backend_dev_init(gpu_dev, nullptr));
    if (!transfer_backend) {
        LLAMA_LOG_ERROR(
            "[HYBRID_PROFILE_WEIGHT_H2D] status=FAIL "
            "reason=TRANSFER_BACKEND_INIT\n");
        return false;
    }

    static constexpr size_t WEIGHT_H2D_STAGE_SLOT_SIZE =
        size_t(64) * 1024 * 1024;
    static constexpr size_t WEIGHT_H2D_STAGE_SLOTS = 2;

    struct weight_h2d_probe_stage {
        std::array<ggml_backend_buffer_ptr,
            WEIGHT_H2D_STAGE_SLOTS> buffers;
        std::array<ggml_backend_event_t,
            WEIGHT_H2D_STAGE_SLOTS> events {};

        ~weight_h2d_probe_stage() {
            for (ggml_backend_event_t event : events) {
                if (event != nullptr) {
                    ggml_backend_event_free(event);
                }
            }
        }
    } stage;

    ggml_backend_buffer_type_t host_buft =
        ggml_backend_dev_host_buffer_type(gpu_dev);
    if (host_buft == nullptr) {
        LLAMA_LOG_ERROR(
            "[HYBRID_PROFILE_WEIGHT_H2D] status=FAIL "
            "reason=NO_PINNED_HOST_BUFFER\n");
        return false;
    }

    for (size_t slot = 0;
            slot < WEIGHT_H2D_STAGE_SLOTS; ++slot) {
        stage.buffers[slot].reset(
            ggml_backend_buft_alloc_buffer(
                host_buft, WEIGHT_H2D_STAGE_SLOT_SIZE));
        if (!stage.buffers[slot] ||
                ggml_backend_buffer_get_type(
                    stage.buffers[slot].get()) != host_buft ||
                ggml_backend_buffer_get_base(
                    stage.buffers[slot].get()) == nullptr) {
            LLAMA_LOG_ERROR(
                "[HYBRID_PROFILE_WEIGHT_H2D] status=FAIL "
                "reason=PINNED_STAGE_ALLOC slot=%zu\n",
                slot);
            return false;
        }

        stage.events[slot] =
            ggml_backend_event_new(gpu_dev);
        if (stage.events[slot] == nullptr) {
            LLAMA_LOG_ERROR(
                "[HYBRID_PROFILE_WEIGHT_H2D] status=FAIL "
                "reason=STAGE_EVENT slot=%zu\n",
                slot);
            return false;
        }
    }

    static constexpr std::array<size_t, 5>
        WEIGHT_H2D_PROBE_MIB = {
            256, 512, 1024, 1536, 2048
        };

    LLAMA_LOG_ERROR(
        "[HYBRID_PROFILE_WEIGHT_H2D] phase=BEGIN "
        "backend=%s device=%s stream=INDEPENDENT "
        "stage=PINNED_DOUBLE slot_mib=%.1f "
        "points=%zu\n",
        ggml_backend_name(transfer_backend.get()),
        ggml_backend_dev_name(gpu_dev),
        WEIGHT_H2D_STAGE_SLOT_SIZE / 1048576.0,
        WEIGHT_H2D_PROBE_MIB.size());

    for (size_t mib : WEIGHT_H2D_PROBE_MIB) {
        const size_t bytes = mib * 1024ull * 1024ull;

        // Leave enough headroom for the profiling/model CUDA allocations.
        if (profile.gpu_free_mem > 0 &&
                (long double) bytes >
                    (long double) profile.gpu_free_mem * 0.45L) {
            LLAMA_LOG_WARN(
                "[HYBRID_PROFILE_WEIGHT_H2D] "
                "bytes=%zu mib=%zu status=SKIP "
                "reason=GPU_HEADROOM free_mib=%.1f\n",
                bytes, mib,
                profile.gpu_free_mem / 1048576.0);
            break;
        }

        const size_t probe_ctx_size =
            ggml_tensor_overhead();
        const ggml_init_params probe_params = {
            /*.mem_size   =*/probe_ctx_size,
            /*.mem_buffer =*/nullptr,
            /*.no_alloc   =*/true,
        };
        ggml_context_ptr probe_pc_ctx(
            ggml_init(probe_params));
        ggml_context_ptr probe_gpu_ctx(
            ggml_init(probe_params));
        if (!probe_pc_ctx || !probe_gpu_ctx) {
            LLAMA_LOG_WARN(
                "[HYBRID_PROFILE_WEIGHT_H2D] "
                "mib=%zu status=SKIP reason=CTX_ALLOC\n",
                mib);
            break;
        }

        const int64_t n_f32 =
            (int64_t) (bytes / sizeof(float));
        ggml_tensor * src =
            ggml_new_tensor_1d(
                probe_pc_ctx.get(), GGML_TYPE_F32, n_f32);
        ggml_tensor * dst =
            ggml_new_tensor_1d(
                probe_gpu_ctx.get(), GGML_TYPE_F32, n_f32);

        ggml_backend_buffer_ptr probe_pc_buffer(
            ggml_backend_alloc_ctx_tensors(
                probe_pc_ctx.get(), pc_backend));
        ggml_backend_buffer_ptr probe_gpu_buffer(
            ggml_backend_alloc_ctx_tensors(
                probe_gpu_ctx.get(), gpu_backend));
        if (!probe_pc_buffer || !probe_gpu_buffer ||
                src->data == nullptr || dst->data == nullptr) {
            LLAMA_LOG_WARN(
                "[HYBRID_PROFILE_WEIGHT_H2D] "
                "mib=%zu status=SKIP "
                "reason=BUFFER_ALLOC\n",
                mib);
            break;
        }

        // Commit/touch the complete host source before timing so page faults
        // are not charged to the DMA measurement.
        ggml_backend_buffer_clear(
            probe_pc_buffer.get(), 0x5a);
        ggml_backend_synchronize(pc_backend);
        ggml_backend_synchronize(
            transfer_backend.get());

        std::array<double,
            LLAMA_HYBRID_COMPUTE_MEASURE_RUNS> samples {};
        std::array<double,
            LLAMA_HYBRID_COMPUTE_MEASURE_RUNS>
                cpu_copy_samples {};
        for (int run = 0;
                run < LLAMA_HYBRID_COMPUTE_WARMUP_RUNS +
                    LLAMA_HYBRID_COMPUTE_MEASURE_RUNS;
                ++run) {
            ggml_backend_synchronize(
                transfer_backend.get());

            std::array<bool,
                WEIGHT_H2D_STAGE_SLOTS> inflight {};
            size_t next_slot = 0;
            int64_t cpu_copy_us = 0;
            const int64_t begin_us = ggml_time_us();

            for (size_t offset = 0; offset < bytes;
                    offset += WEIGHT_H2D_STAGE_SLOT_SIZE) {
                const size_t chunk_bytes =
                    std::min(
                        WEIGHT_H2D_STAGE_SLOT_SIZE,
                        bytes - offset);
                const size_t slot =
                    next_slot % WEIGHT_H2D_STAGE_SLOTS;
                next_slot =
                    (slot + 1) % WEIGHT_H2D_STAGE_SLOTS;

                if (inflight[slot]) {
                    ggml_backend_event_synchronize(
                        stage.events[slot]);
                    inflight[slot] = false;
                }

                void * stage_ptr =
                    ggml_backend_buffer_get_base(
                        stage.buffers[slot].get());
                const int64_t copy_begin_us =
                    ggml_time_us();
                memcpy(
                    stage_ptr,
                    static_cast<const uint8_t *>(
                        src->data) + offset,
                    chunk_bytes);
                cpu_copy_us +=
                    ggml_time_us() - copy_begin_us;

                ggml_backend_tensor_set_async(
                    transfer_backend.get(), dst,
                    stage_ptr, offset, chunk_bytes);
                ggml_backend_event_record(
                    stage.events[slot],
                    transfer_backend.get());
                inflight[slot] = true;
            }

            ggml_backend_synchronize(
                transfer_backend.get());
            const int64_t end_us = ggml_time_us();

            if (run >= LLAMA_HYBRID_COMPUTE_WARMUP_RUNS) {
                const int sample =
                    run - LLAMA_HYBRID_COMPUTE_WARMUP_RUNS;
                samples[sample] =
                    (end_us - begin_us) / 1000.0;
                cpu_copy_samples[sample] =
                    cpu_copy_us / 1000.0;
            }
        }

        const double ms =
            llama_hybrid_rpc_median(samples);
        const double cpu_copy_ms =
            llama_hybrid_rpc_median(cpu_copy_samples);
        if (!std::isfinite(ms) || ms <= 0.0) {
            LLAMA_LOG_WARN(
                "[HYBRID_PROFILE_WEIGHT_H2D] "
                "mib=%zu status=SKIP reason=INVALID_TIME\n",
                mib);
            break;
        }

        profile.gpu_weight_h2d.push_back(
            { bytes, ms, ms });
        const double gib_s =
            ((double) bytes / (1024.0 * 1024.0 * 1024.0)) /
            (ms / 1000.0);
        LLAMA_LOG_ERROR(
            "[HYBRID_PROFILE_WEIGHT_H2D] "
            "mib=%zu bytes=%zu ms=%.3f "
            "cpu_stage_copy_ms=%.3f gib_s=%.3f "
            "stage=PINNED_DOUBLE status=MEASURED\n",
            mib, bytes, ms, cpu_copy_ms, gib_s);
    }

    if (profile.gpu_weight_h2d.size() < 2) {
        LLAMA_LOG_ERROR(
            "[HYBRID_PROFILE_WEIGHT_H2D] phase=END "
            "points=%zu status=FAIL reason=INSUFFICIENT_POINTS\n",
            profile.gpu_weight_h2d.size());
        return false;
    }

    LLAMA_LOG_ERROR(
        "[HYBRID_PROFILE_WEIGHT_H2D] phase=END "
        "points=%zu max_mib=%.1f status=READY\n",
        profile.gpu_weight_h2d.size(),
        profile.gpu_weight_h2d.back().bytes / 1048576.0);
    return true;
}

bool llama_hybrid_profile_rpc(llama_hybrid_profile & profile, ggml_backend_t pc_backend, ggml_backend_t phone_backend) {
    if (pc_backend == nullptr || phone_backend == nullptr) {
        LLAMA_LOG_ERROR("%s: backend is null\n", __func__);
        return false;
    }
    if (profile.n_embd <= 0 || profile.probe_tokens <= 0 || profile.probe_chunk_min_tokens <= 0) {
        LLAMA_LOG_ERROR("%s: invalid probe shape: n_embd=%d probe_tokens=%d probe_chunk_min_tokens=%d\n", __func__,
                        profile.n_embd, profile.probe_tokens, profile.probe_chunk_min_tokens);
        return false;
    }

    const std::vector<int> chunk_tokens = llama_hybrid_probe_transfer_tokens(profile);
    if (chunk_tokens.empty()) {
        LLAMA_LOG_ERROR("%s: no valid transfer probe sizes\n", __func__);
        return false;
    }

    if ((size_t) profile.n_embd > std::numeric_limits<size_t>::max() / sizeof(float) / (size_t) chunk_tokens.back()) {
        LLAMA_LOG_ERROR("%s: probe tensor size overflow\n", __func__);
        return false;
    }

    const auto rpc_fence = reinterpret_cast<ggml_backend_rpc_fence_t>(
        llama_hybrid_rpc_get_proc_address(phone_backend, GGML_BACKEND_RPC_FENCE_PROC));
    if (rpc_fence == nullptr) {
        LLAMA_LOG_ERROR("%s: phone backend does not support RPC fence\n", __func__);
        return false;
    }
    if (profile.rpc_fence_ms <= 0.0 && !llama_hybrid_profile_rpc_fence(phone_backend, profile.rpc_fence_ms)) {
        return false;
    }
    LLAMA_LOG_INFO("[HYBRID_PROFILE_RPC] completion fence baseline=%.3f ms\n", profile.rpc_fence_ms);

    const std::vector<std::pair<int, int>> dual_chunks = llama_hybrid_probe_dual_chunks(profile);

    // Explicit opt-in. Probe is outside prefill timing and uses the same
    // real RPC server, but has no side effects on Planner scoring or worker
    // synchronization until a measured duplex transport model is selected.
    const char * duplex_env = std::getenv(
        "LLAMA_HYBRID_REGION_RING_DUPLEX_PROFILE");
    const bool duplex_requested =
        duplex_env != nullptr && std::atoi(duplex_env) != 0;
    const auto duplex_probe =
        duplex_requested ?
            reinterpret_cast<ggml_backend_rpc_profile_duplex_t>(
                llama_hybrid_rpc_get_proc_address(
                    phone_backend, GGML_BACKEND_RPC_PROFILE_DUPLEX_PROC)) :
            nullptr;
    const bool duplex_available = duplex_probe != nullptr;

    const size_t           n_tensors  =
        chunk_tokens.size() + 2 * dual_chunks.size() +
        (duplex_available ? chunk_tokens.size() : 0);
    const size_t           ctx_size   = n_tensors * ggml_tensor_overhead();
    const ggml_init_params ctx_params = {
        /*.mem_size   =*/ctx_size,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };

    ggml_context_ptr pc_ctx(ggml_init(ctx_params));
    ggml_context_ptr phone_ctx(ggml_init(ctx_params));
    if (!pc_ctx || !phone_ctx) {
        LLAMA_LOG_ERROR("%s: failed to create tensor contexts\n", __func__);
        return false;
    }

    std::vector<ggml_tensor *> pc_tensors;
    std::vector<ggml_tensor *> phone_tensors;
    pc_tensors.reserve(chunk_tokens.size());
    phone_tensors.reserve(chunk_tokens.size());

    for (const int tokens : chunk_tokens) {
        pc_tensors.push_back(ggml_new_tensor_2d(pc_ctx.get(), GGML_TYPE_F32, profile.n_embd, tokens));
        phone_tensors.push_back(ggml_new_tensor_2d(phone_ctx.get(), GGML_TYPE_F32, profile.n_embd, tokens));
    }

    // Upload and download must use different remote tensors when the
    // threads overlap, even though both share the same RPC backend.
    std::vector<ggml_tensor *> duplex_upload_phone;
    if (duplex_available) {
        duplex_upload_phone.reserve(chunk_tokens.size());
        for (const int tokens : chunk_tokens) {
            duplex_upload_phone.push_back(
                ggml_new_tensor_2d(
                    phone_ctx.get(), GGML_TYPE_F32,
                    profile.n_embd, tokens));
        }
    }

    std::vector<std::array<ggml_tensor *, 2>> dual_pc_tensors(dual_chunks.size());
    std::vector<std::array<ggml_tensor *, 2>> dual_phone_tensors(dual_chunks.size());
    for (size_t i = 0; i < dual_chunks.size(); ++i) {
        const std::array<int, 2> tokens = { dual_chunks[i].first, dual_chunks[i].second };
        for (size_t lane = 0; lane < 2; ++lane) {
            dual_pc_tensors[i][lane] = ggml_new_tensor_2d(pc_ctx.get(), GGML_TYPE_F32, profile.n_embd, tokens[lane]);
            dual_phone_tensors[i][lane] =
                ggml_new_tensor_2d(phone_ctx.get(), GGML_TYPE_F32, profile.n_embd, tokens[lane]);
        }
    }

    ggml_backend_buffer_ptr pc_buffer(ggml_backend_alloc_ctx_tensors(pc_ctx.get(), pc_backend));
    ggml_backend_buffer_ptr phone_buffer(ggml_backend_alloc_ctx_tensors(phone_ctx.get(), phone_backend));
    if (!pc_buffer || !phone_buffer) {
        LLAMA_LOG_ERROR("%s: failed to allocate probe tensors\n", __func__);
        return false;
    }

    profile.pc_to_phone.clear();
    profile.snapshot_phone_to_pc.clear();
    profile.phone_to_pc.clear();
    profile.dual_phone_to_pc.clear();
    profile.duplex_phone_link.clear();
    profile.pc_to_phone.reserve(chunk_tokens.size());
    profile.snapshot_phone_to_pc.reserve(chunk_tokens.size());
    profile.phone_to_pc.reserve(chunk_tokens.size());

    const size_t         max_bytes = (size_t) profile.n_embd * (size_t) chunk_tokens.back() * sizeof(float);
    std::vector<uint8_t> source_data(max_bytes);

    LLAMA_LOG_INFO("[HYBRID_PROFILE_RPC] pc=%s phone=%s\n", ggml_backend_name(pc_backend),
                   ggml_backend_name(phone_backend));
    LLAMA_LOG_INFO("[HYBRID_PROFILE_RPC] warmup begin sizes=%zu warmup=%d measure=%d\n", chunk_tokens.size(),
                   LLAMA_HYBRID_RPC_WARMUP_RUNS, LLAMA_HYBRID_RPC_MEASURE_RUNS);

    for (size_t i = 0; i < chunk_tokens.size(); ++i) {
        ggml_tensor * pc_tensor    = pc_tensors[i];
        ggml_tensor * phone_tensor = phone_tensors[i];
        const size_t  bytes        = ggml_nbytes(pc_tensor);

        std::array<double, LLAMA_HYBRID_RPC_MEASURE_RUNS> pc_to_phone_est_samples;
        std::array<double, LLAMA_HYBRID_RPC_MEASURE_RUNS> pc_to_phone_wall_samples;
        std::array<double, LLAMA_HYBRID_RPC_MEASURE_RUNS> phone_to_pc_samples;

        for (int run = 0; run < LLAMA_HYBRID_RPC_WARMUP_RUNS + LLAMA_HYBRID_RPC_MEASURE_RUNS; ++run) {
            std::fill_n(source_data.begin(), bytes, (uint8_t) (run + 1));
            ggml_backend_tensor_set(pc_tensor, source_data.data(), 0, bytes);

            const int64_t fence0_begin_us = ggml_time_us();
            rpc_fence(phone_backend);
            const int64_t fence0_end_us = ggml_time_us();

            const int64_t begin_us = ggml_time_us();
            ggml_backend_tensor_copy(pc_tensor, phone_tensor);
            rpc_fence(phone_backend);
            const int64_t end_us = ggml_time_us();

            const int64_t fence1_begin_us = ggml_time_us();
            rpc_fence(phone_backend);
            const int64_t fence1_end_us = ggml_time_us();

            if (run >= LLAMA_HYBRID_RPC_WARMUP_RUNS) {
                const int    sample          = run - LLAMA_HYBRID_RPC_WARMUP_RUNS;
                const double wall_ms         = (end_us - begin_us) / 1000.0;
                const double fence_before_ms = (fence0_end_us - fence0_begin_us) / 1000.0;
                const double fence_after_ms  = (fence1_end_us - fence1_begin_us) / 1000.0;
                const double local_fence_ms  = 0.5 * (fence_before_ms + fence_after_ms);
                const double transfer_est_ms = wall_ms - local_fence_ms;

                pc_to_phone_wall_samples[sample] = wall_ms;
                pc_to_phone_est_samples[sample]  = transfer_est_ms;
            }
        }

        for (int run = 0; run < LLAMA_HYBRID_RPC_WARMUP_RUNS + LLAMA_HYBRID_RPC_MEASURE_RUNS; ++run) {
            std::fill_n(source_data.begin(), bytes, (uint8_t) (run + 17));
            ggml_backend_tensor_set(phone_tensor, source_data.data(), 0, bytes);
            rpc_fence(phone_backend);
            const int64_t begin_us = ggml_time_us();
            ggml_backend_tensor_copy(phone_tensor, pc_tensor);
            const int64_t end_us = ggml_time_us();

            if (run >= LLAMA_HYBRID_RPC_WARMUP_RUNS) {
                phone_to_pc_samples[run - LLAMA_HYBRID_RPC_WARMUP_RUNS] = (end_us - begin_us) / 1000.0;
            }
        }

        const double pc_to_phone_ms      = std::max(0.0, llama_hybrid_rpc_median(pc_to_phone_est_samples));
        const double pc_to_phone_wall_ms = llama_hybrid_rpc_median(pc_to_phone_wall_samples);
        const double phone_to_pc_ms      = llama_hybrid_rpc_median(phone_to_pc_samples);

        profile.pc_to_phone.push_back({ bytes, pc_to_phone_ms, pc_to_phone_wall_ms });
        profile.phone_to_pc.push_back({ bytes, phone_to_pc_ms, phone_to_pc_ms });
    }

    const auto snapshot_arm = reinterpret_cast<ggml_backend_rpc_snapshot_arm_t>(
        llama_hybrid_rpc_get_proc_address(phone_backend, GGML_BACKEND_RPC_SNAPSHOT_ARM_PROC));
    const auto set_snapshot_read = reinterpret_cast<ggml_backend_rpc_set_snapshot_read_t>(
        llama_hybrid_rpc_get_proc_address(phone_backend, GGML_BACKEND_RPC_SET_SNAPSHOT_READ_PROC));
    if (snapshot_arm == nullptr || set_snapshot_read == nullptr) {
        LLAMA_LOG_ERROR("%s: phone backend does not support RPC snapshots\n", __func__);
        return false;
    }

    static std::atomic<uint64_t> next_snapshot_seq{ uint64_t(1) << 63 };
    for (size_t i = 0; i < chunk_tokens.size(); ++i) {
        ggml_tensor *                                     pc_tensor    = pc_tensors[i];
        ggml_tensor *                                     phone_tensor = phone_tensors[i];
        const size_t                                      bytes        = ggml_nbytes(phone_tensor);
        std::array<double, LLAMA_HYBRID_RPC_MEASURE_RUNS> samples;

        for (int run = 0; run < LLAMA_HYBRID_RPC_WARMUP_RUNS + LLAMA_HYBRID_RPC_MEASURE_RUNS; ++run) {
            std::fill_n(source_data.begin(), bytes, (uint8_t) (run + 81));
            ggml_backend_tensor_set(phone_tensor, source_data.data(), 0, bytes);
            rpc_fence(phone_backend);

            const uint64_t seq = next_snapshot_seq.fetch_add(1, std::memory_order_relaxed);
            if (!snapshot_arm(phone_backend, phone_tensor, 0, bytes, 0, seq)) {
                LLAMA_LOG_ERROR("%s: failed to arm single snapshot\n", __func__);
                return false;
            }

            const int64_t begin_us = ggml_time_us();
            set_snapshot_read(true, 0, seq);
            ggml_backend_tensor_copy_async(phone_backend, pc_backend, phone_tensor, pc_tensor);
            set_snapshot_read(false, 0, 0);
            const int64_t end_us = ggml_time_us();

            if (run >= LLAMA_HYBRID_RPC_WARMUP_RUNS) {
                samples[run - LLAMA_HYBRID_RPC_WARMUP_RUNS] = (end_us - begin_us) / 1000.0;
            }
        }

        const double ms = llama_hybrid_rpc_median(samples);
        profile.snapshot_phone_to_pc.push_back({ bytes, ms, ms });
    }

    if (!dual_chunks.empty()) {
        for (size_t pair_index = 0; pair_index < dual_chunks.size(); ++pair_index) {
            const std::array<size_t, 2> dual_bytes = {
                ggml_nbytes(dual_phone_tensors[pair_index][0]),
                ggml_nbytes(dual_phone_tensors[pair_index][1]),
            };
            std::array<double, LLAMA_HYBRID_RPC_MEASURE_RUNS> dual_samples;

            LLAMA_LOG_INFO("[HYBRID_PROFILE_RPC] dual warmup begin bytes0=%zu bytes1=%zu\n", dual_bytes[0],
                           dual_bytes[1]);

            for (int run = 0; run < LLAMA_HYBRID_RPC_WARMUP_RUNS + LLAMA_HYBRID_RPC_MEASURE_RUNS; ++run) {
                std::array<uint64_t, 2> snapshot_seq;
                for (size_t lane = 0; lane < 2; ++lane) {
                    std::fill_n(source_data.begin(), dual_bytes[lane], (uint8_t) (run + 33 + lane));
                    ggml_backend_tensor_set(dual_phone_tensors[pair_index][lane], source_data.data(), 0,
                                            dual_bytes[lane]);
                }

                rpc_fence(phone_backend);

                for (size_t lane = 0; lane < 2; ++lane) {
                    snapshot_seq[lane] = next_snapshot_seq.fetch_add(1, std::memory_order_relaxed);
                    if (!snapshot_arm(phone_backend, dual_phone_tensors[pair_index][lane], 0, dual_bytes[lane],
                                      (uint32_t) lane, snapshot_seq[lane])) {
                        LLAMA_LOG_ERROR("%s: failed to arm snapshot lane %zu\n", __func__, lane);
                        return false;
                    }
                }

                std::mutex              start_mutex;
                std::condition_variable start_cv;
                int                     ready = 0;
                bool                    start = false;
                std::array<int64_t, 2>  lane_begin_us{ 0, 0 };
                std::array<int64_t, 2>  lane_end_us{ 0, 0 };

                std::array<std::thread, 2> workers;
                for (size_t lane = 0; lane < workers.size(); ++lane) {
                    workers[lane] = std::thread([&, lane]() {
                        {
                            std::unique_lock<std::mutex> lock(start_mutex);
                            ++ready;
                            start_cv.notify_all();
                            start_cv.wait(lock, [&]() { return start; });
                        }

                        lane_begin_us[lane] = ggml_time_us();
                        set_snapshot_read(true, (uint32_t) lane, snapshot_seq[lane]);
                        ggml_backend_tensor_copy_async(phone_backend, pc_backend, dual_phone_tensors[pair_index][lane],
                                                       dual_pc_tensors[pair_index][lane]);
                        set_snapshot_read(false, 0, 0);
                        lane_end_us[lane] = ggml_time_us();
                    });
                }

                {
                    std::unique_lock<std::mutex> lock(start_mutex);
                    start_cv.wait(lock, [&]() { return ready == (int) workers.size(); });
                    start = true;
                }
                start_cv.notify_all();

                for (auto & worker : workers) {
                    worker.join();
                }

                if (run >= LLAMA_HYBRID_RPC_WARMUP_RUNS) {
                    const int64_t begin_us                           = std::min(lane_begin_us[0], lane_begin_us[1]);
                    const int64_t end_us                             = std::max(lane_end_us[0], lane_end_us[1]);
                    dual_samples[run - LLAMA_HYBRID_RPC_WARMUP_RUNS] = (end_us - begin_us) / 1000.0;
                }
            }

            profile.dual_phone_to_pc.push_back({
                dual_bytes[0],
                dual_bytes[1],
                llama_hybrid_rpc_median(dual_samples),
            });
        }
    }

    if (duplex_requested && !duplex_available) {
        LLAMA_LOG_WARN(
            "[HYBRID_PROFILE_RPC_DUPLEX] "
            "status=UNSUPPORTED reason=RPC_CLIENT_PROBE_UNAVAILABLE "
            "action=KEEP_SERIAL_DAG\n");
    } else if (duplex_available) {
        profile.duplex_phone_link.reserve(chunk_tokens.size());
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_RPC_DUPLEX] phase=BEGIN "
            "sizes=%zu socket_mode=INDEPENDENT "
            "commands=SET_TENSOR_ACK_AND_GET_TENSOR "
            "sampling=MEDIAN5 status=READY\n",
            chunk_tokens.size());
        bool all_ok = true;
        for (size_t i = 0; i < chunk_tokens.size(); ++i) {
            const size_t bytes = ggml_nbytes(phone_tensors[i]);
            // The Phone source is populated before the timing starts.
            // SET and GET access distinct tensors, so there is no
            // server-side read/write race during the concurrent sample.
            std::fill_n(source_data.begin(), bytes,
                        static_cast<uint8_t>(0x60 + (i & 0x0f)));
            ggml_backend_tensor_set(
                phone_tensors[i], source_data.data(), 0, bytes);
            rpc_fence(phone_backend);
            ggml_rpc_duplex_profile measurement {};
            if (!duplex_probe(
                    phone_backend, duplex_upload_phone[i],
                    phone_tensors[i], bytes, &measurement)) {
                LLAMA_LOG_WARN(
                    "[HYBRID_PROFILE_RPC_DUPLEX] "
                    "bytes=%zu status=FAILED "
                    "action=KEEP_SERIAL_DAG\n", bytes);
                all_ok = false;
                break;
            }

            llama_hybrid_duplex_transfer_point p {};
            p.bytes = bytes;
            p.c2p_solo_ms = measurement.c2p_solo_ms;
            p.p2c_solo_ms = measurement.p2c_solo_ms;
            p.c2p_concurrent_ms = measurement.c2p_concurrent_ms;
            p.p2c_concurrent_ms = measurement.p2c_concurrent_ms;
            p.concurrent_wall_ms = measurement.concurrent_wall_ms;
            p.concurrent_overlap_ms = measurement.concurrent_overlap_ms;
            profile.duplex_phone_link.push_back(p);

            const double c2p_factor = p.c2p_solo_ms > 0.0 ?
                p.c2p_concurrent_ms / p.c2p_solo_ms : 0.0;
            const double p2c_factor = p.p2c_solo_ms > 0.0 ?
                p.p2c_concurrent_ms / p.p2c_solo_ms : 0.0;
            const double c2p_mib_s = p.c2p_concurrent_ms > 0.0 ?
                bytes / 1048576.0 * 1000.0 /
                    p.c2p_concurrent_ms : 0.0;
            const double p2c_mib_s = p.p2c_concurrent_ms > 0.0 ?
                bytes / 1048576.0 * 1000.0 /
                    p.p2c_concurrent_ms : 0.0;
            LLAMA_LOG_INFO(
                "[HYBRID_PROFILE_RPC_DUPLEX] "
                "bytes=%zu solo_c2p_ms=%.3f solo_p2c_ms=%.3f "
                "both_c2p_ms=%.3f both_p2c_ms=%.3f "
                "wall_ms=%.3f overlap_ms=%.3f "
                "c2p_slowdown=%.3f p2c_slowdown=%.3f "
                "c2p_mib_s=%.3f p2c_mib_s=%.3f "
                "status=MEASURED\n",
                bytes, p.c2p_solo_ms, p.p2c_solo_ms,
                p.c2p_concurrent_ms, p.p2c_concurrent_ms,
                p.concurrent_wall_ms, p.concurrent_overlap_ms,
                c2p_factor, p2c_factor,
                c2p_mib_s, p2c_mib_s);

            // Small buffered metadata record; no per-chunk logging.
            if (const char * metrics_path = std::getenv(
                    "LLAMA_REGION_RING_METRICS_FILE")) {
                if (*metrics_path != '\0') {
                    std::ofstream metrics(metrics_path, std::ios::app);
                    if (metrics) {
                        metrics << std::fixed << std::setprecision(4)
                            << "{\"type\":\"rpc_duplex_profile\","
                            << "\"schema\":1,"
                            << "\"transport\":\"RPC_SET_ACK_GET_TENSOR\","
                            << "\"socket_mode\":\"INDEPENDENT\","
                            << "\"samples\":5,"
                            << "\"bytes\":" << bytes
                            << ",\"c2p_solo_ms\":" << p.c2p_solo_ms
                            << ",\"p2c_solo_ms\":" << p.p2c_solo_ms
                            << ",\"c2p_concurrent_ms\":"
                            << p.c2p_concurrent_ms
                            << ",\"p2c_concurrent_ms\":"
                            << p.p2c_concurrent_ms
                            << ",\"concurrent_wall_ms\":"
                            << p.concurrent_wall_ms
                            << ",\"concurrent_overlap_ms\":"
                            << p.concurrent_overlap_ms
                            << ",\"c2p_slowdown\":" << c2p_factor
                            << ",\"p2c_slowdown\":" << p2c_factor
                            << "}\n";
                    }
                }
            }
        }
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_RPC_DUPLEX] phase=END "
            "measured=%zu requested=%zu status=%s "
            "planner_scoring=UNCHANGED\n",
            profile.duplex_phone_link.size(),
            chunk_tokens.size(), all_ok ? "READY" : "PARTIAL");
    }

    llama_hybrid_transfer_print("pc_to_phone", profile.pc_to_phone);
    llama_hybrid_transfer_print("snapshot_phone_to_pc", profile.snapshot_phone_to_pc);
    llama_hybrid_transfer_print("phone_to_pc", profile.phone_to_pc);
    for (const auto & point : profile.dual_phone_to_pc) {
        LLAMA_LOG_INFO("[HYBRID_PROFILE] dual_phone_to_pc bytes0=%zu bytes1=%zu wall_ms=%.3f\n", point.bytes0,
                       point.bytes1, point.wall_ms);
    }
    return true;
}

int64_t llama_hybrid_ffn_shard_size(int64_t n_ff, ggml_type down_type, float pc_ratio, int backend_index) {
    if (n_ff <= 0 || down_type < 0 || down_type >= GGML_TYPE_COUNT || pc_ratio < 0.0f || pc_ratio > 1.0f ||
        (backend_index != 0 && backend_index != 1)) {
        return 0;
    }
    if (pc_ratio == 0.0f) {
        return backend_index == 0 ? 0 : n_ff;
    }
    if (pc_ratio == 1.0f) {
        return backend_index == 0 ? n_ff : 0;
    }

    const int64_t granularity = std::lcm<int64_t>(ggml_blck_size(down_type), 128);

    // Ratios are stored as float, while valid shard boundaries are integral
    // multiples of granularity.  Recover values that are only microscopically
    // below an integer boundary because of float representation (for example
    // 768 * float(1/3) -> 255.99999...) before applying the historical
    // round-down policy.
    double raw_pc_size = n_ff * (double) pc_ratio;
    const double nearest = std::round(raw_pc_size);
    // Environment ratios are commonly written with six decimals
    // (for example 0.333333).  That textual rounding can be a few float ULPs
    // away from an exact representable shard boundary: 768 * 0.333333 is
    // slightly below 256.  Give the integer-boundary snap enough room for
    // both float representation and six-decimal configuration text, while
    // remaining far below half an element.
    const double integer_tol =
        std::max(1e-6,
                 8.0 * std::numeric_limits<float>::epsilon() *
                     (double) n_ff);
    if (std::fabs(raw_pc_size - nearest) <= integer_tol) {
        raw_pc_size = nearest;
    }

    int64_t pc_size = (int64_t) std::floor(raw_pc_size);
    pc_size -= pc_size % granularity;
    pc_size = std::clamp<int64_t>(pc_size, 0, n_ff);
    return backend_index == 0 ? pc_size : n_ff - pc_size;
}

float llama_hybrid_mixed_pc_ratio_for_layer(
        int64_t n_ff,
        ggml_type down_type,
        float target_pc_ratio,
        int tensor_layer_index,
        int tensor_layers) {
    if (n_ff <= 0 ||
        down_type < 0 || down_type >= GGML_TYPE_COUNT ||
        target_pc_ratio <= 0.0f || target_pc_ratio >= 1.0f ||
        tensor_layers <= 0 ||
        tensor_layer_index < 0 ||
        tensor_layer_index >= tensor_layers) {
        return target_pc_ratio;
    }

    const int64_t granularity =
        std::lcm<int64_t>(
            ggml_blck_size(down_type), 128);
    const int64_t max_width =
        std::max<int64_t>(
            granularity,
            (n_ff / granularity - 1) * granularity);
    if (max_width < granularity) {
        return target_pc_ratio;
    }

    const double raw_width = std::clamp(
        (double) n_ff * target_pc_ratio,
        (double) granularity,
        (double) max_width);
    int64_t low_width =
        (int64_t) std::floor(
            raw_width / granularity) *
        granularity;
    int64_t high_width =
        (int64_t) std::ceil(
            raw_width / granularity) *
        granularity;
    low_width = std::clamp<int64_t>(
        low_width, granularity, max_width);
    high_width = std::clamp<int64_t>(
        high_width, granularity, max_width);

    if (low_width == high_width) {
        return (float) (
            (double) low_width / (double) n_ff);
    }

    const double high_fraction = std::clamp(
        (raw_width - low_width) /
            (double) (high_width - low_width),
        0.0, 1.0);
    const int high_layers = std::clamp(
        (int) std::llround(
            high_fraction * tensor_layers),
        0, tensor_layers);

    const int high_before =
        (tensor_layer_index * high_layers) /
        tensor_layers;
    const int high_after =
        ((tensor_layer_index + 1) * high_layers) /
        tensor_layers;
    const int64_t width =
        high_after > high_before ?
            high_width : low_width;
    return (float) (
        (double) width / (double) n_ff);
}

static bool llama_hybrid_profile_ffn_point(const llama_hybrid_ffn_desc & desc,
                                           ggml_backend_t                backend,
                                           int                           backend_index,
                                           int                           tokens,
                                           float                         local_ratio,
                                           double &                      result_ms,
                                           size_t &                      runtime_bytes) {
    const float   pc_ratio   = backend_index == 0 ? local_ratio : 1.0f - local_ratio;
    const int64_t n_ff_shard = llama_hybrid_ffn_shard_size(desc.n_ff, desc.down_type, pc_ratio, backend_index);
    if (n_ff_shard <= 0) {
        LLAMA_LOG_ERROR("%s: empty FFN shard for backend=%d local_ratio=%.2f\n", __func__, backend_index, local_ratio);
        return false;
    }

    static constexpr size_t graph_size = 16;
    const ggml_init_params  params     = {
        /*.mem_size   =*/32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        LLAMA_LOG_ERROR("%s: failed to create FFN context\n", __func__);
        return false;
    }

    ggml_tensor * input  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, desc.n_embd, tokens);
    ggml_tensor * w_gate = ggml_new_tensor_2d(ctx.get(), desc.gate_type, desc.n_embd, n_ff_shard);
    ggml_tensor * w_up   = ggml_new_tensor_2d(ctx.get(), desc.up_type, desc.n_embd, n_ff_shard);
    ggml_tensor * w_down = ggml_new_tensor_2d(ctx.get(), desc.down_type, n_ff_shard, desc.n_embd);

    ggml_tensor * gate   = ggml_mul_mat(ctx.get(), w_gate, input);
    gate                 = ggml_silu(ctx.get(), gate);
    ggml_tensor * up     = ggml_mul_mat(ctx.get(), w_up, input);
    ggml_tensor * hidden = ggml_mul(ctx.get(), gate, up);
    ggml_tensor * output = ggml_mul_mat(ctx.get(), w_down, hidden);

    ggml_cgraph *                graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_probe_uid{ uint64_t(1) << 62 };
    graph->uid = next_probe_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, output);

    if (!ggml_backend_supports_op(backend, gate) || !ggml_backend_supports_op(backend, up) ||
        !ggml_backend_supports_op(backend, hidden) || !ggml_backend_supports_op(backend, output)) {
        LLAMA_LOG_ERROR("%s: backend %s does not support synthetic FFN graph\n", __func__, ggml_backend_name(backend));
        return false;
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR("%s: failed to allocate synthetic FFN tensors on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    const size_t total_buffer = ggml_backend_buffer_get_size(buffer.get());
    size_t       weight_bytes = 0;
    if (!llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(w_gate)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(w_up)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(w_down))) {
        return false;
    }
    runtime_bytes = total_buffer > weight_bytes ? total_buffer - weight_bytes : 0;

    llama_hybrid_graph_timing timing;
    if (!llama_hybrid_profile_graph_timing(backend, graph, timing)) {
        LLAMA_LOG_ERROR("%s: FFN graph failed on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }

    const bool is_rpc = llama_hybrid_rpc_get_proc_address(backend, GGML_BACKEND_RPC_FENCE_PROC) != nullptr;
    result_ms         = is_rpc ? timing.compute_est_ms : timing.wall_ms;
    return true;
}

bool llama_hybrid_profile_ffn(llama_hybrid_profile &        profile,
                              const llama_hybrid_ffn_desc & desc,
                              ggml_backend_t                cpu_backend,
                              ggml_backend_t                phone_backend,
                              bool htp_only_profile) {
    if (cpu_backend == nullptr || phone_backend == nullptr || desc.n_embd <= 0 || desc.n_ff <= 0 ||
        desc.gate_type < 0 || desc.gate_type >= GGML_TYPE_COUNT || desc.up_type < 0 ||
        desc.up_type >= GGML_TYPE_COUNT || desc.down_type < 0 || desc.down_type >= GGML_TYPE_COUNT) {
        LLAMA_LOG_ERROR("%s: invalid FFN profile arguments\n", __func__);
        return false;
    }

    std::vector<int> chunk_tokens = llama_hybrid_probe_chunk_tokens(profile);
    chunk_tokens.push_back(1);
    std::sort(chunk_tokens.begin(), chunk_tokens.end());
    chunk_tokens.erase(std::unique(chunk_tokens.begin(), chunk_tokens.end()), chunk_tokens.end());
    if (chunk_tokens.empty()) {
        LLAMA_LOG_ERROR("%s: no valid chunk candidates\n", __func__);
        return false;
    }
    if (profile.n_embd != 0 && profile.n_embd != desc.n_embd) {
        LLAMA_LOG_ERROR("%s: profile n_embd=%d does not match FFN n_embd=%" PRId64 "\n", __func__, profile.n_embd,
                        desc.n_embd);
        return false;
    }

    profile.n_embd                     = (int) desc.n_embd;
    profile.n_ff                       = (int) desc.n_ff;
    profile.ffn_shard_granularity      = std::lcm<int64_t>(ggml_blck_size(desc.down_type), 128);
    profile.ffn_weight_bytes_per_layer = desc.weight_bytes;
    llama_hybrid_update_weight_bytes(profile);
    profile.cpu_ffn.clear();
    profile.phone_ffn.clear();

    if (profile.rpc_fence_ms <= 0.0) {
        if (!llama_hybrid_profile_rpc_fence(phone_backend, profile.rpc_fence_ms)) {
            return false;
        }
    }
    LLAMA_LOG_INFO("[HYBRID_PROFILE_COMPUTE] backend=%s kind=rpc_fence ms=%.3f\n", ggml_backend_name(phone_backend),
                   profile.rpc_fence_ms);

    for (const int tokens : chunk_tokens) {
        for (const float requested_local_ratio : LLAMA_HYBRID_FFN_RATIO_PROBES) {
            const int64_t cpu_local_ff = llama_hybrid_ffn_shard_size(desc.n_ff, desc.down_type,
                                                                      requested_local_ratio, 0);
            if (cpu_local_ff <= 0) {
                continue;
            }
            const float cpu_ratio_eff = (float) ((double) cpu_local_ff / (double) desc.n_ff);

            double cpu_ms;
            size_t cpu_runtime_bytes;
            if (!llama_hybrid_profile_ffn_point(desc, cpu_backend, 0, tokens, requested_local_ratio,
                                                cpu_ms, cpu_runtime_bytes)) {
                return false;
            }
            profile.cpu_ffn.push_back({ tokens, cpu_ratio_eff, cpu_local_ff, cpu_ms, cpu_runtime_bytes });
            LLAMA_LOG_INFO(
                "[HYBRID_PROFILE_COMPUTE] backend=%s kind=ffn tokens=%d local_ratio=%.5f local_ff=%" PRId64
                " ms=%.3f runtime_bytes=%zu\n",
                ggml_backend_name(cpu_backend), tokens, cpu_ratio_eff, cpu_local_ff, cpu_ms, cpu_runtime_bytes);

            // The RPC-visible CPU is a transport in HTP-only mode.
            // Never benchmark its synthetic FFN as if it ran on HTP.
            if (htp_only_profile) { continue; }
            const float pc_ratio_for_phone = 1.0f - requested_local_ratio;
            const int64_t phone_local_ff = llama_hybrid_ffn_shard_size(desc.n_ff, desc.down_type,
                                                                        pc_ratio_for_phone, 1);
            if (phone_local_ff <= 0) {
                continue;
            }
            const float phone_ratio_eff = (float) ((double) phone_local_ff / (double) desc.n_ff);

            double phone_ms;
            size_t phone_runtime_bytes;
            if (!llama_hybrid_profile_ffn_point(desc, phone_backend, 1, tokens, requested_local_ratio,
                                                phone_ms, phone_runtime_bytes)) {
                return false;
            }
            profile.phone_ffn.push_back({ tokens, phone_ratio_eff, phone_local_ff, phone_ms, phone_runtime_bytes });
            LLAMA_LOG_INFO(
                "[HYBRID_PROFILE_COMPUTE] backend=%s kind=ffn tokens=%d local_ratio=%.5f local_ff=%" PRId64
                " ms=%.3f runtime_bytes=%zu\n",
                ggml_backend_name(phone_backend), tokens, phone_ratio_eff, phone_local_ff, phone_ms,
                phone_runtime_bytes);
        }
    }
    return true;
}


static bool llama_hybrid_profile_moe_ffn_point(
        const llama_hybrid_moe_desc & desc,
        ggml_backend_t                backend,
        int                           backend_index,
        int                           tokens,
        float                         local_ratio,
        double &                      result_ms,
        size_t &                      runtime_bytes,
        double *                      result_prepare_ms = nullptr) {
    if (backend == nullptr || tokens <= 0 || desc.n_embd <= 0 || desc.n_ff_exp <= 0 ||
        desc.n_expert <= 0 || desc.n_expert_used <= 0 || desc.n_expert_used > desc.n_expert) {
        return false;
    }

    const float pc_ratio = backend_index == 0 ? local_ratio : 1.0f - local_ratio;
    const int64_t n_ff_shard = llama_hybrid_ffn_shard_size(
        desc.n_ff_exp, desc.down_exps_type, pc_ratio, backend_index);
    if (n_ff_shard <= 0) {
        LLAMA_LOG_ERROR(
            "%s: empty MoE FFN shard backend=%d local_ratio=%.3f\n",
            __func__, backend_index, local_ratio);
        return false;
    }

    static constexpr size_t graph_size = 128;
    const ggml_init_params params = {
        /*.mem_size   =*/256 * ggml_tensor_overhead() +
                         ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    const int64_t k = desc.n_expert_used;
    ggml_tensor * input = ggml_new_tensor_2d(
        ctx.get(), GGML_TYPE_F32, desc.n_embd, tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(
        ctx.get(), GGML_TYPE_I32, k, tokens);
    ggml_tensor * mix_weights = ggml_new_tensor_3d(
        ctx.get(), GGML_TYPE_F32, 1, k, tokens);

    ggml_tensor * w_gate = ggml_new_tensor_3d(
        ctx.get(), desc.gate_exps_type, desc.n_embd, n_ff_shard, desc.n_expert);
    ggml_tensor * w_up = ggml_new_tensor_3d(
        ctx.get(), desc.up_exps_type, desc.n_embd, n_ff_shard, desc.n_expert);
    ggml_tensor * w_down = ggml_new_tensor_3d(
        ctx.get(), desc.down_exps_type, n_ff_shard, desc.n_embd, desc.n_expert);

    // OpenCL Adreno MoE dispatch identifies expert weights by the same naming
    // convention used by real model tensors. Keep synthetic HYBRID_PROFILE
    // weights named as ffn_*_exps so RPC graph serialization does not turn
    // them into anonymous leaf_N tensors and accidentally bypass the Q4_K/
    // Q5_K/Q6_K MoE kernels.
    ggml_set_name(w_gate, "ffn_gate_exps_probe");
    ggml_set_name(w_up,   "ffn_up_exps_probe");
    ggml_set_name(w_down, "ffn_down_exps_probe");

    ggml_tensor * input3 = ggml_reshape_3d(
        ctx.get(), input, desc.n_embd, 1, tokens);
    ggml_tensor * gate = ggml_mul_mat_id(ctx.get(), w_gate, input3, ids);
    gate = ggml_silu(ctx.get(), gate);
    ggml_tensor * up = ggml_mul_mat_id(ctx.get(), w_up, input3, ids);
    ggml_tensor * hidden = ggml_mul(ctx.get(), gate, up);
    ggml_tensor * experts = ggml_mul_mat_id(ctx.get(), w_down, hidden, ids);
    experts = ggml_mul(ctx.get(), experts, mix_weights);

    std::vector<ggml_tensor *> expert_views;
    expert_views.reserve((size_t) k);
    for (int64_t ie = 0; ie < k; ++ie) {
        expert_views.push_back(ggml_view_2d(
            ctx.get(), experts, desc.n_embd, tokens,
            experts->nb[2], ie * experts->nb[1]));
    }

    ggml_tensor * output = expert_views.front();
    for (size_t ie = 1; ie < expert_views.size(); ++ie) {
        output = ggml_add(ctx.get(), output, expert_views[ie]);
    }
    if (k == 1) {
        output = ggml_cont(ctx.get(), output);
    }

    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_moe_probe_uid{
        (uint64_t(1) << 62) | (uint64_t(1) << 58)
    };
    graph->uid = next_moe_probe_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, output);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR(
                "%s: backend=%s unsupported MoE expert op=%s node=%s\n",
                __func__, ggml_backend_name(backend),
                ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR(
            "%s: failed to allocate MoE expert probe on %s\n",
            __func__, ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    std::vector<int32_t> ids_data((size_t) k * (size_t) tokens);
    for (int t = 0; t < tokens; ++t) {
        for (int64_t ie = 0; ie < k; ++ie) {
            ids_data[(size_t) t * (size_t) k + (size_t) ie] =
                (int32_t) (((int64_t) t * k + ie) % desc.n_expert);
        }
    }
    ggml_backend_tensor_set(
        ids, ids_data.data(), 0, ids_data.size() * sizeof(ids_data[0]));

    std::vector<float> mix_data((size_t) k * (size_t) tokens, 1.0f / (float) k);
    ggml_backend_tensor_set(
        mix_weights, mix_data.data(), 0, mix_data.size() * sizeof(mix_data[0]));

    const size_t total_buffer = ggml_backend_buffer_get_size(buffer.get());
    size_t weight_bytes = 0;
    if (!llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(w_gate)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(w_up)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(w_down))) {
        return false;
    }
    runtime_bytes = total_buffer > weight_bytes ? total_buffer - weight_bytes : 0;

    llama_hybrid_graph_timing timing;
    if (!llama_hybrid_profile_graph_timing(backend, graph, timing)) {
        LLAMA_LOG_ERROR(
            "%s: MoE expert graph failed on %s\n",
            __func__, ggml_backend_name(backend));
        return false;
    }

    const bool is_rpc =
        llama_hybrid_rpc_get_proc_address(
            backend, GGML_BACKEND_RPC_FENCE_PROC) != nullptr;
    result_ms = is_rpc ? timing.compute_est_ms : timing.wall_ms;
    if (result_prepare_ms != nullptr) {
        *result_prepare_ms = timing.prepare_ms;
    }
    return true;
}

static bool llama_hybrid_profile_moe_decode_ratio_block_point(
        const llama_hybrid_moe_desc & desc,
        ggml_backend_t                backend,
        int                           backend_index,
        float                         pc_ratio,
        int                           n_layers,
        llama_hybrid_graph_timing &   timing) {
    if (backend == nullptr ||
        (backend_index != 0 && backend_index != 1) ||
        pc_ratio <= 0.0f || pc_ratio >= 1.0f ||
        n_layers <= 0 ||
        desc.n_embd <= 0 || desc.n_ff_exp <= 0 ||
        desc.n_expert <= 0 || desc.n_expert_used <= 0 ||
        desc.n_expert_used > desc.n_expert) {
        return false;
    }

    const int64_t n_ff_shard = llama_hybrid_ffn_shard_size(
        desc.n_ff_exp, desc.down_exps_type,
        pc_ratio, backend_index);
    if (n_ff_shard <= 0) {
        return false;
    }

    const int tokens = 1;
    const int64_t k = desc.n_expert_used;
    const size_t graph_size =
        (size_t) n_layers * 64 + 32;
    const size_t tensor_budget =
        128 + (size_t) n_layers * 96;
    const ggml_init_params params = {
        /*.mem_size   =*/tensor_budget * ggml_tensor_overhead() +
                         ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * cur = ggml_new_tensor_2d(
        ctx.get(), GGML_TYPE_F32, desc.n_embd, tokens);

    for (int il = 0; il < n_layers; ++il) {
        ggml_tensor * router_w = ggml_new_tensor_2d(
            ctx.get(), desc.router_type,
            desc.n_embd, desc.n_expert);
        ggml_tensor * w_gate = ggml_new_tensor_3d(
            ctx.get(), desc.gate_exps_type,
            desc.n_embd, n_ff_shard, desc.n_expert);
        ggml_tensor * w_up = ggml_new_tensor_3d(
            ctx.get(), desc.up_exps_type,
            desc.n_embd, n_ff_shard, desc.n_expert);
        ggml_tensor * w_down = ggml_new_tensor_3d(
            ctx.get(), desc.down_exps_type,
            n_ff_shard, desc.n_embd, desc.n_expert);

        ggml_set_name(w_gate, "ffn_gate_exps_probe");
        ggml_set_name(w_up,   "ffn_up_exps_probe");
        ggml_set_name(w_down, "ffn_down_exps_probe");

        ggml_tensor * logits =
            ggml_mul_mat(ctx.get(), router_w, cur);
        ggml_tensor * probs =
            ggml_soft_max(ctx.get(), logits);
        ggml_tensor * selected =
            ggml_argsort_top_k(ctx.get(), probs, (int) k);

        probs = ggml_reshape_3d(
            ctx.get(), probs, 1, desc.n_expert, tokens);
        ggml_tensor * mix_weights =
            ggml_get_rows(ctx.get(), probs, selected);
        mix_weights = ggml_reshape_2d(
            ctx.get(), mix_weights, k, tokens);
        ggml_tensor * weights_sum =
            ggml_sum_rows(ctx.get(), mix_weights);
        weights_sum = ggml_clamp(
            ctx.get(), weights_sum, 6.103515625e-5f, INFINITY);
        mix_weights =
            ggml_div(ctx.get(), mix_weights, weights_sum);
        mix_weights = ggml_reshape_3d(
            ctx.get(), mix_weights, 1, k, tokens);

        ggml_tensor * input3 = ggml_reshape_3d(
            ctx.get(), cur, desc.n_embd, 1, tokens);
        ggml_tensor * gate =
            ggml_mul_mat_id(ctx.get(), w_gate, input3, selected);
        gate = ggml_silu(ctx.get(), gate);
        ggml_tensor * up =
            ggml_mul_mat_id(ctx.get(), w_up, input3, selected);
        ggml_tensor * hidden =
            ggml_mul(ctx.get(), gate, up);
        ggml_tensor * experts =
            ggml_mul_mat_id(ctx.get(), w_down, hidden, selected);
        experts = ggml_mul(ctx.get(), experts, mix_weights);

        std::vector<ggml_tensor *> expert_views;
        expert_views.reserve((size_t) k);
        for (int64_t ie = 0; ie < k; ++ie) {
            expert_views.push_back(ggml_view_2d(
                ctx.get(), experts, desc.n_embd, tokens,
                experts->nb[2], ie * experts->nb[1]));
        }

        ggml_tensor * branch = expert_views.front();
        for (size_t ie = 1; ie < expert_views.size(); ++ie) {
            branch = ggml_add(
                ctx.get(), branch, expert_views[ie]);
        }
        if (k == 1) {
            branch = ggml_cont(ctx.get(), branch);
        }

        cur = branch;
    }

    ggml_cgraph * graph =
        ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_decode_ratio_uid{
        (uint64_t(1) << 62) | (uint64_t(1) << 54)
    };
    graph->uid =
        next_decode_ratio_uid.fetch_add(
            1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, cur);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR(
                "%s: backend=%s R=%.5f layers=%d unsupported "
                "op=%s node=%s\n",
                __func__, ggml_backend_name(backend),
                pc_ratio, n_layers,
                ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR(
            "%s: allocation failed backend=%s R=%.5f layers=%d\n",
            __func__, ggml_backend_name(backend),
            pc_ratio, n_layers);
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    if (!llama_hybrid_profile_graph_timing(
            backend, graph, timing)) {
        LLAMA_LOG_ERROR(
            "%s: execution failed backend=%s R=%.5f layers=%d\n",
            __func__, ggml_backend_name(backend),
            pc_ratio, n_layers);
        return false;
    }
    return true;
}

static bool llama_hybrid_profile_moe_router_point(
        const llama_hybrid_attn_desc & attn_desc,
        const llama_hybrid_moe_desc &  moe_desc,
        ggml_backend_t                 backend,
        int                            tokens,
        double &                       result_ms,
        double *                       result_prepare_ms = nullptr);

bool llama_hybrid_profile_moe_ffn(
        llama_hybrid_profile &         profile,
        const llama_hybrid_moe_desc &  desc,
        const llama_hybrid_attn_desc & attn_desc,
        ggml_backend_t                 cpu_backend,
        ggml_backend_t                 phone_backend) {
    if (cpu_backend == nullptr || phone_backend == nullptr ||
        desc.n_embd <= 0 || desc.n_ff_exp <= 0 ||
        desc.n_expert <= 0 || desc.n_expert_used <= 0 ||
        desc.gate_exps_type < 0 || desc.gate_exps_type >= GGML_TYPE_COUNT ||
        desc.up_exps_type < 0 || desc.up_exps_type >= GGML_TYPE_COUNT ||
        desc.down_exps_type < 0 || desc.down_exps_type >= GGML_TYPE_COUNT) {
        LLAMA_LOG_ERROR("%s: invalid MoE profile arguments\n", __func__);
        return false;
    }

    std::vector<int> chunk_tokens =
        llama_hybrid_probe_chunk_tokens(profile);
    chunk_tokens.push_back(1);
    std::sort(chunk_tokens.begin(), chunk_tokens.end());
    chunk_tokens.erase(std::unique(chunk_tokens.begin(), chunk_tokens.end()), chunk_tokens.end());
    if (chunk_tokens.empty()) {
        return false;
    }

    profile.n_embd = (int) desc.n_embd;
    profile.n_ff = (int) desc.n_ff_exp;
    profile.ffn_shard_granularity =
        std::lcm<int64_t>(ggml_blck_size(desc.down_exps_type), 128);
    profile.ffn_weight_bytes_per_layer = desc.weight_bytes;
    llama_hybrid_update_weight_bytes(profile);
    profile.cpu_ffn.clear();
    profile.phone_ffn.clear();
    profile.decode_ratio_blocks.clear();

    if (profile.rpc_fence_ms <= 0.0 &&
        !llama_hybrid_profile_rpc_fence(
            phone_backend, profile.rpc_fence_ms)) {
        return false;
    }

    for (const int tokens : chunk_tokens) {
        std::set<int64_t> seen_cpu_ff;
        std::set<int64_t> seen_phone_ff;

        double cpu_router_ms = 0.0;
        double phone_router_ms = 0.0;
        double cpu_router_prepare_ms = 0.0;
        double phone_router_prepare_ms = 0.0;
        if (!llama_hybrid_profile_moe_router_point(
                attn_desc, desc, cpu_backend, tokens,
                cpu_router_ms, &cpu_router_prepare_ms) ||
            !llama_hybrid_profile_moe_router_point(
                attn_desc, desc, phone_backend, tokens,
                phone_router_ms, &phone_router_prepare_ms)) {
            return false;
        }

        for (const float requested_local_ratio :
             LLAMA_HYBRID_FFN_RATIO_PROBES) {
            const int64_t cpu_local_ff = llama_hybrid_ffn_shard_size(
                desc.n_ff_exp, desc.down_exps_type,
                requested_local_ratio, 0);
            if (cpu_local_ff > 0 && seen_cpu_ff.insert(cpu_local_ff).second) {
                const float cpu_ratio_eff =
                    (float) ((double) cpu_local_ff / (double) desc.n_ff_exp);
                double cpu_ms = 0.0;
                double cpu_prepare_ms = 0.0;
                size_t cpu_runtime_bytes = 0;
                if (!llama_hybrid_profile_moe_ffn_point(
                        desc, cpu_backend, 0, tokens,
                        requested_local_ratio,
                        cpu_ms, cpu_runtime_bytes,
                        &cpu_prepare_ms)) {
                    return false;
                }
                const double cpu_branch_ms = cpu_router_ms + cpu_ms;
                const double cpu_branch_prepare_ms =
                    cpu_router_prepare_ms + cpu_prepare_ms;
                profile.cpu_ffn.push_back({
                    tokens, cpu_ratio_eff, cpu_local_ff,
                    cpu_branch_ms, cpu_runtime_bytes,
                    cpu_branch_prepare_ms
                });
                LLAMA_LOG_INFO(
                    "[HYBRID_PROFILE_COMPUTE] backend=%s kind=moe_branch "
                    "tokens=%d topk=%" PRId64 " local_ratio=%.5f "
                    "local_ff=%" PRId64 " router_ms=%.3f expert_ms=%.3f "
                    "total_ms=%.3f runtime_bytes=%zu\n",
                    ggml_backend_name(cpu_backend), tokens,
                    desc.n_expert_used, cpu_ratio_eff,
                    cpu_local_ff, cpu_router_ms, cpu_ms,
                    cpu_branch_ms, cpu_runtime_bytes);
            }

            const float pc_ratio_for_phone =
                1.0f - requested_local_ratio;
            const int64_t phone_local_ff =
                llama_hybrid_ffn_shard_size(
                    desc.n_ff_exp, desc.down_exps_type,
                    pc_ratio_for_phone, 1);
            if (phone_local_ff > 0 && seen_phone_ff.insert(phone_local_ff).second) {
                const float phone_ratio_eff =
                    (float) ((double) phone_local_ff /
                             (double) desc.n_ff_exp);
                double phone_ms = 0.0;
                double phone_prepare_ms = 0.0;
                size_t phone_runtime_bytes = 0;
                if (!llama_hybrid_profile_moe_ffn_point(
                        desc, phone_backend, 1, tokens,
                        requested_local_ratio,
                        phone_ms, phone_runtime_bytes,
                        &phone_prepare_ms)) {
                    return false;
                }
                const double phone_branch_ms = phone_router_ms + phone_ms;
                const double phone_branch_prepare_ms =
                    phone_router_prepare_ms + phone_prepare_ms;
                profile.phone_ffn.push_back({
                    tokens, phone_ratio_eff, phone_local_ff,
                    phone_branch_ms, phone_runtime_bytes,
                    phone_branch_prepare_ms
                });
                LLAMA_LOG_INFO(
                    "[HYBRID_PROFILE_COMPUTE] backend=%s kind=moe_branch "
                    "tokens=%d topk=%" PRId64 " local_ratio=%.5f "
                    "local_ff=%" PRId64 " router_ms=%.3f expert_ms=%.3f "
                    "total_ms=%.3f runtime_bytes=%zu\n",
                    ggml_backend_name(phone_backend), tokens,
                    desc.n_expert_used, phone_ratio_eff,
                    phone_local_ff, phone_router_ms, phone_ms,
                    phone_branch_ms, phone_runtime_bytes);
            }
        }
    }

    std::vector<float> decode_pc_ratios;
    for (const auto & point : profile.cpu_ffn) {
        if (point.tokens == 1 &&
            point.local_ratio > 0.0f &&
            point.local_ratio < 1.0f) {
            decode_pc_ratios.push_back(point.local_ratio);
        }
    }
    std::sort(decode_pc_ratios.begin(), decode_pc_ratios.end());
    decode_pc_ratios.erase(
        std::unique(
            decode_pc_ratios.begin(),
            decode_pc_ratios.end(),
            [](float a, float b) {
                return std::fabs(a - b) < 1e-4f;
            }),
        decode_pc_ratios.end());

    for (const float pc_ratio : decode_pc_ratios) {
        llama_hybrid_graph_timing cpu_timing;
        llama_hybrid_graph_timing phone_timing;
        const bool cpu_ok =
            llama_hybrid_profile_moe_decode_ratio_block_point(
                desc, cpu_backend, 0, pc_ratio,
                LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
                cpu_timing);
        const bool phone_ok =
            llama_hybrid_profile_moe_decode_ratio_block_point(
                desc, phone_backend, 1, pc_ratio,
                LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
                phone_timing);
        if (!cpu_ok || !phone_ok) {
            LLAMA_LOG_DEBUG(
                "[HYBRID_PROFILE_DECODE_RATIO_BLOCK] R=%.5f layers=%d "
                "status=SKIP cpu_ok=%d phone_ok=%d\n",
                pc_ratio,
                LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
                cpu_ok ? 1 : 0,
                phone_ok ? 1 : 0);
            continue;
        }

        profile.decode_ratio_blocks.push_back({
            pc_ratio,
            LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
            cpu_timing.wall_ms,
            phone_timing.wall_ms,
            phone_timing.compute_est_ms,
        });

        LLAMA_LOG_DEBUG(
            "[HYBRID_PROFILE_DECODE_RATIO_BLOCK] R=%.5f layers=%d "
            "cpu_total_ms=%.3f cpu_per_layer_ms=%.3f "
            "phone_wall_total_ms=%.3f phone_wall_per_layer_ms=%.3f "
            "phone_compute_total_ms=%.3f phone_compute_per_layer_ms=%.3f\n",
            pc_ratio,
            LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
            cpu_timing.wall_ms,
            cpu_timing.wall_ms /
                LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
            phone_timing.wall_ms,
            phone_timing.wall_ms /
                LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS,
            phone_timing.compute_est_ms,
            phone_timing.compute_est_ms /
                LLAMA_HYBRID_DECODE_RATIO_BLOCK_LAYERS);
    }

    return !profile.cpu_ffn.empty() && !profile.phone_ffn.empty();
}

static bool llama_hybrid_profile_attn_point(const llama_hybrid_attn_desc & desc,
                                            ggml_backend_t                 backend,
                                            int                            tokens,
                                            int                            kv_tokens,
                                            double &                       result_ms,
                                            size_t &                       runtime_bytes,
                                            double *                       result_prepare_ms = nullptr) {
    if (backend == nullptr || tokens <= 0 || kv_tokens <= 0) {
        return false;
    }
    if (kv_tokens != tokens) {
        LLAMA_LOG_ERROR("%s: full attention probe requires kv_tokens == tokens\n", __func__);
        return false;
    }
    if (desc.n_embd <= 0 || desc.n_head <= 0 || desc.n_head_kv <= 0 || desc.q_dim % desc.n_head != 0 ||
        desc.k_dim % desc.n_head_kv != 0 || desc.v_dim % desc.n_head_kv != 0 ||
        desc.rope_type == LLAMA_ROPE_TYPE_NONE || desc.n_rot <= 0 || desc.n_ctx_orig <= 0 || desc.freq_base <= 0.0f ||
        desc.freq_scale <= 0.0f) {
        return false;
    }

    const int64_t head_dim_q = desc.q_dim / desc.n_head;
    const int64_t head_dim_k = desc.k_dim / desc.n_head_kv;
    const int64_t head_dim_v = desc.v_dim / desc.n_head_kv;
    if (head_dim_q != head_dim_k || desc.o_in_dim != head_dim_v * desc.n_head) {
        return false;
    }

    static constexpr size_t graph_size = 64;
    const ggml_init_params  params     = {
        /*.mem_size   =*/128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * input       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, desc.n_embd, tokens);
    ggml_tensor * attn_norm_w = ggml_new_tensor_1d(ctx.get(), desc.attn_norm_type, desc.n_embd);
    ggml_tensor * wq          = ggml_new_tensor_2d(ctx.get(), desc.q_type, desc.n_embd, desc.q_dim);
    ggml_tensor * wk          = ggml_new_tensor_2d(ctx.get(), desc.k_type, desc.n_embd, desc.k_dim);
    ggml_tensor * wv          = ggml_new_tensor_2d(ctx.get(), desc.v_type, desc.n_embd, desc.v_dim);
    ggml_tensor * wo          = ggml_new_tensor_2d(ctx.get(), desc.o_type, desc.o_in_dim, desc.n_embd);

    ggml_tensor * norm = ggml_rms_norm(ctx.get(), input, desc.rms_eps);
    norm               = ggml_mul(ctx.get(), norm, attn_norm_w);

    ggml_tensor * q = ggml_mul_mat(ctx.get(), wq, norm);
    ggml_tensor * k = ggml_mul_mat(ctx.get(), wk, norm);
    ggml_tensor * v = ggml_mul_mat(ctx.get(), wv, norm);

    q = ggml_reshape_3d(ctx.get(), q, head_dim_q, desc.n_head, tokens);
    k = ggml_reshape_3d(ctx.get(), k, head_dim_k, desc.n_head_kv, tokens);
    v = ggml_reshape_3d(ctx.get(), v, head_dim_v, desc.n_head_kv, tokens);

    ggml_tensor * q_norm_w = nullptr;
    ggml_tensor * k_norm_w = nullptr;
    if (desc.has_q_norm) {
        q_norm_w = ggml_new_tensor_1d(ctx.get(), desc.q_norm_type, head_dim_q);
        q        = ggml_rms_norm(ctx.get(), q, desc.rms_eps);
        q        = ggml_mul(ctx.get(), q, q_norm_w);
    }
    if (desc.has_k_norm) {
        k_norm_w = ggml_new_tensor_1d(ctx.get(), desc.k_norm_type, head_dim_k);
        k        = ggml_rms_norm(ctx.get(), k, desc.rms_eps);
        k        = ggml_mul(ctx.get(), k, k_norm_w);
    }

    ggml_tensor * pos = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
    q = ggml_rope_ext(ctx.get(), q, pos, nullptr, desc.n_rot, (int) desc.rope_type, desc.n_ctx_orig, desc.freq_base,
                      desc.freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_ext(ctx.get(), k, pos, nullptr, desc.n_rot, (int) desc.rope_type, desc.n_ctx_orig, desc.freq_base,
                      desc.freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);

    q = ggml_permute(ctx.get(), q, 0, 2, 1, 3);
    k = ggml_permute(ctx.get(), k, 0, 2, 1, 3);
    v = ggml_permute(ctx.get(), v, 0, 2, 1, 3);
    k = ggml_cast(ctx.get(), k, GGML_TYPE_F16);
    v = ggml_cast(ctx.get(), v, GGML_TYPE_F16);

    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, kv_tokens, tokens);

    const float   kq_scale = 1.0f / std::sqrt((float) head_dim_q);
    ggml_tensor * attn     = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
    attn = ggml_reshape_2d(ctx.get(), attn, desc.o_in_dim, tokens);

    ggml_tensor * output = ggml_mul_mat(ctx.get(), wo, attn);
    output               = ggml_add(ctx.get(), output, input);

    ggml_cgraph *                graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_attn_probe_uid{ uint64_t(1) << 61 };
    graph->uid = next_attn_probe_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, output);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR("%s: backend=%s does not support attention op=%s node=%s\n", __func__,
                            ggml_backend_name(backend), ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR("%s: failed to allocate attention probe on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    const size_t total_buffer = ggml_backend_buffer_get_size(buffer.get());
    size_t       weight_bytes = 0;
    if (!llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(attn_norm_w)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(wq)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(wk)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(wv)) ||
        !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(wo)) ||
        (q_norm_w != nullptr && !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(q_norm_w))) ||
        (k_norm_w != nullptr && !llama_hybrid_add_bytes(weight_bytes, ggml_nbytes(k_norm_w)))) {
        return false;
    }
    runtime_bytes = total_buffer > weight_bytes ? total_buffer - weight_bytes : 0;

    std::vector<int32_t> pos_data(tokens);
    for (int i = 0; i < tokens; ++i) {
        pos_data[i] = i;
    }
    ggml_backend_tensor_set(pos, pos_data.data(), 0, ggml_nbytes(pos));

    std::vector<ggml_fp16_t> mask_data((size_t) kv_tokens * (size_t) tokens);
    const float              neg_inf = -std::numeric_limits<float>::infinity();
    for (int iq = 0; iq < tokens; ++iq) {
        for (int ik = 0; ik < kv_tokens; ++ik) {
            const float value                                         = ik <= iq ? 0.0f : neg_inf;
            mask_data[(size_t) iq * (size_t) kv_tokens + (size_t) ik] = ggml_fp32_to_fp16(value);
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    llama_hybrid_graph_timing timing;
    if (!llama_hybrid_profile_graph_timing(backend, graph, timing)) {
        LLAMA_LOG_ERROR("%s: attention graph failed on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }

    const bool is_rpc = llama_hybrid_rpc_get_proc_address(backend, GGML_BACKEND_RPC_FENCE_PROC) != nullptr;
    result_ms         = is_rpc ? timing.compute_est_ms : timing.wall_ms;
    if (result_prepare_ms != nullptr) {
        *result_prepare_ms = timing.prepare_ms;
    }
    return true;
}

static bool llama_hybrid_profile_attn_kv_kernel_point(const llama_hybrid_attn_desc & desc,
                                                      ggml_backend_t                 backend,
                                                      int                            tokens,
                                                      int                            kv_tokens,
                                                      double &                       result_ms,
                                                      size_t &                       runtime_bytes) {
    if (backend == nullptr || tokens <= 0 || kv_tokens < tokens || desc.n_head <= 0 || desc.n_head_kv <= 0 ||
        desc.q_dim % desc.n_head != 0 || desc.k_dim % desc.n_head_kv != 0 || desc.v_dim % desc.n_head_kv != 0) {
        return false;
    }

    const int64_t head_dim_q = desc.q_dim / desc.n_head;
    const int64_t head_dim_k = desc.k_dim / desc.n_head_kv;
    const int64_t head_dim_v = desc.v_dim / desc.n_head_kv;
    if (head_dim_q != head_dim_k) {
        return false;
    }

    static constexpr size_t graph_size = 16;
    const ggml_init_params  params     = {
        /*.mem_size   =*/32 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * q    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, head_dim_q, tokens, desc.n_head);
    ggml_tensor * k    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, head_dim_k, kv_tokens, desc.n_head_kv);
    ggml_tensor * v    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, head_dim_v, kv_tokens, desc.n_head_kv);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, kv_tokens, tokens);

    const float   kq_scale = 1.0f / std::sqrt((float) head_dim_q);
    ggml_tensor * attn     = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);

    ggml_cgraph *                graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_attn_kv_probe_uid{ (uint64_t(1) << 60) | (uint64_t(1) << 59) };
    graph->uid = next_attn_kv_probe_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, attn);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR("%s: backend=%s does not support attention KV op=%s node=%s\n", __func__,
                            ggml_backend_name(backend), ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR("%s: failed to allocate attention KV probe on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    const size_t total_buffer = ggml_backend_buffer_get_size(buffer.get());
    size_t       persistent_kv = 0;
    if (!llama_hybrid_add_bytes(persistent_kv, ggml_nbytes(k)) ||
        !llama_hybrid_add_bytes(persistent_kv, ggml_nbytes(v))) {
        return false;
    }
    runtime_bytes = total_buffer > persistent_kv ? total_buffer - persistent_kv : 0;

    const int                past_tokens = kv_tokens - tokens;
    std::vector<ggml_fp16_t> mask_data((size_t) kv_tokens * (size_t) tokens);
    const float              neg_inf = -std::numeric_limits<float>::infinity();
    for (int iq = 0; iq < tokens; ++iq) {
        for (int ik = 0; ik < kv_tokens; ++ik) {
            const float value                                         = ik <= past_tokens + iq ? 0.0f : neg_inf;
            mask_data[(size_t) iq * (size_t) kv_tokens + (size_t) ik] = ggml_fp32_to_fp16(value);
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    llama_hybrid_graph_timing timing;
    if (!llama_hybrid_profile_graph_timing(backend, graph, timing)) {
        LLAMA_LOG_ERROR("%s: attention KV graph failed on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }

    const bool is_rpc = llama_hybrid_rpc_get_proc_address(backend, GGML_BACKEND_RPC_FENCE_PROC) != nullptr;
    result_ms         = is_rpc ? timing.compute_est_ms : timing.wall_ms;
    return true;
}

bool llama_hybrid_profile_attention(llama_hybrid_profile &         profile,
                                    const llama_hybrid_attn_desc & desc,
                                    ggml_backend_t                 cpu_backend,
                                    ggml_backend_t                 phone_backend,
                                    ggml_backend_t                 gpu_backend,
                                    bool htp_only_profile) {
    if (cpu_backend == nullptr || phone_backend == nullptr) {
        LLAMA_LOG_ERROR("%s: CPU/Phone backend missing\n", __func__);
        return false;
    }
    if (desc.n_embd <= 0 || desc.k_dim <= 0 || desc.v_dim <= 0 || desc.n_head <= 0 || desc.n_head_kv <= 0 ||
        desc.n_ctx_orig <= 0 || desc.attn_norm_type >= GGML_TYPE_COUNT || desc.q_type >= GGML_TYPE_COUNT ||
        desc.k_type >= GGML_TYPE_COUNT || desc.v_type >= GGML_TYPE_COUNT || desc.o_type >= GGML_TYPE_COUNT ||
        (desc.has_q_norm && desc.q_norm_type >= GGML_TYPE_COUNT) ||
        (desc.has_k_norm && desc.k_norm_type >= GGML_TYPE_COUNT)) {
        LLAMA_LOG_ERROR("%s: invalid attention descriptor\n", __func__);
        return false;
    }
    if (profile.n_embd != 0 && profile.n_embd != desc.n_embd) {
        LLAMA_LOG_ERROR("%s: profile n_embd=%d attention n_embd=%" PRId64 "\n", __func__, profile.n_embd, desc.n_embd);
        return false;
    }

    if (profile.probe_tokens <= 0) {
        LLAMA_LOG_ERROR("%s: invalid probe token count\n", __func__);
        return false;
    }

    profile.cpu_attn.clear();
    profile.phone_attn.clear();
    profile.gpu_attn.clear();
    profile.attn_weight_bytes_per_layer  = desc.weight_bytes;
    profile.kv_bytes_per_token_per_layer = ((size_t) desc.k_dim + (size_t) desc.v_dim) * sizeof(ggml_fp16_t);
    profile.n_ctx_train                  = desc.n_ctx_orig;
    llama_hybrid_update_weight_bytes(profile);

    profile.cpu_attn_ms   = 0.0;
    profile.phone_attn_ms = 0.0;

    const auto profile_backend = [&](ggml_backend_t backend, std::vector<llama_hybrid_attn_compute_point> & points,
                                     double * legacy_ms, const auto & token_candidates) {
        for (const int tokens : token_candidates) {
            if (tokens <= 0 || tokens > desc.n_ctx_orig) {
                continue;
            }

            double full_base_ms      = 0.0;
            double full_base_prepare_ms = 0.0;
            size_t full_base_runtime = 0;
            if (!llama_hybrid_profile_attn_point(
                    desc, backend, tokens, tokens,
                    full_base_ms, full_base_runtime,
                    &full_base_prepare_ms)) {
                return false;
            }
            if (legacy_ms != nullptr && tokens == profile.probe_tokens) {
                *legacy_ms = full_base_ms;
            }

            points.push_back({
                tokens, tokens, full_base_ms,
                full_base_runtime, full_base_prepare_ms
            });
            LLAMA_LOG_INFO(
                "[HYBRID_PROFILE_COMPUTE] backend=%s kind=attention tokens=%d kv_tokens=%d ms=%.3f "
                "runtime_bytes=%zu\n",
                ggml_backend_name(backend), tokens, tokens, full_base_ms, full_base_runtime);

            double flash_base_ms      = 0.0;
            size_t flash_base_runtime = 0;
            if (!llama_hybrid_profile_attn_kv_kernel_point(desc, backend, tokens, tokens, flash_base_ms,
                                                           flash_base_runtime)) {
                return false;
            }

            for (const int kv_tokens : LLAMA_HYBRID_PREFILL_KV_ANCHORS) {
                if (kv_tokens <= tokens || kv_tokens > desc.n_ctx_orig) {
                    continue;
                }

                double flash_ms      = 0.0;
                size_t flash_runtime = 0;
                if (!llama_hybrid_profile_attn_kv_kernel_point(desc, backend, tokens, kv_tokens, flash_ms,
                                                               flash_runtime)) {
                    return false;
                }

                const double attn_ms = full_base_ms + flash_ms - flash_base_ms;
                size_t       attn_runtime = full_base_runtime;
                if (flash_runtime > flash_base_runtime &&
                    !llama_hybrid_add_bytes(attn_runtime, flash_runtime - flash_base_runtime)) {
                    return false;
                }
                points.push_back({
                    tokens, kv_tokens, attn_ms,
                    attn_runtime, full_base_prepare_ms
                });
                LLAMA_LOG_INFO(
                    "[HYBRID_PROFILE_COMPUTE] backend=%s kind=attention tokens=%d kv_tokens=%d ms=%.3f "
                    "runtime_bytes=%zu\n",
                    ggml_backend_name(backend), tokens, kv_tokens, attn_ms, attn_runtime);
            }
        }
        return true;
    };

    if (!profile_backend(cpu_backend, profile.cpu_attn, &profile.cpu_attn_ms,
                         LLAMA_HYBRID_CPU_LAYER_TOKENS) ||
        (!htp_only_profile &&
         !profile_backend(phone_backend, profile.phone_attn, &profile.phone_attn_ms,
                          LLAMA_HYBRID_PHONE_LAYER_TOKENS)) ||
        (gpu_backend != nullptr &&
         !profile_backend(gpu_backend, profile.gpu_attn, nullptr, LLAMA_HYBRID_GPU_LAYER_TOKENS))) {
        return false;
    }

    if (profile.cpu_attn.empty()) {
        LLAMA_LOG_ERROR("%s: no valid attention profile points for context=%" PRId64 "\n", __func__,
                        desc.n_ctx_orig);
        return false;
    }

    return true;
}


static bool llama_hybrid_profile_moe_router_point(
        const llama_hybrid_attn_desc & attn_desc,
        const llama_hybrid_moe_desc &  moe_desc,
        ggml_backend_t                 backend,
        int                            tokens,
        double &                       result_ms,
        double *                       result_prepare_ms) {
    if (backend == nullptr || tokens <= 0 ||
        moe_desc.n_embd <= 0 || moe_desc.n_expert <= 0 ||
        moe_desc.n_expert_used <= 0 ||
        moe_desc.n_expert_used > moe_desc.n_expert) {
        return false;
    }

    static constexpr size_t graph_size = 64;
    const ggml_init_params params = {
        /*.mem_size   =*/128 * ggml_tensor_overhead() +
                         ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * input = ggml_new_tensor_2d(
        ctx.get(), GGML_TYPE_F32, moe_desc.n_embd, tokens);
    ggml_tensor * router_w = ggml_new_tensor_2d(
        ctx.get(), moe_desc.router_type,
        moe_desc.n_embd, moe_desc.n_expert);

    // Qwen3-MoE computes FFN norm once for the whole stage macro, then
    // Router/Top-K per XT chunk.  Keep the per-chunk profile aligned with
    // that execution and do not charge RMSNorm here.
    GGML_UNUSED(attn_desc);
    ggml_tensor * logits = ggml_mul_mat(
        ctx.get(), router_w, input);
    ggml_tensor * probs = ggml_soft_max(
        ctx.get(), logits);
    ggml_tensor * selected = ggml_argsort_top_k(
        ctx.get(), probs, (int) moe_desc.n_expert_used);

    probs = ggml_reshape_3d(
        ctx.get(), probs, 1, moe_desc.n_expert, tokens);
    ggml_tensor * weights = ggml_get_rows(
        ctx.get(), probs, selected);
    weights = ggml_reshape_2d(
        ctx.get(), weights, moe_desc.n_expert_used, tokens);
    ggml_tensor * weights_sum = ggml_sum_rows(
        ctx.get(), weights);
    weights_sum = ggml_clamp(
        ctx.get(), weights_sum, 6.103515625e-5f, INFINITY);
    weights = ggml_div(ctx.get(), weights, weights_sum);
    weights = ggml_reshape_3d(
        ctx.get(), weights, 1, moe_desc.n_expert_used, tokens);

    ggml_cgraph * graph =
        ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_moe_router_uid{
        (uint64_t(1) << 62) | (uint64_t(1) << 57)
    };
    graph->uid =
        next_moe_router_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, weights);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR(
                "%s: backend=%s unsupported MoE router op=%s node=%s\n",
                __func__, ggml_backend_name(backend),
                ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR(
            "%s: failed to allocate MoE router probe on %s\n",
            __func__, ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    llama_hybrid_graph_timing timing;
    if (!llama_hybrid_profile_graph_timing(
            backend, graph, timing)) {
        return false;
    }

    const bool is_rpc =
        llama_hybrid_rpc_get_proc_address(
            backend, GGML_BACKEND_RPC_FENCE_PROC) != nullptr;
    result_ms =
        is_rpc ? timing.compute_est_ms : timing.wall_ms;
    if (result_prepare_ms != nullptr) {
        *result_prepare_ms = timing.prepare_ms;
    }
    return true;
}

static bool llama_hybrid_profile_moe_misc_point(
        const llama_hybrid_attn_desc & attn_desc,
        const llama_hybrid_moe_desc &  moe_desc,
        ggml_backend_t                 backend,
        int                            tokens,
        double &                       result_ms,
        double *                       result_prepare_ms = nullptr) {
    if (backend == nullptr || tokens <= 0 ||
        moe_desc.n_embd <= 0 ||
        moe_desc.ffn_norm_type < 0 ||
        moe_desc.ffn_norm_type >= GGML_TYPE_COUNT) {
        return false;
    }

    static constexpr size_t graph_size = 16;
    const ggml_init_params params = {
        /*.mem_size   =*/32 * ggml_tensor_overhead() +
                         ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * input = ggml_new_tensor_2d(
        ctx.get(), GGML_TYPE_F32, moe_desc.n_embd, tokens);
    ggml_tensor * norm_w = ggml_new_tensor_1d(
        ctx.get(), moe_desc.ffn_norm_type, moe_desc.n_embd);

    ggml_tensor * norm = ggml_rms_norm(
        ctx.get(), input, attn_desc.rms_eps);
    norm = ggml_mul(ctx.get(), norm, norm_w);
    ggml_tensor * output = ggml_add(ctx.get(), norm, input);

    ggml_cgraph * graph =
        ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_moe_misc_uid{
        (uint64_t(1) << 62) | (uint64_t(1) << 56)
    };
    graph->uid =
        next_moe_misc_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, output);

    for (int i = 0; i < graph->n_nodes; ++i) {
        if (!ggml_backend_supports_op(backend, graph->nodes[i])) {
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    llama_hybrid_graph_timing timing;
    if (!llama_hybrid_profile_graph_timing(
            backend, graph, timing)) {
        return false;
    }

    const bool is_rpc =
        llama_hybrid_rpc_get_proc_address(
            backend, GGML_BACKEND_RPC_FENCE_PROC) != nullptr;
    result_ms =
        is_rpc ? timing.compute_est_ms : timing.wall_ms;
    if (result_prepare_ms != nullptr) {
        *result_prepare_ms = timing.prepare_ms;
    }
    return true;
}

static bool llama_hybrid_profile_moe_branch_block_point(
        const llama_hybrid_attn_desc & attn_desc,
        const llama_hybrid_moe_desc &  moe_desc,
        ggml_backend_t                 backend,
        int                            n_layers,
        int                            tokens,
        llama_hybrid_graph_timing &    timing) {
    if (backend == nullptr || n_layers <= 0 || tokens <= 0 ||
        moe_desc.n_embd <= 0 || moe_desc.n_ff_exp <= 0 ||
        moe_desc.n_expert <= 0 || moe_desc.n_expert_used <= 0 ||
        moe_desc.n_expert_used > moe_desc.n_expert ||
        moe_desc.ffn_norm_type < 0 ||
        moe_desc.ffn_norm_type >= GGML_TYPE_COUNT ||
        moe_desc.router_type < 0 ||
        moe_desc.router_type >= GGML_TYPE_COUNT ||
        moe_desc.gate_exps_type < 0 ||
        moe_desc.gate_exps_type >= GGML_TYPE_COUNT ||
        moe_desc.up_exps_type < 0 ||
        moe_desc.up_exps_type >= GGML_TYPE_COUNT ||
        moe_desc.down_exps_type < 0 ||
        moe_desc.down_exps_type >= GGML_TYPE_COUNT) {
        return false;
    }

    const size_t graph_size =
        (size_t) n_layers * 64 + 32;
    const size_t tensor_budget =
        192 + (size_t) n_layers * 96;
    const ggml_init_params params = {
        /*.mem_size   =*/tensor_budget * ggml_tensor_overhead() +
                         ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    const int64_t k = moe_desc.n_expert_used;
    ggml_tensor * cur = ggml_new_tensor_2d(
        ctx.get(), GGML_TYPE_F32, moe_desc.n_embd, tokens);

    for (int il = 0; il < n_layers; ++il) {
        // Distinct synthetic weights per layer are essential here: the point
        // of this probe is to expose sustained weight-streaming behaviour that
        // a one-layer cache-hot microbenchmark cannot see.
        ggml_tensor * norm_w = ggml_new_tensor_1d(
            ctx.get(), moe_desc.ffn_norm_type, moe_desc.n_embd);
        ggml_tensor * router_w = ggml_new_tensor_2d(
            ctx.get(), moe_desc.router_type,
            moe_desc.n_embd, moe_desc.n_expert);
        ggml_tensor * w_gate = ggml_new_tensor_3d(
            ctx.get(), moe_desc.gate_exps_type,
            moe_desc.n_embd, moe_desc.n_ff_exp,
            moe_desc.n_expert);
        ggml_tensor * w_up = ggml_new_tensor_3d(
            ctx.get(), moe_desc.up_exps_type,
            moe_desc.n_embd, moe_desc.n_ff_exp,
            moe_desc.n_expert);
        ggml_tensor * w_down = ggml_new_tensor_3d(
            ctx.get(), moe_desc.down_exps_type,
            moe_desc.n_ff_exp, moe_desc.n_embd,
            moe_desc.n_expert);

        ggml_set_name(w_gate, "ffn_gate_exps_probe");
        ggml_set_name(w_up,   "ffn_up_exps_probe");
        ggml_set_name(w_down, "ffn_down_exps_probe");

        ggml_tensor * norm =
            ggml_rms_norm(ctx.get(), cur, attn_desc.rms_eps);
        norm = ggml_mul(ctx.get(), norm, norm_w);

        ggml_tensor * logits =
            ggml_mul_mat(ctx.get(), router_w, norm);
        ggml_tensor * probs =
            ggml_soft_max(ctx.get(), logits);
        ggml_tensor * selected =
            ggml_argsort_top_k(ctx.get(), probs, (int) k);

        probs = ggml_reshape_3d(
            ctx.get(), probs, 1, moe_desc.n_expert, tokens);
        ggml_tensor * mix_weights =
            ggml_get_rows(ctx.get(), probs, selected);
        mix_weights = ggml_reshape_2d(
            ctx.get(), mix_weights, k, tokens);
        ggml_tensor * weights_sum =
            ggml_sum_rows(ctx.get(), mix_weights);
        weights_sum = ggml_clamp(
            ctx.get(), weights_sum, 6.103515625e-5f, INFINITY);
        mix_weights =
            ggml_div(ctx.get(), mix_weights, weights_sum);
        mix_weights = ggml_reshape_3d(
            ctx.get(), mix_weights, 1, k, tokens);

        ggml_tensor * input3 = ggml_reshape_3d(
            ctx.get(), norm, moe_desc.n_embd, 1, tokens);
        ggml_tensor * gate =
            ggml_mul_mat_id(ctx.get(), w_gate, input3, selected);
        gate = ggml_silu(ctx.get(), gate);
        ggml_tensor * up =
            ggml_mul_mat_id(ctx.get(), w_up, input3, selected);
        ggml_tensor * hidden =
            ggml_mul(ctx.get(), gate, up);
        ggml_tensor * experts =
            ggml_mul_mat_id(ctx.get(), w_down, hidden, selected);
        experts = ggml_mul(ctx.get(), experts, mix_weights);

        std::vector<ggml_tensor *> expert_views;
        expert_views.reserve((size_t) k);
        for (int64_t ie = 0; ie < k; ++ie) {
            expert_views.push_back(ggml_view_2d(
                ctx.get(), experts, moe_desc.n_embd, tokens,
                experts->nb[2], ie * experts->nb[1]));
        }

        ggml_tensor * branch = expert_views.front();
        for (size_t ie = 1; ie < expert_views.size(); ++ie) {
            branch = ggml_add(ctx.get(), branch, expert_views[ie]);
        }
        if (k == 1) {
            branch = ggml_cont(ctx.get(), branch);
        }
        cur = ggml_add(ctx.get(), branch, cur);
    }

    ggml_cgraph * graph =
        ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_moe_block_uid{
        (uint64_t(1) << 62) | (uint64_t(1) << 55)
    };
    graph->uid =
        next_moe_block_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, cur);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR(
                "%s: backend=%s layers=%d tokens=%d unsupported "
                "op=%s node=%s\n",
                __func__, ggml_backend_name(backend),
                n_layers, tokens,
                ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR(
            "%s: allocation failed backend=%s layers=%d tokens=%d\n",
            __func__, ggml_backend_name(backend),
            n_layers, tokens);
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    if (!llama_hybrid_profile_graph_timing(
            backend, graph, timing)) {
        LLAMA_LOG_ERROR(
            "%s: execution failed backend=%s layers=%d tokens=%d\n",
            __func__, ggml_backend_name(backend),
            n_layers, tokens);
        return false;
    }
    return true;
}

bool llama_hybrid_profile_moe_full_layer(
        llama_hybrid_profile &         profile,
        const llama_hybrid_attn_desc & attn_desc,
        const llama_hybrid_moe_desc &  moe_desc,
        ggml_backend_t                 cpu_backend,
        ggml_backend_t                 phone_backend,
        ggml_backend_t                 gpu_backend) {
    if (cpu_backend == nullptr || phone_backend == nullptr ||
        attn_desc.n_embd != moe_desc.n_embd) {
        return false;
    }

    profile.cpu_layer_blocks.clear();
    profile.phone_layer_blocks.clear();
    profile.gpu_layer_blocks.clear();
    profile.phone_blocks.clear();

    profile.cpu_full_layer_ms = 0.0;
    profile.phone_full_layer_ms = 0.0;
    profile.phone_full_layer_compute_est_ms = 0.0;
    profile.gpu_full_layer_ms = 0.0;

    const auto profile_one = [&](ggml_backend_t backend,
                                 const std::vector<llama_hybrid_attn_compute_point> & attn_points,
                                 const std::vector<llama_hybrid_ffn_compute_point> * expert_points,
                                 int backend_index,
                                 int tokens,
                                 double & total_ms,
                                 double & total_prepare_ms) {
        double attn_ms = 0.0;
        double branch_ms = 0.0;
        double misc_ms = 0.0;
        double attn_prepare_ms = 0.0;
        double branch_prepare_ms = 0.0;
        double misc_prepare_ms = 0.0;

        if (!llama_hybrid_attn_cost(
                attn_points, tokens, tokens, attn_ms) ||
            !llama_hybrid_attn_prepare_cost(
                attn_points, tokens, attn_prepare_ms) ||
            !llama_hybrid_profile_moe_misc_point(
                attn_desc, moe_desc, backend, tokens,
                misc_ms, &misc_prepare_ms)) {
            return false;
        }

        if (expert_points != nullptr) {
            // cpu_ffn/phone_ffn are MoE branch points here:
            // Router + Top-K + expert compute + combine.
            if (!llama_hybrid_ffn_cost(
                    *expert_points, tokens, 1.0f, branch_ms) ||
                !llama_hybrid_ffn_prepare_cost(
                    *expert_points, tokens, 1.0f,
                    branch_prepare_ms)) {
                return false;
            }
        } else {
            double router_ms = 0.0;
            double expert_ms = 0.0;
            double router_prepare_ms = 0.0;
            double expert_prepare_ms = 0.0;
            size_t expert_runtime_bytes = 0;
            if (!llama_hybrid_profile_moe_router_point(
                    attn_desc, moe_desc, backend, tokens,
                    router_ms, &router_prepare_ms) ||
                !llama_hybrid_profile_moe_ffn_point(
                    moe_desc, backend, backend_index, tokens, 1.0f,
                    expert_ms, expert_runtime_bytes,
                    &expert_prepare_ms)) {
                return false;
            }
            branch_ms = router_ms + expert_ms;
            branch_prepare_ms =
                router_prepare_ms + expert_prepare_ms;
        }

        total_ms = attn_ms + misc_ms + branch_ms;
        total_prepare_ms =
            attn_prepare_ms + misc_prepare_ms + branch_prepare_ms;
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=%s kind=moe_layer "
            "tokens=%d attn_ms=%.3f misc_ms=%.3f branch_ms=%.3f "
            "prepare_ms=%.3f total_ms=%.3f\n",
            ggml_backend_name(backend), tokens,
            attn_ms, misc_ms, branch_ms,
            total_prepare_ms, total_ms);
        return true;
    };

    // CPU-only regions are searched up to XC=256. Probe those token sizes
    // directly instead of extrapolating the 32->64 slope into the large-token
    // regime. Passing nullptr for expert_points measures Router + Top-K +
    // full local expert compute on the CPU backend at the requested token size.
    for (const int tokens : LLAMA_HYBRID_CPU_LAYER_TOKENS) {
        if (tokens <= 0 || tokens > attn_desc.n_ctx_orig) {
            continue;
        }

        double cpu_ms = 0.0;
        double cpu_prepare_ms = 0.0;
        if (!profile_one(
                cpu_backend, profile.cpu_attn, nullptr, 0,
                tokens, cpu_ms, cpu_prepare_ms)) {
            return false;
        }
        profile.cpu_layer_blocks.push_back({
            tokens, 1, cpu_ms, cpu_ms, cpu_prepare_ms
        });
        if (tokens == profile.probe_tokens) {
            profile.cpu_full_layer_ms = cpu_ms;
        }
    }

    // The 4-layer MoE block uses distinct synthetic expert weights per layer,
    // so it already exceeds cache-hot one-layer behaviour and is a practical
    // sustained anchor for CPU_DIRECT without allocating tens of layers of
    // temporary expert weights during startup.
    for (const int tokens : LLAMA_HYBRID_MOE_CPU_BLOCK_TOKENS) {
        if (tokens <= 0 || tokens > attn_desc.n_ctx_orig ||
            LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS > profile.n_layer) {
            continue;
        }

        llama_hybrid_graph_timing branch_timing;
        if (!llama_hybrid_profile_moe_branch_block_point(
                attn_desc, moe_desc, cpu_backend,
                LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS,
                tokens, branch_timing)) {
            return false;
        }

        double attn_ms = 0.0;
        double attn_prepare_ms = 0.0;
        if (!llama_hybrid_attn_cost(
                profile.cpu_attn, tokens, tokens, attn_ms) ||
            !llama_hybrid_attn_prepare_cost(
                profile.cpu_attn, tokens, attn_prepare_ms)) {
            return false;
        }

        const double total_ms =
            branch_timing.wall_ms +
            LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS * attn_ms;
        const double total_prepare_ms =
            branch_timing.prepare_ms +
            LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS * attn_prepare_ms;
        profile.cpu_layer_blocks.push_back({
            tokens,
            LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS,
            total_ms,
            total_ms,
            total_prepare_ms
        });
        LLAMA_LOG_DEBUG(
            "[HYBRID_PROFILE_CPU_DEPTH] kind=cpu_direct_region layers=%d "
            "tokens=%d branch_ms=%.3f attn_ms_per_layer=%.3f "
            "prepare_ms=%.3f total_ms=%.3f per_layer_ms=%.3f\n",
            LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS,
            tokens,
            branch_timing.wall_ms,
            attn_ms,
            total_prepare_ms,
            total_ms,
            total_ms / LLAMA_HYBRID_MOE_CPU_BLOCK_LAYERS);
    }

    // Keep phone full-layer probes at the existing small-token anchors; large
    // CPU anchors are specifically for the PC CPU-only planner stage.
    for (const int tokens : LLAMA_HYBRID_PHONE_LAYER_TOKENS) {
        if (tokens <= 0 || tokens > attn_desc.n_ctx_orig) {
            continue;
        }

        double phone_ms = 0.0;
        double phone_prepare_ms = 0.0;
        if (!profile_one(
                phone_backend, profile.phone_attn, &profile.phone_ffn, 1,
                tokens, phone_ms, phone_prepare_ms)) {
            return false;
        }
        profile.phone_layer_blocks.push_back({
            tokens, 1, phone_ms, phone_ms, phone_prepare_ms
        });
        if (tokens == profile.probe_tokens) {
            profile.phone_full_layer_ms = phone_ms;
            profile.phone_full_layer_compute_est_ms = phone_ms;
        }
    }

    if (gpu_backend != nullptr) {
        for (const int tokens : LLAMA_HYBRID_GPU_LAYER_TOKENS) {
            if (tokens <= 0 || tokens > attn_desc.n_ctx_orig) {
                continue;
            }
            double gpu_ms = 0.0;
            double gpu_prepare_ms = 0.0;
            if (!profile_one(
                    gpu_backend, profile.gpu_attn, nullptr, 0,
                    tokens, gpu_ms, gpu_prepare_ms)) {
                return false;
            }
            profile.gpu_layer_blocks.push_back({
                tokens, 1, gpu_ms, gpu_ms, gpu_prepare_ms
            });
            if (tokens == profile.probe_tokens) {
                profile.gpu_full_layer_ms = gpu_ms;
            }
        }
    }

    if (profile.cpu_full_layer_ms <= 0.0 &&
        !profile.cpu_layer_blocks.empty()) {
        profile.cpu_full_layer_ms =
            profile.cpu_layer_blocks.front().wall_ms;
    }
    if (profile.phone_full_layer_compute_est_ms <= 0.0 &&
        !profile.phone_layer_blocks.empty()) {
        profile.phone_full_layer_ms =
            profile.phone_layer_blocks.front().wall_ms;
        profile.phone_full_layer_compute_est_ms =
            profile.phone_layer_blocks.front().compute_est_ms;
    }
    if (gpu_backend != nullptr &&
        profile.gpu_full_layer_ms <= 0.0 &&
        !profile.gpu_layer_blocks.empty()) {
        profile.gpu_full_layer_ms =
            profile.gpu_layer_blocks.front().wall_ms;
    }

    return !profile.cpu_layer_blocks.empty() &&
           !profile.phone_layer_blocks.empty() &&
           (gpu_backend == nullptr || !profile.gpu_layer_blocks.empty());
}

struct llama_hybrid_probe_layer_weights {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * wq        = nullptr;
    ggml_tensor * wk        = nullptr;
    ggml_tensor * wv        = nullptr;
    ggml_tensor * wo        = nullptr;
    ggml_tensor * q_norm    = nullptr;
    ggml_tensor * k_norm    = nullptr;
    ggml_tensor * ffn_norm  = nullptr;
    ggml_tensor * gate      = nullptr;
    ggml_tensor * up        = nullptr;
    ggml_tensor * down      = nullptr;
};

static llama_hybrid_probe_layer_weights llama_hybrid_make_probe_layer_weights(ggml_context *                 ctx,
                                                                              const llama_hybrid_attn_desc & attn,
                                                                              const llama_hybrid_ffn_desc &  ffn) {
    llama_hybrid_probe_layer_weights weights;

    weights.attn_norm = ggml_new_tensor_1d(ctx, attn.attn_norm_type, attn.n_embd);
    weights.wq        = ggml_new_tensor_2d(ctx, attn.q_type, attn.n_embd, attn.q_dim);
    weights.wk        = ggml_new_tensor_2d(ctx, attn.k_type, attn.n_embd, attn.k_dim);
    weights.wv        = ggml_new_tensor_2d(ctx, attn.v_type, attn.n_embd, attn.v_dim);
    weights.wo        = ggml_new_tensor_2d(ctx, attn.o_type, attn.o_in_dim, attn.n_embd);

    if (attn.has_q_norm) {
        const int64_t head_dim = attn.q_dim / attn.n_head;
        weights.q_norm         = ggml_new_tensor_1d(ctx, attn.q_norm_type, head_dim);
    }
    if (attn.has_k_norm) {
        const int64_t head_dim = attn.k_dim / attn.n_head_kv;
        weights.k_norm         = ggml_new_tensor_1d(ctx, attn.k_norm_type, head_dim);
    }

    weights.ffn_norm = ggml_new_tensor_1d(ctx, ffn.ffn_norm_type, ffn.n_embd);
    weights.gate     = ggml_new_tensor_2d(ctx, ffn.gate_type, ffn.n_embd, ffn.n_ff);
    weights.up       = ggml_new_tensor_2d(ctx, ffn.up_type, ffn.n_embd, ffn.n_ff);
    weights.down     = ggml_new_tensor_2d(ctx, ffn.down_type, ffn.n_ff, ffn.n_embd);

    return weights;
}

static ggml_tensor * llama_hybrid_build_probe_layer(ggml_context *                           ctx,
                                                    ggml_tensor *                            input,
                                                    ggml_tensor *                            pos,
                                                    ggml_tensor *                            mask,
                                                    const llama_hybrid_attn_desc &           attn_desc,
                                                    const llama_hybrid_ffn_desc &            ffn_desc,
                                                    const llama_hybrid_probe_layer_weights & weights,
                                                    int                                      tokens) {
    (void) ffn_desc;

    const int64_t head_dim_q = attn_desc.q_dim / attn_desc.n_head;
    const int64_t head_dim_k = attn_desc.k_dim / attn_desc.n_head_kv;
    const int64_t head_dim_v = attn_desc.v_dim / attn_desc.n_head_kv;

    ggml_tensor * norm = ggml_rms_norm(ctx, input, attn_desc.rms_eps);
    norm               = ggml_mul(ctx, norm, weights.attn_norm);

    ggml_tensor * q = ggml_mul_mat(ctx, weights.wq, norm);
    ggml_tensor * k = ggml_mul_mat(ctx, weights.wk, norm);
    ggml_tensor * v = ggml_mul_mat(ctx, weights.wv, norm);

    q = ggml_reshape_3d(ctx, q, head_dim_q, attn_desc.n_head, tokens);
    k = ggml_reshape_3d(ctx, k, head_dim_k, attn_desc.n_head_kv, tokens);
    v = ggml_reshape_3d(ctx, v, head_dim_v, attn_desc.n_head_kv, tokens);

    if (weights.q_norm != nullptr) {
        q = ggml_rms_norm(ctx, q, attn_desc.rms_eps);
        q = ggml_mul(ctx, q, weights.q_norm);
    }
    if (weights.k_norm != nullptr) {
        k = ggml_rms_norm(ctx, k, attn_desc.rms_eps);
        k = ggml_mul(ctx, k, weights.k_norm);
    }

    q = ggml_rope_ext(ctx, q, pos, nullptr, attn_desc.n_rot, (int) attn_desc.rope_type, attn_desc.n_ctx_orig,
                      attn_desc.freq_base, attn_desc.freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_ext(ctx, k, pos, nullptr, attn_desc.n_rot, (int) attn_desc.rope_type, attn_desc.n_ctx_orig,
                      attn_desc.freq_base, attn_desc.freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);

    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    k = ggml_cast(ctx, k, GGML_TYPE_F16);
    v = ggml_cast(ctx, v, GGML_TYPE_F16);

    const float   kq_scale = 1.0f / std::sqrt((float) head_dim_q);
    ggml_tensor * attn     = ggml_flash_attn_ext(ctx, q, k, v, mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(attn, GGML_PREC_F32);
    attn = ggml_reshape_2d(ctx, attn, attn_desc.o_in_dim, tokens);

    ggml_tensor * attn_out = ggml_mul_mat(ctx, weights.wo, attn);
    ggml_tensor * ffn_inp  = ggml_add(ctx, attn_out, input);

    ggml_tensor * ffn_norm = ggml_rms_norm(ctx, ffn_inp, attn_desc.rms_eps);
    ffn_norm               = ggml_mul(ctx, ffn_norm, weights.ffn_norm);

    ggml_tensor * gate    = ggml_silu(ctx, ggml_mul_mat(ctx, weights.gate, ffn_norm));
    ggml_tensor * up      = ggml_mul_mat(ctx, weights.up, ffn_norm);
    ggml_tensor * hidden  = ggml_mul(ctx, gate, up);
    ggml_tensor * ffn_out = ggml_mul_mat(ctx, weights.down, hidden);

    return ggml_add(ctx, ffn_out, ffn_inp);
}

static bool llama_hybrid_profile_full_layer_point(const llama_hybrid_attn_desc & attn_desc,
                                                  const llama_hybrid_ffn_desc &  ffn_desc,
                                                  ggml_backend_t                 backend,
                                                  int                            tokens,
                                                  int                            kv_tokens,
                                                  llama_hybrid_graph_timing &    result) {
    if (backend == nullptr || tokens <= 0 || kv_tokens <= 0) {
        return false;
    }
    if (kv_tokens != tokens) {
        LLAMA_LOG_ERROR("%s: current full-layer probe requires kv_tokens == tokens\n", __func__);
        return false;
    }
    if (attn_desc.n_embd <= 0 || ffn_desc.n_embd <= 0 || ffn_desc.n_ff <= 0 || attn_desc.n_embd != ffn_desc.n_embd) {
        LLAMA_LOG_ERROR("%s: invalid/mismatched layer descriptor\n", __func__);
        return false;
    }
    if (ffn_desc.ffn_norm_type < 0 || ffn_desc.ffn_norm_type >= GGML_TYPE_COUNT || ffn_desc.gate_type < 0 ||
        ffn_desc.gate_type >= GGML_TYPE_COUNT || ffn_desc.up_type < 0 || ffn_desc.up_type >= GGML_TYPE_COUNT ||
        ffn_desc.down_type < 0 || ffn_desc.down_type >= GGML_TYPE_COUNT || attn_desc.attn_norm_type < 0 ||
        attn_desc.attn_norm_type >= GGML_TYPE_COUNT || attn_desc.q_type < 0 || attn_desc.q_type >= GGML_TYPE_COUNT ||
        attn_desc.k_type < 0 || attn_desc.k_type >= GGML_TYPE_COUNT || attn_desc.v_type < 0 ||
        attn_desc.v_type >= GGML_TYPE_COUNT || attn_desc.o_type < 0 || attn_desc.o_type >= GGML_TYPE_COUNT ||
        (attn_desc.has_q_norm && (attn_desc.q_norm_type < 0 || attn_desc.q_norm_type >= GGML_TYPE_COUNT)) ||
        (attn_desc.has_k_norm && (attn_desc.k_norm_type < 0 || attn_desc.k_norm_type >= GGML_TYPE_COUNT))) {
        LLAMA_LOG_ERROR("%s: invalid layer tensor types\n", __func__);
        return false;
    }
    if (attn_desc.n_head <= 0 || attn_desc.n_head_kv <= 0 || attn_desc.q_dim % attn_desc.n_head != 0 ||
        attn_desc.k_dim % attn_desc.n_head_kv != 0 || attn_desc.v_dim % attn_desc.n_head_kv != 0 ||
        attn_desc.rope_type == LLAMA_ROPE_TYPE_NONE || attn_desc.n_rot <= 0 || attn_desc.n_ctx_orig <= 0 ||
        attn_desc.freq_base <= 0.0f || attn_desc.freq_scale <= 0.0f) {
        return false;
    }

    const int64_t head_dim_q = attn_desc.q_dim / attn_desc.n_head;
    const int64_t head_dim_k = attn_desc.k_dim / attn_desc.n_head_kv;
    const int64_t head_dim_v = attn_desc.v_dim / attn_desc.n_head_kv;
    if (head_dim_q != head_dim_k || attn_desc.o_in_dim != head_dim_v * attn_desc.n_head) {
        return false;
    }

    static constexpr size_t graph_size = 128;
    const ggml_init_params  params     = {
        /*.mem_size   =*/256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        LLAMA_LOG_ERROR("%s: failed to create full-layer context\n", __func__);
        return false;
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, attn_desc.n_embd, tokens);
    ggml_tensor * pos   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, kv_tokens, tokens);

    const llama_hybrid_probe_layer_weights weights =
        llama_hybrid_make_probe_layer_weights(ctx.get(), attn_desc, ffn_desc);
    ggml_tensor * output =
        llama_hybrid_build_probe_layer(ctx.get(), input, pos, mask, attn_desc, ffn_desc, weights, tokens);

    ggml_cgraph *                graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_full_layer_probe_uid{ uint64_t(1) << 60 };
    graph->uid = next_full_layer_probe_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, output);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR("%s: backend=%s does not support full-layer op=%s node=%s\n", __func__,
                            ggml_backend_name(backend), ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR("%s: failed to allocate full-layer probe on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);

    std::vector<int32_t> pos_data(tokens);
    for (int i = 0; i < tokens; ++i) {
        pos_data[i] = i;
    }
    ggml_backend_tensor_set(pos, pos_data.data(), 0, ggml_nbytes(pos));

    std::vector<ggml_fp16_t> mask_data((size_t) kv_tokens * (size_t) tokens);
    const float              neg_inf = -std::numeric_limits<float>::infinity();
    for (int iq = 0; iq < tokens; ++iq) {
        for (int ik = 0; ik < kv_tokens; ++ik) {
            const float value                                         = ik <= iq ? 0.0f : neg_inf;
            mask_data[(size_t) iq * (size_t) kv_tokens + (size_t) ik] = ggml_fp32_to_fp16(value);
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    if (!llama_hybrid_profile_graph_timing(backend, graph, result)) {
        LLAMA_LOG_ERROR("%s: full-layer graph failed on %s\n", __func__, ggml_backend_name(backend));
        return false;
    }

    return true;
}

static bool llama_hybrid_profile_layer_block_point(const llama_hybrid_attn_desc & attn_desc,
                                                   const llama_hybrid_ffn_desc &  ffn_desc,
                                                   ggml_backend_t                 backend,
                                                   int                            n_layers,
                                                   int                            tokens,
                                                   llama_hybrid_graph_timing &    timing) {
    if (backend == nullptr || n_layers <= 0 || tokens <= 0 || attn_desc.n_embd <= 0 || ffn_desc.n_embd <= 0 ||
        ffn_desc.n_ff <= 0 || attn_desc.n_embd != ffn_desc.n_embd || attn_desc.n_head <= 0 ||
        attn_desc.n_head_kv <= 0 || attn_desc.q_dim % attn_desc.n_head != 0 ||
        attn_desc.k_dim % attn_desc.n_head_kv != 0 || attn_desc.v_dim % attn_desc.n_head_kv != 0) {
        return false;
    }

    const int64_t head_dim_q = attn_desc.q_dim / attn_desc.n_head;
    const int64_t head_dim_k = attn_desc.k_dim / attn_desc.n_head_kv;
    const int64_t head_dim_v = attn_desc.v_dim / attn_desc.n_head_kv;
    if (head_dim_q != head_dim_k || attn_desc.o_in_dim != head_dim_v * attn_desc.n_head) {
        return false;
    }

    const size_t           graph_size    = (size_t) n_layers * 32 + 32;
    const size_t           tensor_budget = 192 + (size_t) n_layers * 96;
    const ggml_init_params params        = {
        /*.mem_size   =*/tensor_budget * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, attn_desc.n_embd, tokens);
    ggml_tensor * pos   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, tokens, tokens);

    ggml_tensor * cur = input;
    size_t probe_weight_bytes = 0;
    for (int il = 0; il < n_layers; ++il) {
        // Use distinct synthetic weights per layer. Reusing one weight set would make later
        // layers unrealistically cache-hot and underestimate real multi-layer execution time.
        const llama_hybrid_probe_layer_weights weights =
            llama_hybrid_make_probe_layer_weights(ctx.get(), attn_desc, ffn_desc);
        // Sum the exact probed weight tensors. The rest of the CUDA buffer
        // is measured graph input/output/attention/FFN activation storage.
        const ggml_tensor * const tensors[] = {
            weights.attn_norm, weights.wq, weights.wk, weights.wv,
            weights.wo, weights.q_norm, weights.k_norm,
            weights.ffn_norm, weights.gate, weights.up, weights.down,
        };
        for (const ggml_tensor * tensor : tensors) {
            if (tensor != nullptr &&
                    !llama_hybrid_add_bytes(
                        probe_weight_bytes, ggml_nbytes(tensor))) {
                return false;
            }
        }
        cur = llama_hybrid_build_probe_layer(ctx.get(), cur, pos, mask, attn_desc, ffn_desc, weights, tokens);
    }

    ggml_cgraph *                graph = ggml_new_graph_custom(ctx.get(), graph_size, false);
    static std::atomic<uint64_t> next_layer_block_uid{ uint64_t(1) << 59 };
    graph->uid = next_layer_block_uid.fetch_add(1, std::memory_order_relaxed);
    ggml_build_forward_expand(graph, cur);

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_backend_supports_op(backend, node)) {
            LLAMA_LOG_ERROR("%s: backend=%s layers=%d unsupported op=%s node=%s\n", __func__,
                            ggml_backend_name(backend), n_layers, ggml_op_name(node->op), node->name);
            return false;
        }
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        LLAMA_LOG_ERROR("%s: allocation failed layers=%d backend=%s\n", __func__, n_layers,
                        ggml_backend_name(backend));
        return false;
    }
    const size_t allocated_bytes = ggml_backend_buffer_get_size(buffer.get());
    const size_t compute_buffer_bytes =
        allocated_bytes > probe_weight_bytes ?
        allocated_bytes - probe_weight_bytes : 0;
    ggml_backend_buffer_clear(buffer.get(), 0);

    std::vector<int32_t> pos_data(tokens);
    for (int i = 0; i < tokens; ++i) {
        pos_data[i] = i;
    }
    ggml_backend_tensor_set(pos, pos_data.data(), 0, ggml_nbytes(pos));

    std::vector<ggml_fp16_t> mask_data((size_t) tokens * (size_t) tokens);
    const float              neg_inf = -std::numeric_limits<float>::infinity();
    for (int iq = 0; iq < tokens; ++iq) {
        for (int ik = 0; ik < tokens; ++ik) {
            const float value                                      = ik <= iq ? 0.0f : neg_inf;
            mask_data[(size_t) iq * (size_t) tokens + (size_t) ik] = ggml_fp32_to_fp16(value);
        }
    }
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));

    if (!llama_hybrid_profile_graph_timing(backend, graph, timing)) {
        LLAMA_LOG_ERROR("%s: layer block execution failed layers=%d\n", __func__, n_layers);
        return false;
    }
    // profile_graph_timing() resets timing, so retain the allocated
    // non-weight CUDA graph-buffer measurement only after it completes.
    timing.runtime_bytes = compute_buffer_bytes;

    return true;
}

bool llama_hybrid_profile_full_layer(llama_hybrid_profile &         profile,
                                     const llama_hybrid_attn_desc & attn_desc,
                                     const llama_hybrid_ffn_desc &  ffn_desc,
                                     ggml_backend_t                 cpu_backend,
                                     ggml_backend_t                 phone_backend,
                                     ggml_backend_t                 gpu_backend,
                                     bool htp_only_profile) {
    if (cpu_backend == nullptr || phone_backend == nullptr) {
        LLAMA_LOG_ERROR("%s: CPU/Phone backend missing\n", __func__);
        return false;
    }
    if (attn_desc.n_embd != ffn_desc.n_embd) {
        LLAMA_LOG_ERROR("%s: ATTN/FFN n_embd mismatch: %" PRId64 " vs %" PRId64 "\n", __func__, attn_desc.n_embd,
                        ffn_desc.n_embd);
        return false;
    }

    const int tokens = profile.probe_tokens;
    if (tokens <= 0) {
        return false;
    }

    if (profile.rpc_fence_ms <= 0.0 && !llama_hybrid_profile_rpc_fence(phone_backend, profile.rpc_fence_ms)) {
        return false;
    }

    profile.attn_weight_bytes_per_layer = attn_desc.weight_bytes;
    profile.ffn_weight_bytes_per_layer  = ffn_desc.weight_bytes;
    llama_hybrid_update_weight_bytes(profile);

    profile.cpu_layer_blocks.clear();
    profile.phone_layer_blocks.clear();
    profile.gpu_layer_blocks.clear();

    const int block_layers = std::max(1, std::min(profile.profile_block_layers > 0 ? profile.profile_block_layers :
                                                  LLAMA_HYBRID_PROFILE_BLOCK_LAYERS,
                                                  profile.n_layer > 0 ? profile.n_layer : LLAMA_HYBRID_PROFILE_BLOCK_LAYERS));

    profile.cpu_full_layer_ms              = 0.0;
    profile.phone_full_layer_ms            = 0.0;
    profile.phone_full_layer_compute_est_ms = 0.0;
    profile.gpu_full_layer_ms              = 0.0;

    for (const int tokens : LLAMA_HYBRID_CPU_LAYER_TOKENS) {
        if (tokens <= 0 || tokens > attn_desc.n_ctx_orig) {
            continue;
        }

        llama_hybrid_graph_timing cpu_timing;
        if (!llama_hybrid_profile_layer_block_point(attn_desc, ffn_desc, cpu_backend, block_layers, tokens,
                                                    cpu_timing)) {
            return false;
        }
        profile.cpu_layer_blocks.push_back({
            tokens, block_layers, cpu_timing.wall_ms,
            cpu_timing.compute_est_ms, cpu_timing.prepare_ms
        });
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=%s kind=layer_block layers=%d tokens=%d total_ms=%.3f "
            "prepare_ms=%.3f per_layer_ms=%.3f\n",
            ggml_backend_name(cpu_backend), block_layers, tokens,
            cpu_timing.wall_ms, cpu_timing.prepare_ms,
            cpu_timing.wall_ms / block_layers);
    }

    for (const int tokens : LLAMA_HYBRID_PHONE_LAYER_TOKENS) {
        if (htp_only_profile || tokens <= 0 || tokens > attn_desc.n_ctx_orig) {
            continue;
        }

        llama_hybrid_graph_timing phone_timing;
        if (!llama_hybrid_profile_layer_block_point(attn_desc, ffn_desc, phone_backend, block_layers, tokens,
                                                    phone_timing)) {
            return false;
        }
        profile.phone_layer_blocks.push_back({
            tokens, block_layers, phone_timing.wall_ms,
            phone_timing.compute_est_ms, phone_timing.prepare_ms,
            phone_timing.phone_server_ms
        });
        LLAMA_LOG_INFO(
            "[HYBRID_PROFILE_COMPUTE] backend=%s kind=layer_block layers=%d tokens=%d wall_ms=%.3f "
            "compute_est_ms=%.3f prepare_ms=%.3f per_layer_est_ms=%.3f\n",
            ggml_backend_name(phone_backend), block_layers, tokens,
            phone_timing.wall_ms, phone_timing.compute_est_ms,
            phone_timing.prepare_ms,
            phone_timing.compute_est_ms / block_layers);
    }

    if (gpu_backend != nullptr) {
        for (const int tokens : LLAMA_HYBRID_GPU_LAYER_TOKENS) {
            if (tokens <= 0 || tokens > attn_desc.n_ctx_orig) {
                continue;
            }

            llama_hybrid_graph_timing gpu_timing;
            if (!llama_hybrid_profile_layer_block_point(attn_desc, ffn_desc, gpu_backend, block_layers, tokens,
                                                        gpu_timing)) {
                return false;
            }
            profile.gpu_layer_blocks.push_back({
                tokens, block_layers, gpu_timing.wall_ms,
                gpu_timing.compute_est_ms, gpu_timing.prepare_ms,
                0.0, gpu_timing.runtime_bytes
            });
            LLAMA_LOG_INFO(
                "[HYBRID_PROFILE_COMPUTE] backend=%s kind=layer_block layers=%d tokens=%d total_ms=%.3f "
                "prepare_ms=%.3f per_layer_ms=%.3f cuda_compute_buffer_mib=%.3f\n",
                ggml_backend_name(gpu_backend), block_layers, tokens,
                gpu_timing.wall_ms, gpu_timing.prepare_ms,
                gpu_timing.wall_ms / block_layers,
                gpu_timing.runtime_bytes / 1048576.0);
        }
    }

    auto find_probe_block = [&](const std::vector<llama_hybrid_layer_compute_point> & points,
                                bool use_compute_est, double & result_ms) -> bool {
        if (points.empty()) {
            return false;
        }
        const llama_hybrid_layer_compute_point * best = nullptr;
        for (const auto & point : points) {
            if (best == nullptr || std::abs(point.tokens - profile.probe_tokens) <
                                   std::abs(best->tokens - profile.probe_tokens)) {
                best = &point;
            }
        }
        if (best == nullptr || best->layers <= 0) {
            return false;
        }
        const double total = use_compute_est ? best->compute_est_ms : best->wall_ms;
        result_ms = total / best->layers;
        return true;
    };

    if (!find_probe_block(profile.cpu_layer_blocks, false, profile.cpu_full_layer_ms) ||
        (!htp_only_profile &&
         (!find_probe_block(profile.phone_layer_blocks, false, profile.phone_full_layer_ms) ||
          !find_probe_block(profile.phone_layer_blocks, true, profile.phone_full_layer_compute_est_ms)))) {
        return false;
    }
    if (gpu_backend != nullptr && !find_probe_block(profile.gpu_layer_blocks, false, profile.gpu_full_layer_ms)) {
        return false;
    }

    return true;
}

bool llama_hybrid_profile_phone_blocks(llama_hybrid_profile &         profile,
                                       const llama_hybrid_attn_desc & attn_desc,
                                       const llama_hybrid_ffn_desc &  ffn_desc,
                                       ggml_backend_t                 phone_backend) {
    if (phone_backend == nullptr || attn_desc.n_embd != ffn_desc.n_embd) {
        return false;
    }

    const int tokens = profile.probe_tokens;
    if (tokens <= 0) {
        return false;
    }

    profile.phone_blocks.clear();
    for (const int n_layers : LLAMA_HYBRID_PHONE_BLOCK_CANDIDATES) {
        if (profile.n_layer > 0 && n_layers > profile.n_layer) {
            continue;
        }

        llama_hybrid_graph_timing timing;
        if (!llama_hybrid_profile_layer_block_point(attn_desc, ffn_desc, phone_backend, n_layers, tokens, timing)) {
            return false;
        }

        profile.phone_blocks.push_back({
            n_layers, tokens, tokens, timing.wall_ms,
            timing.compute_est_ms, timing.rpc_graph_wire_bytes,
            timing.phone_server_ms
        });
        LLAMA_LOG_ERROR(
            "[HYBRID_PROFILE_DENSE_PHONE_GRAPH] layers=%d tokens=%d "
            "rpc_graph_bytes=%zu wall_ms=%.3f compute_est_ms=%.3f "
            "phone_server_ms=%.3f status=%s\n",
            n_layers, tokens, timing.rpc_graph_wire_bytes,
            timing.wall_ms, timing.compute_est_ms,
            timing.phone_server_ms,
            timing.rpc_graph_wire_bytes > 0 ? "READY" : "NO_WIRE_SHAPE");
    }

    return true;
}

// A genuine independent Profile: each backend benchmarks a self-contained
// multi-layer Graph/Chunk, never a fixed G/P Ring or a Prompt. The existing
// RPC/CUDA transfer probes above measure network and weight movement.
// HTP timings below are reported by private Phone-owned HTP graphs, not
// by the RPC-visible CPU transport.
static bool llama_hybrid_calibrate_independent_ring(
        const llama_hybrid_profile & profile,
        const llama_hybrid_attn_desc & attn_desc,
        const llama_hybrid_ffn_desc & ffn_desc,
        ggml_backend_t cpu, ggml_backend_t gpu, ggml_backend_t phone,
        const char * path) {
    // Independent HTP full-layer profiling is supported by Qwen3 and
    // Llama; the Qwen3-only directional fusion flag is not a prerequisite.
    if (!path || !*path || !cpu || !phone || profile.is_moe) {
        return false;
    }
    // Long-Context evaluation is opt-in: preserve the short 256/512/1024
    // HTP calibration for ordinary ShareGPT40 runs. 4096 is intentionally
    // NOT probed on phones with insufficient HTP memory.
    const bool long_kv_grid = [] {
        const char * value =
            std::getenv("LLAMA_REGION_RING_PROFILE_KV_EXTEND");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    // Short-main benchmarks need REAL 16/24-token HTP/GPU/CPU samples.
    // X=8 is not measured or selected. Older Profiles containing X=8
    // remain readable because the 16/24 measurements are still valid.
    const bool short_chunk_grid = [] {
        const char * value =
            std::getenv("LLAMA_REGION_RING_PROFILE_SHORT_CHUNKS");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    const std::string expected_chunk_grid = short_chunk_grid ?
        "\"chunk_widths\":[16,24,32,64,96,128,192,256]" :
        "\"chunk_widths\":[32,64,96,128,192,256]";
    const std::string legacy_short_chunk_grid =
        "\"chunk_widths\":[8,16,24,32,64,96,128,192,256]";
    {
        std::ifstream cached(path);
        if (cached) {
            bool has_htp = false;
            bool has_kv2048 = false;
            bool has_kv3072 = false;
            // A legacy fixed-X=64 ablation is allowed to reuse a smaller
            // measured grid, but never to synthesize a missing X64 sample.
            std::array<bool, 3> measured_x64 {{false, false, false}};
            bool measured_phone_x64_kv2048 = false;
            std::string row;
            while (std::getline(cached, row)) {
                const bool is_cpu = row.rfind("CPU,", 0) == 0;
                const bool is_gpu = row.rfind("GPU,", 0) == 0;
                const bool is_phone = row.rfind("PHONE,", 0) == 0;
                if (!is_cpu && !is_gpu && !is_phone) {
                    continue;
                }
                std::istringstream fields(row);
                std::vector<std::string> cols;
                std::string cell;
                while (std::getline(fields, cell, ',')) {
                    cols.push_back(cell);
                }
                if (cols.size() < 8) {
                    continue;
                }
                if (is_phone) {
                    has_htp = true;
                    has_kv2048 |= cols[3] == "2048";
                    has_kv3072 |= cols[3] == "3072";
                }
                if (cols[2] != "64") {
                    continue;
                }
                char * finish = nullptr;
                const double compute_ms =
                    std::strtod(cols[7].c_str(), &finish);
                if (finish == cols[7].c_str() || *finish != '\0' ||
                        !std::isfinite(compute_ms) || compute_ms <= 0.0) {
                    continue;
                }
                const size_t index = is_cpu ? 0 : is_gpu ? 1 : 2;
                measured_x64[index] = true;
                if (is_phone && cols[3] == "2048") {
                    measured_phone_x64_kv2048 = true;
                }
            }
            if ((long_kv_grid && (!has_kv2048 || !has_kv3072)) ||
                    (short_chunk_grid && !has_kv2048)) {
                LLAMA_LOG_ERROR(
                    "[INDEPENDENT_PROFILE] status=REJECT"
                    " reason=CACHE_MISSING_LONG_HTP_KV"
                    " kv2048=%d kv3072=%d path=%s"
                    " action=GENERATE_NEW_PROFILE_IN_NEW_OUT_DIR\n",
                    has_kv2048 ? 1 : 0, has_kv3072 ? 1 : 0, path);
                return false;
            }
            if (!has_htp) {
                LLAMA_LOG_ERROR("[INDEPENDENT_PROFILE] status=REJECT"
                                " reason=CACHE_MISSING_HTP path=%s\n", path);
                return false;
            }
            const std::string csv_path(path);
            if (csv_path.find("independent-profile") != std::string::npos) {
                std::string json_path = csv_path;
                const auto suffix = json_path.rfind(".csv");
                if (suffix != std::string::npos &&
                        suffix + 4 == json_path.size()) {
                    json_path.replace(suffix, 4, ".json");
                } else {
                    json_path += ".json";
                }
                std::ifstream saved(json_path);
                if (!saved) {
                    LLAMA_LOG_ERROR(
                        "[INDEPENDENT_PROFILE] status=REJECT"
                        " reason=CACHE_JSON_MISSING path=%s\n",
                        json_path.c_str());
                    return false;
                }
                // A previous V0 profile sampled only through Chunk=128.
                // Never silently reuse it after expanding the measured grid.
                const std::string metadata(
                    (std::istreambuf_iterator<char>(saved)),
                    std::istreambuf_iterator<char>());
                const bool cached_new =
                    metadata.find(expected_chunk_grid) != std::string::npos;
                const bool cached_legacy =
                    short_chunk_grid &&
                    metadata.find(legacy_short_chunk_grid) !=
                        std::string::npos;

                // Strict full-grid equality is correct for the normal
                // adaptive Planner. The no-DAG experiment only ranks
                // fixed-X64 candidates; requiring unused 16/24/192/256
                // samples would discard genuine old X64 measurements.
                // Keep this exception exclusive to the no-DAG opt-in.
                const char * linear_env =
                    std::getenv("LLAMA_REGION_RING_NO_DAG_PLANNER");
                const bool linear_fixed64 =
                    linear_env != nullptr &&
                    std::strcmp(linear_env, "1") == 0 &&
                    !short_chunk_grid;
                bool metadata_has_x64 = false;
                const size_t width_key =
                    metadata.find("\"chunk_widths\"");
                const size_t array_begin =
                    width_key == std::string::npos ?
                        std::string::npos :
                        metadata.find('[', width_key);
                const size_t array_end =
                    array_begin == std::string::npos ?
                        std::string::npos :
                        metadata.find(']', array_begin);
                if (array_end != std::string::npos) {
                    std::istringstream widths(metadata.substr(
                        array_begin + 1, array_end - array_begin - 1));
                    std::string width_text;
                    while (std::getline(widths, width_text, ',')) {
                        char * finish = nullptr;
                        const long width =
                            std::strtol(width_text.c_str(), &finish, 10);
                        if (finish != width_text.c_str() &&
                                *finish == '\0' && width == 64) {
                            metadata_has_x64 = true;
                            break;
                        }
                    }
                }
                const bool fixed64_legacy_compatible =
                    linear_fixed64 && metadata_has_x64 &&
                    metadata.find("\"schema\":1") !=
                        std::string::npos &&
                    metadata.find(
                        "\"mode\":\"INDEPENDENT_BACKEND_PROFILE\"") !=
                        std::string::npos &&
                    metadata.find("\"layers\":64") !=
                        std::string::npos &&
                    measured_x64[0] && measured_x64[1] &&
                    measured_x64[2] && measured_phone_x64_kv2048;
                if (!cached_new && !cached_legacy &&
                        !fixed64_legacy_compatible) {
                    LLAMA_LOG_ERROR(
                        "[INDEPENDENT_PROFILE] status=REJECT"
                        " reason=CACHE_CHUNK_GRID_MISMATCH path=%s"
                        " linear_fixed64=%d metadata_x64=%d"
                        " measured_c64=%d g64=%d n64=%d n64_kv2048=%d"
                        " action=CHECK_EXISTING_PROFILE_GRID\n",
                        json_path.c_str(),
                        linear_fixed64 ? 1 : 0, metadata_has_x64 ? 1 : 0,
                        measured_x64[0] ? 1 : 0,
                        measured_x64[1] ? 1 : 0,
                        measured_x64[2] ? 1 : 0,
                        measured_phone_x64_kv2048 ? 1 : 0);
                    return false;
                }
                if (fixed64_legacy_compatible &&
                        !cached_new && !cached_legacy) {
                    LLAMA_LOG_ERROR(
                        "[INDEPENDENT_PROFILE] event=LEGACY_FIXED64_REUSE"
                        " policy=NO_DAG_ONLY"
                        " x64=C_G_N_MEASURED n64_kv2048=MEASURED"
                        " full_grid=NOT_REQUIRED sampling=SKIPPED"
                        " status=READY\n");
                }
                if (cached_legacy) {
                    LLAMA_LOG_INFO(
                        "[INDEPENDENT_PROFILE] event=LEGACY_SHORT_GRID"
                        " old_x8=CACHED_ONLY"
                        " new_min_chunk=16 action=REUSE_16_PLUS\n");
                }
            }
            LLAMA_LOG_INFO(
                "[INDEPENDENT_PROFILE] event=REUSE path=%s"
                " mode=STANDALONE_BACKEND_GRID status=READY\n", path);
            return true;
        }
    }

    const auto phone_probe = reinterpret_cast<
        ggml_backend_rpc_phone_independent_probe_t>(
            llama_hybrid_rpc_get_proc_address(
                phone, GGML_BACKEND_RPC_PHONE_INDEPENDENT_PROBE_PROC));
    if (!phone_probe) {
        LLAMA_LOG_ERROR("[INDEPENDENT_PROFILE] status=REJECT"
                        " reason=PHONE_RPC_PATCH_32_REQUIRED\n");
        return false;
    }
    const bool full_grid = [] {
        const char * grid = std::getenv("LLAMA_REGION_RING_PROFILE_GRID");
        return grid && std::strcmp(grid, "full") == 0;
    }();
    const std::vector<int> depths = full_grid ?
        std::vector<int>{1, 2, 4, 6} : std::vector<int>{2, 4, 6};
    const std::vector<int> widths = short_chunk_grid ?
        std::vector<int>{16, 24, 32, 64, 96, 128, 192, 256} :
        std::vector<int>{32, 64, 96, 128, 192, 256};
    LLAMA_LOG_INFO(
        "[INDEPENDENT_PROFILE] event=CHUNK_GRID"
        " widths=%s source=MEASURED_BACKENDS status=READY\n",
        short_chunk_grid ? "16,24,32,64,96,128,192,256" :
                           "32,64,96,128,192,256");
    const std::vector<int> kv_spans = long_kv_grid ?
        std::vector<int>{256, 512, 1024, 2048, 3072} :
        short_chunk_grid ?
        std::vector<int>{256, 512, 1024, 2048} :
        std::vector<int>{256, 512, 1024};
    LLAMA_LOG_INFO(
        "[INDEPENDENT_PROFILE] event=KV_GRID mode=%s"
        " kv=%s status=READY\n",
        long_kv_grid ? "LONG_2048_3072" :
            short_chunk_grid ? "MAIN50_CTX_2048" : "DEFAULT",
        long_kv_grid ? "256,512,1024,2048,3072" :
            short_chunk_grid ? "256,512,1024,2048" :
                               "256,512,1024");
    const int first_layer = std::max(0, profile.n_layer / 2 - 3);
    // First write to a temporary file so a failed HTP point never publishes
    // a partial CSV which a later Prompt may mistakenly trust.
    const std::string temporary = std::string(path) + ".tmp";
    std::ofstream csv(temporary, std::ios::trunc);
    if (!csv) {
        LLAMA_LOG_ERROR(
            "[INDEPENDENT_PROFILE] status=REJECT"
            " reason=CSV_OPEN_FAILED path=%s\n", temporary.c_str());
        return false;
    }
    csv << std::fixed << std::setprecision(6);
    csv << "device,layers,tokens,kv_tokens,setup_ms,upload_ms,"
           "prepare_ms,compute_ms,terminal,samples\n";
    struct point {
        std::string dev;
        int layers, tokens, kv_tokens;
        double setup_ms, upload_ms, prepare_ms, compute_ms, output_read_ms;
        int repeats;
        uint64_t htp_weight_bytes = 0;
        double htp_weight_load_ms = 0.0;
    };
    std::vector<point> details;
    const auto record = [&](const char * dev, int layers, int tokens,
                            int kv, double setup, double upload,
                            double prepare, double compute, double read,
                            int repetitions) {
        csv << dev << ',' << layers << ',' << tokens << ',' << kv
            << ',' << setup << ',' << upload << ','
            << prepare << ',' << compute << ",0," << repetitions << '\n';
        details.push_back({dev, layers, tokens, kv,
                           setup, upload, prepare, compute, read, repetitions});
    };

    // G/C graph-block timing is directly measured at each (depth, Chunk).
    // KV=x is the actual graph KV span. The Planner's independent
    // attention profile handles larger KV anchors, so do not fabricate
    // measurements at KV=512/1024 for these synthetic block graphs.
    for (const auto & backend : std::array<
             std::pair<ggml_backend_t, const char *>, 2>{{
                {cpu, "CPU"}, {gpu, "GPU"}}}) {
        if (!backend.first) { continue; } // A backend may own zero layers.
        for (int layers : depths) {
            if (layers > profile.n_layer) { continue; }
            for (int tokens : widths) {
                llama_hybrid_graph_timing timing {};
                if (!llama_hybrid_profile_layer_block_point(
                        attn_desc, ffn_desc, backend.first,
                        layers, tokens, timing)) {
                    LLAMA_LOG_WARN(
                        "[INDEPENDENT_PROFILE] status=SKIP_POINT"
                        " reason=PC_GRAPH_PROBE_UNSUPPORTED_OR_OOM device=%s"
                        " layers=%d tokens=%d\n",
                        backend.second, layers, tokens);
                    continue; // Unsupported shapes are not zero-cost.
                }
                record(backend.second, layers, tokens, tokens, 0, 0,
                       timing.prepare_ms, timing.wall_ms, 0, 1);
                LLAMA_LOG_INFO(
                    "[INDEPENDENT_PROFILE] status=PASS device=%s"
                    " layers=%d chunk=%d kv=%d compute_ms=%.3f"
                    " prepare_ms=%.3f\n",
                    backend.second, layers, tokens, tokens,
                    timing.wall_ms, timing.prepare_ms);
            }
        }
    }

    // The NPU's actual execution is serialized across the independent
    // HTP FastRPC sessions (a consecutive Pn Region is striped), including
    // intermediate Phone-host activation copies.
    for (int layers : depths) {
        if (layers > profile.n_layer ||
                first_layer + layers > profile.n_layer) { continue; }
        for (int tokens : widths) {
            for (int kv : kv_spans) {
                ggml_backend_rpc_phone_owned_plan plan {};
                plan.version = 4;
                // The 108-byte RPC descriptor uses bit 1 to select Llama's
                // Normal-RoPE math; the original Qwen3 bit pattern is kept.
                plan.flags = (attn_desc.rope_type == LLAMA_ROPE_TYPE_NORM ?
                    3u : 1u) | (uint32_t(layers) << 16);
                plan.run_id = 1;
                plan.p2c_run_id = 1;
                plan.region = 0;
                plan.layer = (uint32_t) first_layer;
                plan.total_tokens = (uint32_t) tokens;
                plan.chunk_tokens = (uint32_t) tokens;
                plan.n_embd = (uint32_t) attn_desc.n_embd;
                plan.position_base = 0;
                plan.kv_capacity = (uint32_t) kv;
                plan.n_heads = (uint32_t) attn_desc.n_head;
                plan.n_heads_kv = (uint32_t) attn_desc.n_head_kv;
                plan.head_dim = (uint32_t) (attn_desc.k_dim / attn_desc.n_head_kv);
                plan.n_kv = (uint32_t) kv;
                plan.rope_type = (uint32_t) attn_desc.rope_type;
                plan.n_ctx_orig = (uint32_t) attn_desc.n_ctx_orig;
                plan.kv_type = (uint32_t) GGML_TYPE_F16;
                plan.rms_norm_eps = attn_desc.rms_eps;
                plan.rope_freq_base = attn_desc.freq_base;
                plan.rope_freq_scale = attn_desc.freq_scale;
                // Identical to the existing independent Qwen3 full-layer
                // RoPE probe. No YaRN-specific overrides are inferred.
                plan.rope_ext_factor = 0.0f;
                plan.rope_attn_factor = 1.0f;
                plan.rope_beta_fast = 32.0f;
                plan.rope_beta_slow = 1.0f;
                ggml_rpc_phone_independent_result measured {};
                if (!phone_probe(phone, &plan, 2, 0, &measured) ||
                        measured.repeats == 0 ||
                        !std::isfinite(measured.compute_ms) ||
                        measured.compute_ms <= 0.0) {
                    LLAMA_LOG_WARN(
                        "[INDEPENDENT_PROFILE] status=SKIP_POINT"
                        " reason=REAL_HTP_PROBE_UNSUPPORTED_OR_OOM"
                        " layers=%d tokens=%d kv=%d\n",
                        layers, tokens, kv);
                    continue; // Never publish an invented HTP cost.
                }
                // This is serialized Phone Stage SERVICE, not only the
                // HTP kernel. HTP upload and readback are on the Phone
                // compute lane and cannot be omitted from DAG service.
                // Preserve upload/readback separately in profile.json.
                const double service_ms =
                    measured.upload_ms + measured.compute_ms +
                    measured.output_read_ms;
                if (!std::isfinite(service_ms) ||
                        service_ms <= 0.0 ||
                        !std::isfinite(measured.prepare_ms) ||
                        measured.prepare_ms < 0.0) {
                    LLAMA_LOG_WARN(
                        "[INDEPENDENT_PROFILE] status=SKIP_POINT"
                        " reason=INVALID_HTP_SERVICE_BREAKDOWN"
                        " layers=%d tokens=%d kv=%d\n",
                        layers, tokens, kv);
                    continue;
                }
                record("PHONE", layers, tokens, kv,
                       measured.setup_ms, measured.upload_ms,
                       measured.prepare_ms, service_ms,
                       measured.output_read_ms, (int) measured.repeats);
                details.back().htp_weight_bytes = measured.weight_bytes;
                details.back().htp_weight_load_ms = measured.weight_load_ms;
                LLAMA_LOG_INFO(
                    "[INDEPENDENT_PROFILE] status=PASS device=HTP"
                    " layers=%d chunk=%d kv=%d"
                    " upload_ms=%.3f prepare_ms=%.3f"
                    " htp_compute_ms=%.3f output_read_ms=%.3f"
                    " setup_ms=%.3f service_ms=%.3f\n",
                    layers, tokens, kv, measured.upload_ms,
                    measured.prepare_ms, measured.compute_ms,
                    measured.output_read_ms, measured.setup_ms,
                    service_ms);
            }
        }
    }
    // Require actual HTP KV=2048 service in the main 50-token-range
    // experiment, and KV=2048/3072 only in the legacy long-context grid.
    // Never silently estimate the max Context using only KV<=1024.
    if (long_kv_grid || short_chunk_grid) {
        const std::vector<int> required_kv_anchors = long_kv_grid ?
            std::vector<int>{2048, 3072} : std::vector<int>{2048};
        for (const int required_kv : required_kv_anchors) {
            const bool has_anchor = std::any_of(
                details.begin(), details.end(),
                [required_kv](const point & p) {
                    return p.dev == "PHONE" &&
                           p.kv_tokens == required_kv &&
                           p.compute_ms > 0.0;
                });
            if (!has_anchor) {
                LLAMA_LOG_ERROR(
                    "[INDEPENDENT_PROFILE] status=REJECT"
                    " reason=LONG_HTP_KV_NO_VALID_SAMPLES kv=%d"
                    " action=CHECK_PHONE_HTP_MEMORY_OR_PROBE_LOG\n",
                    required_kv);
                csv.close();
                std::remove(temporary.c_str());
                return false;
            }
        }
    }
    // A partial grid is valid only if every backend participating in
    // the HTP-only 32B Plan has at least one *measured* anchor. A/OFF is
    // intentionally absent; zero-layer choices need no service probes.
    const auto count_device = [&](const char * name) {
        return std::count_if(details.begin(), details.end(),
                             [name](const point & p) {
                                 return p.dev == name;
                             });
    };
    if (!count_device("CPU") || (gpu && !count_device("GPU")) ||
            !count_device("PHONE")) {
        LLAMA_LOG_ERROR(
            "[INDEPENDENT_PROFILE] status=REJECT"
            " reason=REQUIRED_BACKEND_HAS_NO_REAL_SAMPLES"
            " cpu=%zu gpu=%zu npu=%zu\n",
            (size_t) count_device("CPU"),
            (size_t) count_device("GPU"),
            (size_t) count_device("PHONE"));
        csv.close();
        std::remove(temporary.c_str());
        return false;
    }
    if (short_chunk_grid) {
        const auto has_short_measurement = [&](const char * name) {
            return std::any_of(details.begin(), details.end(),
                [name](const point & p) {
                    return p.dev == name && p.tokens > 0 &&
                        p.tokens < 32 && std::isfinite(p.compute_ms) &&
                        p.compute_ms > 0.0;
                });
        };
        const bool cpu_short = has_short_measurement("CPU");
        const bool gpu_short = has_short_measurement("GPU");
        const bool htp_short = has_short_measurement("PHONE");
        if (!cpu_short || (gpu && !gpu_short) || !htp_short) {
            LLAMA_LOG_ERROR(
                "[INDEPENDENT_PROFILE] status=REJECT"
                " reason=SHORT_CHUNK_ANCHOR_UNAVAILABLE"
                " cpu=%d gpu=%d phone=%d"
                " action=CHECK_GPU_HTP_PROBES\n",
                cpu_short ? 1 : 0, gpu_short ? 1 : 0,
                htp_short ? 1 : 0);
            csv.close();
            std::remove(temporary.c_str());
            return false;
        }
    }
    csv.flush();
    if (!csv.good()) {
        csv.close();
        std::remove(temporary.c_str());
        return false;
    }
    csv.close();
    if (std::rename(temporary.c_str(), path) != 0) {
        LLAMA_LOG_ERROR("[INDEPENDENT_PROFILE] status=REJECT"
                        " reason=CSV_ATOMIC_RENAME_FAILED path=%s\n", path);
        std::remove(temporary.c_str());
        return false;
    }

    // Persist machine-readable independent service points, transfer curves,
    // and the actual capabilities. The CSV is directly consumed by the
    // existing C++ Planner; this JSON is the portable Profile artifact.
    std::string json_path(path);
    const size_t csv_suffix = json_path.rfind(".csv");
    if (csv_suffix != std::string::npos &&
            csv_suffix + 4 == json_path.size()) {
        json_path.replace(csv_suffix, 4, ".json");
    } else {
        json_path += ".json";
    }
    const std::string json_tmp = json_path + ".tmp";
    std::ofstream json(json_tmp, std::ios::trunc);
    if (!json) {
        LLAMA_LOG_ERROR("[INDEPENDENT_PROFILE] status=FAIL"
                        " reason=JSON_OPEN_FAILED path=%s\n", json_tmp.c_str());
        std::remove(path);
        return false;
    }
    {
        json << std::fixed << std::setprecision(6);
        json << "{\"schema\":1,\"mode\":\"INDEPENDENT_BACKEND_PROFILE\","
             << "\"model\":{\"layers\":" << profile.n_layer
             << ",\"hidden\":" << profile.n_embd << "},"
             << expected_chunk_grid << ","
             << "\"backends\":{\"G\":\"CUDA\",\"C\":\"CPU\","
             << "\"N\":\"HTP_STRIPED\","
             << "\"A\":\"UNAVAILABLE_IN_HTP_ONLY_MODE\"},"
             << "\"stage_points\":[";
        for (size_t i = 0; i < details.size(); ++i) {
            const auto & p = details[i];
            if (i) { json << ','; }
            json << "{\"device\":\"" << p.dev
                 << "\",\"layers\":" << p.layers
                 << ",\"tokens\":" << p.tokens
                 << ",\"kv_tokens\":" << p.kv_tokens
                 << ",\"setup_ms\":" << p.setup_ms
                 << ",\"upload_ms\":" << p.upload_ms
                 << ",\"prepare_ms\":" << p.prepare_ms
                 << ",\"service_ms\":" << p.compute_ms
                 << ",\"output_read_ms\":" << p.output_read_ms
                 << ",\"samples\":" << p.repeats;
            if (p.dev == "PHONE") {
                const double htp_kernel_ms = p.compute_ms -
                    p.upload_ms - p.output_read_ms;
                const double activation_mib =
                    (double) p.layers * p.tokens *
                    profile.n_embd * sizeof(float) / 1048576.0;
                const double upload_mib_s = p.upload_ms > 0 ?
                    activation_mib * 1000.0 / p.upload_ms : 0.0;
                const double read_mib_s = p.output_read_ms > 0 ?
                    activation_mib * 1000.0 / p.output_read_ms : 0.0;
                const double weights_mib = p.htp_weight_bytes / 1048576.0;
                const double weight_load_mib_s =
                    p.htp_weight_load_ms > 0 ?
                        weights_mib * 1000.0 / p.htp_weight_load_ms : 0.0;
                json << ",\"htp_kernel_ms\":" << htp_kernel_ms
                     << ",\"input_activation_mib\":" << activation_mib
                     << ",\"upload_mib_s\":" << upload_mib_s
                     << ",\"readback_mib_s\":" << read_mib_s
                     << ",\"cold_weight_bytes\":" << p.htp_weight_bytes
                     << ",\"cold_weight_load_ms\":" << p.htp_weight_load_ms
                     << ",\"cold_weight_load_mib_s\":" << weight_load_mib_s;
            }
            json << '}';
        }
        json << "],\"transfers\":{";
        const auto write_transfer = [&](const char * name,
                const std::vector<llama_hybrid_transfer_point> & points,
                bool last) {
            json << '\"' << name << "\":[";
            for (size_t i = 0; i < points.size(); ++i) {
                if (i) { json << ','; }
                const double mib = points[i].bytes / 1048576.0;
                const double mib_s = points[i].ms > 0.0 ?
                    mib * 1000.0 / points[i].ms : 0.0;
                json << "{\"bytes\":" << points[i].bytes
                     << ",\"ms\":" << points[i].ms
                     << ",\"mib_per_s\":" << mib_s << '}';
            }
            json << ']' << (last ? "" : ",");
        };
        write_transfer("pc_to_phone", profile.pc_to_phone, false);
        write_transfer("phone_to_pc", profile.phone_to_pc, false);
        write_transfer("snapshot_phone_to_pc",
                       profile.snapshot_phone_to_pc, false);
        write_transfer("gpu_weight_h2d", profile.gpu_weight_h2d, false);
        write_transfer("gpu_to_pc", profile.gpu_to_pc, true);
        json << "}}\n";
    }
    json.flush();
    const bool json_ok = json.good();
    json.close();
    if (!json_ok || std::rename(json_tmp.c_str(), json_path.c_str()) != 0) {
        LLAMA_LOG_ERROR("[INDEPENDENT_PROFILE] status=FAIL"
                        " reason=JSON_WRITE_OR_RENAME_FAILED path=%s\n",
                        json_path.c_str());
        std::remove(json_tmp.c_str());
        std::remove(path);
        return false;
    }
    LLAMA_LOG_INFO(
        "[INDEPENDENT_PROFILE] event=READY path=%s"
        " rows=%zu network_c2p=%zu network_p2c=%zu"
        " gpu_h2d=%zu source=STANDALONE_G_C_N"
        " phone_rpc_cpu_proxy=SKIPPED status=PASS\n",
        path, details.size(), profile.pc_to_phone.size(),
        profile.phone_to_pc.size(), profile.gpu_weight_h2d.size());
    return true;
}

bool llama_hybrid_autoplan(llama_model_loader & ml, const llama_model_params & params, llama_hybrid_plan & best_plan) {
    llama_hybrid_runtime_plan_clear();

    ggml_backend_ptr cpu;
    ggml_backend_ptr phone;
    ggml_backend_ptr gpu;

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev      = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg      = ggml_backend_dev_backend_reg(dev);
        const std::string  reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : "";

        if (!phone && reg_name == "RPC") {
            phone.reset(ggml_backend_dev_init(dev, nullptr));
        } else if (!cpu && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu.reset(ggml_backend_dev_init(dev, nullptr));
        } else if (!gpu && reg_name == "CUDA" && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu.reset(ggml_backend_dev_init(dev, nullptr));
        }
    }

    if (!cpu || !phone) {
        LLAMA_LOG_ERROR("%s: automatic planning requires CPU and RPC backends\n", __func__);
        return false;
    }

    // Model-load profiling precedes llama_context initialization. The
    // synthetic CPU backend otherwise uses GGML_DEFAULT_N_THREADS (4),
    // even when prefill was configured with -t/-tb 8.
    const int profile_cpu_threads =
        params.hybrid_profile_n_threads_batch > 0 ?
            params.hybrid_profile_n_threads_batch : GGML_DEFAULT_N_THREADS;
    ggml_backend_reg_t cpu_reg =
        ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
    const auto set_cpu_threads = cpu_reg != nullptr ?
        reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(
                cpu_reg, "ggml_backend_set_n_threads")) : nullptr;
    if (set_cpu_threads == nullptr) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_CPU_PROFILE_THREADS] requested=%d "
            "status=REJECT reason=CPU_SET_THREADS_UNAVAILABLE\n",
            profile_cpu_threads);
        return false;
    }
    set_cpu_threads(cpu.get(), profile_cpu_threads);
    // A standalone Backend otherwise builds and destroys a disposable
    // threadpool on EVERY graph compute. Keep one alive across all isolated
    // CPU profile samples, matching the Region Ring Runtime worker lifetime.
    // Declared after cpu, so its destructor unbinds/frees before the Backend.
    llama_hybrid_profile_cpu_threadpool profile_pool;
    if (!profile_pool.attach(cpu.get(), profile_cpu_threads)) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_CPU_PROFILE_THREADS] requested=%d "
            "status=REJECT reason=CPU_PROFILE_POOL_UNAVAILABLE\n",
            profile_cpu_threads);
        return false;
    }
    LLAMA_LOG_INFO(
        "[REGION_RING_PLAN_CPU_PROFILE_THREADS] profile_threads=%d "
        "batch_threads_requested=%d source=%s "
        "threadpool=REUSED_MODEL_LOAD status=APPLIED\n",
        profile_cpu_threads, params.hybrid_profile_n_threads_batch,
        params.hybrid_profile_n_threads_batch > 0 ?
            "BATCH_ARGUMENT" : "BACKEND_DEFAULT");

    const bool is_qwen3_moe =
        llama_hybrid_arch_is_moe(ml.get_arch());
    if (!llama_hybrid_arch_supported(ml.get_arch())) {
        LLAMA_LOG_ERROR(
            "%s: hybrid auto does not support architecture %s\n",
            __func__, ml.get_arch_name().c_str());
        return false;
    }

    int n_layer = 0;
    for (int il = 0; il < 1024; ++il) {
        bool ok = false;
        if (is_qwen3_moe) {
            llama_hybrid_moe_desc desc;
            ok = ml.get_hybrid_moe_desc(il, desc);
        } else {
            llama_hybrid_ffn_desc desc;
            ok = ml.get_hybrid_ffn_desc(il, desc);
        }
        if (!ok) {
            break;
        }
        ++n_layer;
    }
    if (n_layer <= 0) {
        LLAMA_LOG_ERROR(
            "%s: model has no supported %s layers\n",
            __func__, is_qwen3_moe ? "MoE" : "dense FFN");
        return false;
    }

    const int probe_layer = n_layer / 2;
    llama_hybrid_ffn_desc    ffn_desc;
    llama_hybrid_moe_desc    moe_desc;
    llama_hybrid_attn_desc   attn_desc;
    llama_hybrid_output_desc output_desc;

    const bool desc_ok = is_qwen3_moe ?
        ml.get_hybrid_moe_desc(probe_layer, moe_desc) :
        ml.get_hybrid_ffn_desc(probe_layer, ffn_desc);
    if (!desc_ok ||
        !ml.get_hybrid_attn_desc(probe_layer, attn_desc) ||
        !ml.get_hybrid_output_desc(output_desc)) {
        LLAMA_LOG_ERROR(
            "%s: failed to describe probe layer/output at layer %d\n",
            __func__, probe_layer);
        return false;
    }

    llama_hybrid_profile profile;
    profile.is_moe = is_qwen3_moe;
    profile.pc_model_weights_mmap = ml.use_mmap;
    // This bit denotes Qwen3's fused directional Phone island only.
    // Llama's full-layer HTP support is advertised by htp_only_profile;
    // never claim Qwen3's unrelated directional fusion is available.
    profile.dense_phone_region_capable =
        ml.get_arch() == LLM_ARCH_QWEN3;
    profile.n_layer = n_layer;
    profile.n_embd = (int) (is_qwen3_moe ?
        moe_desc.n_embd : ffn_desc.n_embd);
    profile.n_ff = (int) (is_qwen3_moe ?
        moe_desc.n_ff_exp : ffn_desc.n_ff);
    profile.probe_tokens = LLAMA_HYBRID_PROFILE_TOKENS;
    profile.reference_tokens = LLAMA_HYBRID_REFERENCE_TOKENS;
    profile.probe_chunk_min_tokens = 4;
    profile.profile_block_layers = LLAMA_HYBRID_PROFILE_BLOCK_LAYERS;
    const char * controlled_env = std::getenv("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED");
    const bool htp_only_profile = controlled_env &&
        std::strcmp(controlled_env, "1") == 0 &&
        (ml.get_arch() == LLM_ARCH_QWEN3 ||
         ml.get_arch() == LLM_ARCH_LLAMA) &&
        std::getenv("LLAMA_REGION_RING_REAL_STAGE_PROFILE_CSV") != nullptr;
    LLAMA_LOG_INFO("[REGION_RING_HTP_PROFILE] mode=%s source=%s\n",
                   htp_only_profile ? "HTP_ONLY" : "LEGACY",
                   htp_only_profile ? "REAL_STAGE_CSV" : "NATIVE_RPC_PROBES");

    if (!ml.get_hybrid_weight_bytes(
            n_layer,
            profile.model_weight_bytes,
            profile.non_layer_weight_bytes,
            profile.layer_weight_bytes,
            profile.layer_attn_forced_bytes,
            profile.layer_ffn_split_bytes,
            profile.layer_mirrored_bytes) ||
        !llama_hybrid_profile_memory(
            profile, cpu.get(), phone.get(), gpu.get()) ||
        !llama_hybrid_profile_gpu_transfer(
            profile, gpu.get(), cpu.get()) ||
        !llama_hybrid_profile_rpc(
            profile, cpu.get(), phone.get()) ||
        !llama_hybrid_profile_attention(
            profile, attn_desc, cpu.get(), phone.get(), gpu.get(), htp_only_profile) ||
        !llama_hybrid_profile_decode_tail(
            profile, output_desc, attn_desc.rms_eps, cpu.get())) {
        LLAMA_LOG_ERROR("%s: common profiling failed\n", __func__);
        return false;
    }

    if (is_qwen3_moe) {
        LLAMA_LOG_INFO(
            "[HYBRID_MOE] arch=qwen3moe layers=%d n_embd=%" PRId64
            " n_ff_exp=%" PRId64 " experts=%" PRId64
            " topk=%" PRId64 "\n",
            n_layer, moe_desc.n_embd, moe_desc.n_ff_exp,
            moe_desc.n_expert, moe_desc.n_expert_used);

        if (!llama_hybrid_profile_moe_ffn(
                profile, moe_desc, attn_desc, cpu.get(), phone.get()) ||
            !llama_hybrid_profile_moe_full_layer(
                profile, attn_desc, moe_desc,
                cpu.get(), phone.get(), gpu.get())) {
            LLAMA_LOG_ERROR("%s: MoE profiling failed\n", __func__);
            return false;
        }
    } else {
        if (!llama_hybrid_profile_ffn(
                profile, ffn_desc, cpu.get(), phone.get(), htp_only_profile) ||
            !llama_hybrid_profile_full_layer(
                profile, attn_desc, ffn_desc,
                cpu.get(), phone.get(), gpu.get(), htp_only_profile)) {
            LLAMA_LOG_ERROR("%s: dense profiling failed\n", __func__);
            return false;
        }
        // Only the Ring Planner needs the extra one/five-layer RPC wire
        // probes. Leave ordinary Dense --hybrid-auto profiling unchanged.
        // A missing probe keeps the fixed Ring usable, but APPLY must not
        // silently replace Dense graph costs with the MoE P5 constant.
        const bool dense_ring_planner_profile =
            llama_region_ring_enabled() &&
            std::getenv("LLAMA_HYBRID_REGION_RING_PLANNER") != nullptr;
        if (dense_ring_planner_profile && !htp_only_profile &&
                !llama_hybrid_profile_phone_blocks(
                    profile, attn_desc, ffn_desc, phone.get())) {
            profile.phone_blocks.clear();
            LLAMA_LOG_WARN(
                "[HYBRID_PROFILE_DENSE_PHONE_GRAPH] "
                "status=UNAVAILABLE action=KEEP_FIXED_RING\n");
        }
    }

    // HTP-only: calibrate independent backends BEFORE any Plan is searched.
    // The CSV is generated on the first Prompt and reused on the next ones.
    if (htp_only_profile) {
        const char * csv_path =
            std::getenv("LLAMA_REGION_RING_REAL_STAGE_PROFILE_CSV");
        if (!llama_hybrid_calibrate_independent_ring(
                profile, attn_desc, ffn_desc,
                cpu.get(), gpu.get(), phone.get(), csv_path)) {
            LLAMA_LOG_ERROR("[INDEPENDENT_PROFILE] status=FAIL"
                            " action=REJECT_AUTO_PLAN\n");
            return false;
        }
    }

    // CUDA profiling can retain allocations (driver pools / graph state).
    // The initial memory sample predates those probes; re-query the live
    // device before caching an APPLY_WIDE budget so retained CUDA allocations
    // are not incorrectly treated as free space. This is not a WDDM
    // residency-budget query, only the best backend-reported free-VRAM floor.
    const char * ring_memory_mode =
        std::getenv("LLAMA_HYBRID_REGION_RING_PLANNER");
    if (gpu &&
            ring_memory_mode != nullptr &&
            std::strcmp(ring_memory_mode, "apply-wide") == 0) {
        size_t free_after = 0;
        size_t total_after = 0;
        if (llama_hybrid_read_backend_memory(
                gpu.get(), free_after, total_after) &&
                free_after > 0) {
            const size_t previous_free = profile.gpu_free_mem;
            profile.gpu_free_mem =
                previous_free > 0 ?
                std::min(previous_free, free_after) : free_after;
            LLAMA_LOG_INFO(
                "[REGION_RING_GPU_MEMORY_PROFILE] before_free_mib=%.1f "
                "after_free_mib=%.1f budget_free_mib=%.1f "
                "retained_delta_mib=%.1f status=MEASURED\n",
                previous_free / 1048576.0,
                free_after / 1048576.0,
                profile.gpu_free_mem / 1048576.0,
                previous_free > free_after ?
                    (previous_free - free_after) / 1048576.0 : 0.0);
        }
    }

    llama_hybrid_profile_print(profile);

    // Startup-only native Phone GPU graph timing. Runs are already complete;
    // writing the experiment file does not affect Phone graph measurements.
    if (const char * path = std::getenv("LLAMA_REGION_RING_METRICS_FILE")) {
        if (*path != '\0') {
            std::ofstream file(path, std::ios::app);
            if (file) {
                file << std::fixed << std::setprecision(6);
                for (const auto & p : profile.phone_layer_blocks) {
                    file << "{\"type\":\"phone_native_profile\",\"schema\":1,"
                         << "\"kind\":\"layer_block\",\"tokens\":" << p.tokens
                         << ",\"layers\":" << p.layers
                         << ",\"phone_server_ms\":" << p.phone_server_ms
                         << ",\"pc_wall_ms\":" << p.wall_ms
                         << ",\"pc_compute_est_ms\":" << p.compute_est_ms
                         << ",\"prepare_ms\":" << p.prepare_ms << "}\n";
                }
                for (const auto & p : profile.phone_blocks) {
                    file << "{\"type\":\"phone_native_profile\",\"schema\":1,"
                         << "\"kind\":\"dense_phone_graph\",\"tokens\":" << p.tokens
                         << ",\"layers\":" << p.layers
                         << ",\"phone_server_ms\":" << p.phone_server_ms
                         << ",\"pc_wall_ms\":" << p.wall_ms
                         << ",\"pc_compute_est_ms\":" << p.compute_est_ms
                         << ",\"rpc_graph_wire_bytes\":" << p.rpc_graph_wire_bytes
                         << "}\n";
                }
            }
        }
    }

    // The Region Ring dry-run search requires measured compute/transfer
    // samples, not a feasible legacy Hybrid placement. Cache the independent
    // Profile immediately after measurement so a legacy placement rejection
    // cannot silently disable the Ring Planner. No runtime plan is applied.
    const char * ring_plan_env =
        std::getenv("LLAMA_HYBRID_REGION_RING_PLANNER");
    if (llama_region_ring_enabled() && ring_plan_env != nullptr &&
            (std::strcmp(ring_plan_env, "dry-run") == 0 ||
             std::strcmp(ring_plan_env, "apply-baseline") == 0 ||
             std::strcmp(ring_plan_env, "apply-safe") == 0 ||
             std::strcmp(ring_plan_env, "apply-cgp") == 0 ||
             std::strcmp(ring_plan_env, "apply-wide") == 0 ||
             std::strcmp(ring_plan_env, "topology-preview") == 0)) {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        g_llama_hybrid_runtime_profile = profile;
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_PROFILE] phase=MEASURED status=CACHED "
            "cpu=%zu gpu=%zu phone=%zu applied=0\n",
            profile.cpu_layer_blocks.size(),
            profile.gpu_layer_blocks.size(),
            profile.phone_layer_blocks.size());
    }

    llama_hybrid_constraints constraints;
    constraints.target_ctx           = params.hybrid_target_ctx;
    constraints.score_kv_tokens      = params.hybrid_target_ctx;
    constraints.target_ubatch_tokens = params.hybrid_target_ubatch_tokens;
    const bool region_ring_requested = llama_region_ring_enabled();
    if (region_ring_requested) {
        // The Ring layout is the authoritative topology. Old environment
        // overrides (e.g. PC=32 from a T1/P15 run) must not override it:
        // C22+G11+P15+T0 accounts for all 48 layers, but PC=32 does not.
        const auto counts = llama_region_ring_layer_counts(
            llama_region_ring_from_env(profile.n_layer));
        constraints.fixed_tensor_layers = 0;
        constraints.fixed_pc_layers = counts[0] + counts[1];
        constraints.fixed_phone_layers = counts[2];
        constraints.fixed_gpu_pc_layers = counts[1];

        for (const char * name : {
                "LLAMA_HYBRID_FIXED_TENSOR_LAYERS",
                "LLAMA_HYBRID_FIXED_PC_LAYERS",
                "LLAMA_HYBRID_FIXED_PHONE_LAYERS",
                "LLAMA_HYBRID_FIXED_TENSOR_PC_RATIO",
                "LLAMA_HYBRID_FIXED_TENSOR_CHUNK_TOKENS" }) {
            if (const char * value = std::getenv(name)) {
                LLAMA_LOG_WARN(
                    "[REGION_RING_IGNORE_FIXED] name=%s value=%s "
                    "reason=RING_LAYOUT_IS_AUTHORITATIVE\n",
                    name, value);
            }
        }

        LLAMA_LOG_ERROR(
            "[REGION_RING_FIXED] cpu=%d gpu=%d phone=%d pc=%d "
            "tensor=0 gpu_pc=%d status=CONSISTENT\n",
            counts[0], counts[1], counts[2],
            counts[0] + counts[1], counts[1]);
    } else {
    // Legacy planner constraints only apply when Ring mode is disabled.
    if (const char * value =
            std::getenv("LLAMA_HYBRID_FIXED_TENSOR_LAYERS")) {
        char * end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && parsed >= 0 &&
            parsed <= profile.n_layer) {
            constraints.fixed_tensor_layers = (int) parsed;
            LLAMA_LOG_ERROR(
                "[HYBRID_FIXED] tensor_layers=%ld source=environment\n",
                parsed);
        }
    }
    if (const char * value =
            std::getenv("LLAMA_HYBRID_FIXED_PC_LAYERS")) {
        char * end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && parsed >= 0 &&
            parsed <= profile.n_layer) {
            constraints.fixed_pc_layers = (int) parsed;
            LLAMA_LOG_ERROR(
                "[HYBRID_FIXED] pc_layers=%ld source=environment\n",
                parsed);
        }
    }
    if (const char * value =
            std::getenv("LLAMA_HYBRID_FIXED_PHONE_LAYERS")) {
        char * end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && parsed >= 0 &&
            parsed <= profile.n_layer) {
            constraints.fixed_phone_layers = (int) parsed;
            LLAMA_LOG_ERROR(
                "[HYBRID_FIXED] phone_layers=%ld source=environment\n",
                parsed);
        }
    }
    if (const char * value =
            std::getenv("LLAMA_HYBRID_FIXED_TENSOR_PC_RATIO")) {
        char * end = nullptr;
        const float parsed = std::strtof(value, &end);
        if (end != value && *end == '\0' &&
            parsed > 0.0f && parsed < 1.0f) {
            constraints.fixed_tensor_pc_ratio = parsed;
            LLAMA_LOG_ERROR(
                "[HYBRID_FIXED] tensor_pc_ratio=%.5f source=environment\n",
                parsed);
        }
    }
    if (const char * value =
            std::getenv("LLAMA_HYBRID_FIXED_TENSOR_CHUNK_TOKENS")) {
        char * end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && parsed > 0) {
            constraints.fixed_tensor_chunk_tokens = (int) parsed;
            LLAMA_LOG_ERROR(
                "[HYBRID_FIXED] tensor_chunk_tokens=%ld source=environment\n",
                parsed);
        }
    }
    }
    // Legacy layout uses the automatic search; Ring fixes only the device
    // layer totals and still searches chunk sizes within those constraints.
    const size_t pc_budget = llama_hybrid_effective_budget(
        constraints.pc_memory_budget, profile.pc_free_mem, LLAMA_HYBRID_PC_MEMORY_FRACTION);
    const size_t phone_budget = llama_hybrid_effective_budget(
        constraints.phone_memory_budget, profile.phone_free_mem, llama_hybrid_phone_memory_fraction());
    const size_t gpu_budget = llama_hybrid_effective_budget(
        constraints.gpu_memory_budget, profile.gpu_free_mem, LLAMA_HYBRID_GPU_MEMORY_FRACTION);

    const std::vector<llama_hybrid_plan> candidates = llama_hybrid_enumerate_feasible_plans(profile, constraints);
    bool   found                  = false;
    size_t scored                 = 0;
    size_t memory_feasible        = 0;
    size_t memory_estimate_failed = 0;
    size_t reject_pc              = 0;
    size_t reject_phone           = 0;
    size_t reject_gpu             = 0;

    for (auto plan : candidates) {
        if (!llama_hybrid_score_plan(profile, constraints, plan)) {
            continue;
        }
        ++scored;

        // XG/XC/XP are final only after score_plan(). Estimate the runtime peak
        // with those selected chunks, then apply the single memory feasibility filter.
        if (!llama_hybrid_estimate_plan_memory(profile, constraints, plan)) {
            ++memory_estimate_failed;
            continue;
        }
        if (pc_budget > 0 && plan.pc_memory > pc_budget) {
            ++reject_pc;
            continue;
        }
        if (phone_budget > 0 && plan.phone_memory > phone_budget) {
            ++reject_phone;
            continue;
        }
        if (plan.gpu_pc_layers > 0 && (gpu_budget == 0 || plan.gpu_memory > gpu_budget)) {
            ++reject_gpu;
            continue;
        }
        ++memory_feasible;

        if (!found || plan.predicted_ms < best_plan.predicted_ms ||
            (plan.predicted_ms == best_plan.predicted_ms && plan.gpu_memory < best_plan.gpu_memory)) {
            best_plan = plan;
            found     = true;
        }
    }

    LLAMA_LOG_ERROR(
        "[HYBRID_PLAN_MEMORY_FILTER] scored=%zu feasible=%zu estimate_failed=%zu "
        "reject_pc=%zu reject_phone=%zu reject_gpu=%zu pc_budget=%zu phone_budget=%zu gpu_budget=%zu\n",
        scored, memory_feasible, memory_estimate_failed, reject_pc, reject_phone, reject_gpu,
        pc_budget, phone_budget, gpu_budget);

    if (!found) {
        LLAMA_LOG_ERROR("%s: no scoreable hybrid plans\n", __func__);
    } else {
        {
            std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
            g_llama_hybrid_runtime_profile = profile;
            g_llama_hybrid_runtime_constraints = constraints;
        }

        if (best_plan.tensor_layers > 0) {
            if (best_plan.tensor_phone_primary) {
                llama_hybrid_mixed_ratio_layout mixed_layout;
                if (llama_hybrid_mixed_ratio_layout_for_profile(
                        profile, best_plan.tensor_pc_ratio,
                        best_plan.tensor_layers, mixed_layout)) {
                    LLAMA_LOG_ERROR(
                        "[HYBRID_MIXED_R] target=%.5f effective=%.5f "
                        "low=%.5f high=%.5f low_layers=%d high_layers=%d "
                        "tensor_layers=%d\n",
                        best_plan.tensor_pc_ratio,
                        mixed_layout.effective_ratio,
                        mixed_layout.low_ratio,
                        mixed_layout.high_ratio,
                        mixed_layout.low_layers,
                        mixed_layout.high_layers,
                        best_plan.tensor_layers);
                }
            }

            const int work_tokens =
                constraints.target_ubatch_tokens > 0 ?
                    constraints.target_ubatch_tokens :
                    (profile.reference_tokens > 0 ?
                        profile.reference_tokens :
                        LLAMA_HYBRID_REFERENCE_TOKENS);
            const int cpu_layers =
                best_plan.pc_layers - best_plan.gpu_pc_layers;
            int tensor_macro_tokens = work_tokens;
            if (!best_plan.tensor_phone_primary) {
                if (cpu_layers > 0) {
                    tensor_macro_tokens =
                        std::min(work_tokens, best_plan.cpu_chunk_tokens);
                } else if (best_plan.gpu_pc_layers > 0) {
                    tensor_macro_tokens =
                        std::min(work_tokens, best_plan.gpu_chunk_tokens);
                }
            }

            const auto raw_chunks =
                llama_hybrid_split_by_chunk_size(
                    tensor_macro_tokens,
                    best_plan.tensor_chunk_tokens);
            std::vector<int> selected_chunks;
            const bool selected_layout =
                best_plan.tensor_phone_primary ?
                    llama_hybrid_select_tensor_phone_chunks(
                        profile, best_plan.tensor_pc_ratio,
                        tensor_macro_tokens,
                        best_plan.tensor_chunk_tokens,
                        constraints.max_tensor_chunks,
                        selected_chunks) :
                    llama_hybrid_select_tensor_chunks(
                        profile, best_plan.tensor_pc_ratio,
                        tensor_macro_tokens,
                        best_plan.tensor_chunk_tokens,
                        constraints.max_tensor_chunks,
                        selected_chunks);
            if (selected_layout) {
                const auto chunk_list =
                    [](const std::vector<int> & sizes) {
                        std::string result;
                        for (size_t i = 0; i < sizes.size(); ++i) {
                            if (i > 0) {
                                result += ",";
                            }
                            result += std::to_string(sizes[i]);
                        }
                        return result;
                    };
                LLAMA_LOG_ERROR(
                    "[HYBRID_TENSOR_LAYOUT] T=%d primary=%s R=%.3f macro_tokens=%d "
                    "XT=%d raw=%s final=%s chunks=%zu->%zu "
                    "depth_factor=%.3f\n",
                    best_plan.tensor_layers,
                    best_plan.tensor_phone_primary ? "PHONE" : "PC",
                    best_plan.tensor_pc_ratio,
                    tensor_macro_tokens,
                    best_plan.tensor_chunk_tokens,
                    chunk_list(raw_chunks).c_str(),
                    chunk_list(selected_chunks).c_str(),
                    raw_chunks.size(), selected_chunks.size(),
                    llama_hybrid_tensor_depth_factor(
                        best_plan.tensor_layers));
            }
        }
    }

    if (found) {
        llama_hybrid_decode_plan decode_plan;
        if (!llama_hybrid_predict_decode_plan(
                profile, constraints, decode_plan)) {
            LLAMA_LOG_ERROR(
                "[DECODE_PLAN] prediction_failed applied=0\n");
        }
    }

    if (found && !best_plan.tensor_phone_primary &&
        !llama_hybrid_sim_stages(best_plan).empty()) {
        const int reference_tokens = profile.reference_tokens > 0 ?
            profile.reference_tokens : LLAMA_HYBRID_REFERENCE_TOKENS;
        const int work_tokens = constraints.target_ubatch_tokens > 0 ?
            constraints.target_ubatch_tokens : reference_tokens;
        llama_hybrid_sim_result sim;
        if (llama_hybrid_simulate_prefill(profile, constraints, best_plan, work_tokens, true, sim)) {
            LLAMA_LOG_ERROR(
                "[PRED_PIPE_LEGACY] plan=T%d,P%d,C%d,G%d,XG%d,XC%d,XT%d,XP%d sim_ms=%.3f "
                "gpu_busy_ms=%.3f downstream_ms=%.3f gpu_wait_ms=%.3f tensor_peak_mib=%.2f "
                "phone_peak_mib=%.2f schedule=%s\n",
                best_plan.tensor_layers, best_plan.phone_layers, best_plan.pc_layers,
                best_plan.gpu_pc_layers, best_plan.gpu_chunk_tokens, best_plan.cpu_chunk_tokens,
                best_plan.tensor_chunk_tokens, best_plan.phone_chunk_tokens, sim.makespan_ms,
                sim.gpu_busy_ms, sim.downstream_ms, sim.gpu_wait_ms,
                sim.tensor_peak_bytes / 1048576.0, sim.phone_peak_bytes / 1048576.0,
                sim.schedule.c_str());
        }
    }
    return found;
}



static bool llama_hybrid_region_ring_planner_evaluate(
        int tokens, int kv_start, int baseline_chunk,
        std::string * selected_layout, bool topology_preview = false,
        bool baseline_only = false, bool free_cgp = false,
        bool wide_apply = false,
        int * selected_xc = nullptr,
        int * selected_xg = nullptr,
        int * selected_xp = nullptr) {
    if (selected_layout != nullptr) {
        selected_layout->clear();
    }
    if (selected_xc != nullptr) { *selected_xc = 0; }
    if (selected_xg != nullptr) { *selected_xg = 0; }
    if (selected_xp != nullptr) { *selected_xp = 0; }
    llama_hybrid_profile profile;
    {
        std::lock_guard<std::mutex> lock(g_llama_hybrid_runtime_plan_mutex);
        if (!g_llama_hybrid_runtime_profile.has_value()) {
            LLAMA_LOG_ERROR("[REGION_RING_PLAN_REJECT] reason=NO_HYBRID_PROFILE "
                            "action=KEEP_FIXED_RING\n");
            return false;
        }
        profile = *g_llama_hybrid_runtime_profile;
    }
    if (tokens < 16 || profile.n_layer <= 0 || profile.n_embd <= 0 ||
        baseline_chunk <= 0) {
        LLAMA_LOG_ERROR("[REGION_RING_PLAN_REJECT] reason=INVALID_DIMENSIONS "
                        "tokens=%d baseline_x=%d\n", tokens, baseline_chunk);
        return false;
    }

    llama_ring_planner::model model;
    model.layers = profile.n_layer;
    model.tokens = tokens;
    model.kv_start = std::max(0, kv_start);
    model.hidden = profile.n_embd;
    model.slot_pool = (int) LLAMA_REGION_RING_SLOT_POOL_SIZE;
    model.max_tail = 12;
    model.shared_phone_link = true; // Conservative Wi-Fi contention.
    const char * phone_stream_env = std::getenv(
        "LLAMA_HYBRID_REGION_RING_PHONE_RETURN_STREAM");
    model.phone_full_return_stream =
        phone_stream_env != nullptr && std::atoi(phone_stream_env) != 0;
    const auto flag_on = [](const char * name) {
        const char * value = std::getenv(name);
        return value != nullptr && std::strcmp(value, "1") == 0;
    };
    model.phone_autonomous_prebuild = model.phone_full_return_stream &&
        flag_on("LLAMA_REGION_RING_PHONE_AUTONOMOUS") &&
        flag_on("LLAMA_REGION_RING_PHONE_STATIC_TEMPLATES") &&
        flag_on("LLAMA_REGION_RING_PHONE_INPUT_STREAM");
    model.phone_autonomous_final = model.phone_autonomous_prebuild &&
        flag_on("LLAMA_REGION_RING_PHONE_AUTONOMOUS_FINAL");
    model.phone_autonomous_prepare_overlap =
        model.phone_autonomous_prebuild;
    // Explicit empirical overrides are opt-in: network conditions fluctuate,
    // so never silently bake one run's measurements into a persisted Profile.
    const auto optional_ms = [](const char * name, double & target) {
        const char * value = std::getenv(name);
        if (value == nullptr || *value == '\0') {
            return true;
        }
        char * end = nullptr;
        const double parsed = std::strtod(value, &end);
        if (end == value || *end != '\0' ||
                !std::isfinite(parsed) || parsed < 0.0 ||
                parsed > 100000.0) {
            return false;
        }
        target = parsed;
        return true;
    };
    if (model.phone_autonomous_prebuild &&
            !optional_ms("LLAMA_REGION_RING_PLAN_PHONE_AUTO_SETUP_PER_GRAPH_MS",
                         model.phone_auto_setup_per_graph_ms)) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_REJECT] reason=INVALID_PHONE_AUTO_SETUP_MS\n");
        return false;
    }
    if (model.phone_autonomous_final &&
            !optional_ms("LLAMA_REGION_RING_PLAN_PHONE_AUTO_HEAD_MS",
                         model.phone_auto_final_head_ms)) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_REJECT] reason=INVALID_PHONE_AUTO_HEAD_MS\n");
        return false;
    }
    LLAMA_LOG_INFO(
        "[REGION_RING_PLAN_AUTONOMOUS] prebuild=%d final=%d "
        "setup_per_graph_ms=%.3f setup_source=%s head_ms=%.3f "
        "head_source=%s network_source=EXISTING_PROFILE "
        "status=MODELED\n",
        model.phone_autonomous_prebuild ? 1 : 0,
        model.phone_autonomous_final ? 1 : 0,
        model.phone_auto_setup_per_graph_ms,
        model.phone_auto_setup_per_graph_ms >= 0.0 ?
            "EXPLICIT_MEASUREMENT" : "REGISTRATION_PROFILE",
        model.phone_auto_final_head_ms,
        std::getenv("LLAMA_REGION_RING_PLAN_PHONE_AUTO_HEAD_MS") != nullptr ?
            "EXPLICIT_MEASUREMENT" : "UNCALIBRATED_ZERO");
    // Stream uses the legacy Phone->PC GET curve as a timing proxy.
    // Frame count, payload bytes, Sender ordering and dependency fan-out are
    // modeled exactly, but synchronous Arena capture/readback is not separately
    // calibrated yet; compare predicted and measured wall time before tuning.
    // Runtime validation now shows CPU/CUDA compute are independently gated;
    // GPU/Phone CPU wait is no longer the execution bottleneck.
    model.pc_compute_gate = false;
    const char * planner_gpu_stream_env =
        std::getenv("LLAMA_HYBRID_REGION_RING_GPU_WEIGHT_STREAM");
    const char * planner_ring_exec_env =
        std::getenv("LLAMA_HYBRID_REGION_RING_EXEC");
    model.gpu_weight_streaming =
        planner_gpu_stream_env != nullptr &&
        std::atoi(planner_gpu_stream_env) != 0 &&
        planner_ring_exec_env != nullptr &&
        std::strcmp(planner_ring_exec_env, "fifo-pc-phone") == 0;

    // Phone RPC registration is architecture-specific. MoE keeps the
    // previously measured P5 compatibility model. Dense instead profiles
    // real one/five-layer *Dense* graphs and uses their serialized tensor
    // count to predict the wire cost of the concrete Phone stage.
    if (profile.is_moe) {
        double graph_wire_ms = 0.0;
        constexpr size_t OBSERVED_P5_GRAPH_BYTES = 117676;
        if (!llama_hybrid_transfer_cost(
                profile.pc_to_phone, OBSERVED_P5_GRAPH_BYTES,
                graph_wire_ms)) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_REJECT] reason=NO_PC_TO_PHONE_PROFILE\n");
            return false;
        }
        model.phone_register_ms =
            std::max(0.0, profile.rpc_submit_ms) + graph_wire_ms;
    } else if (flag_on("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED")) {
        // Graphless HTP registration is not an RPC CPU Graph upload.
        // Runtime Stage samples will override this fixed-cost prior.
        const double submit = std::max(0.01, profile.rpc_submit_ms);
        model.phone_register_ms = submit;
        model.phone_registration_cost = [submit](
                llama_region_ring_stage_kind kind, int layers,
                int tokens, bool embedded_directional, double & cost) {
            GGML_UNUSED(tokens);
            GGML_UNUSED(embedded_directional);
            if (kind != llama_region_ring_stage_kind::PHONE || layers <= 0) {
                return false;
            }
            cost = submit * layers;
            return true;
        };
        LLAMA_LOG_INFO("[REGION_RING_PLAN_PHONE_COST] source=HTP_GRAPHLESS"
                       " cpu_rpc_graph_probe=SKIPPED status=ESTIMATED\n");
    } else {
        size_t single_wire_bytes = 0;
        size_t five_wire_bytes = 0;
        for (const auto & sample : profile.phone_blocks) {
            if (sample.layers == 1) {
                single_wire_bytes = sample.rpc_graph_wire_bytes;
            } else if (sample.layers == 5) {
                five_wire_bytes = sample.rpc_graph_wire_bytes;
            }
        }
        if (single_wire_bytes == 0 || five_wire_bytes == 0) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_REJECT] reason=NO_DENSE_PHONE_GRAPH_PROFILE "
                "samples=%zu status=KEEP_BASELINE\n",
                profile.phone_blocks.size());
            return false;
        }
        const char * region_fusion =
            std::getenv("LLAMA_HYBRID_DENSE_PHONE_REGION");
        const bool dense_region_fusion =
            profile.dense_phone_region_capable &&
            region_fusion != nullptr &&
            std::atoi(region_fusion) != 0;
        const double single_bytes = (double) single_wire_bytes;
        const double per_layer_bytes =
            std::max(0.0,
                ((double) five_wire_bytes - single_bytes) / 4.0);
        const double rpc_submit_ms =
            std::max(0.0, profile.rpc_submit_ms);

        model.phone_registration_cost =
            [&profile, single_bytes, per_layer_bytes, rpc_submit_ms,
             dense_region_fusion](
                    llama_region_ring_stage_kind kind, int layers,
                    int tokens, bool embedded_directional,
                    double & cost) -> bool {
                GGML_UNUSED(tokens);
                if (layers <= 0) {
                    return false;
                }
                auto cost_of_graph =
                    [&](double bytes, double & ms) -> bool {
                        if (!std::isfinite(bytes) ||
                                bytes <= 0.0 ||
                                bytes > (double)
                                    std::numeric_limits<size_t>::max()) {
                            return false;
                        }
                        double wire_ms = 0.0;
                        if (!llama_hybrid_transfer_cost(
                                profile.pc_to_phone,
                                (size_t) std::ceil(bytes),
                                wire_ms)) {
                            return false;
                        }
                        ms = rpc_submit_ms + wire_ms;
                        return std::isfinite(ms) && ms >= 0.0;
                    };

                // A direct Phone Full stage is one RPC graph per outer
                // Chunk. With an embedded Dense directional island the
                // device-local region is one graph ONLY when its fused
                // builder is enabled; the legacy Meta fallback submits
                // Attention/FFN subgraphs separately.
                if (kind == llama_region_ring_stage_kind::PHONE) {
                    if (embedded_directional &&
                            !dense_region_fusion) {
                        double one_sg_ms = 0.0;
                        if (!cost_of_graph(
                                single_bytes / 2.0,
                                one_sg_ms)) {
                            return false;
                        }
                        cost = (double) (2 * layers) * one_sg_ms;
                        return true;
                    }
                    return cost_of_graph(
                        single_bytes +
                        per_layer_bytes * (layers - 1),
                        cost);
                }

                if (kind == llama_region_ring_stage_kind::C2P ||
                        kind == llama_region_ring_stage_kind::P2C) {
                    double one_sg_ms = 0.0;
                    if (!cost_of_graph(
                            single_bytes / 2.0, one_sg_ms)) {
                        return false;
                    }
                    // Dense C2P sends a Phone FFN shard; P2C executes
                    // Phone Attention and FFN separately around READY.
                    cost = (kind == llama_region_ring_stage_kind::C2P ?
                            1.0 : 2.0) * one_sg_ms;
                    return true;
                }
                cost = 0.0;
                return true;
            };

        LLAMA_LOG_DEBUG(
            "[REGION_RING_PLAN_PHONE_COST] arch=DENSE "
            "source=RPC_WIRE_DENSE_GRAPH_PROBE "
            "graph_bytes_1=%zu graph_bytes_5=%zu "
            "rpc_submit_ms=%.3f fusion=%d "
            "meta_sgs_per_layer=2 fallback=UNFUSED "
            "status=CALIBRATED\n",
            single_wire_bytes, five_wire_bytes,
            rpc_submit_ms, dense_region_fusion ? 1 : 0);
    }

    model.compute_ms = [&profile](
            llama_region_ring_device dev, int layers,
            int query_tokens, int kv_tokens, double & cost) -> bool {
        const auto & block = dev == llama_region_ring_device::CPU ?
            profile.cpu_layer_blocks :
            dev == llama_region_ring_device::GPU ?
            profile.gpu_layer_blocks : profile.phone_layer_blocks;
        const auto & attn = dev == llama_region_ring_device::CPU ?
            profile.cpu_attn :
            dev == llama_region_ring_device::GPU ?
            profile.gpu_attn : profile.phone_attn;

        double base = 0.0;
        double attn_ref = 0.0;
        double attn_now = 0.0;
        const bool use_compute_est = dev == llama_region_ring_device::PHONE;
        if (!llama_hybrid_layer_block_total_cost(
                block, query_tokens, layers, use_compute_est, base)) {
            return false;
        }
        // Some Phone probes expose wall_ms before compute_est_ms is filled.
        // Never interpret a zero compute estimate as a free GPU Region.
        if (use_compute_est && base <= 0.0 &&
                !llama_hybrid_layer_block_total_cost(
                    block, query_tokens, layers, false, base)) {
            return false;
        }
        if (!(base > 0.0) ||
                !llama_hybrid_attn_cost(
                    attn, query_tokens, query_tokens, attn_ref) ||
                !llama_hybrid_attn_cost(
                    attn, query_tokens, kv_tokens, attn_now)) {
            return false;
        }
        cost = base + layers * (attn_now - attn_ref);
        return std::isfinite(cost) && cost > 0.0;
    };

    model.prepare_ms = [&profile](
            llama_region_ring_device dev, int layers,
            int query_tokens, int kv_tokens, double & cost) -> bool {
        GGML_UNUSED(kv_tokens);
        const auto & block =
            dev == llama_region_ring_device::CPU ?
                profile.cpu_layer_blocks :
            dev == llama_region_ring_device::GPU ?
                profile.gpu_layer_blocks :
                profile.phone_layer_blocks;
        if (!llama_hybrid_layer_block_prepare_total_cost(
                block, query_tokens, layers, cost)) {
            return false;
        }
        return std::isfinite(cost) && cost >= 0.0;
    };

    model.transfer_ms = [&profile](
            llama_region_ring_device src,
            llama_region_ring_device dst,
            size_t bytes, double & cost) -> bool {
        // A GPU<->CPU crossing uses the measured GPU->PC staging curve as a
        // first approximation. Its uncertainty must be checked by A/B timing.
        const auto & points =
            src == llama_region_ring_device::PHONE ?
                (!profile.phone_to_pc.empty() ?
                    profile.phone_to_pc :
                    profile.snapshot_phone_to_pc) :
            dst == llama_region_ring_device::PHONE ?
                profile.pc_to_phone : profile.gpu_to_pc;
        return llama_hybrid_transfer_cost(points, bytes, cost);
    };

    // One-time real-path profile import. The CSV must come from actual Ring
    // Stage execution on the same model/hardware. Incomplete coverage falls
    // back to independent legacy Profile functions; the measured samples
    // never launch an additional inference during the DAG search.
    if (const char * csv_path =
            std::getenv("LLAMA_REGION_RING_REAL_STAGE_PROFILE_CSV")) {
        if (*csv_path != '\0') {
            auto measured =
                std::make_shared<llama_ring_planner::real_stage_profile>();
            std::string why;
            if (!measured->load(csv_path, why)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_REAL_STAGE_PROFILE] status=REJECT "
                    "reason=%s path=%s\n", why.c_str(), csv_path);
                return false;
            }
            const auto base_compute = model.compute_ms;
            const auto base_prepare = model.prepare_ms;
            const bool htp_graphless_kv =
                flag_on("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED");
            const auto measured_kv = [htp_graphless_kv](
                    llama_region_ring_device d, int tokens, int kv) -> int {
                return htp_graphless_kv &&
                        d == llama_region_ring_device::PHONE ?
                    llama_ring_planner::phone_graphless_profile_kv(
                        tokens, kv) : kv;
            };
            if (htp_graphless_kv) {
                LLAMA_LOG_INFO(
                    "[REGION_RING_PROFILE_KV] source=PHONE_HTP_GRAPHLESS"
                    " logical_kv=%d coarse_kv=%d padded_kv=%d"
                    " stride=256 status=CALIBRATED_SHAPE\n",
                    model.tokens, model.kv_start + model.tokens / 2,
                    llama_ring_planner::phone_graphless_profile_kv(
                        128, model.kv_start + model.tokens / 2));
            }
            const auto cost_kind =
                llama_ring_planner::real_stage_phase::COMPUTE;
            const auto prep_kind =
                llama_ring_planner::real_stage_phase::PREPARE;
            const auto setup_kind =
                llama_ring_planner::real_stage_phase::SETUP;
            model.compute_ms = [measured, base_compute, cost_kind, measured_kv](
                    llama_region_ring_device d, int layers, int tokens,
                    int kv, double & ms) {
                const int physical_kv = measured_kv(d, tokens, kv);
                return (physical_kv > 0 &&
                    measured->estimate(
                        d, layers, tokens, physical_kv,
                        false, cost_kind, ms)) ||
                    base_compute(d, layers, tokens, kv, ms);
            };
            model.prepare_ms = [measured, base_prepare, prep_kind, measured_kv](
                    llama_region_ring_device d, int layers, int tokens,
                    int kv, double & ms) {
                const int physical_kv = measured_kv(d, tokens, kv);
                return (physical_kv > 0 &&
                    measured->estimate(
                        d, layers, tokens, physical_kv,
                        false, prep_kind, ms)) ||
                    !base_prepare ||
                    base_prepare(d, layers, tokens, kv, ms);
            };
            // The explicit w/o Multi-Cycle topology has one P21
            // (layers [36,57)) rather than P4/P5 stages. HTP executes
            // this Region as serial per-layer subplans. For this exact
            // ablation only, compose calibrated Phone block costs instead
            // of extrapolating a nonexistent measured 21-layer graph.
            const auto estimate_real_region =
                [measured](llama_region_ring_device d,
                           int begin, int end, int tokens, int physical_kv,
                           bool terminal, llama_ring_planner::real_stage_phase phase,
                           double & ms) -> bool {
                    if (physical_kv <= 0) { return false; }
                    const bool final_phone =
                        d == llama_region_ring_device::PHONE && terminal;
                    if (measured->estimate(
                            d, end - begin, tokens, physical_kv,
                            final_phone, phase, ms)) {
                        return true;
                    }
                    // G36 is one execution stage. The resident Profile does not
                    // measure paging at this depth; sum measured compute blocks
                    // only as a Chunk-ranking proxy, never as runtime windows.
                    if (llama_region_ring_monolithic_gpg_enabled() &&
                            d == llama_region_ring_device::GPU &&
                            begin == 0 && end == 36 && !terminal) {
                        double total = 0.0;
                        for (const int depth : {7, 7, 8, 7, 7}) {
                            double block = 0.0;
                            if (!measured->estimate(d, depth, tokens, physical_kv,
                                    false, phase, block) ||
                                    !std::isfinite(block) || block < 0.0) {
                                return false; // existing independent fallback
                            }
                            total += block;
                        }
                        ms = total;
                        return std::isfinite(ms);
                    }
                    return (llama_region_ring_gpg_ablation_enabled() ||
                            llama_region_ring_monolithic_gpg_enabled()) &&
                        d == llama_region_ring_device::PHONE &&
                        begin == 36 && end == 57 && !terminal &&
                        measured->estimate_phone_serial_blocks(
                            end - begin, tokens, physical_kv, false, phase, ms);
                };
            model.compute_region_ms =
                [estimate_real_region, base_compute, cost_kind, measured_kv](
                    llama_region_ring_device d, int begin, int end,
                    int tokens, int kv, bool terminal, double & ms) {
                    const int physical_kv = measured_kv(d, tokens, kv);
                    return estimate_real_region(
                            d, begin, end, tokens, physical_kv, terminal,
                            cost_kind, ms) ||
                        base_compute(d, end - begin, tokens, kv, ms);
                };
            model.prepare_region_ms =
                [estimate_real_region, base_prepare, prep_kind, measured_kv](
                    llama_region_ring_device d, int begin, int end,
                    int tokens, int kv, bool terminal, double & ms) {
                    const int physical_kv = measured_kv(d, tokens, kv);
                    return estimate_real_region(
                            d, begin, end, tokens, physical_kv, terminal,
                            prep_kind, ms) ||
                        !base_prepare ||
                        base_prepare(d, end - begin, tokens, kv, ms);
                };
            model.phone_autonomous_graph_setup_ms =
                [measured, &model, setup_kind](
                    int layers, int tokens, bool terminal, double & ms) {
                    // The actual registration callback is preserved as a
                    // fallback when a measured shape is absent.
                    // Registration builds HTP graphs with padded KV
                    // metadata (minimum 256), not KV=stage Chunk length.
                    // Reuse the corresponding independently calibrated
                    // Graph setup; otherwise keep the nonzero cost prior.
                    const int padded_kv =
                        llama_ring_planner::phone_graphless_profile_kv(
                            tokens, tokens);
                    if (padded_kv > 0 &&
                            (measured->estimate(
                                 llama_region_ring_device::PHONE, layers,
                                 tokens, padded_kv, terminal, setup_kind, ms) ||
                             ((llama_region_ring_gpg_ablation_enabled() ||
                               llama_region_ring_monolithic_gpg_enabled()) &&
                              layers == 21 && !terminal &&
                              measured->estimate_phone_serial_blocks(
                                  layers, tokens, padded_kv, false,
                                  setup_kind, ms)))) {
                        return true;
                    }
                    return llama_ring_planner::phone_registration_cost(
                        model, llama_region_ring_stage_kind::PHONE,
                        layers, tokens, false, ms);
                };
            if (llama_region_ring_monolithic_gpg_enabled()) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_MONOLITHIC_GPG_PROFILE]"
                    " gpu36=CALIBRATED_BLOCK_PROXY driver_paging=UNMODELED"
                    " phone21=SERIAL_BLOCK_COMPOSITION status=READY\n");
            }
            if (llama_region_ring_gpg_ablation_enabled()) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_GPG_PROFILE] mode=HTP_SERIAL_BLOCK_COMPOSITION"
                    " logical_phone_layers=21 blocks=PROFILE_CALIBRATED"
                    " direct_depth_extrapolation=DISABLED"
                    " missing_sample=FAIL_CLOSED status=READY\n");
            }
            LLAMA_LOG_INFO(
                "[REGION_RING_REAL_STAGE_PROFILE] status=LOADED "
                "points=%zu path=%s missing=LEGACY_FALLBACK\n",
                measured->size(), csv_path);
        }
    }

    if (!profile.duplex_phone_link.empty()) {
        model.duplex_slowdown = [&profile](
                size_t c2p_bytes, size_t p2c_bytes,
                double & c2p_factor, double & p2c_factor) -> bool {
            // The duplex probe measured equal-size SET and GET. Until
            // asymmetric paired probes are available, interpolate each
            // direction's slowdown by its OWN payload size. This is a
            // calibrated first-order approximation, not a 2D bandwidth
            // surface. Clamp outlier speedups caused by Wi-Fi jitter.
            const auto & pts = profile.duplex_phone_link;
            const auto at = [&](size_t bytes, bool c2p) {
                const auto slowdown = [&](const llama_hybrid_duplex_transfer_point & p) {
                    const double solo = c2p ?
                        p.c2p_solo_ms : p.p2c_solo_ms;
                    const double both = c2p ?
                        p.c2p_concurrent_ms : p.p2c_concurrent_ms;
                    return solo > 0.0 && std::isfinite(solo) &&
                           std::isfinite(both) && both > 0.0 ?
                           std::clamp(both / solo, 1.0, 3.0) : 1.0;
                };
                if (bytes <= pts.front().bytes) {
                    return slowdown(pts.front());
                }
                if (bytes >= pts.back().bytes) {
                    return slowdown(pts.back());
                }
                const auto upper = std::lower_bound(
                    pts.begin(), pts.end(), bytes,
                    [](const llama_hybrid_duplex_transfer_point & p, size_t n) {
                        return p.bytes < n;
                    });
                const auto lower = upper - 1;
                const double x0 = std::log((double) lower->bytes);
                const double x1 = std::log((double) upper->bytes);
                const double x = std::log((double) bytes);
                const double alpha = x1 > x0 ?
                    std::clamp((x - x0) / (x1 - x0), 0.0, 1.0) : 0.0;
                return (1.0 - alpha) * slowdown(*lower) +
                       alpha * slowdown(*upper);
            };
            if (c2p_bytes == 0 || p2c_bytes == 0) {
                return false;
            }
            c2p_factor = at(c2p_bytes, true);
            p2c_factor = at(p2c_bytes, false);
            return std::isfinite(c2p_factor) &&
                   std::isfinite(p2c_factor);
        };
    }

    const auto read_boundary_ratio =
        [](const char * name, float fallback, float & ratio) {
            const char * raw = std::getenv(name);
            ratio = raw != nullptr && raw[0] != '\0' ?
                std::strtof(raw, nullptr) : fallback;
            return std::isfinite(ratio) &&
                ratio > 0.0f && ratio < 1.0f;
        };
    float c2p_pc_ratio = 1.0f / 3.0f;
    float p2c_pc_ratio = 1.0f / 3.0f;
    const bool directional_ratio_ok =
        read_boundary_ratio(
            "LLAMA_HYBRID_REGION_C2P_PC_RATIO",
            1.0f / 3.0f, c2p_pc_ratio) &&
        read_boundary_ratio(
            "LLAMA_HYBRID_REGION_P2C_PC_RATIO",
            1.0f / 3.0f, p2c_pc_ratio);

    if (directional_ratio_ok) {
        model.directional_ms =
            [&profile, c2p_pc_ratio, p2c_pc_ratio](
                    llama_region_ring_stage_kind kind,
                    int tokens, int kv_tokens,
                    double & cost) -> bool {
                const bool c2p =
                    kind == llama_region_ring_stage_kind::C2P;
                const bool p2c =
                    kind == llama_region_ring_stage_kind::P2C;
                if ((!c2p && !p2c) || tokens <= 0 ||
                        kv_tokens < tokens) {
                    return false;
                }

                const auto & attn_points =
                    c2p ? profile.cpu_attn : profile.phone_attn;
                const auto & layer_points =
                    c2p ? profile.cpu_layer_blocks :
                          profile.phone_layer_blocks;
                const auto & primary_ffn =
                    c2p ? profile.cpu_ffn : profile.phone_ffn;
                const float pc_ratio =
                    c2p ? c2p_pc_ratio : p2c_pc_ratio;

                double attn_kv_ms = 0.0;
                double attn_base_ms = 0.0;
                double layer_base_ms = 0.0;
                double full_ffn_ms = 0.0;
                double pc_ffn_ms = 0.0;
                double phone_ffn_ms = 0.0;
                if (!llama_hybrid_attn_cost(
                        attn_points, tokens, kv_tokens,
                        attn_kv_ms) ||
                    !llama_hybrid_attn_cost(
                        attn_points, tokens, tokens,
                        attn_base_ms) ||
                    !llama_hybrid_layer_block_cost(
                        layer_points, tokens, !c2p,
                        layer_base_ms) ||
                    !llama_hybrid_ffn_cost(
                        primary_ffn, tokens, 1.0f,
                        full_ffn_ms) ||
                    !llama_hybrid_ffn_cost(
                        profile.cpu_ffn, tokens, pc_ratio,
                        pc_ffn_ms) ||
                    !llama_hybrid_ffn_cost(
                        profile.phone_ffn, tokens,
                        1.0f - pc_ratio, phone_ffn_ms)) {
                    return false;
                }

                const size_t bytes =
                    (size_t) profile.n_embd *
                    (size_t) tokens * sizeof(float);
                double first_wire_ms = 0.0;
                double second_wire_ms = 0.0;
                double pipeline_ms = 0.0;

                if (c2p) {
                    // Current Region C2P is not the legacy PC-primary Tensor
                    // protocol. Ownership flips to Phone:
                    //
                    //   PC Router/READY ----> Phone
                    //   PC FFN -----------\
                    //                       +--> PC partial ----> Phone Reduce
                    //   Phone FFN <--------/
                    //
                    // Both network legs therefore use PC->Phone. The second
                    // transfer shares that link and cannot start until READY
                    // has drained and the PC partial exists.
                    if (!llama_hybrid_transfer_cost(
                            profile.pc_to_phone, bytes,
                            first_wire_ms) ||
                        !llama_hybrid_transfer_cost(
                            profile.pc_to_phone, bytes,
                            second_wire_ms)) {
                        return false;
                    }
                    const double ready_end = first_wire_ms;
                    const double pc_finish = pc_ffn_ms;
                    const double phone_finish =
                        ready_end + phone_ffn_ms;
                    const double partial_start =
                        std::max(ready_end, pc_finish);
                    const double partial_end =
                        partial_start + second_wire_ms;
                    pipeline_ms =
                        std::max(phone_finish, partial_end) +
                        profile.reduce_ms;
                } else {
                    // Current Region P2C likewise differs from the legacy
                    // Phone-primary Tensor protocol. Ownership flips to PC:
                    //
                    //   Phone Router/READY ----> PC FFN
                    //   Phone FFN -------------\
                    //                            +--> Phone partial ----> PC Reduce
                    //
                    // Route and folded partial both move Phone->PC. Route
                    // uses the snapshot path; the folded partial uses the
                    // ordinary return path. The Phone FFN may overlap the
                    // route transfer, but both network legs share one link.
                    const auto & route_points =
                        !profile.snapshot_phone_to_pc.empty() ?
                            profile.snapshot_phone_to_pc :
                            profile.phone_to_pc;
                    const auto & return_points =
                        !profile.phone_to_pc.empty() ?
                            profile.phone_to_pc :
                            profile.snapshot_phone_to_pc;
                    if (!llama_hybrid_transfer_cost(
                            route_points, bytes,
                            first_wire_ms) ||
                        !llama_hybrid_transfer_cost(
                            return_points, bytes,
                            second_wire_ms)) {
                        return false;
                    }
                    const double route_end = first_wire_ms;
                    const double pc_finish =
                        route_end + pc_ffn_ms;
                    const double phone_finish = phone_ffn_ms;
                    const double return_start =
                        std::max(route_end, phone_finish);
                    const double return_end =
                        return_start + second_wire_ms;
                    pipeline_ms =
                        std::max(pc_finish, return_end) +
                        profile.reduce_ms;
                }

                const double misc_ms =
                    std::max(
                        0.0,
                        layer_base_ms -
                        attn_base_ms -
                        full_ffn_ms);
                cost = attn_kv_ms + misc_ms + pipeline_ms;
                return std::isfinite(cost) && cost >= 0.0;
            };

        model.directional_prepare_ms =
            [&profile, c2p_pc_ratio, p2c_pc_ratio](
                    llama_region_ring_stage_kind kind,
                    int tokens, int,
                    double & cost) -> bool {
                const bool c2p =
                    kind == llama_region_ring_stage_kind::C2P;
                const bool p2c =
                    kind == llama_region_ring_stage_kind::P2C;
                if ((!c2p && !p2c) || tokens <= 0) {
                    return false;
                }

                const auto & primary_layers =
                    c2p ? profile.cpu_layer_blocks :
                          profile.phone_layer_blocks;
                const auto & primary_ffn =
                    c2p ? profile.cpu_ffn : profile.phone_ffn;
                const auto & remote_ffn =
                    c2p ? profile.phone_ffn : profile.cpu_ffn;
                const float pc_ratio =
                    c2p ? c2p_pc_ratio : p2c_pc_ratio;
                const float primary_ratio =
                    c2p ? pc_ratio : 1.0f - pc_ratio;
                const float remote_ratio =
                    c2p ? 1.0f - pc_ratio : pc_ratio;

                double full_prepare = 0.0;
                double full_ffn_prepare = 0.0;
                double primary_ffn_prepare = 0.0;
                double remote_ffn_prepare = 0.0;
                if (!llama_hybrid_layer_block_prepare_total_cost(
                        primary_layers, tokens, 1,
                        full_prepare) ||
                    !llama_hybrid_ffn_prepare_cost(
                        primary_ffn, tokens, 1.0f,
                        full_ffn_prepare) ||
                    !llama_hybrid_ffn_prepare_cost(
                        primary_ffn, tokens, primary_ratio,
                        primary_ffn_prepare) ||
                    !llama_hybrid_ffn_prepare_cost(
                        remote_ffn, tokens, remote_ratio,
                        remote_ffn_prepare)) {
                    return false;
                }

                cost =
                    std::max(0.0, full_prepare - full_ffn_prepare) +
                    primary_ffn_prepare +
                    remote_ffn_prepare;
                return std::isfinite(cost) && cost >= 0.0;
            };
    }

    std::function<bool(
        const std::vector<llama_region_ring_region> &)>
        boundary_memory_feasible;

    const size_t weight_fallback = profile.total_weight_bytes_per_layer;
    const bool have_layer_weights =
        profile.layer_weight_bytes.size() == (size_t) profile.n_layer ||
        weight_fallback != 0;
    // Physical Bank-count ablation must be in scope for forced-layout
    // validation as well as model-memory callbacks.
    const char * bank_count_env =
        std::getenv("LLAMA_REGION_RING_GPU_BANK_COUNT");
    const bool single_gpu_bank =
        bank_count_env != nullptr &&
        std::strcmp(bank_count_env, "1") == 0;
    // Aggregate all memory callback outcomes without writing per-candidate
    // logs in the hot search loop. They are calls, not unique layouts.
    auto htp_memory_diag = std::make_shared<std::array<size_t, 7>>();
    htp_memory_diag->fill(0);
    const bool htp_session_guard =
        flag_on("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED");
    // Explicit opt-in. A model loaded with --no-mmap always uses full PC
    // model-weight residency, regardless of this environment variable.
    const bool pc_mmap_budget_requested =
        flag_on("LLAMA_REGION_RING_PC_MMAP_BUDGET");
    if (pc_mmap_budget_requested &&
            (!wide_apply || !htp_session_guard ||
             !model.gpu_weight_streaming ||
             !profile.pc_model_weights_mmap)) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PC_MEMORY_POLICY] mode=MMAP_WINDOWED "
            "model_mmap=%d htp_guard=%d gpu_stream=%d "
            "status=REJECT reason=ACTUAL_MMAP_AND_HTP_STREAM_REQUIRED\n",
            profile.pc_model_weights_mmap ? 1 : 0,
            htp_session_guard ? 1 : 0,
            model.gpu_weight_streaming ? 1 : 0);
        return false;
    }
    const bool pc_mmap_windowed = pc_mmap_budget_requested;
    if (pc_mmap_windowed && profile.pc_free_mem == 0) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PC_MEMORY_POLICY] status=REJECT "
            "reason=PC_FREE_MEMORY_UNAVAILABLE\n");
        return false;
    }
    if (htp_session_guard && wide_apply) {
        LLAMA_LOG_INFO(
            "[REGION_RING_PC_MEMORY_POLICY] mode=%s model_mmap=%d "
            "cpu_weights=FULL gpu_host_weights=%s "
            "phone_pc_weights=%s htp_ram=SEPARATE "
            "pc_free_mib=%.1f status=CONFIGURED\n",
            pc_mmap_windowed ? "MMAP_WINDOWED" : "RESIDENT_FULL",
            profile.pc_model_weights_mmap ? 1 : 0,
            pc_mmap_windowed ? "TWO_BANK_WINDOWS" : "FULL_RESIDENT",
            pc_mmap_windowed ? "FILE_BACKED" : "FULL_RESIDENT",
            profile.pc_free_mem / 1048576.0);
    }
    // Resolve FORCE once, before constructing any estimated memory guards.
    // This also permits forced execution when the free-RAM sample is absent.
    const auto forced_value_present = [](const char * key) {
        const char * raw = std::getenv(key);
        return raw != nullptr && *raw != '\0';
    };
    const bool force_ab_requested =
        wide_apply && selected_layout != nullptr &&
        (forced_value_present("LLAMA_HYBRID_REGION_RING_FORCE_LAYOUT") ||
         forced_value_present("LLAMA_HYBRID_REGION_RING_FORCE_XC") ||
         forced_value_present("LLAMA_HYBRID_REGION_RING_FORCE_XG") ||
         forced_value_present("LLAMA_HYBRID_REGION_RING_FORCE_XP"));
    // Explicit diagnostic opt-in: skip estimated memory feasibility ONLY
    // in the native locked-placement Chunk search. Actual CUDA, HTP and
    // host memory allocations remain unchanged and can still fail.
    const bool skip_locked_memory_requested =
        flag_on("LLAMA_REGION_RING_LOCKED_SKIP_MEMORY_CHECKS");
    const char * requested_locked_layout =
        std::getenv("LLAMA_HYBRID_REGION_RING_LOCKED_LAYOUT");
    const bool monolithic_gpg = llama_region_ring_monolithic_gpg_enabled();
    if (monolithic_gpg && selected_layout != nullptr &&
            (!wide_apply || !htp_session_guard || model.gpu_weight_streaming ||
             force_ab_requested || llama_region_ring_gpg_ablation_enabled() ||
             requested_locked_layout == nullptr ||
             llama_region_ring_native_gpg_gpu_layers() < 1 ||
             llama_region_ring_native_gpg_layout(
                 llama_region_ring_native_gpg_gpu_layers()) != requested_locked_layout ||
             model.layers != 64)) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_MONOLITHIC_GPG] event=REJECT"
            " reason=REQUIRES_LOCKED_NATIVE_CUDA_G36_P21_G7 status=FAIL\n");
        return false;
    }
    if (monolithic_gpg && selected_layout != nullptr) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_MONOLITHIC_GPG_MEMORY]"
            " gpu_vram_estimate=%s driver_paging=UNMODELED status=READY\n",
            llama_region_ring_native_gpg_auto_enabled() ?
                "NATIVE_FIT_PREFLIGHT" : "DELEGATED_TO_CUDA");
    }
    const bool skip_locked_memory =
        skip_locked_memory_requested && wide_apply &&
        selected_layout != nullptr && htp_session_guard &&
        (model.gpu_weight_streaming || monolithic_gpg) && !force_ab_requested &&
        requested_locked_layout != nullptr &&
        *requested_locked_layout != '\0';
    if (skip_locked_memory_requested && !skip_locked_memory) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_MEMORY] mode=LOCKED_CHUNK_SEARCH"
            " status=REJECT reason=REQUIRES_HTP_STREAMED_LOCKED_LAYOUT\n");
        return false;
    }
    if (skip_locked_memory) {
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_MEMORY] mode=LOCKED_CHUNK_SEARCH"
            " checks=CPU_RAM_GPU_VRAM_PHONE_RAM_HTP_SESSION"
            " policy=SKIP_ESTIMATES_ONLY runtime_allocators=UNCHANGED"
            " status=SKIPPED\n");
    }
    llama_ring_planner::htp_memory_limits htp_limits;
    if (have_layer_weights) {
        const auto planner_layer_bytes =
            [&profile, weight_fallback](int l) -> size_t {
                return profile.layer_weight_bytes.size() ==
                    (size_t) profile.n_layer ?
                    profile.layer_weight_bytes[(size_t) l] :
                    weight_fallback;
            };

        model.gpu_region_weight_bytes =
            [planner_layer_bytes](
                    int layer_begin, int layer_end,
                    size_t & bytes) -> bool {
                if (layer_begin < 0 || layer_end <= layer_begin) {
                    return false;
                }
                bytes = 0;
                for (int l = layer_begin; l < layer_end; ++l) {
                    const size_t w = planner_layer_bytes(l);
                    if (w == 0 ||
                            w > std::numeric_limits<size_t>::max() - bytes) {
                        return false;
                    }
                    bytes += w;
                }
                return bytes > 0;
            };

        if (!profile.gpu_weight_h2d.empty()) {
            model.gpu_weight_h2d_ms =
                [&profile](size_t bytes, double & cost) -> bool {
                    return llama_hybrid_transfer_cost(
                        profile.gpu_weight_h2d, bytes, cost);
                };
        }

        // Charge two independent CUDA graph allocation buffers, measured
        // from the actual GPU backend's synthetic multi-layer probe after
        // excluding weights. Pick an anchor at or above the planned XG.
        // The non-weight CUDA allocation is a conservative proxy for each
        // Bank Scheduler's runtime buffer, not a prediction of its exact
        // pointer layout.
        model.gpu_compute_buffer_bytes =
            [&profile](int xg, size_t & bytes) -> bool {
                bytes = 0;
                if (xg <= 0) { return false; }
                int best_tokens = std::numeric_limits<int>::max();
                const auto consider = [&](int tokens, size_t runtime) {
                    if (tokens >= xg && runtime > 0 &&
                            tokens <= best_tokens) {
                        if (tokens < best_tokens) {
                            best_tokens = tokens;
                            bytes = 0;
                        }
                        bytes = std::max(bytes, runtime);
                    }
                };
                for (const auto & p : profile.gpu_layer_blocks) {
                    consider(p.tokens, p.runtime_bytes);
                }
                for (const auto & p : profile.gpu_attn) {
                    consider(p.tokens, p.runtime_bytes);
                }
                return bytes > 0;
            };
        // Miscellaneous allocations not represented by CUDA weight Bank,
        // GPU KV, host Slots or synthetic graph buffers (CUDA pool,
        // transfer backend, graph executable and device-side workspaces).
        // This is a clearly labelled future-allocation reserve, NOT an
        // assertion that cudaMemGetInfo reports WDDM residency limits.
        long double cuda_misc_reserve_mib = 128.0L;
        if (const char * raw = std::getenv(
                "LLAMA_REGION_RING_CUDA_MISC_RESERVE_MIB")) {
            char * end = nullptr;
            const double parsed = std::strtod(raw, &end);
            if (end == raw || *end != '\0' ||
                    !std::isfinite(parsed) ||
                    parsed < 0.0 || parsed > 4096.0) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_GPU_MEMORY] status=REJECT "
                    "reason=INVALID_CUDA_MISC_RESERVE value=%s\n", raw);
                return false;
            }
            cuda_misc_reserve_mib = (long double) parsed;
        }
        model.gpu_cuda_other_reserve_bytes =
            cuda_misc_reserve_mib * 1048576.0L;
        // The per-Region 50% guard is a conservative shape limit, not
        // the actual two-Bank capacity. Permit a small, explicit relaxation:
        // A/B peak weights + KV + two CUDA compute buffers + runtime
        // reserves still have to fit together under the 0.97 VRAM budget.
        // Never raise physical RAM, HTP VMEM, or the global GPU fraction.
        if (const char * raw = std::getenv(
                "LLAMA_REGION_RING_GPU_REGION_BUDGET_FRACTION")) {
            char * end = nullptr;
            const double parsed = std::strtod(raw, &end);
            if (end == raw || *end != '\0' ||
                    !std::isfinite(parsed) ||
                    parsed < 0.50 || parsed > 0.60) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_GPU_MEMORY] status=REJECT "
                    "reason=INVALID_REGION_BUDGET_FRACTION "
                    "value=%s supported=0.50..0.60\n", raw);
                return false;
            }
            model.gpu_max_region_budget_fraction = (long double) parsed;
        }
        model.gpu_memory_budget_bytes =
            profile.gpu_free_mem == 0 ? 0.0L :
            (long double) profile.gpu_free_mem *
                LLAMA_REGION_RING_GPU_MEMORY_FRACTION;
        model.gpu_kv_bytes_per_layer =
            (long double) profile.kv_bytes_per_token_per_layer *
            (model.kv_start + model.tokens);
        size_t sample_compute_bytes = 0;
        const int sampled_xg = 32;
        const bool sample_available =
            model.gpu_compute_buffer_bytes(
                sampled_xg, sample_compute_bytes);
        LLAMA_LOG_INFO(
            "[REGION_RING_GPU_MEMORY] fraction=%.2Lf free_mib=%.1f "
            "budget_mib=%.1Lf sample_xg=%d sample_compute_per_bank_mib=%.1f "
            "sample_status=%s cuda_other_reserve_mib=%.1Lf "
            "max_region_fraction=%.2Lf"
            " source=PROFILED_CUDA_GRAPH_ALLOCATION status=CONFIGURED\n",
            LLAMA_REGION_RING_GPU_MEMORY_FRACTION,
            profile.gpu_free_mem / 1048576.0,
            model.gpu_memory_budget_bytes / 1048576.0L,
            sampled_xg,
            sample_compute_bytes / 1048576.0,
            sample_available ? "AVAILABLE" : "MISSING",
            cuda_misc_reserve_mib,
            model.gpu_max_region_budget_fraction);

        // Actual HTP RPC runtime: a Region chooses a starting FastRPC
        // Session, then stripes EACH layer across HTP0..HTP3. Four virtual
        // address spaces still share physical Android RAM.
        // HTP VMEM is capped at the observed 3200 MiB per Session.
        // Do not apply an additional 10% planner-only margin: the
        // per-layer Graphless scratch and repacked weights are already
        // charged by htp_plan_memory_feasible().
        long double htp_session_budget_bytes =
            LLAMA_REGION_RING_HTP_SESSION_VMEM_MIB * 1048576.0L;
        if (htp_session_guard && !force_ab_requested &&
                !skip_locked_memory) {
            if (!have_layer_weights || profile.phone_free_mem == 0) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_HTP_MEMORY] status=REJECT"
                    " reason=HTP_WEIGHT_OR_PHYSICAL_RAM_UNAVAILABLE\n");
                return false;
            }
            if (const char * raw = std::getenv(
                    "LLAMA_REGION_RING_HTP_SESSION_BUDGET_MIB")) {
                char * end = nullptr;
                const double mib = std::strtod(raw, &end);
                if (end != raw && *end == '\0' && std::isfinite(mib) &&
                        mib >= 256.0 && mib <= LLAMA_REGION_RING_HTP_SESSION_VMEM_MIB) {
                    htp_session_budget_bytes =
                        (long double) mib * 1048576.0L;
                } else {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_HTP_MEMORY] status=REJECT"
                        " reason=INVALID_SESSION_BUDGET value=%s"
                        " max_mib=3200\n", raw);
                    return false;
                }
            }
        }
        htp_limits.session_budget_bytes = htp_session_budget_bytes;
        // The phone server returns /proc/meminfo MemAvailable, NOT a
        // fabricated free=total report from its CPU transport backend.
        htp_limits.shared_budget_bytes =
            (long double) profile.phone_free_mem * LLAMA_REGION_RING_HTP_SHARED_MEMORY_FRACTION;
        if (htp_session_guard && !force_ab_requested &&
                !skip_locked_memory) {
            LLAMA_LOG_INFO(
                "[REGION_RING_MEMORY_POLICY] mode=APPLY_WIDE"
                " basis=BACKEND_REPORTED_AVAILABLE"
                " pc_free_mib=%.1f gpu_free_mib=%.1f phone_free_mib=%.1f"
                " pc_fraction=%.2Lf gpu_fraction=%.2Lf phone_fraction=%.2Lf"
                " htp_shared_fraction=%.2Lf"
                " htp_session_budget_mib=%.1Lf"
                " status=PHYSICAL_CAPACITY_GUARDED\n",
                profile.pc_free_mem / 1048576.0,
                profile.gpu_free_mem / 1048576.0,
                profile.phone_free_mem / 1048576.0,
                LLAMA_REGION_RING_PC_MEMORY_FRACTION,
                LLAMA_REGION_RING_GPU_MEMORY_FRACTION,
                LLAMA_REGION_RING_PHONE_MEMORY_FRACTION,
                LLAMA_REGION_RING_HTP_SHARED_MEMORY_FRACTION,
                htp_session_budget_bytes / 1048576.0L);
        }
        htp_limits.tokens = model.tokens;
        htp_limits.kv_start = model.kv_start;
        htp_limits.n_embd = model.hidden;
        htp_limits.n_ff = profile.n_ff;
        htp_limits.kv_bytes_per_token_per_layer =
            (long double) profile.kv_bytes_per_token_per_layer;
        if (htp_session_guard && !force_ab_requested &&
                !skip_locked_memory) {
            LLAMA_LOG_INFO(
                "[REGION_RING_HTP_MEMORY] sessions=4"
                " per_session_budget_mib=%.1Lf"
                " session_vmem_observed_mib=3200"
                " phone_memavailable_mib=%.1f"
                " shared_budget_mib=%.1Lf"
                " weight_factor=%.2Lf"
                " scratch=PER_LAYER_QWEN3_F32_BOUND"
                " aggregate=PHONE_SHARED_RAM status=GUARDED\n",
                htp_limits.session_budget_bytes / 1048576.0L,
                profile.phone_free_mem / 1048576.0,
                htp_limits.shared_budget_bytes / 1048576.0L,
                htp_limits.weight_allocation_factor);
        }
        model.memory_feasible =
            [&profile, &model, planner_layer_bytes, htp_session_guard,
             htp_limits, htp_memory_diag, single_gpu_bank,
             pc_mmap_windowed, monolithic_gpg](
                    const llama_ring_planner::candidate & candidate) -> bool {
                std::vector<llama_region_ring_region> regions;
                if (!llama_ring_planner::make_regions(
                        candidate, model.layers, regions)) {
                    ++(*htp_memory_diag)[0]; // invalid geometry
                    return false;
                }
                // A region may be smaller than the total available VRAM but
                // larger than the single alternating weight Bank. Reject
                // every full candidate (including forced and GPU-tail)
                // unless BOTH Bank peaks strictly fit their dynamically
                // available capacity after GPU KV, scratch and CUDA
                // compute/runtime reservations.
                if (model.gpu_weight_streaming) {
                    bool gpu_fits = false;
                    if (single_gpu_bank) {
                        size_t max_weight = 0;
                        int gpu_layers = 0;
                        bool known = model.gpu_region_weight_bytes != nullptr;
                        for (const auto & r : regions) {
                            if (r.device != llama_region_ring_device::GPU) { continue; }
                            size_t bytes = 0;
                            known = known && model.gpu_region_weight_bytes(
                                r.layer_begin, r.layer_end, bytes);
                            max_weight = std::max(max_weight, bytes);
                            gpu_layers += r.layer_end - r.layer_begin;
                        }
                        const long double kv =
                            (long double) gpu_layers *
                            model.gpu_kv_bytes_per_layer;
                        const long double cuda_extra =
                            llama_ring_planner::gpu_cuda_additional_reserve_bytes(
                                model, candidate.xg, 1);
                        gpu_fits = gpu_layers == 0 ||
                            (known && model.gpu_memory_budget_bytes > 0.0L &&
                             llama_ring_planner::gpu_streamed_region_within_limit(
                                 model, max_weight) &&
                             (long double) max_weight + kv + cuda_extra <
                                 model.gpu_memory_budget_bytes);
                    } else {
                        gpu_fits = llama_ring_planner::gpu_streamed_banks_fit(
                            model, regions, candidate.xg);
                    }
                    if (!gpu_fits) {
                        ++(*htp_memory_diag)[4];
                        return false;
                    }
                }

                std::array<long double, 3> usage {};
                for (const auto & region : regions) {
                    long double region_weight = 0.0L;
                    for (int l = region.layer_begin;
                            l < region.layer_end; ++l) {
                        region_weight +=
                            (long double) planner_layer_bytes(l);
                        if (!htp_session_guard ||
                                region.device !=
                                    llama_region_ring_device::PHONE) {
                            usage[(size_t) region.device] +=
                                (long double)
                                    profile.kv_bytes_per_token_per_layer *
                                (model.kv_start + model.tokens);
                        }
                    }

                    if (model.gpu_weight_streaming &&
                            region.device ==
                                llama_region_ring_device::GPU) {
                        // Streamed GPU weights remain canonical on PC.
                        // Without mmap all of them are resident. With mmap,
                        // charge simultaneous Bank A+B page-cache windows
                        // below rather than the full logical GPU layer set.
                        if (!pc_mmap_windowed) {
                            usage[(size_t) llama_region_ring_device::CPU] +=
                                region_weight;
                        }
                    } else if (htp_session_guard &&
                            region.device ==
                                llama_region_ring_device::PHONE) {
                        // HTP weights/KV/scratch are counted on Phone.
                        // The PC's canonical Phone GGUF tensors are real
                        // allocations under --no-mmap; with mmap they are
                        // file-backed and need not be pinned on PC.
                        if (!pc_mmap_windowed) {
                            usage[(size_t) llama_region_ring_device::CPU] +=
                                region_weight;
                        }
                    } else {
                        usage[(size_t) region.device] += region_weight;
                    }
                }

                if (htp_session_guard) {
                    auto limits = htp_limits;
                    limits.xp = candidate.xp;
                    llama_ring_planner::htp_memory_usage htp_usage;
                    const bool fits = llama_ring_planner::
                        htp_plan_memory_feasible(
                            regions, limits, planner_layer_bytes,
                            &htp_usage);
                    if (!fits) {
                        switch (htp_usage.reject) {
                            case llama_ring_planner::htp_memory_reject::
                                    SESSION_MAPPING:
                                ++(*htp_memory_diag)[1];
                                break;
                            case llama_ring_planner::htp_memory_reject::
                                    SHARED_RAM:
                                ++(*htp_memory_diag)[5];
                                break;
                            default:
                                ++(*htp_memory_diag)[0];
                                break;
                        }
                        return false;
                    }
                    usage[(size_t) llama_region_ring_device::PHONE] +=
                        htp_usage.shared_total_bytes;
                }

                if (model.gpu_weight_streaming) {
                    std::array<size_t, 2> bank_peaks {};
                    if (!llama_ring_planner::gpu_weight_bank_peaks(
                            model, regions, bank_peaks)) {
                        ++(*htp_memory_diag)[2]; // invalid bank geometry
                        return false;
                    }
                    // One physical Bank is reused by all GPU Regions; it
                    // needs only the largest Region, not both parity peaks.
                    const long double resident_weights = single_gpu_bank ?
                        (long double) std::max(bank_peaks[0], bank_peaks[1]) :
                        (long double) bank_peaks[0] +
                        (long double) bank_peaks[1];
                    if (bank_peaks[0] > 0 || bank_peaks[1] > 0) {
                        usage[(size_t) llama_region_ring_device::GPU] +=
                            resident_weights +
                            llama_ring_planner::gpu_cuda_additional_reserve_bytes(
                                model, candidate.xg,
                                single_gpu_bank || bank_peaks[1] == 0 ?
                                    1 : 2);
                        if (pc_mmap_windowed) {
                            // Conservatively reserve both concurrently
                            // staged GPU Bank source windows in PC RAM. The
                            // GPU VRAM charge is independent, and CPU-model
                            // weights, KV and activation buffers stay full.
                            usage[(size_t) llama_region_ring_device::CPU] +=
                                resident_weights;
                        }
                    }
                }

                usage[(size_t) llama_region_ring_device::CPU] +=
                    (long double) profile.non_layer_weight_bytes;

                if (model.slot_pool > 0) {
                    const int sizes[] = {
                        candidate.xc, candidate.xg, candidate.xp};
                    for (size_t i = 0; i < 3; ++i) {
                        usage[i] +=
                            (long double) model.slot_pool * sizes[i] *
                            model.hidden * sizeof(float) * 3;
                    }
                } else {
                    const size_t boundary_count =
                        regions.empty() ? 0 : regions.size() - 1;
                    usage[(size_t) llama_region_ring_device::CPU] +=
                        (long double) boundary_count *
                        model.tokens * model.hidden * sizeof(float);
                }

                const size_t free_bytes[] = {
                    profile.pc_free_mem,
                    profile.gpu_free_mem,
                    profile.phone_free_mem
                };
                const long double fraction[] = {
                    LLAMA_REGION_RING_PC_MEMORY_FRACTION,
                    LLAMA_REGION_RING_GPU_MEMORY_FRACTION,
                    LLAMA_REGION_RING_PHONE_MEMORY_FRACTION};
                for (size_t i = 0; i < 3; ++i) {
                    // Native CUDA may use OS/driver-managed shared memory.
                    // Do not reject this exact ablation merely for exceeding
                    // physical VRAM. CPU/Phone/HTP guards still apply when
                    // the caller requests guarded estimates; allocation
                    // failures remain real failures in all modes.
                    if (monolithic_gpg &&
                            !llama_region_ring_native_gpg_auto_enabled() &&
                            i == (size_t) llama_region_ring_device::GPU) {
                        continue;
                    }
                    if (free_bytes[i] != 0 &&
                            usage[i] >
                                (long double) free_bytes[i] *
                                fraction[i]) {
                        ++(*htp_memory_diag)[3 + i];
                        return false;
                    }
                }
                ++(*htp_memory_diag)[6];
                return true;

            };
        const bool have_directional_weight_split =
            profile.layer_weight_bytes.size() ==
                (size_t) profile.n_layer &&
            profile.layer_attn_forced_bytes.size() ==
                (size_t) profile.n_layer &&
            profile.layer_ffn_split_bytes.size() ==
                (size_t) profile.n_layer &&
            profile.layer_mirrored_bytes.size() ==
                (size_t) profile.n_layer;
        if (have_directional_weight_split &&
                directional_ratio_ok && !htp_session_guard) {
            boundary_memory_feasible =
                [&profile, &model, c2p_pc_ratio, p2c_pc_ratio, single_gpu_bank, baseline_chunk](
                    const std::vector<
                        llama_region_ring_region> & regions) {
                    std::array<long double, 3> usage {};
                    usage[(size_t)
                        llama_region_ring_device::CPU] +=
                        (long double)
                            profile.non_layer_weight_bytes;

                    const long double kv_per_layer =
                        (long double)
                            profile.kv_bytes_per_token_per_layer *
                        (model.kv_start + model.tokens);

                    for (const auto & region : regions) {
                        for (int il = region.layer_begin;
                                il < region.layer_end; ++il) {
                            const size_t i = (size_t) il;
                            const long double total =
                                profile.layer_weight_bytes[i];
                            const long double attn =
                                profile.layer_attn_forced_bytes[i];
                            const long double ffn =
                                profile.layer_ffn_split_bytes[i];
                            const long double mirrored =
                                profile.layer_mirrored_bytes[i];

                            switch (region.kind) {
                                case llama_region_ring_stage_kind::GPU:
                                    if (model.gpu_weight_streaming) {
                                        usage[(size_t)
                                            llama_region_ring_device::CPU] +=
                                            total;
                                        usage[(size_t)
                                            llama_region_ring_device::GPU] +=
                                            kv_per_layer;
                                    } else {
                                        usage[(size_t)
                                            llama_region_ring_device::GPU] +=
                                            total + kv_per_layer;
                                    }
                                    break;
                                case llama_region_ring_stage_kind::CPU:
                                    usage[(size_t)
                                        llama_region_ring_device::CPU] +=
                                        total + kv_per_layer;
                                    break;
                                case llama_region_ring_stage_kind::PHONE:
                                    usage[(size_t)
                                        llama_region_ring_device::PHONE] +=
                                        total + kv_per_layer;
                                    usage[(size_t)
                                        llama_region_ring_device::CPU] +=
                                        mirrored;
                                    break;
                                case llama_region_ring_stage_kind::C2P: {
                                    const long double pc_ffn =
                                        (long double)
                                            llama_hybrid_ratio_bytes(
                                                (size_t) ffn,
                                                c2p_pc_ratio);
                                    const long double phone_ffn =
                                        ffn - pc_ffn;
                                    usage[(size_t)
                                        llama_region_ring_device::CPU] +=
                                        attn + pc_ffn +
                                        mirrored + kv_per_layer;
                                    usage[(size_t)
                                        llama_region_ring_device::PHONE] +=
                                        phone_ffn + mirrored;
                                    break;
                                }
                                case llama_region_ring_stage_kind::P2C: {
                                    const long double pc_ffn =
                                        (long double)
                                            llama_hybrid_ratio_bytes(
                                                (size_t) ffn,
                                                p2c_pc_ratio);
                                    const long double phone_ffn =
                                        ffn - pc_ffn;
                                    usage[(size_t)
                                        llama_region_ring_device::CPU] +=
                                        pc_ffn + mirrored;
                                    usage[(size_t)
                                        llama_region_ring_device::PHONE] +=
                                        attn + phone_ffn +
                                        mirrored + kv_per_layer;
                                    break;
                                }
                            }
                        }
                    }

                    if (model.gpu_weight_streaming) {
                        std::array<size_t, 2> bank_peaks {};
                        if (!llama_ring_planner::gpu_weight_bank_peaks(
                                model, regions, bank_peaks)) {
                            return false;
                        }
                        const long double resident_weights = single_gpu_bank ?
                            (long double) std::max(bank_peaks[0], bank_peaks[1]) :
                            (long double) bank_peaks[0] +
                            (long double) bank_peaks[1];
                        if (bank_peaks[0] > 0 || bank_peaks[1] > 0) {
                            usage[(size_t)
                                llama_region_ring_device::GPU] +=
                                resident_weights +
                                llama_ring_planner::gpu_cuda_additional_reserve_bytes(
                                    model, baseline_chunk,
                                    single_gpu_bank || bank_peaks[1] == 0 ?
                                        1 : 2);
                        }
                    }

                    const size_t boundary_count =
                        regions.empty() ? 0 : regions.size() - 1;
                    usage[(size_t)
                        llama_region_ring_device::CPU] +=
                        (long double) boundary_count *
                        model.tokens * model.hidden *
                        sizeof(float);

                    const size_t free_bytes[] = {
                        profile.pc_free_mem,
                        profile.gpu_free_mem,
                        profile.phone_free_mem
                    };
                    const long double fraction[] = {
                        LLAMA_REGION_RING_PC_MEMORY_FRACTION,
                    LLAMA_REGION_RING_GPU_MEMORY_FRACTION,
                    LLAMA_REGION_RING_PHONE_MEMORY_FRACTION};
                    for (size_t i = 0; i < 3; ++i) {
                        if (free_bytes[i] != 0 &&
                                usage[i] >
                                    (long double) free_bytes[i] *
                                    fraction[i]) {
                            return false;
                        }
                    }
                    return true;
                };
        }
    }

    LLAMA_LOG_INFO(
        "[REGION_RING_PLAN_PROFILE] source=HYBRID_AUTO "
        "tokens=%d kv_start=%d cpu_points=%zu gpu_points=%zu "
        "phone_points=%zu h2p_points=%zu p2h_points=%zu "
        "weight_h2d_points=%zu "
        "register_ms_per_task=%.3f phone_cost=%s weights=%s "
        "gpu_weight_stream=%s weight_h2d_profile=%s "
        "network=SHARED_CONSERVATIVE pc_compute=CPU_CUDA_INDEPENDENT "
        "scheduler=DEVICE_FIFO slot_pool=%d action=%s\n",
        tokens, model.kv_start,
        profile.cpu_layer_blocks.size(), profile.gpu_layer_blocks.size(),
        profile.phone_layer_blocks.size(), profile.pc_to_phone.size(),
        profile.phone_to_pc.size(), profile.gpu_weight_h2d.size(),
        model.phone_register_ms,
        profile.is_moe ? "MOE_P5_LEGACY" : "DENSE_RPC_GRAPH_WIRE",
        have_layer_weights ? "ESTIMATED" : "UNKNOWN",
        model.gpu_weight_streaming ? "TWO_BANK" : "OFF",
        model.gpu_weight_streaming ?
            (profile.gpu_weight_h2d.size() >= 2 ?
                "ASYNC_WEIGHT_H2D_MEASURED" :
                "MISSING") :
            "OFF",
        model.slot_pool,
        baseline_only ? "APPLY_BASELINE" :
        wide_apply ? "APPLY_WIDE" :
        free_cgp ? "APPLY_CGP" :
        selected_layout != nullptr ? "APPLY_SAFE" :
        topology_preview ? "TOPOLOGY_PREVIEW" : "DRY_RUN");

    const bool no_dag_planner =
        flag_on("LLAMA_REGION_RING_NO_DAG_PLANNER");
    if (no_dag_planner) {
        if (!wide_apply || selected_layout == nullptr ||
                selected_xc == nullptr || selected_xg == nullptr ||
                selected_xp == nullptr || !htp_session_guard ||
                !model.gpu_weight_streaming || force_ab_requested ||
                !model.memory_feasible) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_NO_DAG_PLAN] status=REJECT"
                " reason=REQUIRES_HTP_STREAMED_APPLY_WIDE\n");
            return false;
        }
        model.linear_no_dag_ablation = true;
        // The first full Placement search used fixed X64. Once that layout
        // is locked, preserve its layer ownership while searching XC/XG/XP
        // independently for every Prompt using the same no-DAG scorer.
        const bool locked_chunk_adaptive =
            requested_locked_layout != nullptr &&
            *requested_locked_layout != '\0';
        model.fixed_planner_chunk = locked_chunk_adaptive ? 0 : 64;
        // Only a supplied locked Placement may bypass the planner's
        // ESTIMATED memory callback. Full Placement search still has all
        // memory guards; backend CUDA/HTP allocations are never bypassed.
        LLAMA_LOG_ERROR(
            "[REGION_RING_NO_DAG_PLAN] mode=LINEAR_SUM_NO_QUEUE"
            " chunk_policy=%s profile=INDEPENDENT_G_C_N"
            " memory=%s"
            " placement=%s candidate_search=UNCHANGED"
            " event_simulation=OFF runtime=UNCHANGED status=READY\n",
            locked_chunk_adaptive ? "ADAPTIVE_XC_XG_XP" : "FIXED_64",
            skip_locked_memory ? "ESTIMATES_SKIPPED" :
                "GPU_CPU_PHONE_HTP_GUARDED",
            locked_chunk_adaptive ? "LOCKED" : "SEARCH_NEW");
    }

    if (wide_apply && selected_layout != nullptr) {
        // Forced layouts keep topology, profile and DAG validation, but do
        // not reject on estimated RAM, GPU Bank or HTP memory budgets.
        // Actual backend allocations can still fail at runtime.
        if (model.gpu_weight_streaming &&
                profile.gpu_weight_h2d.size() < 2) {
            // No prompt H2D is needed for the first one/two GPU Regions.
            // Rank2+ candidates still fail with WEIGHT_PROFILE_MISSING
            // inside the exact DAG if the rolling H2D curve is absent.
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_PROFILE] mode=APPLY_WIDE "
                "weight_h2d_points=%zu rolling_profile=PARTIAL "
                "initial_banks=LOAD_TIME status=DEFER_TO_DAG\n",
                profile.gpu_weight_h2d.size());
        }
        if (selected_xc == nullptr || selected_xg == nullptr ||
                selected_xp == nullptr) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_REJECT] mode=APPLY_WIDE "
                "reason=MISSING_CHUNK_OUTPUTS status=KEEP_BASELINE\n");
            return false;
        }
        if (const char * requested =
                std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_LAYOUT")) {
            if (*requested != '\0') {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_REJECT] mode=APPLY_WIDE "
                    "reason=PLAN_LAYOUT_OVERRIDE_FORBIDDEN "
                    "status=KEEP_BASELINE\n");
                return false;
            }
        }
        if (!force_ab_requested && !skip_locked_memory &&
                !model.memory_feasible) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_REJECT] mode=APPLY_WIDE "
                "reason=NO_MEMORY_PROFILE status=KEEP_BASELINE\n");
            return false;
        }

        const auto baseline_regions =
            llama_region_ring_from_env(profile.n_layer);
        if (baseline_regions.empty() ||
                baseline_regions.back().device !=
                    llama_region_ring_device::PHONE ||
                baseline_chunk <= 0) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_REJECT] mode=APPLY_WIDE "
                "reason=INVALID_BASELINE status=KEEP_BASELINE\n");
            return false;
        }

        // Cross-Prompt placement lock: first Prompt performs the full
        // G/C/P search; the runner passes that chosen layer ownership to
        // subsequent processes. Only XC/XG/XP may vary. Unlike the user
        // FORCE_LAYOUT path this keeps ALL GPU/HTP/host memory guards.
        const char * locked_layout = std::getenv(
            "LLAMA_HYBRID_REGION_RING_LOCKED_LAYOUT");
        if (locked_layout != nullptr && *locked_layout != '\0') {
            if (force_ab_requested) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK] status=REJECT"
                    " reason=CONFLICTS_WITH_USER_FORCE\n");
                return false;
            }
            std::vector<llama_region_ring_region> locked_regions;
            try {
                locked_regions =
                    llama_region_ring_parse_apply_wide_layout(
                        locked_layout, model.layers);
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK] status=REJECT"
                    " reason=INVALID_LAYOUT detail=%s\n", e.what());
                return false;
            }
            if (locked_regions.empty() ||
                    (!llama_region_ring_apply_topology_compatible(
                        locked_regions, model.layers) &&
                     !llama_region_ring_single_cycle_force_compatible(
                        locked_regions, model.layers))) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK] status=REJECT"
                    " reason=INVALID_TOPOLOGY\n");
                return false;
            }
            const int n_gpu_regions = (int) std::count_if(
                locked_regions.begin(), locked_regions.end(),
                [](const auto & region) {
                    return region.device ==
                        llama_region_ring_device::GPU;
                });
            if (n_gpu_regions == 0) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK] status=REJECT"
                    " reason=NO_GPU_REGIONS\n");
                return false;
            }
            llama_ring_planner::model locked_model = model;
            if (locked_regions.back().device !=
                    llama_region_ring_device::PHONE) {
                locked_model.phone_autonomous_final = false;
            }
            llama_ring_planner::candidate best_chunk;
            best_chunk.concrete_regions = locked_regions;
            best_chunk.cycles = n_gpu_regions;
            const int first = locked_regions.front().layer_end;
            best_chunk.g = first;
            best_chunk.c = 0;
            best_chunk.p = 0;
            bool valid = false;
            size_t tried = 0;
            size_t rejected_memory = 0;
            size_t rejected_profile = 0;
            std::map<std::string, size_t> profile_rejection_reasons;
            // Capture deltas: the same memory callback also serves parent
            // searches, and its cumulative diagnostics are not a per-layout
            // summary. A locked search should report its OWN rejects.
            const auto memory_diag_before = *htp_memory_diag;
            // Short prompts may use a separately measured sub-32 grid.
            // A long placement anchor always uses the original Chunk grid;
            // only <=256-token locked prompts can use 16/24 below X=32.
            // X=8 remains a historical Profile point, never a Plan candidate.
            const bool short_chunk_search =
                flag_on("LLAMA_REGION_RING_LOCKED_SHORT_CHUNKS") &&
                model.tokens <= 256;
            const std::vector<int> widths = short_chunk_search ?
                std::vector<int>{16, 24, 32, 48, 64, 80, 96,
                                 112, 128, 160, 192, 256} :
                std::vector<int>(
                    llama_ring_planner::first_cycle_chunk_candidates.begin(),
                    llama_ring_planner::first_cycle_chunk_candidates.end());
            // Bound (do not fix) Chunk search for diagnostic regressions.
            // Restrict overrides to the locked-placement path.
            const auto read_locked_chunk_cap =
                [short_chunk_search](const char * key, int & cap) -> bool {
                    const char * raw = std::getenv(key);
                    if (raw == nullptr || *raw == '\0') { return true; }
                    char * end = nullptr;
                    const long value = std::strtol(raw, &end, 10);
                    if (end == raw || *end != '\0' ||
                            value < (short_chunk_search ? 16 : 32) ||
                            value > 256 ||
                            (!llama_ring_planner::first_cycle_chunk_supported(
                                 (int) value) &&
                             !(short_chunk_search &&
                               (value == 16 || value == 24)))) {
                        return false;
                    }
                    cap = (int) value;
                    return true;
                };
            int max_plan_xg = 256;
            int max_plan_xp = 256;
            if (!read_locked_chunk_cap(
                    "LLAMA_REGION_RING_LOCKED_MAX_XG", max_plan_xg) ||
                !read_locked_chunk_cap(
                    "LLAMA_REGION_RING_LOCKED_MAX_XP", max_plan_xp)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK] status=REJECT "
                    "reason=INVALID_CHUNK_CAP supported=16,24(only_when_short),32,48,64,80,96,112,128,160,192,256\n");
                return false;
            }
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_LOCK] event=CHUNK_SEARCH_BOUNDS"
                " max_xg=%d max_xp=%d short_grid=%d min_width=%d"
                " policy=AUTOMATIC_UNDER_CAP\n",
                max_plan_xg, max_plan_xp, short_chunk_search ? 1 : 0,
                widths.front());
            const auto xc_widths = llama_ring_planner::locked_cpu_chunk_candidates(
                locked_model, locked_regions, widths,
                flag_on("LLAMA_REGION_RING_LOCKED_FULL_XC_SEARCH"));
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_LOCK] event=XC_SEARCH"
                " original=%zu effective=%zu dedup=%d status=READY\n",
                widths.size(), xc_widths.size(),
                xc_widths.size() < widths.size() ? 1 : 0);
            for (const int xg : widths) {
                if (xg > max_plan_xg || xg > model.tokens) { continue; }
                // Two-Bank streaming requires at least two GPU chunks for
                // the verified normal prefill path. Never silently pick
                // a short-batch Chunk shape whose runtime cannot use it.
                if (model.gpu_weight_streaming &&
                        n_gpu_regions >= 2 && xg * 2 > model.tokens) {
                    continue;
                }
                for (const int xc : xc_widths) {
                    if (xc > model.tokens) { continue; }
                    for (const int xp : widths) {
                        // Phone-owned Plan v4 validates chunk_tokens <=
                        // total_tokens. The DAG may score a wider one-Chunk
                        // region, but the actual HTP RPC would reject it.
                        if (xp > max_plan_xp || xp > model.tokens) { continue; }
                        ++tried;
                        llama_ring_planner::candidate probe;
                        probe.concrete_regions = locked_regions;
                        probe.cycles = n_gpu_regions;
                        probe.g = first;
                        probe.xc = xc;
                        probe.xg = xg;
                        probe.xp = xp;
                        if (!skip_locked_memory &&
                                (!model.memory_feasible ||
                                 !model.memory_feasible(probe))) {
                            ++rejected_memory;
                            continue;
                        }
                        std::string why;
                        const bool simulated = llama_ring_planner::simulate(
                            locked_model, locked_regions, probe, &why);
                        if (!simulated ||
                                !std::isfinite(probe.wall_ms) ||
                                probe.wall_ms <= 0.0) {
                            ++rejected_profile;
                            ++profile_rejection_reasons[
                                simulated ? "INVALID_PREDICTED_WALL" :
                                (why.empty() ? "UNKNOWN" : why)];
                            continue;
                        }
                        if (!valid || probe.wall_ms < best_chunk.wall_ms) {
                            best_chunk = std::move(probe);
                            valid = true;
                        }
                    }
                }
            }
            if (!valid) {
                const auto memory_diag_after = *htp_memory_diag;
                const auto delta = [&](size_t index) -> size_t {
                    return memory_diag_after[index] -
                           memory_diag_before[index];
                };
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK_MEMORY_DIAG]"
                    " geometry=%zu session_map=%zu bank_shape=%zu"
                    " host_ram=%zu gpu_vram=%zu phone_ram=%zu pass=%zu"
                    " source=LOCKED_CANDIDATE_MEMORY_CALLBACK"
                    " status=COUNTED\n",
                    delta(0), delta(1), delta(2), delta(3),
                    delta(4), delta(5), delta(6));
                if (model.gpu_weight_streaming) {
                    std::array<size_t, 2> bank_peaks {};
                    if (llama_ring_planner::gpu_weight_bank_peaks(
                            model, locked_regions, bank_peaks)) {
                        int gpu_layers = 0;
                        for (const auto & r : locked_regions) {
                            if (r.device == llama_region_ring_device::GPU) {
                                gpu_layers += r.layer_end - r.layer_begin;
                            }
                        }
                        const long double gpu_kv =
                            (long double) gpu_layers *
                            model.gpu_kv_bytes_per_layer;
                        const long double cuda_extra =
                            llama_ring_planner::
                                gpu_cuda_additional_reserve_bytes(
                                    model, widths.front(), 2);
                        const long double estimated_total =
                            (long double) bank_peaks[0] +
                            (long double) bank_peaks[1] +
                            gpu_kv + cuda_extra;
                        LLAMA_LOG_ERROR(
                            "[REGION_RING_PLAN_LOCK_GPU_MEMORY]"
                            " min_xg=%d bankA_mib=%.1Lf bankB_mib=%.1Lf"
                            " gpu_kv_mib=%.1Lf cuda_extra_mib=%.1Lf"
                            " estimated_total_mib=%.1Lf"
                            " gpu_budget_mib=%.1Lf"
                            " region_limit_mib=%.1Lf"
                            " status=DIAGNOSTIC_NOT_A_BYPASS\n",
                            widths.front(),
                            (long double) bank_peaks[0] / 1048576.0L,
                            (long double) bank_peaks[1] / 1048576.0L,
                            gpu_kv / 1048576.0L,
                            cuda_extra / 1048576.0L,
                            estimated_total / 1048576.0L,
                            model.gpu_memory_budget_bytes / 1048576.0L,
                            model.gpu_max_region_budget_fraction *
                                model.gpu_memory_budget_bytes / 1048576.0L);
                    }
                }
                std::string most_common_reason = "NONE";
                size_t most_common_count = 0;
                for (const auto & entry : profile_rejection_reasons) {
                    if (entry.second > most_common_count) {
                        most_common_reason = entry.first;
                        most_common_count = entry.second;
                    }
                }
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_LOCK] status=REJECT"
                    " reason=NO_FEASIBLE_CHUNK"
                    " layout=%s tried=%zu reject_memory=%zu"
                    " reject_profile=%zu top_profile_reason=%s"
                    " top_profile_reason_count=%zu\n",
                    locked_layout, tried, rejected_memory,
                    rejected_profile, most_common_reason.c_str(),
                    most_common_count);
                return false; // Never unlock/repartition as a fallback.
            }
            *selected_layout =
                llama_region_ring_layout_string(locked_regions);
            *selected_xc = best_chunk.xc;
            *selected_xg = best_chunk.xg;
            *selected_xp = best_chunk.xp;
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_LOCK] status=PASS"
                " source=%s layout=%s"
                " XC=%d XG=%d XP=%d predicted_ms=%.3f"
                " tried=%zu reject_memory=%zu reject_profile=%zu"
                " region_budget_fraction=%.2Lf memory_policy=%s"
                " max_xg=%d max_xp=%d\n",
                no_dag_planner ? "LINEAR_NO_DAG_CHUNK_ONLY" : "CHUNK_ONLY",
                selected_layout->c_str(), *selected_xc,
                *selected_xg, *selected_xp, best_chunk.wall_ms,
                tried, rejected_memory, rejected_profile,
                model.gpu_max_region_budget_fraction,
                skip_locked_memory ? "SKIPPED" : "GUARDED",
                max_plan_xg, max_plan_xp);
            if (const char * metrics_path = std::getenv(
                    "LLAMA_REGION_RING_METRICS_FILE")) {
                if (*metrics_path != '\0') {
                    std::ofstream metrics(metrics_path, std::ios::app);
                    if (metrics) {
                        metrics << std::fixed << std::setprecision(4)
                                << "{\"type\":\"planner\",\"schema\":1,"
                                << "\"mode\":\"apply-wide\","
                                << "\"source\":\""
                                << (no_dag_planner ?
                                    "locked_linear_no_dag_chunk_only" :
                                    "locked_chunk_only")
                                << "\","
                                << "\"applied\":true,"
                                << "\"selected_layout\":\""
                                << *selected_layout << "\","
                                << "\"baseline_layout\":\""
                                << *selected_layout << "\","
                                << "\"layers\":" << model.layers << ","
                                << "\"plan_tokens\":" << model.tokens << ","
                                << "\"cycles\":" << n_gpu_regions << ","
                                << "\"xc\":" << *selected_xc << ","
                                << "\"xg\":" << *selected_xg << ","
                                << "\"xp\":" << *selected_xp << ","
                                << "\"gpu_weight_streaming\":"
                                << (model.gpu_weight_streaming ?
                                    "true" : "false") << ","
                                << "\"locked_layout\":true,"
                                << "\"memory_checks_skipped\":"
                                << (skip_locked_memory ? "true" : "false")
                                << ",\"max_plan_xg\":" << max_plan_xg
                                << ",\"max_plan_xp\":" << max_plan_xp
                                << ",\"predicted_ms\":" << best_chunk.wall_ms
                                << ",\"score_mode\":\""
                                << (no_dag_planner ?
                                    "LINEAR_SUM_NO_QUEUE" : "EVENT_DAG")
                                << "\"}\n";
                    }
                }
            }
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_WIDE"
                " phase=PRE_MODEL_LOAD selected=1"
                " source=%s layout=%s"
                " XC=%d XG=%d XP=%d"
                " status=AWAIT_MODEL_PLACEMENT\n",
                no_dag_planner ?
                    "LINEAR_NO_DAG_CHUNK_ONLY" : "LOCKED_CHUNK_ONLY",
                selected_layout->c_str(),
                *selected_xc, *selected_xg, *selected_xp);
            return true;
        }

        double wide_e_margin = 0.08;
        if (const char * raw = std::getenv(
                "LLAMA_HYBRID_REGION_RING_PLAN_E_MARGIN")) {
            char * end = nullptr;
            const double parsed = std::strtod(raw, &end);
            if (end != raw && *end == '\0' &&
                    std::isfinite(parsed) &&
                    parsed >= 0.0 && parsed <= 0.50) {
                wide_e_margin = parsed;
            }
        }

        // APPLY_WIDE preserves the original uniform E-window/floor as its
        // control group. Nonuniform candidates are generated independently:
        // minimize the first Cycle's E, then compensate accumulated load
        // through the remaining Cycles before full Prompt simulation.
        constexpr int wide_min_simulations = 64;
        // A forced A/B must never depend on a successful or expensive
        // automatic search. Only topology, profiles and the exact full-prompt
        // event DAG are enforced for a user-forced layout.
        llama_ring_planner::result result;
        if (force_ab_requested) {
            // Baseline is diagnostic only in forced mode. If its profile
            // cannot be scored, the forced candidate is still eligible.
            result.baseline.xc = baseline_chunk;
            result.baseline.xg = baseline_chunk;
            result.baseline.xp = baseline_chunk;
            result.baseline_valid =
                llama_ring_planner::estimate_region_ring_balance(
                    model, baseline_regions, result.baseline) &&
                llama_ring_planner::simulate(
                    model, baseline_regions, result.baseline);
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_SEARCH] mode=APPLY_WIDE "
                "search=SKIPPED reason=FORCED_AB "
                "baseline_valid=%d baseline_ms=%.3f\n",
                result.baseline_valid ? 1 : 0,
                result.baseline_valid ?
                    result.baseline.wall_ms : -1.0);
        } else {
            result = llama_ring_planner::search_runtime_applicable(
                model, baseline_regions,
                no_dag_planner ? 64 : baseline_chunk,
                1, wide_e_margin, wide_min_simulations);
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_CPU_OPTIONAL] mode=APPLY_WIDE "
                "zero_cpu=ELIGIBLE cycles=2..5 enumerated=%zu "
                "profiled=%zu simulated=%zu dag_cap=96 "
                "search=AFTER_LEGACY_LOCAL status=COMPARED\n",
                result.cpu_optional_enumerated,
                result.cpu_optional_profiled,
                result.cpu_optional_simulated);
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_CPU_SHRINK] mode=APPLY_WIDE "
                "phase=PHONE_FINAL_PARENT "
                "operation=ONE_CPU_STAGE_MINUS_1_OR_2 "
                "recipient=ADJACENT_GPU_OR_PHONE "
                "anchors=%zu generated=%zu reject_memory=%zu "
                "reject_profile=%zu profiled=%zu shortlisted=%zu "
                "reject_dag=%zu simulated=%zu improvements=%zu "
                "before_ms=%.3f after_ms=%.3f "
                "constraints=UNCHANGED rank=EVALUATOR_SELECTED\n",
                result.cpu_shrink_anchors,
                result.cpu_shrink_generated,
                result.cpu_shrink_memory_rejected,
                result.cpu_shrink_profile_rejected,
                result.cpu_shrink_profiled,
                result.cpu_shrink_shortlisted,
                result.cpu_shrink_dag_rejected,
                result.cpu_shrink_simulated,
                result.cpu_shrink_improved,
                std::isfinite(result.cpu_shrink_before_ms) ?
                    result.cpu_shrink_before_ms : -1.0,
                std::isfinite(result.cpu_shrink_after_ms) ?
                    result.cpu_shrink_after_ms : -1.0);
            LLAMA_LOG_INFO(
            "[REGION_RING_PLAN_SEARCH] mode=APPLY_WIDE "
            "enumerated=%zu profiled=%zu e_window=%zu "
            "shortlisted=%zu simulated=%zu "
            "nonuniform_profiled=%zu nonuniform_simulated=%zu "
            "first_cycle_profiled=%zu first_cycle_e_pool=%zu first_cycle_selected=%zu "
            "gpu_first_pairs_pruned=%zu gpu_first_shapes_pruned=%zu "
            "gpu_first_one_bank_pruned=%zu "
            "prefix_expanded=%zu prefix_completed=%zu "
            "prefix_gpu_pruned=%zu prefix_micro_pruned=%zu "
            "prefix_full_memory_pruned=%zu "
            "throughput_shortlisted=%zu throughput_simulated=%zu "
            "local_anchors=%zu local_generated=%zu local_memory_reject=%zu "
            "local_profile_reject=%zu local_profiled=%zu "
            "local_shortlisted=%zu local_simulated=%zu local_improved=%zu "
            "first_cycle_E_min=%.4f "
            "reject_memory=%zu reject_profile=%zu reject_dag=%zu "
            "E_min=%.4f E_limit=%.4f E_effective_limit=%.4f "
            "E_margin=%.4f shortlist_floor=%d "
            "filter=E_WIDE_THEN_ABSOLUTE_PLUS_UNIFORM_CONTROL "
            "evaluator=ABLATION_SELECTED ranking=EVALUATOR_SCORE "
            "uniform_sim_cap=NONE first_e_pool_cap=640 "
            "first_seeds_total_cap=256 prefix_beam_middle=24 "
            "prefix_beam_final=32 final_parents_top=24 "
            "seed_rank=0.35E_0.65ABS "
            "prefix_rank=CUM_E_PLUS_STAGE_E "
            "later_dev_delta_max=2 later_cycle_width_delta_max=3 "
            "phone_depth=UNRESTRICTED_PREFIX "
            "cycles=2..5 shape=PREFIX_LOAD_COMPENSATION "
            "handoff=TOKEN_INTERVAL_PAIR_COST "
            "first_cycle_X=32..160_INTERPOLATED "
            "later_cycle_X=FIXED_BY_SEED "
            "tail=PREVIEW_ONLY final_owner=PHONE "
            "G=OPEN_BY_BANK_MEMORY gpu_weight_stream=%d "
            "XC/XG/XP=32,48,56,64,80,96,112,128,160 "
            "baseline_ms=%.3f valid=%d\n",
            result.enumerated, result.profiled,
            result.e_window_shortlisted, result.shortlisted,
            result.simulated, result.nonuniform_profiled,
            result.nonuniform_simulated, result.first_cycle_profiled,
            result.first_cycle_e_pool, result.first_cycle_selected,
            result.first_cycle_gpu_pairs_pruned,
            result.first_cycle_gpu_shapes_pruned,
            result.first_cycle_single_bank_pruned,
            result.prefix_expanded, result.prefix_completed,
            result.prefix_gpu_memory_pruned,
            result.prefix_micro_pruned,
            result.prefix_full_memory_pruned,
            result.throughput_shortlisted, result.throughput_simulated,
            result.local_anchors, result.local_generated,
            result.local_memory_rejected, result.local_profile_rejected,
            result.local_profiled, result.local_shortlisted,
            result.local_simulated, result.local_improved,
            result.first_cycle_e_min,
            result.rejected_memory,
            result.rejected_profile, result.rejected_deadlock,
            result.coarse_e_min, result.coarse_e_limit,
            result.shortlist_e_limit, wide_e_margin,
            wide_min_simulations,
            model.gpu_weight_streaming ? 1 : 0,
            result.baseline_valid ? result.baseline.wall_ms : -1.0,
            result.valid ? 1 : 0);
        }

        if (flag_on("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED")) {
            const auto & d = *htp_memory_diag;
            LLAMA_LOG_INFO(
                "[REGION_RING_HTP_MEMORY_DIAG] geometry=%zu"
                " session_map=%zu bank_shape=%zu"
                " host_ram=%zu gpu_vram=%zu phone_ram=%zu"
                " pass=%zu source=CANDIDATE_MEMORY_CALLBACK"
                " status=COUNTED\n",
                d[0], d[1], d[2], d[3], d[4], d[5], d[6]);
        }

        // Experiment-only artifact: a single small CSV after planning has
        // finished. No per-candidate file writes or terminal logging.
        // The prompt sweep sets this path to prompt_N/metrics.jsonl.
        bool first_cycle_seed_csv_saved = false;
        if (const char * metrics_path = std::getenv(
                "LLAMA_REGION_RING_METRICS_FILE")) {
            if (*metrics_path != '\0' &&
                    !result.first_cycle_seeds.empty()) {
                const std::string metrics_file(metrics_path);
                const size_t split = metrics_file.find_last_of("/\\");
                const std::string output_file =
                    (split == std::string::npos ? std::string() :
                     metrics_file.substr(0, split + 1)) +
                    "planner-first-cycle-top256.csv";
                std::ofstream csv(output_file, std::ios::trunc);
                if (csv) {
                    csv << "rank,selected_by,cycles,first_G,first_C,first_P,"
                           "first_cycle_layers,XC,XG,XP,first_E,"
                           "first_absolute_proxy_ms,first_joint_score,"
                           "W_cpu_mspt,W_gpu_mspt,W_phone_mspt,"
                           "T_p2g_mspt,T_g2c_mspt,T_c2p_mspt,"
                           "gpu_bank0_min_mib,gpu_bank1_min_mib,"
                           "gpu_bank_A_capacity_min_mib,"
                           "gpu_bank_B_capacity_min_mib,"
                           "gpu_kv_min_mib,gpu_peak_min_mib,"
                           "gpu_full_possible_min_mib,gpu_budget_mib,"
                           "prefix_gpu_pruned,prefix_full_memory_pruned,"
                           "prefix_completed,duplicates,memory_rejected,"
                           "profile_rejected,dag_rejected,simulated,"
                           "best_prefix_layout,best_prefix_predicted_ms,"
                           "best_prefix_final_E,best_prefix_E,"
                           "best_gpu_bank0_peak_mib,best_gpu_bank1_peak_mib,"
                           "best_gpu_kv_mib,best_gpu_total_mib\n";
                    csv << std::fixed << std::setprecision(6);
                    for (const auto & seed : result.first_cycle_seeds) {
                        csv << seed.selection_rank << ","
                            << seed.selection_reason << ","
                            << seed.cycles << ","
                            << seed.g << "," << seed.c << "," << seed.p
                            << "," << seed.width << ","
                            << seed.xc << "," << seed.xg << ","
                            << seed.xp << "," << seed.first_e << ","
                            << seed.first_absolute_proxy_ms << ","
                            << seed.first_joint_score << ","
                            << seed.first_service_mspt[0] << ","
                            << seed.first_service_mspt[1] << ","
                            << seed.first_service_mspt[2] << ","
                            << seed.first_handoff_mspt[0] << ","
                            << seed.first_handoff_mspt[1] << ","
                            << seed.first_handoff_mspt[2] << ","
                            << (seed.gpu_bank0_min_bytes / 1048576.0L) << ","
                            << (seed.gpu_bank1_min_bytes / 1048576.0L) << ","
                            << (seed.gpu_single_bank_capacity_bytes /
                                1048576.0L) << ","
                            << (seed.gpu_bank1_capacity_bytes /
                                1048576.0L) << ","
                            << (seed.gpu_kv_min_bytes / 1048576.0L) << ","
                            << (seed.gpu_peak_min_bytes / 1048576.0L) << ","
                            << (seed.gpu_full_possible_min_bytes /
                                1048576.0L) << ","
                            << (seed.gpu_budget_bytes / 1048576.0L) << ","
                            << seed.gpu_prefix_pruned << ","
                            << seed.memory_prebeam_rejected << ","
                            << seed.completed << ","
                            << seed.duplicates << ","
                            << seed.rejected_memory << ","
                            << seed.rejected_profile << ","
                            << seed.rejected_dag << ","
                            << seed.simulated << ",\""
                            << seed.best_layout << "\",";
                        if (std::isfinite(seed.best_predicted_ms)) {
                            csv << seed.best_predicted_ms;
                        }
                        csv << ",";
                        if (std::isfinite(seed.best_final_e)) {
                            csv << seed.best_final_e;
                        }
                        csv << ",";
                        if (std::isfinite(seed.best_prefix_e)) {
                            csv << seed.best_prefix_e;
                        }
                        if (seed.simulated > 0 &&
                                seed.gpu_budget_bytes > 0.0L) {
                            csv << ","
                                << (seed.best_bank0_peak_bytes / 1048576.0L)
                                << ","
                                << (seed.best_bank1_peak_bytes / 1048576.0L)
                                << ","
                                << (seed.best_gpu_kv_bytes / 1048576.0L)
                                << ","
                                << (seed.best_gpu_total_bytes / 1048576.0L);
                        } else {
                            csv << ",,,,";
                        }
                        csv << "\n";
                    }
                    csv.flush();
                    first_cycle_seed_csv_saved = csv.good();
                }
            }
        }

        // HTP-only execution requires a verified GPU-tail plan, not a
        // scoreable legacy Phone-final control. The old baseline can be
        // unprofiled or too large for GPU banks. It is only a comparison
        // reference, never a safety condition. Do not bypass any candidate
        // memory, topology or exact-DAG verification.
        const bool htp_gpu_tail_required =
            flag_on("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED");
        const bool legacy_baseline_valid =
            result.baseline_valid &&
            std::isfinite(result.baseline.wall_ms) &&
            result.baseline.wall_ms > 0.0;
        if (!force_ab_requested &&
                (!result.valid ||
                 (!htp_gpu_tail_required && !legacy_baseline_valid))) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_WIDE applied=0 "
                "reason=%s baseline_valid=%d candidate_valid=%d"
                " status=KEEP_BASELINE\n",
                !result.valid ? "NO_SCOREABLE_RUNTIME_PLAN" :
                    "UNSCOREABLE_LEGACY_BASELINE",
                legacy_baseline_valid ? 1 : 0,
                result.valid ? 1 : 0);
            return false;
        }
        if (htp_gpu_tail_required && !legacy_baseline_valid) {
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_BASELINE] mode=APPLY_WIDE"
                " source=HTP_ONLY baseline=UNSCOREABLE"
                " action=VERIFY_CANDIDATE_GPU_TAIL\n");
        }

        for (size_t i = 0; i < result.top.size(); ++i) {
            const auto & c = result.top[i];
            std::vector<llama_region_ring_region> regions;
            if (!llama_ring_planner::make_regions(
                    c, model.layers, regions)) {
                continue;
            }
            LLAMA_LOG_DEBUG(
                "[REGION_RING_PLAN_CANDIDATE] mode=APPLY_WIDE rank=%zu "
                "layout=%s cycles=%d first_C=%d first_G=%d first_P=%d "
                "XC=%d XG=%d XP=%d predicted_ms=%.3f "
                "cpu_busy=%.3f gpu_busy=%.3f phone_busy=%.3f "
                "prepare_busy=%.3f weight_prepare=%.3f "
                "weight_h2d_total=%.3f weight_h2d_startup=%.3f "
                "weight_h2d_exposed=%.3f weight_h2d_hidden=%.3f "
                "E=%.4f tasks=%d edges=%d\n",
                i + 1,
                llama_region_ring_layout_string(regions).c_str(),
                c.cycles, c.c, c.g, c.p,
                c.xc, c.xg, c.xp, c.wall_ms,
                c.busy_ms[0], c.busy_ms[1], c.busy_ms[2],
                c.prepare_busy_ms,
                c.weight_prepare_busy_ms,
                c.weight_h2d_busy_ms,
                c.weight_h2d_startup_ms,
                c.weight_h2d_exposed_ms,
                c.weight_h2d_hidden_ms,
                c.ring_error_max, c.tasks, c.edges);
        }

        llama_ring_planner::candidate best = result.selected;
        std::vector<llama_region_ring_region> best_regions;
        bool forced_ab = false;
        bool forced_single_cycle = false;

        const char * force_layout = std::getenv(
            "LLAMA_HYBRID_REGION_RING_FORCE_LAYOUT");
        const char * force_xc_raw = std::getenv(
            "LLAMA_HYBRID_REGION_RING_FORCE_XC");
        const char * force_xg_raw = std::getenv(
            "LLAMA_HYBRID_REGION_RING_FORCE_XG");
        const char * force_xp_raw = std::getenv(
            "LLAMA_HYBRID_REGION_RING_FORCE_XP");
        const bool any_force =
            (force_layout != nullptr && *force_layout != '\0') ||
            (force_xc_raw != nullptr && *force_xc_raw != '\0') ||
            (force_xg_raw != nullptr && *force_xg_raw != '\0') ||
            (force_xp_raw != nullptr && *force_xp_raw != '\0');

        if (any_force) {
            const bool complete_force =
                force_layout != nullptr && *force_layout != '\0' &&
                force_xc_raw != nullptr && *force_xc_raw != '\0' &&
                force_xg_raw != nullptr && *force_xg_raw != '\0' &&
                force_xp_raw != nullptr && *force_xp_raw != '\0';
            if (!complete_force) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_FORCE] mode=APPLY_WIDE "
                    "status=REJECT reason=INCOMPLETE_OVERRIDE "
                    "required=LAYOUT,XC,XG,XP\n");
                return false;
            }

            auto parse_force_chunk =
                [](const char * raw, int & out) -> bool {
                    char * end = nullptr;
                    const long value = std::strtol(raw, &end, 10);
                    if (end == raw || *end != '\0' ||
                            value < 1 || value > 1024) {
                        return false;
                    }
                    const int chunk = (int) value;
                    if (!llama_ring_planner::first_cycle_chunk_supported(chunk)) {
                        return false;
                    }
                    out = chunk;
                    return true;
                };

            int force_xc = 0;
            int force_xg = 0;
            int force_xp = 0;
            if (!parse_force_chunk(force_xc_raw, force_xc) ||
                    !parse_force_chunk(force_xg_raw, force_xg) ||
                    !parse_force_chunk(force_xp_raw, force_xp)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_FORCE] mode=APPLY_WIDE "
                    "status=REJECT reason=INVALID_CHUNK "
                    "allowed=8,12,16,20,24,28,32,40,48,56,"
                    "64,80,96,112,128,160,192\n");
                return false;
            }

            std::vector<llama_region_ring_region> forced_regions;
            try {
                forced_regions =
                    llama_region_ring_parse_apply_wide_layout(
                        force_layout, model.layers);
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_FORCE] mode=APPLY_WIDE "
                    "status=REJECT reason=INVALID_LAYOUT detail=%s\n",
                    e.what());
                return false;
            }

            const bool single_cycle =
                llama_region_ring_single_cycle_force_compatible(
                    forced_regions, model.layers);
            const bool multi_cycle =
                llama_region_ring_apply_topology_compatible(
                    forced_regions, model.layers);
            const auto forced_counts =
                llama_region_ring_layer_counts(forced_regions);
            const int zero_devices =
                (forced_counts[0] == 0 ? 1 : 0) +
                (forced_counts[1] == 0 ? 1 : 0) +
                (forced_counts[2] == 0 ? 1 : 0);
            if ((!single_cycle && !multi_cycle) ||
                    forced_regions.empty() ||
                    (single_cycle && zero_devices > 1)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_FORCE] mode=APPLY_WIDE "
                    "status=REJECT reason=TOPOLOGY_CONTRACT "
                    "layout=%s single_cycle=%d zero_devices=%d "
                    "final_owner=%s\n",
                    force_layout, single_cycle ? 1 : 0, zero_devices,
                    forced_regions.empty() ? "NONE" :
                        llama_region_ring_device_name(
                            forced_regions.back().device));
                return false;
            }

            forced_single_cycle = single_cycle;
            const bool terminal_pc =
                forced_regions.back().device !=
                llama_region_ring_device::PHONE;
            const int cycles = single_cycle ? 1 :
                (int) std::count_if(forced_regions.begin(),
                    forced_regions.end(), [](const auto & r) {
                        return r.device == llama_region_ring_device::GPU;
                    });
            llama_ring_planner::candidate forced;
            forced.cycles = cycles;
            const bool first_cycle_has_cpu =
                !single_cycle && forced_regions.size() > 1 &&
                forced_regions[1].device == llama_region_ring_device::CPU;
            forced.g = single_cycle ?
                forced_counts[(size_t) llama_region_ring_device::GPU] :
                forced_regions[0].layer_end - forced_regions[0].layer_begin;
            forced.c = single_cycle ?
                forced_counts[(size_t) llama_region_ring_device::CPU] :
                first_cycle_has_cpu ?
                    forced_regions[1].layer_end - forced_regions[1].layer_begin : 0;
            const size_t first_phone =
                first_cycle_has_cpu ? 2 : 1;
            forced.p = single_cycle ?
                forced_counts[(size_t) llama_region_ring_device::PHONE] :
                first_phone < forced_regions.size() &&
                forced_regions[first_phone].device ==
                    llama_region_ring_device::PHONE ?
                    forced_regions[first_phone].layer_end -
                    forced_regions[first_phone].layer_begin : 0;
            forced.tail_c = 0;
            forced.tail_g = 0;
            forced.xc = force_xc;
            forced.xg = force_xg;
            forced.xp = force_xp;
            // Existing MoE concrete-region ownership now accepts unequal
            // Cycle widths for deterministic APPLY_WIDE A/B checks.
            forced.concrete_regions = forced_regions;

            if (single_gpu_bank && model.gpu_weight_streaming) {
                size_t max_region_weight = 0;
                int gpu_layers = 0;
                for (const auto & r : forced_regions) {
                    if (r.device != llama_region_ring_device::GPU) { continue; }
                    size_t bytes = 0;
                    if (!model.gpu_region_weight_bytes ||
                            !model.gpu_region_weight_bytes(
                                r.layer_begin, r.layer_end, bytes)) {
                        LLAMA_LOG_ERROR(
                            "[REGION_RING_ABLATION_MEMORY] status=REJECT "
                            "reason=GPU_REGION_WEIGHT_UNAVAILABLE\n");
                        return false;
                    }
                    max_region_weight = std::max(max_region_weight, bytes);
                    gpu_layers += r.layer_end - r.layer_begin;
                }
                const long double required =
                    (long double) max_region_weight +
                    (long double) gpu_layers * model.gpu_kv_bytes_per_layer +
                    llama_ring_planner::gpu_cuda_additional_reserve_bytes(
                        model, forced.xg, 1);
                LLAMA_LOG_ERROR(
                    "[REGION_RING_ABLATION_MEMORY] mode=SINGLE_BANK "
                    "gpu_layers=%d max_region_mib=%.1f "
                    "kv_mib=%.1Lf budget_mib=%.1Lf status=%s\n",
                    gpu_layers, max_region_weight / 1048576.0,
                    ((long double) gpu_layers *
                        model.gpu_kv_bytes_per_layer) / 1048576.0L,
                    model.gpu_memory_budget_bytes / 1048576.0L,
                    required < model.gpu_memory_budget_bytes ? "PASS" : "REJECT");
                if (model.gpu_memory_budget_bytes <= 0.0L ||
                        required >= model.gpu_memory_budget_bytes) {
                    return false;
                }
            }
            LLAMA_LOG_WARN(
                "[REGION_RING_PLAN_FORCE_MEMORY] status=SKIPPED"
                " reason=USER_FORCED_LAYOUT"
                " checks=CPU_RAM,GPU_BANK,HTP_SESSION,PHONE_SHARED_RAM"
                " runtime_allocation=ENFORCED\n");

            // Phone-autonomous terminal delivery is inapplicable when
            // the final activation belongs to CPU/CUDA. Keep nonterminal
            // Phone prebuilds and link timings when Phone is still present.
            if (terminal_pc) {
                model.phone_autonomous_final = false;
                if (forced_counts[(size_t) llama_region_ring_device::PHONE] == 0) {
                    model.phone_autonomous_prebuild = false;
                    model.phone_autonomous_prepare_overlap = false;
                }
            }
            std::string force_reason;
            bool balance_ok = true;
            if (!single_cycle && !terminal_pc) {
                balance_ok =
                    llama_ring_planner::estimate_region_ring_balance(
                        model, forced_regions, forced);
            } else {
                // Even with all three devices present, one G->C->P pass
                // has no P->G return boundary. E=max(e1,e2,e3) measures
                // a repeating ring, not this pipeline. Force A/B ranking
                // therefore uses the full event DAG without an E-score.
                forced.ring_error = {-1.0, -1.0, -1.0};
                forced.ring_error_max = -1.0;
                forced.ring_error_mean = -1.0;
                forced.balance = -1.0;
            }
            if (!balance_ok ||
                    !llama_ring_planner::simulate(
                        model, forced_regions, forced, &force_reason)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_FORCE] mode=APPLY_WIDE "
                    "status=REJECT reason=PROFILE_OR_DAG_%s "
                    "layout=%s XC=%d XG=%d XP=%d\n",
                    force_reason.empty() ? "BALANCE" :
                        force_reason.c_str(),
                    force_layout, force_xc, force_xg, force_xp);
                return false;
            }

            best = forced;
            best_regions = forced_regions;
            forced_ab = true;
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_FORCE] mode=APPLY_WIDE "
                "status=ACCEPT source=ENV_AB "
                "layout=%s cycles=%d first_C=%d first_G=%d first_P=%d "
                "XC=%d XG=%d XP=%d predicted_ms=%.3f "
                "prepare_busy=%.3f weight_prepare=%.3f "
                "weight_h2d_exposed=%.3f E=%.4f E_applicable=%d\n",
                force_layout, best.cycles, best.c, best.g, best.p,
                best.xc, best.xg, best.xp, best.wall_ms,
                best.prepare_busy_ms, best.weight_prepare_busy_ms,
                best.weight_h2d_exposed_ms, best.ring_error_max,
                single_cycle ? 0 : 1);
        } else if (!llama_ring_planner::make_regions(
                best, model.layers, best_regions)) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_WIDE applied=0 "
                "reason=SELECTED_RUNTIME_LAYOUT_BUILD_FAILED "
                "status=KEEP_BASELINE\n");
            return false;
        }

        if (model.gpu_weight_streaming && !forced_ab) {
            long double capacity = 0.0L;
            std::array<size_t, 2> peaks {};
            std::array<long double, 2> bank_capacities {};
            const bool bank_ok = llama_ring_planner::
                gpu_streamed_banks_fit(
                    model, best_regions, best.xg, &capacity, &peaks,
                    &bank_capacities);
            size_t first_weight_bytes = 0;
            const bool first_weight_known =
                !best_regions.empty() &&
                best_regions.front().device ==
                    llama_region_ring_device::GPU &&
                model.gpu_region_weight_bytes &&
                model.gpu_region_weight_bytes(
                    best_regions.front().layer_begin,
                    best_regions.front().layer_end,
                    first_weight_bytes);
            const long double first_weight_mib =
                (long double) first_weight_bytes / 1048576.0L;
            LLAMA_LOG_INFO(
                "[REGION_RING_GPU_BANK_GUARD] status=%s"
                " first_gpu_region_mib=%.1Lf"
                " bank_A_peak_mib=%.1f bank_B_peak_mib=%.1f"
                " bank_A_capacity_mib=%.1Lf"
                " bank_B_capacity_mib=%.1Lf"
                " basis=DYNAMIC_OTHER_BANK_RESIDUAL"
                " rule=PEAK_A_PLUS_PEAK_B_PLUS_KV_SCRATCH_LT_BUDGET\n",
                bank_ok ? "PASS" : "REJECT",
                first_weight_mib,
                peaks[0] / 1048576.0,
                peaks[1] / 1048576.0,
                bank_capacities[0] / 1048576.0L,
                bank_capacities[1] / 1048576.0L);
            if (!bank_ok || !first_weight_known) { return false; }
        }
        if (htp_session_guard && !forced_ab) {
            auto limits = htp_limits;
            limits.xp = best.xp;
            llama_ring_planner::htp_memory_usage selected_memory;
            const auto layer_bytes = [&profile, weight_fallback](int l) {
                return profile.layer_weight_bytes.size() ==
                        (size_t) profile.n_layer ?
                    profile.layer_weight_bytes[(size_t) l] :
                    weight_fallback;
            };
            if (!llama_ring_planner::htp_plan_memory_feasible(
                    best_regions, limits, layer_bytes, &selected_memory)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_HTP_MEMORY_SELECTED] status=REJECT"
                    " reason=SELECTED_PLAN_EXCEEDS_SESSION_OR_SHARED_BUDGET\n");
                return false;
            }
            const auto & u = selected_memory;
            LLAMA_LOG_INFO(
                "[REGION_RING_HTP_MEMORY_SELECTED] status=ESTIMATED"
                " phone_layers=%d session_layers=%d,%d,%d,%d"
                " session_total_mib=%.1Lf,%.1Lf,%.1Lf,%.1Lf"
                " scratch_per_layer_mib=%.1Lf"
                " phone_total_mib=%.1Lf phone_budget_mib=%.1Lf"
                " session_budget_mib=%.1Lf\n",
                u.phone_layers,
                u.session_layers[0], u.session_layers[1],
                u.session_layers[2], u.session_layers[3],
                u.session_total_bytes[0] / 1048576.0L,
                u.session_total_bytes[1] / 1048576.0L,
                u.session_total_bytes[2] / 1048576.0L,
                u.session_total_bytes[3] / 1048576.0L,
                u.scratch_bytes_per_layer / 1048576.0L,
                u.shared_total_bytes / 1048576.0L,
                limits.shared_budget_bytes / 1048576.0L,
                limits.session_budget_bytes / 1048576.0L);
        }

        // First-Cycle minimax seeds are expanded using prefix load, not
        // uniform layer counts. Keep the chosen trajectory observable:
        // W_n is the accumulated profiled ms/token on each device and
        // E_n is its cyclic minimax mismatch after the first n Cycles.
        // The subsequent optional Tensor pass and final wall ranking stay
        // unchanged.
        if (!forced_ab && best.prefix_cycles > 0) {
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_PREFIX_SELECTED] "
                "cycles=%d layout=%s mode=E1_THEN_PREFIX_LOAD "
                "status=PROFILE_ESTIMATE\n",
                best.prefix_cycles,
                llama_region_ring_layout_string(best_regions).c_str());
            for (int i = 0; i < best.prefix_cycles; ++i) {
                const auto & w = best.prefix_service[(size_t) i];
                const size_t first = (size_t) i * 3;
                const int layers =
                    best_regions[first + 2].layer_end -
                    best_regions[first].layer_begin;
                LLAMA_LOG_INFO(
                    "[REGION_RING_PLAN_PREFIX_LOAD] cycle=%d "
                    "cycle_layers=%d W_cpu_mspt=%.6f "
                    "W_gpu_mspt=%.6f W_phone_mspt=%.6f "
                    "E_prefix=%.6f status=PROFILE_ESTIMATE\n",
                    i + 1, layers, w[0], w[1], w[2],
                    best.prefix_error[(size_t) i]);
            }
        }

        const char * htp_plan_env =
            std::getenv("LLAMA_REGION_RING_PHONE_PLAN_CONTROLLED");
        const bool htp_only_auto = !forced_ab &&
            htp_plan_env != nullptr &&
            std::strcmp(htp_plan_env, "1") == 0;
        bool boundary_tensor_selected = false;
        if (!forced_ab && !best.cpu_optional_seed && !htp_only_auto) {
            // The new Full-Frame Sender and directional Tensor return workers
            // are mutually exclusive runtime modes; do not score impossible
            // directional refiner candidates while the Full stream is on.
            if (!model.phone_full_return_stream &&
                    boundary_memory_feasible &&
                    model.directional_ms &&
                    model.directional_prepare_ms) {
                model.region_memory_feasible =
                    boundary_memory_feasible;
                const auto boundary =
                    llama_ring_planner::refine_optional_boundaries(
                        model, best_regions, best, 0.05);

                LLAMA_LOG_ERROR(
                    "[REGION_RING_BOUNDARY_SEARCH] "
                    "mode=APPLY_WIDE source=CYCLE_RANK1 "
                    "boundaries=%zu enumerated=%zu scored=%zu "
                    "reject_shape=%zu reject_memory=%zu "
                    "reject_profile=%zu baseline_ms=%.3f valid=%d\n",
                    boundary.boundaries,
                    boundary.enumerated,
                    boundary.scored,
                    boundary.rejected_shape,
                    boundary.rejected_memory,
                    boundary.rejected_profile,
                    boundary.baseline_valid ?
                        boundary.baseline.estimate.wall_ms : -1.0,
                    boundary.valid ? 1 : 0);

                const auto widths_text =
                    [](const std::vector<int> & widths) {
                        std::string text;
                        for (size_t i = 0; i < widths.size(); ++i) {
                            if (i != 0) {
                                text += ",";
                            }
                            text += std::to_string(widths[i]);
                        }
                        return text.empty() ?
                            std::string("NONE") : text;
                    };

                for (size_t i = 0;
                        i < boundary.top.size(); ++i) {
                    const auto & choice = boundary.top[i];
                    LLAMA_LOG_DEBUG(
                        "[REGION_RING_BOUNDARY_CANDIDATE] "
                        "rank=%zu mode=%s widths=%s tensor_layers=%d "
                        "layout=%s predicted_ms=%.3f\n",
                        i + 1,
                        choice.tensor_layers == 0 ?
                            "NO_TENSOR" : "TENSOR_ODD",
                        widths_text(choice.widths).c_str(),
                        choice.tensor_layers,
                        llama_region_ring_layout_string(
                            choice.regions).c_str(),
                        choice.estimate.wall_ms);
                }

                if (boundary.valid &&
                        boundary.baseline_valid) {
                    const double boundary_gain_pct =
                        boundary.baseline.estimate.wall_ms > 0.0 ?
                            100.0 *
                            (boundary.baseline.estimate.wall_ms -
                             boundary.selected.estimate.wall_ms) /
                            boundary.baseline.estimate.wall_ms :
                            0.0;
                    const bool use_tensor =
                        boundary.selected.tensor_layers > 0 &&
                        boundary.selected.estimate.wall_ms <
                            boundary.baseline.estimate.wall_ms - 0.05;
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_BOUNDARY_SELECTED] "
                        "mode=%s widths=%s tensor_layers=%d "
                        "baseline_ms=%.3f predicted_ms=%.3f "
                        "gain_pct=%.3f status=%s\n",
                        use_tensor ? "TENSOR_ODD" : "NO_TENSOR",
                        widths_text(
                            boundary.selected.widths).c_str(),
                        boundary.selected.tensor_layers,
                        boundary.baseline.estimate.wall_ms,
                        boundary.selected.estimate.wall_ms,
                        boundary_gain_pct,
                        use_tensor ?
                            "REPLACE_CYCLE_RANK1" :
                            "KEEP_CYCLE_RANK1");
                    if (use_tensor) {
                        // Tensor refinement is a later optional pass. Keep
                        // the local origin observable even when it wins.
                        const bool was_local = best.local_refined;
                        const bool from_prefix = best.local_from_prefix;
                        const bool from_throughput =
                            best.local_from_throughput;
                        const bool throughput_seed = best.throughput_seed;
                        best = boundary.selected.estimate;
                        best.local_refined = was_local;
                        best.local_from_prefix = from_prefix;
                        best.local_from_throughput = from_throughput;
                        best.throughput_seed = throughput_seed;
                        best_regions =
                            boundary.selected.regions;
                        boundary_tensor_selected = true;
                    }
                }
            } else {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_BOUNDARY_SEARCH] "
                    "mode=APPLY_WIDE source=CYCLE_RANK1 "
                    "valid=0 "
                    "reason=DIRECTIONAL_PROFILE_OR_MEMORY_MISSING "
                    "status=KEEP_CYCLE_RANK1\n");
            }
        }

        bool htp_only_tail_selected = false;
        if (htp_only_auto) {
            // Preserve the proven CPU-transport HTP-only execution contract:
            // Phone-only transformer layers followed by a PC GPU tail/head.
            // Reuse E/Memory/Beam survivors and the full DAG score, rather
            // than creating an independent NPU/Adreno search.
            auto tail_model = model;
            tail_model.phone_autonomous_final = false;
            double fastest = std::numeric_limits<double>::infinity();
            std::string last_reason = "NO_PHONE_FINAL_CANDIDATES";
            std::vector<llama_ring_planner::candidate> parents = result.top;
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_HTP_TAIL] event=PARENT_POOL"
                " parents=%zu cap=24 cpu_optional_simulated=%zu"
                " action=VERIFY_GPU_TAIL_BY_EVALUATOR\n",
                parents.size(), result.cpu_optional_simulated);
            if (parents.empty()) {
                parents.push_back(result.selected);
            }
            for (const auto & parent : parents) {
                std::vector<llama_region_ring_region> base;
                if (!llama_ring_planner::make_regions(
                        parent, model.layers, base) ||
                        base.size() < 3 ||
                        base.back().device !=
                            llama_region_ring_device::PHONE) {
                    continue;
                }
                const int depth =
                    base.back().layer_end - base.back().layer_begin;
                for (int tail = 1; tail <= std::min(8, depth); ++tail) {
                    auto shape = base;
                    const int tail_begin = model.layers - tail;
                    if (tail == depth) {
                        shape.pop_back();
                    } else {
                        shape.back().layer_end = tail_begin;
                    }
                    shape.emplace_back(
                        llama_region_ring_device::GPU,
                        tail_begin, model.layers);
                    if (!llama_region_ring_apply_topology_compatible(
                            shape, model.layers) ||
                            std::none_of(shape.begin(), shape.end(),
                                [](const auto & region) {
                                    return region.device ==
                                        llama_region_ring_device::PHONE;
                                })) {
                        continue;
                    }
                    auto candidate = parent;
                    candidate.concrete_regions = shape;
                    if ((tail_model.memory_feasible &&
                         !tail_model.memory_feasible(candidate)) ||
                        (tail_model.region_memory_feasible &&
                         !tail_model.region_memory_feasible(shape))) {
                        last_reason = "MEMORY_BUDGET";
                        continue;
                    }
                    std::string reason;
                    if (!llama_ring_planner::simulate(
                            tail_model, shape, candidate, &reason)) {
                        last_reason = reason.empty() ?
                            "DAG_PROFILE" : reason;
                        continue;
                    }
                    if (candidate.wall_ms < fastest) {
                        fastest = candidate.wall_ms;
                        best = std::move(candidate);
                        best_regions = std::move(shape);
                        htp_only_tail_selected = true;
                    }
                }
            }
            if (!htp_only_tail_selected) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_HTP_TAIL] status=REJECT"
                    " reason=%s action=NO_UNVERIFIED_PHONE_FINAL\n",
                    last_reason.c_str());
                return false;
            }
            model.phone_autonomous_final = false;
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_HTP_TAIL] status=PASS"
                " layout=%s predicted_ms=%.3f"
                " rank=EVALUATOR_SELECTED rpc_visible=CPU\n",
                llama_region_ring_layout_string(best_regions).c_str(),
                best.wall_ms);
        }

        const bool best_has_directional =
            llama_region_ring_has_directional_stages(best_regions);
        const bool best_topology_ok =
            best_has_directional ?
                llama_region_ring_directional_topology_compatible(
                    best_regions, model.layers) :
            forced_ab && forced_single_cycle ?
                llama_region_ring_single_cycle_topology_compatible(
                    best_regions, model.layers) :
                llama_region_ring_apply_topology_compatible(
                    best_regions, model.layers);
        if (!best_topology_ok ||
                (!forced_ab && !htp_only_tail_selected &&
                 best_regions.back().device !=
                     llama_region_ring_device::PHONE) ||
                best.tail_c != 0 || best.tail_g != 0) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_WIDE applied=0 "
                "reason=SELECTED_RUNTIME_CONTRACT_INVALID "
                "status=KEEP_BASELINE\n");
            return false;
        }

        // Diagnostic A/B ONLY: keep the existing conservative serial
        // prediction as the sole Planner ranking score. Re-simulate the
        // selected layout with two independent phone links, then with the
        // measured duplex contention curve if one was opted in at startup.
        // These are event DAG runs, never additional real executions.
        llama_ring_planner::candidate independent_link = best;
        llama_ring_planner::candidate contended_link = best;
        bool independent_link_ok = false;
        bool contended_link_ok = false;
        std::string link_ab_reason;
        if (!best_has_directional && !no_dag_planner) {
            auto independent_model = model;
            independent_model.shared_phone_link = false;
            independent_model.duplex_phone_contention = false;
            independent_link_ok = llama_ring_planner::simulate(
                independent_model, best_regions, independent_link,
                &link_ab_reason);
            if (independent_link_ok && model.duplex_slowdown) {
                independent_model.duplex_phone_contention = true;
                link_ab_reason.clear();
                contended_link_ok = llama_ring_planner::simulate(
                    independent_model, best_regions, contended_link,
                    &link_ab_reason);
            }
        }
        const char * link_ab_status =
            best_has_directional ? "DIRECTIONAL_UNMODELED" :
            !independent_link_ok ? "INDEPENDENT_DAG_FAILED" :
            !model.duplex_slowdown ? "NO_DUPLEX_PROFILE" :
            !contended_link_ok ? "CONTENDED_DAG_FAILED" : "READY";
        LLAMA_LOG_INFO(
            "[REGION_RING_PLAN_LINK_AB] mode=APPLY_WIDE "
            "serial_ms=%.3f independent_ms=%.3f "
            "contended_ms=%.3f overlap_ms=%.3f "
            "profile_points=%zu link_model=DYNAMIC_REMAINING_WORK "
            "legacy_get=PRODUCER_FRAME pc_to_phone=DESTINATION_FRAME "
            "scoring=SERIAL_ONLY status=%s reason=%s\n",
            best.wall_ms,
            independent_link_ok ? independent_link.wall_ms : -1.0,
            contended_link_ok ? contended_link.wall_ms : -1.0,
            contended_link_ok ? contended_link.duplex_overlap_ms : 0.0,
            profile.duplex_phone_link.size(), link_ab_status,
            link_ab_reason.empty() ? "NONE" : link_ab_reason.c_str());

        const std::string baseline_text =
            llama_region_ring_layout_string(baseline_regions);
        const std::string best_text =
            forced_ab && forced_single_cycle ?
                std::string(force_layout) :
                llama_region_ring_layout_string(best_regions);
        const double baseline_ms =
            result.baseline_valid &&
            std::isfinite(result.baseline.wall_ms) &&
            result.baseline.wall_ms > 0.0 ?
                result.baseline.wall_ms : -1.0;
        const double improvement_pct = baseline_ms > 0.0 ?
            100.0 * (baseline_ms - best.wall_ms) / baseline_ms : 0.0;
        double min_gain_pct = 2.0;
        if (const char * raw = std::getenv(
                "LLAMA_HYBRID_REGION_RING_PLAN_MIN_GAIN_PCT")) {
            char * end = nullptr;
            const double parsed = std::strtod(raw, &end);
            if (end != raw && *end == '\0' &&
                    std::isfinite(parsed) && parsed >= 0.0 &&
                    parsed <= 50.0) {
                min_gain_pct = parsed;
            }
        }

        const bool identical =
            best_text == baseline_text &&
            best.xc == baseline_chunk &&
            best.xg == baseline_chunk &&
            best.xp == baseline_chunk;
        LLAMA_LOG_INFO(
            "[REGION_RING_PLAN_P2C_MODEL] mode=APPLY_WIDE "
            "return=%s frames=%d bytes=%" PRIu64 " "
            "terminal_frames=%d terminal_bytes=%" PRIu64 " "
            "auto_setup_ms=%.3f final_head_ms=%.3f "
            "phone_prepare_lane=%s phone_prepare_busy_ms=%.3f "
            "sender=%s dependencies=%s transfer_curve=PHONE_TO_PC_PROXY "
            "arena_capture=UNCALIBRATED status=MODELED\n",
            model.phone_full_return_stream ?
                "PHONE_FULL_ARENA_FRAME" : "LEGACY_PRODUCER_GET",
            best.phone_full_stream_frames, best.phone_full_stream_bytes,
            best.phone_auto_terminal_frames, best.phone_auto_terminal_bytes,
            best.phone_auto_setup_ms, best.phone_auto_head_ms,
            model.phone_autonomous_prepare_overlap ? "SEPARATE_DUAL_SLOT" : "LEGACY_GATED",
            best.phone_prepare_busy_ms,
            model.phone_full_return_stream ?
                "PUBLICATION_FIFO_SINGLE_LANE" : "LEGACY_EDGE_ORDER",
            model.phone_full_return_stream ?
                "RELEASE_ON_COMPLETE_FRAME" : "GET_BLOCKS_PHONE_WORKER");
        LLAMA_LOG_INFO(
            "[REGION_RING_PLAN_TRANSFER_DIAG] mode=APPLY_WIDE "
            "directions=PC_LOCAL,PC_TO_PHONE,PHONE_TO_PC "
            "events=%d,%d,%d stage_copy_proxy=%d,%d,%d "
            "service_ms=%.3f,%.3f,%.3f "
            "lane_busy_ms=%.3f,%.3f,%.3f "
            "shared_phone_link=%d phone_return_stream=%d "
            "policy=DIAGNOSTIC_ONLY\n",
            best.transfer_event_count[0],
            best.transfer_event_count[1],
            best.transfer_event_count[2],
            best.stage_copy_call_proxy_count[0],
            best.stage_copy_call_proxy_count[1],
            best.stage_copy_call_proxy_count[2],
            best.transfer_service_ms[0],
            best.transfer_service_ms[1],
            best.transfer_service_ms[2],
            best.transfer_busy_ms[0],
            best.transfer_busy_ms[1],
            best.transfer_busy_ms[2],
            model.shared_phone_link ? 1 : 0,
            model.phone_full_return_stream ? 1 : 0);
        LLAMA_LOG_INFO(
            "[REGION_RING_PLAN_SELECTED] mode=APPLY_WIDE "
            "source=%s layout=%s baseline_layout=%s "
            "cycles=%d first_C=%d first_G=%d first_P=%d XC=%d XG=%d XP=%d "
            "predicted_ms=%.3f baseline_predicted_ms=%.3f "
            "prepare_busy=%.3f weight_prepare=%.3f "
            "weight_h2d_total=%.3f weight_h2d_startup=%.3f "
            "weight_h2d_exposed=%.3f weight_h2d_hidden=%.3f "
            "gain_pct=%.3f required_gain_pct=%.3f E=%.4f "
            "status=SUPPORTED\n",
            forced_ab ? "FORCED_AB" :
            no_dag_planner ? "LINEAR_NO_DAG" :
            htp_only_tail_selected ? "AUTO_HTP_ONLY_GPU_TAIL" :
            boundary_tensor_selected ?
                "AUTO_RUNTIME_V2_BOUNDARY" :
            best.cpu_optional_seed ? "AUTO_RUNTIME_V2_CPU_OPTIONAL" :
            best.local_refined ? "AUTO_RUNTIME_V2_LOCAL" :
            best.throughput_seed ? "AUTO_RUNTIME_V2_THROUGHPUT" :
                "AUTO_RUNTIME_V2",
            best_text.c_str(), baseline_text.c_str(),
            best.cycles, best.c, best.g, best.p,
            best.xc, best.xg, best.xp,
            best.wall_ms, baseline_ms,
            best.prepare_busy_ms,
            best.weight_prepare_busy_ms,
            best.weight_h2d_busy_ms,
            best.weight_h2d_startup_ms,
            best.weight_h2d_exposed_ms,
            best.weight_h2d_hidden_ms,
            improvement_pct, min_gain_pct,
            best.ring_error_max);

        // One buffered Planner decision per process, written outside
        // model compute and without terminal logging. This shares the
        // experiment JSONL path with the per-ubatch runtime summary.
        if (const char * metrics_path = std::getenv(
                "LLAMA_REGION_RING_METRICS_FILE")) {
            if (*metrics_path != '\0') {
                std::ofstream metrics(metrics_path, std::ios::app);
                if (metrics) {
                    const bool accepted = forced_ab ||
                        htp_only_tail_selected ||
                        (!identical && improvement_pct >= min_gain_pct);
                    metrics << std::fixed << std::setprecision(4)
                            << "{\"type\":\"planner\","
                            << "\"schema\":1,"
                            << "\"mode\":\"apply-wide\","
                            << "\"source\":\""
                            << (forced_ab ? "forced" :
                                no_dag_planner ? "linear_no_dag" :
                                htp_only_tail_selected ? "htp_gpu_tail" :
                                boundary_tensor_selected ? "tensor" :
                                best.local_refined ?
                                    (best.local_from_prefix ?
                                        "local_prefix" :
                                     best.local_from_throughput ?
                                        "local_throughput" : "local_uniform") :
                                best.prefix_cycles > 0 ? "prefix" :
                                best.throughput_seed ? "throughput" :
                                    "uniform")
                            << "\","
                            << "\"selected_layout\":\""
                            << best_text << "\","
                            << "\"baseline_layout\":\""
                            << baseline_text << "\","
                            << "\"applied\":"
                            << (accepted ? "true" : "false") << ","
                            << "\"layers\":" << model.layers << ","
                            << "\"plan_tokens\":" << model.tokens << ","
                            << "\"cycles\":" << best.cycles << ","
                            << "\"xc\":" << best.xc << ","
                            << "\"xg\":" << best.xg << ","
                            << "\"xp\":" << best.xp << ","
                            << "\"tensor_selected\":"
                            << (boundary_tensor_selected ? "true" : "false")
                            << ",\"gpu_weight_streaming\":"
                            << (model.gpu_weight_streaming ? "true" : "false")
                            << ",\"predicted_ms\":" << best.wall_ms
                            << ",\"score_mode\":\""
                            << (no_dag_planner ? "LINEAR_SUM_NO_QUEUE" : "EVENT_DAG")
                            << "\""
                            << ",\"phone_auto_prebuild\":"
                            << (model.phone_autonomous_prebuild ? "true" : "false")
                            << ",\"phone_auto_final\":"
                            << (model.phone_autonomous_final ? "true" : "false")
                            << ",\"phone_auto_setup_pred_ms\":"
                            << best.phone_auto_setup_ms
                            << ",\"phone_auto_head_pred_ms\":"
                            << best.phone_auto_head_ms
                            << ",\"phone_prepare_lane_pred_ms\":"
                            << best.phone_prepare_busy_ms
                            << ",\"phone_auto_terminal_frames\":"
                            << best.phone_auto_terminal_frames
                            << ",\"phone_auto_terminal_bytes\":"
                            << best.phone_auto_terminal_bytes
                            << ",\"link_ab_serial_ms\":" << best.wall_ms
                            << ",\"link_ab_independent_ms\":"
                            << (independent_link_ok ?
                                independent_link.wall_ms : -1.0)
                            << ",\"link_ab_contended_ms\":"
                            << (contended_link_ok ?
                                contended_link.wall_ms : -1.0)
                            << ",\"link_ab_overlap_ms\":"
                            << (contended_link_ok ?
                                contended_link.duplex_overlap_ms : 0.0)
                            << ",\"duplex_profile_points\":"
                            << profile.duplex_phone_link.size()
                            << ",\"link_ab_status\":\""
                            << link_ab_status << "\""
                            << ",\"baseline_predicted_ms\":"
                            << baseline_ms
                            << ",\"estimated_gain_pct\":"
                            << improvement_pct
                            << ",\"e\":" << best.ring_error_max
                            << ",\"e_applicable\":"
                            << (forced_ab && forced_single_cycle ?
                                "false" : "true")
                            << ",\"first_cycle_e\":"
                            << (best.prefix_cycles > 0 ?
                                best.prefix_error[0] : best.ring_error_max)
                            << ",\"local_refined\":"
                            << (best.local_refined ? "true" : "false")
                            << ",\"local_from_prefix\":"
                            << (best.local_from_prefix ? "true" : "false")
                            << ",\"local_from_throughput\":"
                            << (best.local_from_throughput ? "true" : "false")
                            << ",\"throughput_seed\":"
                            << (best.throughput_seed ? "true" : "false")
                            << ",\"throughput_shortlisted\":"
                            << result.throughput_shortlisted
                            << ",\"throughput_simulated\":"
                            << result.throughput_simulated
                            << ",\"local_anchors\":" << result.local_anchors
                            << ",\"local_generated\":" << result.local_generated
                            << ",\"local_memory_rejected\":"
                            << result.local_memory_rejected
                            << ",\"local_profile_rejected\":"
                            << result.local_profile_rejected
                            << ",\"local_shortlisted\":"
                            << result.local_shortlisted
                            << ",\"local_simulated\":"
                            << result.local_simulated
                            << ",\"local_improved\":"
                            << result.local_improved
                            << ",\"first_cycle_seeds\":"
                            << result.first_cycle_selected
                            << ",\"first_cycle_e_pool\":"
                            << result.first_cycle_e_pool
                            << ",\"gpu_first_pairs_pruned\":"
                            << result.first_cycle_gpu_pairs_pruned
                            << ",\"gpu_first_shapes_pruned\":"
                            << result.first_cycle_gpu_shapes_pruned
                            << ",\"prefix_gpu_pruned\":"
                            << result.prefix_gpu_memory_pruned
                            << ",\"prefix_full_memory_pruned\":"
                            << result.prefix_full_memory_pruned
                            << ",\"gpu_memory_budget_mib\":"
                            << (model.gpu_memory_budget_bytes / 1048576.0L)
                            << ",\"first_cycle_seed_csv\":\""
                            << (first_cycle_seed_csv_saved ?
                                "planner-first-cycle-top256.csv" : "")
                            << "\""
                            << ",\"prefix_completed\":"
                            << result.prefix_completed
                            << ",\"weight_h2d_pred_ms\":"
                            << best.weight_h2d_busy_ms
                            << ",\"weight_h2d_exposed_pred_ms\":"
                            << best.weight_h2d_exposed_ms
                            << ",\"cpu_busy_pred_ms\":"
                            << best.busy_ms[0]
                            << ",\"gpu_busy_pred_ms\":"
                            << best.busy_ms[1]
                            << ",\"phone_busy_pred_ms\":"
                            << best.busy_ms[2]
                            << ",\"prepare_pred_ms\":"
                            << best.prepare_busy_ms
                            << ",\"transfer_events_pred\":["
                            << best.transfer_event_count[0] << ","
                            << best.transfer_event_count[1] << ","
                            << best.transfer_event_count[2] << "]"
                            << ",\"stage_copy_calls_proxy\":["
                            << best.stage_copy_call_proxy_count[0] << ","
                            << best.stage_copy_call_proxy_count[1] << ","
                            << best.stage_copy_call_proxy_count[2] << "]"
                            << ",\"transfer_service_pred_ms\":["
                            << best.transfer_service_ms[0] << ","
                            << best.transfer_service_ms[1] << ","
                            << best.transfer_service_ms[2] << "]"
                            << ",\"transfer_lane_busy_pred_ms\":["
                            << best.transfer_busy_ms[0] << ","
                            << best.transfer_busy_ms[1] << ","
                            << best.transfer_busy_ms[2] << "]"
                            << ",\"phone_return_stream\":"
                            << (model.phone_full_return_stream ?
                                "true" : "false")
                            << ",\"shared_phone_link\":"
                            << (model.shared_phone_link ?
                                "true" : "false")
                            << ",\"prefix_cycles\":"
                            << best.prefix_cycles;
                    if (best.prefix_cycles > 0) {
                        metrics << ",\"prefix_e\":[";
                        for (int i = 0; i < best.prefix_cycles; ++i) {
                            if (i > 0) {
                                metrics << ",";
                            }
                            metrics << best.prefix_error[(size_t) i];
                        }
                        metrics << "],\"prefix_service_mspt\":[";
                        for (int i = 0; i < best.prefix_cycles; ++i) {
                            if (i > 0) {
                                metrics << ",";
                            }
                            const auto & w =
                                best.prefix_service[(size_t) i];
                            metrics << "[" << w[0] << ","
                                    << w[1] << "," << w[2] << "]";
                        }
                        metrics << "]";
                    }
                    metrics << "}\n";
                }
            }
        }

        if (!forced_ab && !htp_only_tail_selected &&
                (identical || improvement_pct < min_gain_pct)) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_WIDE applied=0 "
                "reason=%s gain_pct=%.3f status=KEEP_BASELINE\n",
                identical ?
                    "BASELINE_ALREADY_BEST" :
                    "GAIN_BELOW_THRESHOLD",
                improvement_pct);
            return false;
        }

        *selected_layout = best_text;
        *selected_xc = best.xc;
        *selected_xg = best.xg;
        *selected_xp = best.xp;
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_APPLY] mode=APPLY_WIDE "
            "phase=PRE_MODEL_LOAD selected=1 source=%s "
            "layout=%s XC=%d XG=%d XP=%d "
            "status=AWAIT_MODEL_PLACEMENT\n",
            forced_ab ? "FORCED_AB" :
            no_dag_planner ? "LINEAR_NO_DAG" :
            htp_only_tail_selected ? "AUTO_HTP_ONLY_GPU_TAIL" :
            boundary_tensor_selected ?
                "AUTO_RUNTIME_V2_BOUNDARY" :
            best.cpu_optional_seed ? "AUTO_RUNTIME_V2_CPU_OPTIONAL" :
            best.local_refined ? "AUTO_RUNTIME_V2_LOCAL" :
            best.throughput_seed ? "AUTO_RUNTIME_V2_THROUGHPUT" :
                "AUTO_RUNTIME_V2",
            selected_layout->c_str(),
            *selected_xc, *selected_xg, *selected_xp);
        return true;
    }

    if (topology_preview) {
        if (baseline_chunk != 64) {
            LLAMA_LOG_ERROR("[REGION_RING_TOPOLOGY_PREVIEW] applied=0 reason=CHUNK_MUST_BE_64\n");
            return false;
        }
        const auto result = llama_ring_planner::search_supported_topology(model,64,192);
        LLAMA_LOG_ERROR("[REGION_RING_TOPOLOGY_SEARCH] enumerated=%zu profiled=%zu simulated=%zu "
                        "reject_memory=%zu reject_profile=%zu reject_dag=%zu applied=0\n",
                        result.enumerated,result.profiled,result.simulated,
                        result.rejected_memory,result.rejected_profile,result.rejected_deadlock);
        for (size_t i = 0; i < result.top.size(); ++i) {
            const auto & c = result.top[i];
            std::vector<llama_region_ring_region> r;
            if (!llama_ring_planner::make_regions(c,model.layers,r)) {
                continue;
            }
            LLAMA_LOG_ERROR("[REGION_RING_TOPOLOGY_CANDIDATE] rank=%zu layout=%s "
                            "cycles=%d phone_layers=%d tail_c=%d tail_g=%d "
                            "predicted_ms=%.3f applied=0 status=PREVIEW_ONLY\n",
                            i + 1,llama_region_ring_layout_string(r).c_str(),
                            c.cycles,c.p,c.tail_c,c.tail_g,c.wall_ms);
        }
        LLAMA_LOG_ERROR("[REGION_RING_TOPOLOGY_PREVIEW] applied=0 "
                        "reason=PHONE_FUSION_AND_FINAL_OWNER_UNSUPPORTED "
                        "runtime_layout=UNCHANGED\n");
        return result.valid;
    }
    if (selected_layout != nullptr) {
        // APPLY_SAFE preserves the previously validated P5 placement.
        // APPLY_CGP keeps the same three-cycle G->C->P execution contract but
        // deliberately frees C/G/P lengths before model weight allocation.
        const auto baseline_regions =
            llama_region_ring_from_env(profile.n_layer);
        const bool baseline_shape_ok = free_cgp ?
            (baseline_regions.size() == 9 &&
             llama_region_ring_apply_topology_compatible(
                 baseline_regions, profile.n_layer)) :
            llama_region_ring_apply_safe_phone_shape(baseline_regions);
        if (baseline_chunk != 64 || !baseline_shape_ok) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=%s applied=0 "
                "reason=UNVALIDATED_TOPOLOGY_OR_CHUNK "
                "n_layers=%d chunk=%d status=KEEP_BASELINE\n",
                baseline_only ? "APPLY_BASELINE" :
                free_cgp ? "APPLY_CGP" : "APPLY_SAFE",
                profile.n_layer, baseline_chunk);
            return false;
        }
        if (baseline_only) {
            if (const char * requested =
                    std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_LAYOUT")) {
                if (*requested != '\0') {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_PLAN_REJECT] mode=APPLY_BASELINE "
                        "reason=PLAN_LAYOUT_OVERRIDE_FORBIDDEN "
                        "status=KEEP_FIXED_RING\n");
                    return false;
                }
            }
            llama_ring_planner::candidate baseline_estimate;
            baseline_estimate.xc = baseline_chunk;
            baseline_estimate.xg = baseline_chunk;
            baseline_estimate.xp = baseline_chunk;
            std::string simulate_reason;
            if (!llama_ring_planner::simulate(
                    model,baseline_regions,baseline_estimate,
                    &simulate_reason)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_REJECT] mode=APPLY_BASELINE "
                    "reason=PROFILE_OR_DAG_%s status=KEEP_FIXED_RING\n",
                    simulate_reason.c_str());
                return false;
            }
            *selected_layout =
                llama_region_ring_layout_string(baseline_regions);
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_SELECTED] mode=APPLY_BASELINE "
                "source=FIXED_RUNTIME layout=%s tokens=%d chunk=%d "
                "predicted_ms=%.3f status=IDENTICAL_BASELINE\n",
                selected_layout->c_str(),tokens,baseline_chunk,
                baseline_estimate.wall_ms);
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_BASELINE "
                "phase=PRE_MODEL_LOAD selected=1 layout=%s chunk=%d "
                "topology_change=0 status=AWAIT_MODEL_PLACEMENT\n",
                selected_layout->c_str(),baseline_chunk);
            return true;
        }

        if (free_cgp) {
            if (const char * requested =
                    std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_LAYOUT")) {
                if (*requested != '\0') {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_PLAN_REJECT] mode=APPLY_CGP "
                        "reason=PLAN_LAYOUT_OVERRIDE_FORBIDDEN "
                        "status=KEEP_BASELINE\n");
                    return false;
                }
            }
            if (!model.memory_feasible) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_REJECT] mode=APPLY_CGP "
                    "reason=NO_MEMORY_PROFILE status=KEEP_BASELINE\n");
                return false;
            }

            const auto free_result =
                llama_ring_planner::search_three_cycle_cgp(
                    model, baseline_regions, baseline_chunk);
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_CGP_SEARCH] "
                "enumerated=%zu profiled=%zu simulated=%zu "
                "reject_memory=%zu reject_profile=%zu reject_dag=%zu "
                "baseline_ms=%.3f valid=%d cycles=3 chunk=%d "
                "activation_buffer=FULL_BATCH_PER_EDGE slot_limit=NONE legacy_slot_pool=%d "
                "coarse=MINIMAX_RING_ERROR "
                "objective=MIN_PREFILL_WALL_FIFO\n",
                free_result.enumerated, free_result.profiled,
                free_result.simulated, free_result.rejected_memory,
                free_result.rejected_profile, free_result.rejected_deadlock,
                free_result.baseline_valid ?
                    free_result.baseline.wall_ms : -1.0,
                free_result.valid ? 1 : 0, baseline_chunk,
                model.slot_pool);
            if (free_result.baseline_valid) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_CGP_BASELINE] layout=%s "
                    "predicted_ms=%.3f pc_bound_ms=%.3f "
                    "cpu_service_mspt=%.6f gpu_service_mspt=%.6f "
                    "phone_service_mspt=%.6f phone_link_mspt=%.6f "
                    "local_link_mspt=%.6f "
                    "A=%.6f B=%.6f D=%.6f TP2G=%.6f TC2P=%.6f "
                    "e1=%.4f e2=%.4f e3=%.4f E=%.4f\n",
                    llama_region_ring_layout_string(
                        baseline_regions).c_str(),
                    free_result.baseline.wall_ms,
                    free_result.baseline.pc_compute_bound_ms,
                    free_result.baseline.service_ms_per_token[0],
                    free_result.baseline.service_ms_per_token[1],
                    free_result.baseline.service_ms_per_token[2],
                    free_result.baseline.phone_link_ms_per_token,
                    free_result.baseline.pc_local_link_ms_per_token,
                    free_result.baseline.ring_stage_ms_per_token[0],
                    free_result.baseline.ring_stage_ms_per_token[1],
                    free_result.baseline.ring_stage_ms_per_token[2],
                    free_result.baseline.ring_p2c_ms_per_token,
                    free_result.baseline.ring_c2p_ms_per_token,
                    free_result.baseline.ring_error[0],
                    free_result.baseline.ring_error[1],
                    free_result.baseline.ring_error[2],
                    free_result.baseline.ring_error_max);
            }
            if (!free_result.valid || !free_result.baseline_valid ||
                    !(free_result.baseline.wall_ms > 0.0)) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_APPLY] mode=APPLY_CGP applied=0 "
                    "reason=NO_SCOREABLE_CGP_LAYOUT "
                    "status=KEEP_BASELINE\n");
                return false;
            }

            for (size_t i = 0; i < free_result.top.size(); ++i) {
                const auto & c = free_result.top[i];
                std::vector<llama_region_ring_region> regions;
                if (!llama_ring_planner::make_regions(
                        c, model.layers, regions)) {
                    continue;
                }
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_CGP_CANDIDATE] rank=%zu "
                    "layout=%s C=%d G=%d P=%d chunk=%d "
                    "predicted_ms=%.3f pc_bound_ms=%.3f "
                    "cpu_service_mspt=%.6f gpu_service_mspt=%.6f "
                    "phone_service_mspt=%.6f phone_link_mspt=%.6f "
                    "local_link_mspt=%.6f "
                    "A=%.6f B=%.6f D=%.6f TP2G=%.6f TC2P=%.6f "
                    "e1=%.4f e2=%.4f e3=%.4f E=%.4f\n",
                    i + 1,
                    llama_region_ring_layout_string(regions).c_str(),
                    c.c, c.g, c.p, baseline_chunk,
                    c.wall_ms, c.pc_compute_bound_ms,
                    c.service_ms_per_token[0],
                    c.service_ms_per_token[1],
                    c.service_ms_per_token[2],
                    c.phone_link_ms_per_token,
                    c.pc_local_link_ms_per_token,
                    c.ring_stage_ms_per_token[0],
                    c.ring_stage_ms_per_token[1],
                    c.ring_stage_ms_per_token[2],
                    c.ring_p2c_ms_per_token,
                    c.ring_c2p_ms_per_token,
                    c.ring_error[0], c.ring_error[1], c.ring_error[2],
                    c.ring_error_max);
            }

            const auto & best = free_result.selected;
            std::vector<llama_region_ring_region> best_regions;
            if (!llama_ring_planner::make_regions(
                    best, model.layers, best_regions) ||
                    best_regions.size() != 9 ||
                    !llama_region_ring_apply_topology_compatible(
                        best_regions, model.layers) ||
                    best_regions.back().device !=
                        llama_region_ring_device::PHONE) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_APPLY] mode=APPLY_CGP applied=0 "
                    "reason=SELECTED_TOPOLOGY_INVALID "
                    "status=KEEP_BASELINE\n");
                return false;
            }

            const double baseline_ms = free_result.baseline.wall_ms;
            const double improvement_pct =
                100.0 * (baseline_ms - best.wall_ms) / baseline_ms;
            double min_gain_pct = 2.0;
            if (const char * raw = std::getenv(
                    "LLAMA_HYBRID_REGION_RING_PLAN_MIN_GAIN_PCT")) {
                char * end = nullptr;
                const double parsed = std::strtod(raw, &end);
                if (end != raw && *end == '\0' &&
                        std::isfinite(parsed) && parsed >= 0.0 &&
                        parsed <= 50.0) {
                    min_gain_pct = parsed;
                }
            }

            const std::string baseline_text =
                llama_region_ring_layout_string(baseline_regions);
            const std::string best_text =
                llama_region_ring_layout_string(best_regions);
            LLAMA_LOG_INFO(
                "[REGION_RING_PLAN_SELECTED] mode=APPLY_CGP "
                "source=AUTO_FREE_CGP layout=%s "
                "baseline_layout=%s C=%d G=%d P=%d "
                "tokens=%d chunk=%d predicted_ms=%.3f "
                "baseline_predicted_ms=%.3f gain_pct=%.3f "
                "required_gain_pct=%.3f pc_bound_ms=%.3f "
                "cpu_service_mspt=%.6f gpu_service_mspt=%.6f "
                "phone_service_mspt=%.6f phone_link_mspt=%.6f "
                "A=%.6f B=%.6f D=%.6f TP2G=%.6f TC2P=%.6f "
                "e1=%.4f e2=%.4f e3=%.4f E=%.4f status=SUPPORTED\n",
                best_text.c_str(), baseline_text.c_str(),
                best.c, best.g, best.p, tokens, baseline_chunk,
                best.wall_ms, baseline_ms, improvement_pct,
                min_gain_pct, best.pc_compute_bound_ms,
                best.service_ms_per_token[0],
                best.service_ms_per_token[1],
                best.service_ms_per_token[2],
                best.phone_link_ms_per_token,
                best.ring_stage_ms_per_token[0],
                best.ring_stage_ms_per_token[1],
                best.ring_stage_ms_per_token[2],
                best.ring_p2c_ms_per_token,
                best.ring_c2p_ms_per_token,
                best.ring_error[0], best.ring_error[1],
                best.ring_error[2], best.ring_error_max);
            if (best_text == baseline_text ||
                    improvement_pct < min_gain_pct) {
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_APPLY] mode=APPLY_CGP applied=0 "
                    "reason=%s gain_pct=%.3f status=KEEP_BASELINE\n",
                    best_text == baseline_text ?
                        "BASELINE_ALREADY_BEST" :
                        "GAIN_BELOW_THRESHOLD",
                    improvement_pct);
                return false;
            }

            *selected_layout = best_text;
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_CGP "
                "phase=PRE_MODEL_LOAD selected=1 source=AUTO_FREE_CGP "
                "layout=%s C=%d G=%d P=%d chunk=%d "
                "status=AWAIT_MODEL_PLACEMENT\n",
                selected_layout->c_str(),
                best.c, best.g, best.p, baseline_chunk);
            return true;
        }

        const auto layer_bytes = [&profile](int il) -> size_t {
            return profile.layer_weight_bytes.size() ==
                   (size_t) profile.n_layer ?
                profile.layer_weight_bytes[(size_t) il] :
                profile.total_weight_bytes_per_layer;
        };
        const auto memory_footprint = [&](const std::vector<
                llama_region_ring_region> & regions) {
            std::array<long double, 3> weights {};
            for (const auto & r : regions) {
                for (int il = r.layer_begin; il < r.layer_end; ++il) {
                    weights[(size_t) r.device] +=
                        (long double) layer_bytes(il);
                }
            }
            return weights;
        };
        const auto baseline_weights = memory_footprint(baseline_regions);
        model.region_memory_feasible = [&, baseline_weights](
                const std::vector<llama_region_ring_region> & regions) {
            const auto w = memory_footprint(regions);
            // Weight residency may be less efficient after repartition.
            // Never apply a plan increasing either PC CPU or CUDA weight
            // footprint above the already proven layout.
            constexpr long double tolerance = 1.0L;
            return w[0] <= baseline_weights[0] + tolerance &&
                   w[1] <= baseline_weights[1] + tolerance &&
                   w[2] <= baseline_weights[2] + tolerance;
        };
        // For deterministic A/B integration testing, accept an explicit
        // Plan only through the SAME strict safe-layout and memory guards as
        // the automatic search. No model or context state is mutated here.
        // This overrides ranking, not layer ownership or graph legality.
        if (const char * requested =
                std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_LAYOUT")) {
            if (*requested != '\0') {
                std::vector<llama_region_ring_region> manual;
                try {
                    manual = llama_region_ring_parse(requested,model.layers);
                } catch (const std::exception &e) {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_PLAN_REJECT] mode=APPLY_SAFE "
                        "source=MANUAL reason=INVALID_LAYOUT detail=%s "
                        "status=KEEP_BASELINE\n",e.what());
                    return false;
                }
                if (!llama_region_ring_apply_safe_compatible(
                        baseline_regions,manual) ||
                    !llama_region_ring_apply_safe_phone_shape(manual)) {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_PLAN_REJECT] mode=APPLY_SAFE "
                        "source=MANUAL reason=UNSUPPORTED_OWNERSHIP "
                        "layout=%s status=KEEP_BASELINE\n",
                        requested);
                    return false;
                }
                if (model.region_memory_feasible &&
                        !model.region_memory_feasible(manual)) {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_PLAN_REJECT] mode=APPLY_SAFE "
                        "source=MANUAL reason=MEMORY_BUDGET "
                        "layout=%s status=KEEP_BASELINE\n",
                        requested);
                    return false;
                }
                llama_ring_planner::candidate manual_estimate;
                manual_estimate.xc = baseline_chunk;
                manual_estimate.xg = baseline_chunk;
                manual_estimate.xp = baseline_chunk;
                std::string simulate_reason;
                if (!llama_ring_planner::simulate(
                        model,manual,manual_estimate,&simulate_reason)) {
                    LLAMA_LOG_ERROR(
                        "[REGION_RING_PLAN_REJECT] mode=APPLY_SAFE "
                        "source=MANUAL reason=PROFILE_OR_DAG_%s "
                        "status=KEEP_BASELINE\n",
                        simulate_reason.c_str());
                    return false;
                }
                *selected_layout =
                    llama_region_ring_layout_string(manual);
                LLAMA_LOG_INFO(
                    "[REGION_RING_PLAN_SELECTED] mode=APPLY_SAFE "
                    "source=MANUAL layout=%s tokens=%d chunk=%d "
                    "predicted_ms=%.3f "
                    "status=SUPPORTED_OVERRIDE\n",
                    selected_layout->c_str(),tokens,baseline_chunk,
                    manual_estimate.wall_ms);
                LLAMA_LOG_ERROR(
                    "[REGION_RING_PLAN_APPLY] mode=APPLY_SAFE "
                    "phase=PRE_MODEL_LOAD selected=1 source=MANUAL "
                    "layout=%s chunk=%d "
                    "status=AWAIT_MODEL_PLACEMENT\n",
                    selected_layout->c_str(),baseline_chunk);
                return true;
            }
        }

        const auto supported =
            llama_ring_planner::search_supported_fixed_phone(
                model, baseline_regions, baseline_chunk);
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_SUPPORTED_SEARCH] "
            "enumerated=%zu simulated=%zu reject_memory=%zu "
            "reject_profile=%zu baseline_ms=%.3f valid=%d "
            "phone_layout=FIXED_11_27_43 chunk=%d activation_buffer=FULL_BATCH_PER_EDGE slot_limit=NONE legacy_slot_pool=%d\n",
            supported.enumerated,supported.simulated,
            supported.rejected_memory,supported.rejected_profile,
            supported.baseline_valid ?
                supported.baseline.estimate.wall_ms : -1.0,
            supported.valid ? 1 : 0,baseline_chunk,model.slot_pool);
        if (!supported.valid || !supported.baseline_valid ||
                !(supported.baseline.estimate.wall_ms > 0.0)) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_SAFE applied=0 "
                "reason=NO_SCOREABLE_SUPPORTED_LAYOUT "
                "status=KEEP_BASELINE\n");
            return false;
        }
        for (size_t i = 0; i < supported.top.size(); ++i) {
            const auto & c = supported.top[i];
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_SUPPORTED_CANDIDATE] rank=%zu "
                "layout=%s chunk=%d predicted_ms=%.3f "
                "pc_gate_busy_ms=%.3f gpu_shift=%d\n",
                i+1,llama_region_ring_layout_string(c.regions).c_str(),
                baseline_chunk,c.estimate.wall_ms,
                c.estimate.pc_gate_busy_ms,c.gpu_shift);
        }
        const auto & best = supported.selected;
        const double baseline_ms =
            supported.baseline.estimate.wall_ms;
        const double improvement_pct =
            100.0 * (baseline_ms - best.estimate.wall_ms) / baseline_ms;
        double min_gain_pct = 2.0;
        if (const char * raw =
                std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_MIN_GAIN_PCT")) {
            char * end = nullptr;
            const double parsed = std::strtod(raw,&end);
            if (end != raw && *end == '\0' &&
                    std::isfinite(parsed) && parsed >= 0.0 &&
                    parsed <= 50.0) {
                min_gain_pct = parsed;
            }
        }
        const std::string baseline_text =
            llama_region_ring_layout_string(baseline_regions);
        const std::string best_text =
            llama_region_ring_layout_string(best.regions);
        LLAMA_LOG_INFO(
            "[REGION_RING_PLAN_SELECTED] mode=APPLY_SAFE "
            "source=AUTO_FIXED_PHONE "
            "layout=%s baseline_layout=%s "
            "tokens=%d chunk=%d predicted_ms=%.3f "
            "baseline_predicted_ms=%.3f gain_pct=%.3f "
            "required_gain_pct=%.3f status=SUPPORTED\n",
            best_text.c_str(),baseline_text.c_str(),tokens,
            baseline_chunk,best.estimate.wall_ms,baseline_ms,
            improvement_pct,min_gain_pct);
        if (best_text == baseline_text ||
                improvement_pct < min_gain_pct) {
            LLAMA_LOG_ERROR(
                "[REGION_RING_PLAN_APPLY] mode=APPLY_SAFE applied=0 "
                "reason=%s gain_pct=%.3f status=KEEP_BASELINE\n",
                best_text == baseline_text ?
                    "BASELINE_ALREADY_BEST" : "GAIN_BELOW_THRESHOLD",
                improvement_pct);
            return false;
        }
        *selected_layout = best_text;
        LLAMA_LOG_ERROR(
            "[REGION_RING_PLAN_APPLY] mode=APPLY_SAFE "
            "phase=PRE_MODEL_LOAD selected=1 source=AUTO_FIXED_PHONE "
            "layout=%s chunk=%d "
            "status=AWAIT_MODEL_PLACEMENT\n",
            selected_layout->c_str(),baseline_chunk);
        return true;
    }

    int wide_max_simulations = 256;
    int wide_min_simulations = 32;
    double wide_e_margin = 0.08;
    if (const char * raw =
            std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_MAX_SIMULATIONS")) {
        char * end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        if (end != raw && *end == '\0' && parsed >= 16 && parsed <= 2048) {
            wide_max_simulations = (int) parsed;
        }
    }
    if (const char * raw =
            std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_MIN_SIMULATIONS")) {
        char * end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        if (end != raw && *end == '\0' && parsed >= 0 &&
            parsed <= wide_max_simulations) {
            wide_min_simulations = (int) parsed;
        }
    }
    if (const char * raw =
            std::getenv("LLAMA_HYBRID_REGION_RING_PLAN_E_MARGIN")) {
        char * end = nullptr;
        const double parsed = std::strtod(raw, &end);
        if (end != raw && *end == '\0' && std::isfinite(parsed) &&
            parsed >= 0.0 && parsed <= 0.50) {
            wide_e_margin = parsed;
        }
    }

    const auto result = llama_ring_planner::search(
        model, wide_max_simulations, wide_e_margin,
        wide_min_simulations);
    // Measure the same reference on the SAME interpolation model, rather
    // than comparing two predictions from different profile parameters.
    auto baseline_regions = llama_region_ring_from_env(profile.n_layer);
    llama_ring_planner::candidate baseline;
    baseline.xc = baseline.xg = baseline.xp = baseline_chunk;
    const bool base_ok =
        llama_ring_planner::estimate_region_ring_balance(
            model, baseline_regions, baseline) &&
        llama_ring_planner::simulate(model, baseline_regions, baseline);
    LLAMA_LOG_ERROR(
        "[REGION_RING_PLAN_BASELINE] tokens=%d chunk=%d "
        "predicted_ms=%.3f pc_bound_ms=%.3f "
        "cpu_busy_ms=%.3f gpu_busy_ms=%.3f "
        "phone_busy_ms=%.3f status=%s\n",
        tokens, baseline_chunk,
        base_ok ? baseline.wall_ms : -1.0,
        base_ok ? baseline.pc_compute_bound_ms : -1.0,
        base_ok ? baseline.busy_ms[0] : -1.0,
        base_ok ? baseline.busy_ms[1] : -1.0,
        base_ok ? baseline.busy_ms[2] : -1.0,
        base_ok ? "OK" : "NO_PROFILE");

    LLAMA_LOG_INFO(
        "[REGION_RING_PLAN_SEARCH] mode=WIDE_PREVIEW "
        "enumerated=%zu profiled=%zu shortlisted=%zu simulated=%zu "
        "reject_memory=%zu reject_profile=%zu reject_dag=%zu "
        "E_min=%.4f E_limit=%.4f E_margin=%.4f "
        "max_sim=%d min_sim=%d cycles=2..4 "
        "C=OPEN G=OPEN P=2..8 "
        "XC=16,32,64,128 XG=16,32,64,128 XP=16,32,64,128 "
        "tail_max=%d baseline_profile=%s\n",
        result.enumerated, result.profiled, result.shortlisted,
        result.simulated, result.rejected_memory,
        result.rejected_profile, result.rejected_deadlock,
        result.coarse_e_min, result.coarse_e_limit, wide_e_margin,
        wide_max_simulations, wide_min_simulations,
        model.max_tail, base_ok ? "OK" : "MISSING");

    if (!result.valid) {
        LLAMA_LOG_ERROR("[REGION_RING_PLAN_REJECT] reason=NO_VALID_CANDIDATE "
                        "action=KEEP_FIXED_RING\n");
        return false;
    }

    for (size_t i = 0; i < result.top.size(); ++i) {
        const auto & c = result.top[i];
        LLAMA_LOG_DEBUG(
            "[REGION_RING_PLAN_CANDIDATE] rank=%zu cycles=%d "
            "C=%d G=%d P=%d tail_C=%d tail_G=%d "
            "XC=%d XG=%d XP=%d balance=%.4f wall_ms=%.3f "
            "cpu_busy=%.3f gpu_busy=%.3f phone_busy=%.3f "
            "pc_bound=%.3f cpu_mspt=%.6f gpu_mspt=%.6f "
            "phone_mspt=%.6f phone_link_mspt=%.6f "
            "weight_h2d_busy=%.3f "
            "A=%.6f B=%.6f D=%.6f TP2G=%.6f TC2P=%.6f "
            "e1=%.4f e2=%.4f e3=%.4f E=%.4f "
            "tasks=%d edges=%d peak_per_edge_slots=%d\n",
            i + 1, c.cycles, c.c, c.g, c.p, c.tail_c, c.tail_g,
            c.xc, c.xg, c.xp, c.balance, c.wall_ms,
            c.busy_ms[0], c.busy_ms[1], c.busy_ms[2],
            c.pc_compute_bound_ms,
            c.service_ms_per_token[0],
            c.service_ms_per_token[1],
            c.service_ms_per_token[2],
            c.phone_link_ms_per_token,
            c.weight_h2d_busy_ms,
            c.ring_stage_ms_per_token[0],
            c.ring_stage_ms_per_token[1],
            c.ring_stage_ms_per_token[2],
            c.ring_p2c_ms_per_token,
            c.ring_c2p_ms_per_token,
            c.ring_error[0], c.ring_error[1], c.ring_error[2],
            c.ring_error_max,
            c.tasks, c.edges, c.max_live_slots);
    }
    const auto & best = result.selected;
    LLAMA_LOG_INFO(
        "[REGION_RING_PLAN_SELECTED] mode=DRY_RUN cycles=%d "
        "C=%d G=%d P=%d tail_C=%d tail_G=%d "
        "XC=%d XG=%d XP=%d predicted_ms=%.3f "
        "baseline_predicted_ms=%.3f E=%.4f "
        "e1=%.4f e2=%.4f e3=%.4f pc_bound_ms=%.3f\n",
        best.cycles, best.c, best.g, best.p,
        best.tail_c, best.tail_g, best.xc, best.xg, best.xp,
        best.wall_ms, base_ok ? baseline.wall_ms : -1.0,
        best.ring_error_max,
        best.ring_error[0], best.ring_error[1], best.ring_error[2],
        best.pc_compute_bound_ms);
    LLAMA_LOG_ERROR(
        "[REGION_RING_PLAN_APPLY] mode=DRY_RUN applied=0 "
        "reason=WIDE_TOPOLOGY_AND_PER_DEVICE_CHUNKS_PREVIEW_ONLY "
        "runtime_layout=UNCHANGED runtime_chunk=%d status=SAFE\n",
        baseline_chunk);
    return true;
}


bool llama_hybrid_region_ring_planner_topology_preview(
        int tokens, int kv_start, int baseline_chunk) {
    return llama_hybrid_region_ring_planner_evaluate(
        tokens,kv_start,baseline_chunk,nullptr,true);
}

bool llama_hybrid_region_ring_planner_dry_run(
        int tokens, int kv_start, int baseline_chunk) {
    return llama_hybrid_region_ring_planner_evaluate(
        tokens, kv_start, baseline_chunk, nullptr);
}

bool llama_hybrid_region_ring_planner_apply_baseline(
        int tokens, int kv_start, int baseline_chunk,
        std::string & selected_layout) {
    return llama_hybrid_region_ring_planner_evaluate(
        tokens, kv_start, baseline_chunk, &selected_layout, false, true);
}

bool llama_hybrid_region_ring_planner_apply_safe(
        int tokens, int kv_start, int baseline_chunk,
        std::string & selected_layout) {
    return llama_hybrid_region_ring_planner_evaluate(
        tokens, kv_start, baseline_chunk, &selected_layout);
}

bool llama_hybrid_region_ring_planner_apply_cgp(
        int tokens, int kv_start, int baseline_chunk,
        std::string & selected_layout) {
    return llama_hybrid_region_ring_planner_evaluate(
        tokens, kv_start, baseline_chunk, &selected_layout,
        false, false, true);
}

bool llama_hybrid_region_ring_planner_apply_wide(
        int tokens, int kv_start, int baseline_chunk,
        std::string & selected_layout,
        int & selected_xc, int & selected_xg, int & selected_xp) {
    return llama_hybrid_region_ring_planner_evaluate(
        tokens, kv_start, baseline_chunk, &selected_layout,
        false, false, false, true,
        &selected_xc, &selected_xg, &selected_xp);
}

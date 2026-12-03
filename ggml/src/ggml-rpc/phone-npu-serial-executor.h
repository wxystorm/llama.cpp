#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-rpc.h"
#include "phone-qwen3-local-builder.h"
#include "phone-qwen3-local-parity.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <map>
#include <tuple>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Experimental, strictly serial *full-region* HTP execution. The RPC-visible
// backend remains OpenCL; only explicitly selected whole Phone Regions pass
// through this local mirror. In particular, neither individual operators nor
// activation channels are split across GPU and NPU.
//
// The first implementation prioritizes correctness: it keeps private HTP KV
// and weight buffers, copies each dynamic input from OpenCL at the boundary,
// and copies the complete l_out back to OpenCL for the unchanged P2C sender.
// It never silently computes a selected NPU Region on OpenCL.
//
// NOTE: A backend's native quantized weight format is not necessarily the
// GGUF format. HTP quantized weights MUST be allocated in its repack buft.
namespace ggml_phone_npu_serial {

// Optional diagnostic-only spans on the same monotonic phone clock. No
 // lock ordering, scratch ownership, graph UID or execution policy changes.
inline bool graph_prep_trace_enabled() {
    const char * env = std::getenv("GGML_RPC_PHONE_GRAPH_PREP_TRACE");
    // In this diagnostic branch the established chunk-timeline flag also
    // enables graph tracing unless explicitly overridden (including =0).
    if (env == nullptr) {
        env = std::getenv("GGML_RPC_PHONE_CHUNK_TIMELINE");
    }
    return env != nullptr && std::strcmp(env, "1") == 0;
}

inline void graph_prep_trace_span(const char * lane, const char * phase,
        const char * backend, uint64_t run, uint32_t region,
        int64_t layer, int64_t chunk, int64_t begin, int64_t end,
        size_t bytes = 0) {
    std::fprintf(stderr,
        "[PHONE_GRAPH_PREP_TRACE] clock=PHONE_GGML_TIME_US"
        " lane=%s phase=%s backend=%s run=%" PRIu64 " region=%u"
        " layer=%" PRId64 " chunk=%" PRId64
        " begin_us=%" PRId64 " end_us=%" PRId64 " bytes=%zu\n",
        lane, phase, backend, run, region, layer, chunk, begin, end, bytes);
}

inline void graph_prep_trace_mark(const char * lane, const char * phase,
        const char * backend, uint64_t run, uint32_t region,
        int64_t layer, int64_t chunk, int64_t timestamp,
        size_t bytes = 0) {
    graph_prep_trace_span(lane, phase, backend, run, region, layer, chunk,
        timestamp, timestamp, bytes);
}

// Declare BEFORE the unique_lock collection so the last hold is timestamped
// just after the original guards are destroyed. CPU-build unlock/relock
// boundaries are recorded separately. Emit after releasing the guards.
struct graph_prep_lock_trace {
    struct record {
        const char * lock;
        int64_t wait_begin;
        int64_t acquired;
        int64_t released;
    };
    const bool enabled;
    const char * lane;
    uint64_t run;
    uint32_t region;
    int64_t layer;
    int64_t chunk;
    std::vector<record> records;

    graph_prep_lock_trace(const char * lane_, uint64_t run_, uint32_t region_,
            int64_t layer_, int64_t chunk_, bool active = true)
        : enabled(active && graph_prep_trace_enabled()), lane(lane_),
          run(run_), region(region_), layer(layer_), chunk(chunk_) {}

    void acquired(const char * lock, int64_t begin, int64_t end) {
        if (enabled) { records.push_back({lock, begin, end, 0}); }
    }
    void released_last(int64_t end) {
        if (enabled && !records.empty()) { records.back().released = end; }
    }
    void reacquired(int64_t begin, int64_t end) {
        if (enabled && !records.empty()) {
            const char * lock = records.back().lock;
            acquired(lock, begin, end);
        }
    }
    ~graph_prep_lock_trace() {
        if (!enabled || records.empty()) { return; }
        const int64_t end = ggml_time_us();
        for (const auto & rec : records) {
            graph_prep_trace_span(lane, "LOCK_WAIT", rec.lock,
                run, region, layer, chunk, rec.wait_begin, rec.acquired);
            graph_prep_trace_span(lane, "LOCK_HOLD", rec.lock,
                run, region, layer, chunk, rec.acquired,
                rec.released ? rec.released : end);
        }
    }
};

class full_region_executor {
public:
    explicit full_region_executor(ggml_backend_t backend) : backend_(backend) {
        if (backend_ == nullptr) {
            return;
        }
        const auto dev = ggml_backend_get_device(backend_);
        const auto reg = ggml_backend_dev_backend_reg(dev);
        if (reg != nullptr) {
            using extra_bufts_fn = ggml_backend_buffer_type_t * (*)(
                ggml_backend_dev_t);
            const auto extra = reinterpret_cast<extra_bufts_fn>(
                ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_dev_get_extra_bufts"));
            if (extra != nullptr) {
                ggml_backend_buffer_type_t * types = extra(dev);
                if (types != nullptr) {
                    repack_buft_ = types[0];
                }
            }
        }
    }

    ~full_region_executor() {
        // rpc_server destroys this executor before its private HTP backend.
        // Drop any backend opnodes that still reference registered Graphs.
        if (backend_ != nullptr) {
            const auto reg = ggml_backend_dev_backend_reg(
                ggml_backend_get_device(backend_));
            if (reg != nullptr) {
                using clear_fn = void (*)(ggml_backend_t);
                const auto clear = reinterpret_cast<clear_fn>(
                    ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_hexagon_clear_fixed_graph_cache"));
                if (clear != nullptr) { clear(backend_); }
            }
        }
    }

    struct weight_preload_stats {
        size_t new_weights = 0;
        size_t reused_weights = 0;
        size_t model_hits = 0;
        size_t new_bytes = 0;
        double sync_ms = 0.0;
        double copy_ms = 0.0;
    };

    // Opt-in timing for HTP preparation in run(). graph_mirror_ms excludes
    // persistent_bind_ms, so all phase durations can be summed.
    struct stage_profile_stats {
        double context_create_ms = 0.0;
        double graph_mirror_ms = 0.0;
        double persistent_bind_ms = 0.0;
        double weight_bind_ms = 0.0;
        double kv_bind_ms = 0.0;
        double temporary_alloc_ms = 0.0;
        double input_copy_ms = 0.0;
        double op_check_ms = 0.0;
        double other_ms = 0.0;
        size_t graph_nodes = 0;
        size_t input_tensors = 0;
        size_t kv_new = 0;
        size_t kv_reused = 0;
    };

    struct model_load_stats {
        size_t new_weights = 0;
        size_t new_bytes = 0;
        double file_read_ms = 0.0;
        double htp_repack_ms = 0.0;
    };

    // Called once after the Phone's optional local GGUF loader has parsed
    // model metadata, *before* any RPC client connects. This is the exact
    // model-load stage: all selected immutable weight tensors live in HTP0
    // for the server lifetime, independently of per-Prompt Graph UIDs.
    //
    // No source OpenCL buffer or Graph is needed. A missing/incompatible
    // local GGUF tensor fails only this bootstrap layer; the existing
    // on-demand/async preload remains the cache-miss fallback.
    bool load_model_layer(const ggml_rpc_local_tensor_source & local,
                          uint32_t layer,
                          std::string & reason,
                          model_load_stats & stats) {
        reason.clear();
        stats = {};
        if (backend_ == nullptr || local.get_info == nullptr ||
                local.read == nullptr) {
            reason = "HTP_MODEL_LOAD_NO_LOCAL_GGUF";
            return false;
        }

        // Shared mandatory Qwen3 / Llama dense weights. Llama/Mistral omits
        // per-head Q/K norm; Qwen3 requires both. Inspect the local GGUF
        // before early preload, as the PC-owned Plan arrives later.
        std::vector<const char *> suffixes = {
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight", "ffn_norm.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
        };
        const auto contains = [&](const char * suffix) {
            char name[GGML_MAX_NAME] = {};
            if (std::snprintf(name, sizeof(name), "blk.%u.%s", layer, suffix) <= 0) {
                return false;
            }
            ggml_rpc_local_tensor_info info {};
            return local.get_info(local.user_data, name, &info);
        };
        const bool q_norm = contains("attn_q_norm.weight");
        const bool k_norm = contains("attn_k_norm.weight");
        if (q_norm != k_norm) {
            reason = "HTP_MODEL_LOAD_INCOMPLETE_QK_NORM";
            return false;
        }
        if (q_norm) {
            suffixes.push_back("attn_q_norm.weight");
            suffixes.push_back("attn_k_norm.weight");
        }
        // Llama dense optional affine biases participate in the actual
        // graph. Never silently drop a present GGUF bias tensor.
        for (const char * suffix : {
                "attn_q.bias", "attn_k.bias", "attn_v.bias",
                "attn_output.bias", "ffn_gate.bias", "ffn_up.bias",
                "ffn_down.bias" }) {
            if (contains(suffix)) { suffixes.push_back(suffix); }
        }
        // Per-layer custom frequency tensors and unsupported experts need
        // an explicit builder; failing early is safer than wrong outputs.
        for (const char * suffix : {
                "attn_rope_freqs.weight", "rope_freqs.weight",
                "rope_long.weight", "rope_short.weight",
                "ffn_gate_inp.weight", "ffn_gate_exps.weight" }) {
            if (contains(suffix)) {
                reason = std::string("HTP_MODEL_LOAD_UNSUPPORTED_EXTRA:") + suffix;
                return false;
            }
        }
        std::unordered_map<
            std::string, std::unique_ptr<persistent_tensor>> pending;
        for (const char * suffix : suffixes) {
            char name[GGML_MAX_NAME] = {};
            const int written = std::snprintf(
                name, sizeof(name), "blk.%u.%s", layer, suffix);
            if (written <= 0 ||
                    static_cast<size_t>(written) >= sizeof(name)) {
                reason = "HTP_MODEL_LOAD_NAME_TOO_LONG";
                return false;
            }

            ggml_rpc_local_tensor_info info {};
            if (!local.get_info(local.user_data, name, &info)) {
                reason = std::string("HTP_MODEL_LOAD_TENSOR_NOT_FOUND:") +
                    name;
                return false;
            }
            if (info.type >= GGML_TYPE_COUNT ||
                    info.n_dims < 1 || info.n_dims > GGML_MAX_DIMS ||
                    info.nbytes == 0 || info.nbytes > SIZE_MAX) {
                reason = std::string("HTP_MODEL_LOAD_INVALID_INFO:") +
                    name;
                return false;
            }

            int64_t shape[GGML_MAX_DIMS] = {1, 1, 1, 1};
            for (uint32_t d = 0; d < info.n_dims; ++d) {
                if (info.ne[d] == 0 ||
                        info.ne[d] >
                            static_cast<uint64_t>(INT64_MAX)) {
                    reason = std::string("HTP_MODEL_LOAD_BAD_SHAPE:") +
                        name;
                    return false;
                }
                shape[d] = static_cast<int64_t>(info.ne[d]);
            }
            auto entry = std::make_unique<persistent_tensor>();
            ggml_init_params params = {
                ggml_tensor_overhead() * 4, nullptr, true
            };
            entry->ctx.reset(ggml_init(params));
            if (!entry->ctx) {
                reason = "HTP_MODEL_LOAD_CONTEXT_ALLOC";
                return false;
            }
            entry->tensor = ggml_new_tensor(
                entry->ctx.get(),
                static_cast<ggml_type>(info.type),
                GGML_MAX_DIMS, shape);
            if (!entry->tensor ||
                    ggml_nbytes(entry->tensor) !=
                        static_cast<size_t>(info.nbytes)) {
                reason = std::string("HTP_MODEL_LOAD_LAYOUT_MISMATCH:") +
                    name;
                return false;
            }
            ggml_set_name(entry->tensor, name);
            const std::string key = model_weight_key(entry->tensor);
            if (model_weights_.find(key) != model_weights_.end()) {
                continue;
            }

            const auto dev = ggml_backend_get_device(backend_);
            ggml_backend_buffer_type_t buft =
                ggml_backend_dev_buffer_type(dev);
            if (ggml_is_quantized(entry->tensor->type)) {
                if (repack_buft_ == nullptr) {
                    reason = "HTP_MODEL_LOAD_REPACK_UNAVAILABLE";
                    return false;
                }
                buft = repack_buft_;
            }
            entry->buffer.reset(
                ggml_backend_alloc_ctx_tensors_from_buft(
                    entry->ctx.get(), buft));
            if (!entry->buffer) {
                reason = std::string("HTP_MODEL_LOAD_BUFFER_ALLOC:") +
                    name;
                return false;
            }
            ggml_backend_buffer_set_usage(
                entry->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            // HTP repack works on a complete GGUF-layout quantized tensor.
            // Hold just one weight's raw bytes at a time to bound startup
            // RAM. The local loader callback already protects GGUF reads.
            std::vector<uint8_t> raw;
            try {
                raw.resize(static_cast<size_t>(info.nbytes));
            } catch (const std::bad_alloc &) {
                reason = "HTP_MODEL_LOAD_HOST_OOM";
                return false;
            }
            const int64_t read_begin = ggml_time_us();
            if (!local.read(local.user_data, name, 0,
                            raw.data(), raw.size())) {
                reason = std::string("HTP_MODEL_LOAD_READ_FAILED:") +
                    name;
                return false;
            }
            stats.file_read_ms += (ggml_time_us() - read_begin) / 1000.0;

            const int64_t repack_begin = ggml_time_us();
            ggml_backend_tensor_set(
                entry->tensor, raw.data(), 0, raw.size());
            stats.htp_repack_ms +=
                (ggml_time_us() - repack_begin) / 1000.0;
            entry->original = nullptr;
            entry->kv = false;
            pending.emplace(key, std::move(entry));
            ++stats.new_weights;
            stats.new_bytes += raw.size();
        }

        // Atomic layer publication: no partial cache hit if one tensor
        // could not be loaded.
        for (auto & item : pending) {
            model_weights_.emplace(
                item.first, std::move(item.second));
        }
        return true;
    }

    size_t model_resident_weights() const {
        return model_weights_.size();
    }

    // A different Prompt may select different NPU layer ranges. After the
    // previous RUN has fully drained, discard old fixed graphs/KV before
    // releasing HTP-repacked weights so 40 independently planned Prompts
    // cannot accumulate the union of all selected layers in Phone RAM.
    // Caller holds the HTP session lock and verifies no RUN is active.
    void reset_model_residency() {
        reset_kv();
        persistent_.clear();
        model_weights_.clear();
    }

    struct local_graph_shadow_stats {
        uint32_t chunks = 0;
        size_t total_nodes = 0;
        size_t kv_writes = 0;
        size_t flash_nodes = 0;
        size_t rope_nodes = 0;
    };

    // Phase 2: build every Qwen3 Chunk graph from Phone-local immutable
    // weights, without reading or mirroring the PC's RPC graph. No backend
    // memory is allocated and nothing is compiled/executed in this check.
    // A later cutover will bind fixed activation buffers and shared KV to
    // these same graph shapes before precompiling on HTP.
    bool validate_owned_local_graphs(
            const ggml_phone_owned::region_plan & plan,
            std::string & reason,
            local_graph_shadow_stats & stats) const {
        stats = {};
        const char * why = "NONE";
        if (!ggml_phone_owned::validate(plan, why)) {
            reason = why;
            return false;
        }
        ggml_phone_qwen3::layer_weights weights {};
        const auto find_weight = [&](const char * suffix) -> ggml_tensor * {
            char name[GGML_MAX_NAME] = {};
            std::snprintf(name, sizeof(name), "blk.%u.%s", plan.layer, suffix);
            ggml_tensor * selected = nullptr;
            for (const auto & entry : model_weights_) {
                ggml_tensor * tensor = entry.second->tensor;
                if (tensor == nullptr ||
                        std::strcmp(tensor->name, name) != 0) {
                    continue;
                }
                if (selected != nullptr) { return nullptr; }
                selected = tensor;
            }
            return selected;
        };
        weights.attn_norm = find_weight("attn_norm.weight");
        weights.wq = find_weight("attn_q.weight");
        weights.wk = find_weight("attn_k.weight");
        weights.wv = find_weight("attn_v.weight");
        weights.wo = find_weight("attn_output.weight");
        weights.ffn_norm = find_weight("ffn_norm.weight");
        weights.ffn_gate = find_weight("ffn_gate.weight");
        weights.ffn_up = find_weight("ffn_up.weight");
        weights.ffn_down = find_weight("ffn_down.weight");
        weights.q_norm = find_weight("attn_q_norm.weight");
        weights.k_norm = find_weight("attn_k_norm.weight");
        weights.wq_b = find_weight("attn_q.bias");
        weights.wk_b = find_weight("attn_k.bias");
        weights.wv_b = find_weight("attn_v.bias");
        weights.wo_b = find_weight("attn_output.bias");
        weights.ffn_gate_b = find_weight("ffn_gate.bias");
        weights.ffn_up_b = find_weight("ffn_up.bias");
        weights.ffn_down_b = find_weight("ffn_down.bias");
        if (!ggml_phone_qwen3::validate_weights(plan, weights, why)) {
            reason = std::string("PHONE_LOCAL_MODEL_") + why;
            return false;
        }
        const size_t meta_bytes = ggml_tensor_overhead() * 1024 +
            ggml_graph_overhead_custom(512, false) + 4096;
        for (uint32_t chunk = 0;
                chunk < ggml_phone_owned::chunk_count(plan); ++chunk) {
            ggml_init_params params = {meta_bytes, nullptr, true};
            ggml_context_ptr ctx { ggml_init(params) };
            if (!ctx) {
                reason = "PHONE_LOCAL_CONTEXT_ALLOC";
                return false;
            }
            ggml_phone_qwen3::graph_result built {};
            if (!ggml_phone_qwen3::build_graph(
                    ctx.get(), plan, chunk, weights, built, why)) {
                reason = std::string("PHONE_LOCAL_BUILD:") + why;
                return false;
            }
            ggml_phone_qwen3::side_inputs input {};
            if (!ggml_phone_qwen3::make_side_inputs(
                    plan, chunk, input, why)) {
                reason = std::string("PHONE_LOCAL_SIDE_INPUTS:") + why;
                return false;
            }
            size_t set_rows = 0;
            size_t flash = 0;
            size_t rope = 0;
            size_t glu = 0;
            for (int i = 0; i < ggml_graph_n_nodes(built.graph); ++i) {
                const auto * op = ggml_graph_node(built.graph, i);
                set_rows += op->op == GGML_OP_SET_ROWS ? 1 : 0;
                flash += op->op == GGML_OP_FLASH_ATTN_EXT ? 1 : 0;
                rope += op->op == GGML_OP_ROPE ? 1 : 0;
                glu += op->op == GGML_OP_GLU ? 1 : 0;
            }
            if (set_rows != 2 || flash != 1 || rope != 2 || glu != 1 ||
                    input.positions.size() != built.tokens ||
                    input.k_indices.size() != built.tokens ||
                    input.v_indices.size() != built.tokens ||
                    input.causal_mask_f16.size() !=
                        uint64_t(plan.n_kv) * built.tokens) {
                reason = "PHONE_LOCAL_OPERATOR_OR_MASK_PARITY";
                return false;
            }
            ++stats.chunks;
            stats.total_nodes += ggml_graph_n_nodes(built.graph);
            stats.kv_writes += set_rows;
            stats.flash_nodes += flash;
            stats.rope_nodes += rope;
        }
        reason.clear();
        return true;
    }

    struct local_htp_prepare_stats {
        uint32_t chunks = 0;
        size_t graph_nodes = 0;
        size_t kv_bytes = 0;
        // Actual new HTP Graph allocation for this Region.
        size_t graph_storage_bytes = 0;
        // What per-Chunk allocations would have required without reuse.
        size_t graph_logical_storage_bytes = 0;
        size_t scratch_live_bytes = 0;
        size_t session_scratch_live_bytes = 0;
        size_t session_scratch_peak_bytes = 0;
        uint32_t scratch_slots = 0;
        double precompile_ms = 0.0;
        double cpu_build_ms = 0.0;
        double cpu_relock_wait_ms = 0.0;
        double buffer_alloc_ms = 0.0;
        double input_setup_ms = 0.0;
    };

    // Opt-in precompile stage. The Phone allocates KV once per assigned Layer,
    // fixes every Chunk's input/side-input/output Tensor storage, then invokes
    // the same HTP fixed-graph precompiler used by PC-built Graphs. No PC
    // Graph is consulted. This prepares graphs only: input PUSH and P2C still
    // follow the legacy path until a later cutover.
    //
    // Caller holds the owning Session mutex for all HTP operations, and may
    // release it only while building private, unpublished CPU graph metadata.
    // A different RUN must not touch this Session; reset clears plans first.
    bool prepare_owned_htp_graphs(
            const ggml_phone_owned::region_plan & plan,
            std::string & reason,
            local_htp_prepare_stats & stats,
            std::unique_lock<std::mutex> * session_guard = nullptr,
            graph_prep_lock_trace * lock_trace = nullptr,
            int32_t only_chunk = -1) {
        stats = {};
        const uint32_t total_chunks = ggml_phone_owned::chunk_count(plan);
        if (only_chunk < -1 ||
                (only_chunk >= 0 &&
                 static_cast<uint32_t>(only_chunk) >= total_chunks)) {
            reason = "PHONE_OWNED_HTP_CHUNK_OUT_OF_RANGE";
            return false;
        }
        const bool chunk_on_demand = only_chunk >= 0;
        const bool trace = graph_prep_trace_enabled();
        const uint32_t trace_region =
            lock_trace ? lock_trace->region : plan.region;
        const char * trace_backend = ggml_backend_name(backend_);
        const int64_t prepare_begin_us = trace ? ggml_time_us() : 0;
        const auto trace_stage = [&](const char * phase, int64_t begin,
                int64_t chunk, size_t bytes = 0) {
            if (trace) {
                graph_prep_trace_span("PREP", phase, trace_backend,
                    plan.run_id, trace_region,
                    plan.layer, chunk, begin, ggml_time_us(), bytes);
            }
        };
        if (trace) {
            graph_prep_trace_mark("PREP",
                chunk_on_demand ? "CHUNK_PREP_BEGIN" : "REGION_PREP_BEGIN",
                trace_backend, plan.run_id, trace_region, plan.layer,
                chunk_on_demand ? only_chunk : -1, prepare_begin_us);
        }
        const char * why = "NONE";
        if (!ggml_phone_owned::validate(plan, why)) {
            reason = why;
            return false;
        }
        if (!fixed_graph_cache_supported()) {
            reason = "PHONE_OWNED_HTP_FIXED_CACHE_UNAVAILABLE";
            return false;
        }
        const auto key = std::make_pair(plan.run_id, plan.region);
        auto existing = owned_kv_.find(key);
        if (existing != owned_kv_.end()) {
            if (!ggml_phone_owned::equal(existing->second->plan, plan)) {
                reason = "PHONE_OWNED_HTP_PLAN_CONFLICT";
                return false;
            }
            if (chunk_on_demand) {
                if (owned_graphs_.count(std::make_tuple(
                        plan.run_id, plan.region,
                        static_cast<uint32_t>(only_chunk))) != 0) {
                    stats.chunks = 1;
                    if (trace) {
                        graph_prep_trace_mark("PREP", "GRAPH_READY",
                            trace_backend, plan.run_id, trace_region,
                            plan.layer, only_chunk, ggml_time_us());
                    }
                    return true;
                }
            } else {
                for (uint32_t chunk = 0; chunk < total_chunks; ++chunk) {
                    if (owned_graphs_.count(
                            std::make_tuple(plan.run_id, plan.region, chunk)) == 0) {
                        reason = "PHONE_OWNED_HTP_PARTIAL_REGISTRATION";
                        return false;
                    }
                }
                stats.chunks = total_chunks;
                if (trace) {
                    const int64_t ready_us = ggml_time_us();
                    for (uint32_t chunk = 0; chunk < total_chunks; ++chunk) {
                        graph_prep_trace_mark("PREP", "GRAPH_READY", trace_backend,
                            plan.run_id, trace_region, plan.layer, chunk, ready_us);
                    }
                    graph_prep_trace_mark("PREP", "REGION_PREP_REUSE", trace_backend,
                        plan.run_id, trace_region, plan.layer, -1, ready_us);
                }
                return true;
            }
        }

        ggml_phone_qwen3::layer_weights w {};
        const auto load = [&](const char * suffix) -> ggml_tensor * {
            char name[GGML_MAX_NAME] = {};
            std::snprintf(name, sizeof(name), "blk.%u.%s", plan.layer, suffix);
            for (const auto & entry : model_weights_) {
                ggml_tensor * t = entry.second->tensor;
                if (t && std::strcmp(t->name, name) == 0 &&
                        t->buffer && t->data) {
                    return t;
                }
            }
            return nullptr;
        };
        w.attn_norm = load("attn_norm.weight");
        w.wq = load("attn_q.weight");
        w.wk = load("attn_k.weight");
        w.wv = load("attn_v.weight");
        w.wo = load("attn_output.weight");
        w.ffn_norm = load("ffn_norm.weight");
        w.ffn_gate = load("ffn_gate.weight");
        w.ffn_up = load("ffn_up.weight");
        w.ffn_down = load("ffn_down.weight");
        w.q_norm = load("attn_q_norm.weight");
        w.k_norm = load("attn_k_norm.weight");
        w.wq_b = load("attn_q.bias");
        w.wk_b = load("attn_k.bias");
        w.wv_b = load("attn_v.bias");
        w.wo_b = load("attn_output.bias");
        w.ffn_gate_b = load("ffn_gate.bias");
        w.ffn_up_b = load("ffn_up.bias");
        w.ffn_down_b = load("ffn_down.bias");
        if (!ggml_phone_qwen3::validate_weights(plan, w, why)) {
            reason = std::string("PHONE_OWNED_HTP_WEIGHTS:") + why;
            return false;
        }

        std::unique_ptr<owned_layer_kv> new_kv;
        owned_layer_kv * kv = nullptr;
        if (existing != owned_kv_.end()) {
            kv = existing->second.get();
        } else {
            const int64_t kv_meta_begin = trace ? ggml_time_us() : 0;
            new_kv = std::make_unique<owned_layer_kv>();
            kv = new_kv.get();
            kv->plan = plan;
            const size_t kv_ctx_bytes = ggml_tensor_overhead() * 8 + 4096;
            ggml_init_params kv_params = {kv_ctx_bytes, nullptr, true};
            kv->ctx.reset(ggml_init(kv_params));
            if (!kv->ctx) {
                reason = "PHONE_OWNED_HTP_KV_CONTEXT";
                return false;
            }
            const int64_t width = int64_t(plan.n_heads_kv) * plan.head_dim;
            kv->k = ggml_new_tensor_2d(
                kv->ctx.get(), GGML_TYPE_F16, width, plan.kv_capacity);
            kv->v = ggml_new_tensor_2d(
                kv->ctx.get(), GGML_TYPE_F16, width, plan.kv_capacity);
            if (!kv->k || !kv->v) {
                reason = "PHONE_OWNED_HTP_KV_METADATA";
                return false;
            }
            char name[GGML_MAX_NAME] = {};
            std::snprintf(name, sizeof(name), "cache_k_l%u", plan.layer);
            ggml_set_name(kv->k, name);
            std::snprintf(name, sizeof(name), "cache_v_l%u", plan.layer);
            ggml_set_name(kv->v, name);
            trace_stage("KV_METADATA", kv_meta_begin, -1);
            const int64_t kv_alloc_begin = trace ? ggml_time_us() : 0;
            kv->buffer.reset(ggml_backend_alloc_ctx_tensors(
                kv->ctx.get(), backend_));
            trace_stage("KV_ALLOC_BIND", kv_alloc_begin, -1,
                kv->buffer ? ggml_backend_buffer_get_size(kv->buffer.get()) : 0);
            if (!kv->buffer) {
                reason = "PHONE_OWNED_HTP_KV_ALLOC";
                return false;
            }
            const int64_t kv_clear_begin = trace ? ggml_time_us() : 0;
            ggml_backend_buffer_clear(kv->buffer.get(), 0);
            stats.kv_bytes = ggml_backend_buffer_get_size(kv->buffer.get());
            trace_stage("KV_CLEAR", kv_clear_begin, -1, stats.kv_bytes);
        }

        const auto reg = ggml_backend_dev_backend_reg(
            ggml_backend_get_device(backend_));
        using compile_fn = bool (*)(ggml_backend_t, ggml_cgraph *);
        const auto compile = reg == nullptr ? nullptr :
            reinterpret_cast<compile_fn>(
                ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_hexagon_precompile_fixed_graph"));
        if (compile == nullptr) {
            reason = "PHONE_OWNED_HTP_COMPILE_PROC";
            return false;
        }
        // Each Region computes its Chunks serially on the owning HTP Session.
        // Reuse a single stable scratch slot for all its fixed-UID graphs.
        // The default remains private scratch per layer. The opt-in session
        // arena may alias temporary storage between layers only because
        // precompile writes and compute are serialized by the same session
        // mutex. Graph metadata, weights and KV remain distinct.
        //
        // Graphless enables reuse by default; set
        // GGML_RPC_PHONE_QWEN3_SHARED_SCRATCH=0 for an exact legacy A/B.
        const char * graphless_env =
            std::getenv("GGML_RPC_PHONE_QWEN3_LOCAL_GRAPHLESS");
        const char * reuse_env =
            std::getenv("GGML_RPC_PHONE_QWEN3_SHARED_SCRATCH");
        const bool reuse_scratch =
            graphless_env != nullptr &&
            std::strcmp(graphless_env, "1") == 0 &&
            !(reuse_env != nullptr && std::strcmp(reuse_env, "0") == 0);
        // Session scratch is opt-in and restricted to the graphless HTP-only
        // direct-host path: one compute worker, synchronous layer execution,
        // and an owned host output before releasing the session lock.
        const auto flag_is_one = [](const char * name) {
            const char * value = std::getenv(name);
            return value != nullptr && std::strcmp(value, "1") == 0;
        };
        const bool session_scratch_requested =
            flag_is_one("GGML_RPC_PHONE_NPU_SESSION_SCRATCH");
        if (session_scratch_requested &&
                (!reuse_scratch || (session_guard == nullptr && !chunk_on_demand) ||
                 !flag_is_one("GGML_RPC_PHONE_HTP_ONLY") ||
                 !flag_is_one("GGML_RPC_PHONE_QWEN3_LOCAL_ONLY") ||
                 !flag_is_one("GGML_RPC_PHONE_QWEN3_LOCAL_DIRECT_INPUT") ||
                 !flag_is_one("GGML_RPC_PHONE_QWEN3_LOCAL_DIRECT_P2C"))) {
            reason = "PHONE_SESSION_SCRATCH_REQUIRES_GRAPHLESS_HTP_ONLY_DIRECT";
            return false;
        }
        if (session_scratch_requested && owned_session_scratch_ &&
                owned_session_scratch_run_id_ != plan.run_id) {
            reason = "PHONE_SESSION_SCRATCH_RUN_MISMATCH";
            return false;
        }
        bool using_session_scratch = session_scratch_requested &&
            owned_session_scratch_ && kv->scratch_buffer &&
            kv->scratch_buffer.get() == owned_session_scratch_.get();
        const bool scratch_was_allocated = kv->scratch_buffer != nullptr;
        // A fixed Hexagon node cache retains tensor addresses. Never resize
        // an arena after its first graph has been compiled.
        constexpr size_t scratch_cap_bytes = size_t(256) * 1024 * 1024;
        const ggml_backend_buffer_type_t scratch_buft =
            ggml_backend_get_default_buffer_type(backend_);
        // Holding temporary Graphs through the entire loop ensures a
        // successful HTP compilation never sees prematurely released memory.
        std::vector<std::unique_ptr<owned_chunk_graph>> pending;
        const uint32_t first_chunk = chunk_on_demand ?
            static_cast<uint32_t>(only_chunk) : 0;
        const uint32_t end_chunk = chunk_on_demand ?
            first_chunk + 1 : total_chunks;
        pending.reserve(end_chunk - first_chunk);
        const size_t graph_ctx_bytes =
            ggml_tensor_overhead() * 1024 +
            ggml_graph_overhead_custom(512, false) + 4096;
        for (uint32_t chunk = first_chunk; chunk < end_chunk; ++chunk) {
            auto item = std::make_unique<owned_chunk_graph>();
            ggml_phone_qwen3::side_inputs side {};
            // The Graph, masks and indices are CPU-only objects. Construct
            // them ahead of the next Region while a different HTP session
            // (or this session's prepared Graph) is computing.
            const int64_t cpu_begin_us = ggml_time_us();
            if (session_guard != nullptr) {
                GGML_ASSERT(session_guard->owns_lock());
                session_guard->unlock();
                if (lock_trace && lock_trace->enabled) {
                    lock_trace->released_last(ggml_time_us());
                }
            }
            ggml_init_params params = {graph_ctx_bytes, nullptr, true};
            item->ctx.reset(ggml_init(params));
            const bool graph_built = item->ctx != nullptr &&
                ggml_phone_qwen3::build_graph(
                    item->ctx.get(), plan, chunk, w, item->built, why,
                    kv->k, kv->v);
            const bool side_ready = graph_built &&
                ggml_phone_qwen3::make_side_inputs(
                    plan, chunk, side, why);
            stats.cpu_build_ms +=
                (ggml_time_us() - cpu_begin_us) / 1000.0;
            trace_stage("CPU_BUILD_SIDE", cpu_begin_us, chunk);
            if (session_guard != nullptr) {
                const int64_t relock_begin_us = ggml_time_us();
                session_guard->lock();
                const int64_t relock_end_us = ggml_time_us();
                stats.cpu_relock_wait_ms +=
                    (relock_end_us - relock_begin_us) / 1000.0;
                if (lock_trace && lock_trace->enabled) {
                    lock_trace->reacquired(relock_begin_us, relock_end_us);
                }
            }
            if (!item->ctx) {
                reason = "PHONE_OWNED_HTP_GRAPH_CONTEXT";
                break;
            }
            if (!graph_built) {
                reason = std::string("PHONE_OWNED_HTP_BUILD:") + why;
                break;
            }
            if (!side_ready) {
                reason = std::string("PHONE_OWNED_HTP_INPUTS:") + why;
                break;
            }
            const int64_t alloc_begin_us = ggml_time_us();
            const size_t graph_required_bytes =
                ggml_backend_alloc_ctx_tensors_from_buft_size(
                    item->ctx.get(), scratch_buft);
            if (graph_required_bytes == 0 ||
                    graph_required_bytes > SIZE_MAX -
                        graph_required_bytes / 8 - 4096) {
                reason = "PHONE_OWNED_HTP_GRAPH_SIZE_INVALID";
                break;
            }
            trace_stage("SIZE_ESTIMATE", alloc_begin_us, chunk, graph_required_bytes);
            stats.graph_logical_storage_bytes += graph_required_bytes;
            if (reuse_scratch) {
                if (!kv->scratch_buffer) {
                    // Reserve 12.5% for alignment/layout differences; the
                    // first full Chunk is the worst-case graph in this Plan.
                    const size_t reserve_bytes =
                        graph_required_bytes + graph_required_bytes / 8 + 4096;
                    if (reserve_bytes > scratch_cap_bytes) {
                        reason = "PHONE_OWNED_HTP_SCRATCH_BUDGET_EXCEEDED";
                        break;
                    }
                    // Reuse the first stable arena of this HTP executor. A
                    // larger graph may use a private layer arena instead;
                    // never move or resize an arena referenced by fixed UIDs.
                    const bool can_share = session_scratch_requested &&
                        (!owned_session_scratch_ || reserve_bytes <=
                            ggml_backend_buffer_get_size(
                                owned_session_scratch_.get()));
                    if (can_share && owned_session_scratch_) {
                        const int64_t hit_begin = trace ? ggml_time_us() : 0;
                        kv->scratch_buffer = owned_session_scratch_;
                        trace_stage("ARENA_REUSE", hit_begin, chunk,
                            ggml_backend_buffer_get_size(kv->scratch_buffer.get()));
                        using_session_scratch = true;
                        GGML_LOG_INFO(
                            "[PHONE_SESSION_SCRATCH] event=HIT"
                            " run=%" PRIu64 " region=%u layer=%u"
                            " required_bytes=%zu capacity_bytes=%zu"
                            " new_bytes=0 status=PASS\n",
                            plan.run_id, plan.region, plan.layer,
                            reserve_bytes, ggml_backend_buffer_get_size(
                                kv->scratch_buffer.get()));
                    } else {
                        const int64_t arena_begin_us = ggml_time_us();
                        ggml_backend_buffer_ptr allocated(
                            ggml_backend_buft_alloc_buffer(
                                scratch_buft, reserve_bytes));
                        if (!allocated) {
                            reason = "PHONE_OWNED_HTP_SCRATCH_ALLOC";
                            break;
                        }
                        kv->scratch_buffer = std::move(allocated);
                        const size_t actual_bytes = ggml_backend_buffer_get_size(
                            kv->scratch_buffer.get());
                        trace_stage("ARENA_ALLOC_MAP", arena_begin_us, chunk, actual_bytes);
                        stats.graph_storage_bytes += actual_bytes;
                        if (can_share) {
                            owned_session_scratch_ = kv->scratch_buffer;
                            owned_session_scratch_run_id_ = plan.run_id;
                            using_session_scratch = true;
                            // Count the physical arena exactly once, including
                            // the case of a later failed graph registration.
                            owned_scratch_live_bytes_ += actual_bytes;
                            owned_scratch_peak_bytes_ = std::max(
                                owned_scratch_peak_bytes_, owned_scratch_live_bytes_);
                        }
                        if (session_scratch_requested) {
                            GGML_LOG_INFO(
                                "[PHONE_SESSION_SCRATCH] event=%s"
                                " run=%" PRIu64 " region=%u layer=%u"
                                " required_bytes=%zu capacity_bytes=%zu"
                                " new_bytes=%zu alloc_ms=%.3f status=PASS\n",
                                can_share ? "NEW" : "PRIVATE_FALLBACK",
                                plan.run_id, plan.region, plan.layer,
                                reserve_bytes, actual_bytes, actual_bytes,
                                (ggml_time_us() - arena_begin_us) / 1000.0);
                        }
                    }
                }
                if (graph_required_bytes >
                        ggml_backend_buffer_get_size(
                            kv->scratch_buffer.get())) {
                    reason = "PHONE_OWNED_HTP_SCRATCH_CAPACITY_CHANGED";
                    break;
                }
                // Replay ggml-alloc's original context allocation order,
                // restarting its offset for every Chunk. Each Chunk keeps
                // distinct metadata and a fixed UID, but shares one Region
                // scratch address. Its side inputs are rebound on compute.
                const int64_t bind_begin = trace ? ggml_time_us() : 0;
                ggml_tallocr scratch_alloc =
                    ggml_tallocr_new(kv->scratch_buffer.get());
                bool bound = true;
                for (ggml_tensor * t = ggml_get_first_tensor(item->ctx.get());
                        t != nullptr;
                        t = ggml_get_next_tensor(item->ctx.get(), t)) {
                    ggml_status status = GGML_STATUS_SUCCESS;
                    if (t->data == nullptr) {
                        if (t->view_src == nullptr) {
                            status = ggml_tallocr_alloc(&scratch_alloc, t);
                        } else if (t->buffer == nullptr) {
                            status = ggml_backend_view_init(t);
                        }
                    } else if (t->view_src != nullptr &&
                               t->buffer == nullptr) {
                        status = ggml_backend_view_init(t);
                    }
                    if (status != GGML_STATUS_SUCCESS) {
                        bound = false;
                        break;
                    }
                }
                trace_stage("TENSOR_BIND", bind_begin, chunk, graph_required_bytes);
                if (!bound) {
                    reason = "PHONE_OWNED_HTP_SCRATCH_BIND_FAILED";
                    break;
                }
                stats.scratch_live_bytes =
                    ggml_backend_buffer_get_size(kv->scratch_buffer.get());
                stats.scratch_slots = 1;
            } else {
                const int64_t private_begin = trace ? ggml_time_us() : 0;
                item->buffer.reset(ggml_backend_alloc_ctx_tensors(
                    item->ctx.get(), backend_));
                trace_stage("PRIVATE_ALLOC_BIND", private_begin, chunk,
                    item->buffer ? ggml_backend_buffer_get_size(item->buffer.get()) : 0);
                if (item->buffer) {
                    stats.graph_storage_bytes +=
                        ggml_backend_buffer_get_size(item->buffer.get());
                }
            }
            stats.buffer_alloc_ms +=
                (ggml_time_us() - alloc_begin_us) / 1000.0;
            if (!reuse_scratch && !item->buffer) {
                reason = "PHONE_OWNED_HTP_GRAPH_ALLOC";
                break;
            }
            const int64_t setup_begin_us = ggml_time_us();
            ggml_backend_tensor_set(
                item->built.positions, side.positions.data(), 0,
                side.positions.size() * sizeof(int32_t));
            ggml_backend_tensor_set(
                item->built.k_indices, side.k_indices.data(), 0,
                side.k_indices.size() * sizeof(int64_t));
            ggml_backend_tensor_set(
                item->built.v_indices, side.v_indices.data(), 0,
                side.v_indices.size() * sizeof(int64_t));
            ggml_backend_tensor_set(
                item->built.mask, side.causal_mask_f16.data(), 0,
                side.causal_mask_f16.size() * sizeof(uint16_t));
            // Ensure fixed-position/mask bytes are visible to any backend
            // compile-time specialization before registering this graph.
            trace_stage("SIDE_INPUT_WRITE", setup_begin_us, chunk);
            const int64_t sync_begin = trace ? ggml_time_us() : 0;
            ggml_backend_synchronize(backend_);
            trace_stage("PREP_BACKEND_SYNC", sync_begin, chunk);
            stats.input_setup_ms +=
                (ggml_time_us() - setup_begin_us) / 1000.0;
            const int64_t check_begin = trace ? ggml_time_us() : 0;
            bool supported = true;
            for (int i = 0; i < ggml_graph_n_nodes(item->built.graph); ++i) {
                if (!ggml_backend_supports_op(
                        backend_, ggml_graph_node(item->built.graph, i))) {
                    supported = false;
                    reason = std::string("PHONE_OWNED_HTP_UNSUPPORTED_OP:") +
                        ggml_graph_node(item->built.graph, i)->name;
                    break;
                }
            }
            trace_stage("OP_CHECK", check_begin, chunk);
            if (!supported) { break; }
            if (next_owned_uid_ == 0 ||
                    next_owned_uid_ >= (UINT64_C(1) << 62)) {
                reason = "PHONE_OWNED_HTP_GRAPH_UID_EXHAUSTED";
                break;
            }
            item->built.graph->uid = (UINT64_C(3) << 62) |
                next_owned_uid_++;
            const int64_t t0 = ggml_time_us();
            const bool compiled = compile(backend_, item->built.graph);
            stats.precompile_ms += (ggml_time_us() - t0) / 1000.0;
            trace_stage("NODE_LOWER_REGISTER", t0, chunk);
            if (!compiled) {
                reason = "PHONE_OWNED_HTP_COMPILE_FAILED";
                break;
            }
            ++stats.chunks;
            stats.graph_nodes += ggml_graph_n_nodes(item->built.graph);
            if (trace) {
                graph_prep_trace_mark("PREP", "CHUNK_GRAPH_COMPILED",
                    trace_backend, plan.run_id, trace_region,
                    plan.layer, chunk, ggml_time_us(),
                    graph_required_bytes);
            }
            pending.push_back(std::move(item));
        }
        const uint32_t expected_chunks = end_chunk - first_chunk;
        if (stats.chunks != expected_chunks) {
            // The optional precompiler caches Tensor addresses. Invalidate
            // cached plans before releasing any partially built objects.
            using clear_fn = void (*)(ggml_backend_t);
            auto clear = reinterpret_cast<clear_fn>(
                ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_hexagon_clear_fixed_graph_cache"));
            if (clear) { clear(backend_); }
            if (reason.empty()) { reason = "PHONE_OWNED_HTP_PARTIAL"; }
            return false;
        }
        // The shared arena is already counted on its first allocation.
        // Private layer arenas retain the original accounting.
        if (!using_session_scratch && !scratch_was_allocated) {
            owned_scratch_live_bytes_ += stats.scratch_live_bytes;
        }
        owned_scratch_peak_bytes_ = std::max(
            owned_scratch_peak_bytes_, owned_scratch_live_bytes_);
        stats.session_scratch_live_bytes = owned_scratch_live_bytes_;
        stats.session_scratch_peak_bytes = owned_scratch_peak_bytes_;
        if (new_kv) {
            // The lazy path becomes the authoritative HTP-only KV owner as
            // soon as its first Chunk Graph is prepared.
            if (chunk_on_demand) { new_kv->htp_only_prefill = true; }
            owned_kv_.emplace(key, std::move(new_kv));
        } else if (chunk_on_demand) {
            kv->htp_only_prefill = true;
        }
        GGML_LOG_INFO(
            "[PHONE_OWNED_SCRATCH] event=%s run=%" PRIu64
            " region=%u chunks=%u logical_mib=%.3f"
            " allocated_mib=%.3f scratch_live_mib=%.3f"
            " session_live_mib=%.3f session_peak_mib=%.3f"
            " scratch_slots=%u budget_mib=256 mode=%s status=PASS\n",
            chunk_on_demand ? "JIT_CHUNK_PREPARED" : "REGION_PREPARED",
            plan.run_id, plan.region, stats.chunks,
            stats.graph_logical_storage_bytes / 1048576.0,
            stats.graph_storage_bytes / 1048576.0,
            stats.scratch_live_bytes / 1048576.0,
            stats.session_scratch_live_bytes / 1048576.0,
            stats.session_scratch_peak_bytes / 1048576.0,
            stats.scratch_slots,
            using_session_scratch ? "SESSION_SINGLE_SLOT" :
                reuse_scratch ? "REGION_SINGLE_SLOT" : "LEGACY_PER_CHUNK");
        const int64_t publish_begin = trace ? ggml_time_us() : 0;
        for (uint32_t i = 0; i < pending.size(); ++i) {
            const uint32_t chunk = first_chunk + i;
            owned_graphs_.emplace(
                std::make_tuple(plan.run_id, plan.region, chunk),
                std::move(pending[i]));
            if (trace) {
                graph_prep_trace_mark("PREP", "GRAPH_READY", trace_backend,
                    plan.run_id, trace_region, plan.layer, chunk,
                    ggml_time_us());
            }
        }
        trace_stage("GRAPH_PUBLISH", publish_begin,
            chunk_on_demand ? only_chunk : -1);
        if (trace) {
            if (chunk_on_demand) {
                graph_prep_trace_span("PREP", "CHUNK_PREP_TOTAL", trace_backend,
                    plan.run_id, trace_region, plan.layer, only_chunk,
                    prepare_begin_us, ggml_time_us());
                graph_prep_trace_mark("PREP", "CHUNK_PREP_READY", trace_backend,
                    plan.run_id, trace_region, plan.layer, only_chunk,
                    ggml_time_us());
            } else {
                graph_prep_trace_span("PREP", "REGION_PREP_TOTAL", trace_backend,
                    plan.run_id, trace_region, plan.layer, -1,
                    prepare_begin_us, ggml_time_us());
                graph_prep_trace_mark("PREP", "REGION_PREP_READY", trace_backend,
                    plan.run_id, trace_region, plan.layer, -1, ggml_time_us());
            }
        }
        reason.clear();
        return true;
    }


    // HTP-only fresh-prefill owns KV for the full RUN. There is no RPC-visible
    // OpenCL Decode cache, so do not require the legacy canonical KV binding.
    // The server calls this only after the exact local graphs are precompiled.
    bool enable_owned_htp_only_prefill(uint64_t run_id, uint32_t region,
                                      std::string & reason) {
        reason.clear();
        auto it = owned_kv_.find({run_id, region});
        if (it == owned_kv_.end() || it->second->next_chunk != 0 ||
                it->second->canonical_ctx || it->second->canonical_k ||
                it->second->canonical_v) {
            reason = "HTP_ONLY_KV_NOT_PRIVATE_OR_UNPREPARED";
            return false;
        }
        const auto & p = it->second->plan;
        if (!p.total_tokens || !p.kv_capacity ||
                p.total_tokens > p.kv_capacity ||
                !it->second->k || !it->second->v) {
            reason = "HTP_ONLY_KV_INVALID";
            return false;
        }
        for (uint32_t chunk = 0;
                chunk < ggml_phone_owned::chunk_count(p); ++chunk) {
            if (!owned_graphs_.count({run_id, region, chunk})) {
                reason = "HTP_ONLY_CHUNK_GRAPH_MISSING";
                return false;
            }
        }
        it->second->htp_only_prefill = true;
        return true;
    }

    // Validate every private HTP KV region without exporting it to RPC.
    bool validate_owned_htp_only_prefill(uint64_t run_id,
                                         std::string & reason,
                                         size_t & completed_regions) const {
        reason.clear();
        completed_regions = 0;
        for (const auto & [key, item] : owned_kv_) {
            if (key.first != run_id || !item->htp_only_prefill) {
                continue;
            }
            if (item->next_chunk !=
                    ggml_phone_owned::chunk_count(item->plan) ||
                    !item->k || !item->v) {
                reason = "HTP_ONLY_PREFILL_INCOMPLETE";
                return false;
            }
            ++completed_regions;
        }
        return true;
    }

    // Bind canonical Decode storage once, independently of any PC Graph.
    // Caller holds HTP mutex before the Graph mutex.
    bool bind_owned_decode_kv_storage(
            uint64_t run_id, uint32_t region, uint32_t layer,
            ggml_context_ptr canonical_ctx,
            ggml_tensor * canonical_k, ggml_tensor * canonical_v,
            bool identity_slots, std::string & reason) {
        reason.clear();
        const auto it = owned_kv_.find({run_id, region});
        if (it == owned_kv_.end() || !canonical_ctx || !identity_slots) {
            reason = "PHONE_LOCAL_KV_GRAPHLESS_PLAN_OR_SLOTS";
            return false;
        }
        auto & state = *it->second;
        const auto & p = state.plan;
        const uint64_t width = uint64_t(p.n_heads_kv) * p.head_dim;
        const auto valid = [&](const ggml_tensor * t) {
            return t && t->buffer && t->data &&
                t->type == GGML_TYPE_F16 && t->op == GGML_OP_NONE &&
                ggml_is_contiguous(t) && t->ne[0] == int64_t(width) &&
                t->ne[1] >= p.total_tokens && t->ne[1] <= p.kv_capacity &&
                t->ne[2] == 1 && t->ne[3] == 1 &&
                ggml_nbytes(t) >= width * p.total_tokens * sizeof(uint16_t) &&
                !ggml_backend_buffer_is_host(t->buffer);
        };
        if (p.layer != layer || state.next_chunk != 0 ||
                state.canonical_ctx || state.canonical_k || state.canonical_v ||
                !valid(canonical_k) || !valid(canonical_v) ||
                (canonical_k->buffer == canonical_v->buffer &&
                 canonical_k->data == canonical_v->data)) {
            reason = "PHONE_LOCAL_KV_GRAPHLESS_DESTINATION_CONTRACT";
            return false;
        }
        state.canonical_ctx = std::move(canonical_ctx);
        state.canonical_k = canonical_k;
        state.canonical_v = canonical_v;
        state.graphless_identity_slots = true;
        return true;
    }

    // The PC-built Graph remains registered as a metadata carrier in the
    // first local-only phase. Extract ONLY its canonical OpenCL KV leaves,
    // so Phone-owned HTP KV can be copied to the original Decode cache when
    // the input-stream RUN ends. No PC-built Graph executes in this mode.
    //
    // Caller holds HTP before graph_compute_mutex; both KV pointers refer
    // to immutable per-RUN graph metadata while their GPU buffers remain
    // owned by the RPC server until RUN teardown.
    bool bind_owned_decode_kv(uint64_t run_id, uint32_t region,
                              uint32_t chunk, ggml_cgraph * source,
                              std::string & reason) {
        reason.clear();
        auto it = owned_kv_.find(std::make_pair(run_id, region));
        auto chunk_it = owned_graphs_.find(
            std::make_tuple(run_id, region, chunk));
        if (it == owned_kv_.end() ||
                chunk_it == owned_graphs_.end() || source == nullptr) {
            reason = "PHONE_LOCAL_KV_PLAN_OR_GRAPH_MISSING";
            return false;
        }
        auto & state = *it->second;
        const auto & p = state.plan;
        const std::string kn = "cache_k_l" + std::to_string(p.layer);
        const std::string vn = "cache_v_l" + std::to_string(p.layer);
        const auto matches_name = [](const ggml_tensor * t,
                                     const std::string & name) {
            if (!t) { return false; }
            const std::string n(t->name);
            size_t pos = n.find(name);
            while (pos != std::string::npos) {
                const bool left = pos == 0 || n[pos - 1] == '#';
                const size_t after = pos + name.size();
                const bool right = after == n.size() || n[after] == '#';
                if (left && right) { return true; }
                pos = n.find(name, pos + 1);
            }
            return false;
        };
        const ggml_tensor * canonical_k = nullptr;
        const ggml_tensor * canonical_v = nullptr;
        bool ambiguous = false;
        std::unordered_set<const ggml_tensor *> visited;
        std::function<void(const ggml_tensor *)> scan =
            [&](const ggml_tensor * t) {
                if (!t || !visited.insert(t).second) { return; }
                if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
                    const auto assign = [&](const ggml_tensor * & dst) {
                        if (dst && (dst->buffer != t->buffer ||
                                    dst->data != t->data ||
                                    !ggml_are_same_layout(dst, t))) {
                            ambiguous = true;
                        } else {
                            dst = t;
                        }
                    };
                    if (matches_name(t, kn)) { assign(canonical_k); }
                    if (matches_name(t, vn)) { assign(canonical_v); }
                }
                if (t->view_src) { scan(t->view_src); }
                for (const ggml_tensor * src : t->src) { scan(src); }
            };
        for (int i = 0; i < ggml_graph_n_nodes(source); ++i) {
            scan(ggml_graph_node(source, i));
        }
        const uint64_t width =
            uint64_t(p.n_heads_kv) * p.head_dim;
        const uint64_t total_bytes =
            width * p.total_tokens * sizeof(uint16_t);
        const auto valid = [&](const ggml_tensor * t) {
            return t && t->buffer && t->data &&
                t->type == GGML_TYPE_F16 &&
                t->ne[0] == static_cast<int64_t>(width) &&
                t->ne[1] >= static_cast<int64_t>(p.total_tokens) &&
                t->ne[2] == 1 && t->ne[3] == 1 &&
                ggml_is_contiguous(t) &&
                ggml_nbytes(t) >= total_bytes &&
                ggml_backend_buffer_is_host(t->buffer) == false;
        };
        if (ambiguous || !valid(canonical_k) || !valid(canonical_v) ||
                (canonical_k->buffer == canonical_v->buffer &&
                 canonical_k->data == canonical_v->data)) {
            reason = ambiguous ?
                "PHONE_LOCAL_KV_AMBIGUOUS_CANONICAL" :
                "PHONE_LOCAL_KV_CANONICAL_LAYOUT_MISMATCH";
            return false;
        }
        // Extract the exact slot indices from the reference PC graph.
        // The local-only builder assumes KV slot i == absolute position i,
        // but a KV allocator may reuse a nonzero slot even when RoPE
        // positions start at zero. We must validate real PC KV indices
        // per Chunk BEFORE running the local HTP Graph or copying KV back.
        const ggml_tensor * indices_k = nullptr;
        const ggml_tensor * indices_v = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(source); ++i) {
            const ggml_tensor * op = ggml_graph_node(source, i);
            if (!op || op->op != GGML_OP_SET_ROWS ||
                    !op->src[1] || !op->src[2]) {
                continue;
            }
            const ggml_tensor * base = op->src[2];
            // Fresh single-stream Qwen3 cpy_k/cpy_v writes directly
            // to the backing KV leaf; reject additional transforms.
            const ggml_tensor ** dst = nullptr;
            if (base == canonical_k) { dst = &indices_k; }
            if (base == canonical_v) { dst = &indices_v; }
            if (!dst) { continue; }
            if (*dst != nullptr && *dst != op->src[1]) {
                reason = "PHONE_LOCAL_KV_AMBIGUOUS_SLOT_INDICES";
                return false;
            }
            *dst = op->src[1];
        }
        if (chunk >= ggml_phone_owned::chunk_count(p)) {
            reason = "PHONE_LOCAL_KV_CHUNK_OUT_OF_RANGE";
            return false;
        }
        const uint32_t expected_tokens =
            std::min<uint32_t>(
                p.chunk_tokens, p.total_tokens - chunk * p.chunk_tokens);
        const auto valid_indices = [&](const ggml_tensor * t) {
            return t && t->buffer && t->data &&
                t->type == GGML_TYPE_I64 &&
                ggml_is_contiguous(t) &&
                ggml_nelements(t) == expected_tokens;
        };
        if (chunk >= ggml_phone_owned::chunk_count(p) ||
                !valid_indices(indices_k) ||
                !valid_indices(indices_v)) {
            reason = "PHONE_LOCAL_KV_SLOT_INDICES_UNAVAILABLE";
            return false;
        }
        const auto same_binding = [](const ggml_tensor * a,
                                      const ggml_tensor * b) {
            return !a || (a->buffer == b->buffer && a->data == b->data &&
                          ggml_are_same_layout(a, b));
        };
        if (!same_binding(state.canonical_k, canonical_k) ||
                !same_binding(state.canonical_v, canonical_v)) {
            reason = "PHONE_LOCAL_KV_CANONICAL_BINDING_CHANGED";
            return false;
        }
        // Rebind to the most recently registered Chunk's equivalent
        // metadata; old RPC graph metadata may be recycled earlier.
        state.canonical_k = canonical_k;
        state.canonical_v = canonical_v;
        chunk_it->second->canonical_k_indices = indices_k;
        chunk_it->second->canonical_v_indices = indices_v;
        return true;
    }

    // Copy every fully-computed Phone-owned local KV prefix to the
    // authoritative RPC-visible OpenCL cache before decode begins.
    // This is the ONLY KV handoff required for the fresh, 0-based,
    // single-sequence prefill plan validated by region_plan v2.
    bool synchronize_owned_decode_kv(uint64_t run_id,
                                     std::string & reason,
                                     size_t & copied_bytes,
                                     size_t & regions) {
        reason.clear();
        copied_bytes = 0;
        regions = 0;
        std::vector<uint16_t> scratch;
        ggml_backend_synchronize(backend_);
        for (const auto & [key, item] : owned_kv_) {
            if (key.first != run_id) { continue; }
            const auto & state = *item;
            const auto & p = state.plan;
            if (state.next_chunk != ggml_phone_owned::chunk_count(p) ||
                    !state.canonical_k || !state.canonical_v ||
                    !state.k || !state.v) {
                reason = "PHONE_LOCAL_KV_INCOMPLETE_PREFILL_OR_BINDING";
                return false;
            }
            const uint64_t width =
                uint64_t(p.n_heads_kv) * p.head_dim;
            const uint64_t bytes =
                width * p.total_tokens * sizeof(uint16_t);
            if (bytes > ggml_phone_owned::k_max_activation_bytes ||
                    bytes == 0 || bytes > SIZE_MAX ||
                    ggml_nbytes(state.k) < bytes ||
                    ggml_nbytes(state.v) < bytes ||
                    ggml_nbytes(state.canonical_k) < bytes ||
                    ggml_nbytes(state.canonical_v) < bytes) {
                reason = "PHONE_LOCAL_KV_SYNC_SIZE_MISMATCH";
                return false;
            }
            scratch.resize(static_cast<size_t>(bytes / sizeof(uint16_t)));
            for (const auto & pair : {
                    std::make_pair(state.k, state.canonical_k),
                    std::make_pair(state.v, state.canonical_v) }) {
                ggml_backend_tensor_get(
                    pair.first, scratch.data(), 0, size_t(bytes));
                ggml_backend_tensor_set(
                    const_cast<ggml_tensor *>(pair.second),
                    scratch.data(), 0, size_t(bytes));
                copied_bytes += size_t(bytes);
            }
            ++regions;
        }
        // A multi-HTP Plan can use fewer sessions than
        // GGML_HEXAGON_NDEV. An idle session has no owned KV to synchronize
        // and must not fail the entire prefill/decode handoff. The RPC server
        // validates that the run synchronized at least one owned Region.
        return true;
    }

    struct local_only_profile {
        double input_read_ms = 0.0;
        double input_upload_ms = 0.0;
        double htp_compute_ms = 0.0;
        double output_copy_ms = 0.0;
        uint32_t tokens = 0;
        uint32_t layer = 0;
    };

    // Real Phone-local-only execution. The old PC-built Graph supplies
    // the native OpenCL input/output allocation contract, but NO legacy
    // HTP Graph is computed, compiled or copied. The Phone-owned HTP
    // Region KV is the sole prefill cache and is synchronized at RUN END.
    bool run_owned_only_chunk(uint64_t run_id, uint32_t region,
                              uint32_t chunk,
                              const ggml_tensor * input,
                              ggml_tensor * output,
                              std::string & reason,
                              local_only_profile & profile,
                              std::vector<float> * direct_p2c_payload = nullptr,
                              const float * direct_input = nullptr,
                              size_t direct_input_floats = 0,
                              uint32_t trace_outer_region = UINT32_MAX) {
        reason.clear();
        profile = {};
        const auto key = std::make_pair(run_id, region);
        const auto kit = owned_kv_.find(key);
        const auto git = owned_graphs_.find(
            std::make_tuple(run_id, region, chunk));
        if (kit == owned_kv_.end() || git == owned_graphs_.end()) {
            reason = "PHONE_LOCAL_ONLY_GRAPH_NOT_PREPARED";
            return false;
        }
        auto & state = *kit->second;
        const auto & p = state.plan;
        const auto & g = git->second->built;
        const bool trace = graph_prep_trace_enabled();
        const auto trace_compute = [&](const char * phase, int64_t begin,
                size_t bytes = 0) {
            if (trace) {
                graph_prep_trace_span("COMPUTE", phase, ggml_backend_name(backend_),
                    run_id, trace_outer_region == UINT32_MAX ? region : trace_outer_region,
                    p.layer, chunk, begin, ggml_time_us(), bytes);
            }
        };
        if (state.next_chunk != chunk ||
                chunk >= ggml_phone_owned::chunk_count(p) ||
                g.token_begin != uint64_t(chunk) * p.chunk_tokens ||
                g.tokens == 0 ||
                g.tokens != std::min<uint32_t>(
                    p.chunk_tokens, p.total_tokens - g.token_begin) ||
                g.cache_k != state.k || g.cache_v != state.v ||
                (!state.htp_only_prefill &&
                 (!state.canonical_k || !state.canonical_v))) {
            reason = "PHONE_LOCAL_ONLY_KV_FIFO_OR_BINDING_MISMATCH";
            return false;
        }
        // Fail closed unless the PC's actual KV cache slot mapping is
        // exactly the fresh monotonic mapping described by Plan v2.
        // The indices are populated dynamically and are not trustworthy
        // until the OpenCL input graph has been prepared and synchronized.
        const auto & chunk_state = *git->second;
        if (state.htp_only_prefill) {
            // Plan v4 accepts only a fresh, identity-mapped prefill. The
            // HTP-owned F16 KV is the sole authoritative storage.
        } else if (state.graphless_identity_slots) {
            // The PC allocator validated every physical slot for this
            // immutable fresh UBatch when it bound Decode K/V storage.
            if (!state.canonical_ctx) {
                reason = "PHONE_LOCAL_ONLY_GRAPHLESS_KV_CONTEXT_MISSING";
                return false;
            }
        } else {
            // Preserve the old per-Chunk I64 index check when PC Graphs
            // are still registered as metadata carriers.
            if (!chunk_state.canonical_k_indices ||
                    !chunk_state.canonical_v_indices) {
                reason = "PHONE_LOCAL_ONLY_KV_INDICES_NOT_BOUND";
                return false;
            }
            std::vector<int64_t> slot_indices(g.tokens);
            for (const ggml_tensor * src : {
                    chunk_state.canonical_k_indices,
                    chunk_state.canonical_v_indices }) {
                ggml_backend_tensor_get(src, slot_indices.data(), 0,
                                        slot_indices.size() * sizeof(int64_t));
                if (!ggml_phone_owned::identity_kv_slots(
                        slot_indices.data(), slot_indices.size(),
                        g.token_begin)) {
                    reason = "PHONE_LOCAL_ONLY_NONCONTIGUOUS_PC_KV_SLOTS";
                    return false;
                }
            }
        }
        const size_t bytes =
            size_t(g.tokens) * p.n_embd * sizeof(float);
        const bool direct = direct_input != nullptr;
        if ((direct && direct_input_floats != bytes / sizeof(float)) ||
                (!direct && direct_input_floats != 0) ||
                !g.input || !g.output ||
                !g.input->buffer || !g.output->buffer ||
                g.input->type != GGML_TYPE_F32 ||
                g.output->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(g.input) ||
                !ggml_is_contiguous(g.output) ||
                ggml_nbytes(g.input) != bytes ||
                ggml_nbytes(g.output) != bytes ||
                (!direct && (!input || !input->buffer || !input->data ||
                    input->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(input) ||
                    ggml_nbytes(input) != bytes ||
                    !ggml_are_same_layout(g.input, input))) ||
                (direct_p2c_payload == nullptr &&
                 (!output || !output->buffer || !output->data ||
                  output->type != GGML_TYPE_F32 ||
                  !ggml_is_contiguous(output) ||
                  ggml_nbytes(output) != bytes ||
                  !ggml_are_same_layout(g.output, output)))) {
            reason = "PHONE_LOCAL_ONLY_ACTIVATION_CONTRACT";
            return false;
        }
        // The verified PUSH buffer already contains the exact precompute
        // activation. Avoid a host->OpenCL->host roundtrip in direct mode.
        std::vector<float> activation;
        const float * source = direct_input;
        if (!direct) {
            activation.resize(bytes / sizeof(float));
            const int64_t read_begin = ggml_time_us();
            // Always snapshot before Graph compute: the old path can alias
            // an output allocation with the original input.
            ggml_backend_tensor_get(input, activation.data(), 0, bytes);
            profile.input_read_ms = (ggml_time_us() - read_begin) / 1000.0;
            source = activation.data();
        }
        for (size_t i = 0; i < bytes / sizeof(float); ++i) {
            if (!std::isfinite(source[i])) {
                reason = "PHONE_LOCAL_ONLY_NONFINITE_INPUT";
                return false;
            }
        }

        const int64_t upload_begin = ggml_time_us();
        // Fixed Chunk graphs can share scratch across layers on a Session.
        // Positions, KV indices and the full causal mask MUST be restored
        // immediately before compute, under the existing HTP Session lock.
        if (state.scratch_buffer &&
                !refresh_owned_chunk_side_inputs(p, chunk, g, reason)) {
            return false;
        }
        ggml_backend_tensor_set(g.input, source, 0, bytes);
        ggml_backend_synchronize(backend_);
        profile.input_upload_ms = (ggml_time_us() - upload_begin) / 1000.0;
        trace_compute("INPUT_RESTORE_UPLOAD_SYNC", upload_begin, bytes);
        const int64_t compute_begin = ggml_time_us();
        const ggml_status code =
            ggml_backend_graph_compute(backend_, g.graph);
        ggml_backend_synchronize(backend_);
        profile.htp_compute_ms =
            (ggml_time_us() - compute_begin) / 1000.0;
        trace_compute("NPU_COMPUTE_SYNC", compute_begin);
        if (code != GGML_STATUS_SUCCESS) {
            reason = "PHONE_LOCAL_ONLY_HTP_COMPUTE_FAILED";
            return false;
        }
        if (direct_p2c_payload != nullptr) {
            // The HTP output is the authoritative payload. Read it once
            // into owned host storage and hand it directly to the P2C Arena:
            // no PC Graph output lookup or HTP->OpenCL->Host bounce.
            const int64_t read_begin = ggml_time_us();
            direct_p2c_payload->resize(bytes / sizeof(float));
            ggml_backend_tensor_get(
                g.output, direct_p2c_payload->data(), 0, bytes);
            profile.output_copy_ms =
                (ggml_time_us() - read_begin) / 1000.0;
            trace_compute("OUTPUT_COPY", read_begin, bytes);
            for (float value : *direct_p2c_payload) {
                if (!std::isfinite(value)) {
                    direct_p2c_payload->clear();
                    reason = "PHONE_LOCAL_DIRECT_P2C_NONFINITE_OUTPUT";
                    return false;
                }
            }
        } else {
            double copy_ms = 0.0;
            if (!publish_owned_htp_chunk(
                    run_id, region, chunk, output, reason, copy_ms)) {
                return false;
            }
            profile.output_copy_ms = copy_ms;
        }
        profile.tokens = g.tokens;
        profile.layer = p.layer;
        ++state.next_chunk;
        return true;
    }

    struct local_exec_profile {
        double input_read_ms = 0.0;
        double input_upload_ms = 0.0;
        double compute_ms = 0.0;
        double compare_ms = 0.0;
        ggml_phone_qwen3::parity_stats parity {};
        ggml_phone_qwen3::feature_error_stats feature {};
        uint32_t tokens = 0;
        uint32_t layer = 0;
    };

    // REAL HTP execution of the Phone-constructed graph. The activation
    // comes from an immutable snapshot captured from the actual baseline
    // HTP-bound input BEFORE baseline Compute can overwrite its source.
    // The caller still holds the HTP mutex.
    // This path has its OWN KV and DOES NOT change the canonical OpenCL
    // output or the legacy HTP KV: the old path remains the P2C producer.
    // A/B measurements cover the same input activation and the complete
    // per-region FIFO sequence (including dependencies on earlier KV rows).
    bool run_owned_htp_chunk(uint64_t run_id, uint32_t region, uint32_t chunk,
                             const float * reference_input_snapshot,
                             size_t reference_input_count,
                             const ggml_tensor * reference_output,
                             std::string & reason,
                             local_exec_profile & profile) {
        reason.clear();
        profile = {};
        const auto key = std::make_pair(run_id, region);
        const auto kit = owned_kv_.find(key);
        const auto git = owned_graphs_.find(
            std::make_tuple(run_id, region, chunk));
        if (kit == owned_kv_.end() || git == owned_graphs_.end()) {
            reason = "PHONE_LOCAL_EXEC_GRAPH_NOT_PREPARED";
            return false;
        }
        auto & state = *kit->second;
        auto & item = *git->second;
        const auto & p = state.plan;
        const auto & g = item.built;
        if (state.next_chunk != chunk ||
                chunk >= ggml_phone_owned::chunk_count(p) ||
                g.token_begin != uint64_t(chunk) * p.chunk_tokens ||
                g.tokens != std::min<uint32_t>(
                    p.chunk_tokens, p.total_tokens - g.token_begin) ||
                g.cache_k != state.k || g.cache_v != state.v) {
            reason = "PHONE_LOCAL_EXEC_KV_FIFO_OR_BINDING_MISMATCH";
            return false;
        }
        const size_t bytes = uint64_t(g.tokens) * p.n_embd * sizeof(float);
        if (!reference_input_snapshot ||
                reference_input_count != bytes / sizeof(float) ||
                !reference_output || !g.input || !g.output ||
                g.input->buffer == nullptr || g.output->buffer == nullptr ||
                reference_output->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(reference_output) ||
                !ggml_is_contiguous(g.input) ||
                !ggml_is_contiguous(g.output) ||
                ggml_nbytes(g.input) != bytes ||
                ggml_nbytes(g.output) != bytes ||
                ggml_nbytes(reference_output) != bytes) {
            reason = "PHONE_LOCAL_EXEC_ACTIVATION_CONTRACT";
            return false;
        }
        const size_t count = bytes / sizeof(float);
        std::vector<float> ref(count);
        std::vector<float> got(count);

        // Input snapshot read time is accounted at baseline input-copy time,
        // before baseline compute. Do not read the OpenCL source here.
        const int64_t upload_begin = ggml_time_us();
        if (state.scratch_buffer &&
                !refresh_owned_chunk_side_inputs(p, chunk, g, reason)) {
            return false;
        }
        ggml_backend_tensor_set(g.input, reference_input_snapshot, 0, bytes);
        ggml_backend_synchronize(backend_);
        profile.input_upload_ms = (ggml_time_us() - upload_begin) / 1000.0;

        const int64_t compute_begin = ggml_time_us();
        const ggml_status code = ggml_backend_graph_compute(backend_, g.graph);
        ggml_backend_synchronize(backend_);
        profile.compute_ms = (ggml_time_us() - compute_begin) / 1000.0;
        if (code != GGML_STATUS_SUCCESS) {
            reason = "PHONE_LOCAL_EXEC_HTP_COMPUTE_FAILED";
            return false;
        }

        const int64_t compare_begin = ggml_time_us();
        ggml_backend_tensor_get(reference_output, ref.data(), 0, bytes);
        ggml_backend_tensor_get(g.output, got.data(), 0, bytes);
        const bool finite = ggml_phone_qwen3::compare_outputs(
            ref.data(), got.data(), count, profile.parity);
        profile.compare_ms = (ggml_time_us() - compare_begin) / 1000.0;
        profile.tokens = g.tokens;
        profile.layer = p.layer;
        if (!finite) {
            reason = "PHONE_LOCAL_EXEC_NONFINITE_OUTPUT";
            return false;
        }
        if (!ggml_phone_qwen3::compare_feature_errors(
                ref.data(), got.data(), count, p.n_embd,
                profile.parity, profile.feature)) {
            reason = "PHONE_LOCAL_EXEC_FEATURE_ATTRIBUTION_FAILED";
            return false;
        }
        // Only commit this state after a completed HTP run and comparison.
        // It is local-only and never aliases the PC/legacy decode KV.
        ++state.next_chunk;
        return true;
    }

    // Experimental P2C source cutover, gated by exact A/B parity in the
    // RPC compute loop. The baseline graph still executes to preserve its
    // canonical KV for subsequent decode. Only the OpenCL output buffer
    // (which the existing phone_auto_wait_capture publishes) is replaced.
    // Caller holds phone_npu_backend_mutex and graph_compute_mutex.
    bool publish_owned_htp_chunk(uint64_t run_id,
                                 uint32_t region, uint32_t chunk,
                                 ggml_tensor * destination,
                                 std::string & reason,
                                 double & copy_ms) {
        reason.clear();
        copy_ms = 0.0;
        const auto it = owned_graphs_.find(
            std::make_tuple(run_id, region, chunk));
        if (it == owned_graphs_.end() || !it->second ||
                it->second->built.graph == nullptr) {
            reason = "PHONE_LOCAL_P2C_GRAPH_NOT_PREPARED";
            return false;
        }
        const auto & local = it->second->built;
        if (local.output == nullptr || destination == nullptr ||
                local.output->buffer == nullptr ||
                destination->buffer == nullptr ||
                local.output->data == nullptr ||
                destination->data == nullptr ||
                local.output->type != GGML_TYPE_F32 ||
                destination->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(local.output) ||
                !ggml_is_contiguous(destination) ||
                !ggml_are_same_layout(local.output, destination) ||
                ggml_nbytes(local.output) == 0 ||
                ggml_nbytes(local.output) > 
                    ggml_phone_owned::k_max_activation_bytes) {
            reason = "PHONE_LOCAL_P2C_OUTPUT_CONTRACT";
            return false;
        }
        const int64_t t0 = ggml_time_us();
        ggml_backend_synchronize(backend_);
        // The canonical OpenCL Output buffer is private to this Chunk, and
        // is still the object consumed by the proven P2C capture path.
        ggml_backend_tensor_copy(local.output, destination);
        copy_ms = (ggml_time_us() - t0) / 1000.0;
        return true;
    }

    struct local_stage_parity {
        const char * stage = "";
        const char * state = "NOT_CHECKED";
        size_t count = 0;
        ggml_phone_qwen3::parity_stats parity {};
    };

    // Diagnostic only: compare actual HTP buffers from the PC-derived fixed
    // graph with the locally built HTP graph. All graph computation has
    // finished, and the caller still holds phone_npu_backend_mutex.
    // Unlike comparing P2C, these read intermediate Qwen3 operator outputs
    // and identify the FIRST point where local computation diverges.
    std::vector<local_stage_parity> compare_owned_htp_stages(
            uint64_t source_graph_uid, uint64_t run_id,
            uint32_t region, uint32_t chunk, uint32_t layer) const {
        static const std::array<const char *, 12> stages = {{
            "inp_stage", "attn_norm", "Qcur", "Kcur", "Vcur",
            "attn_out", "ffn_inp", "ffn_norm",
            "ffn_up", "ffn_gate", "ffn_swiglu", "ffn_down"
        }};
        std::vector<local_stage_parity> records;
        records.reserve(stages.size());
        const auto reference = registered_graphs_.find(source_graph_uid);
        const auto local = owned_graphs_.find(
            std::make_tuple(run_id, region, chunk));
        if (reference == registered_graphs_.end() ||
                local == owned_graphs_.end() ||
                reference->second->graph == nullptr ||
                local->second->built.graph == nullptr) {
            records.push_back({
                "all", "REFERENCE_FIXED_GRAPH_NOT_AVAILABLE", 0, {}
            });
            return records;
        }
        const auto find_named = [&](ggml_cgraph * graph,
                                    const char * stage,
                                    bool & ambiguous) -> const ggml_tensor * {
            ambiguous = false;
            const std::string tag = std::string(stage) + "-" +
                std::to_string(layer);
            const ggml_tensor * found = nullptr;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * t = ggml_graph_node(graph, i);
                if (t == nullptr) { continue; }
                const std::string name(t->name);
                const auto pos = name.rfind(tag);
                if (pos == std::string::npos ||
                        (pos != 0 && name[pos - 1] != '#') ||
                        (pos + tag.size() != name.size() &&
                         name[pos + tag.size()] != '#')) {
                    continue;
                }
                if (found != nullptr && found != t) {
                    ambiguous = true;
                    return nullptr;
                }
                found = t;
            }
            return found;
        };
        for (const char * stage : stages) {
            local_stage_parity row {};
            row.stage = stage;
            bool ambiguous_ref = false;
            bool ambiguous_local = false;
            const ggml_tensor * a = nullptr;
            const ggml_tensor * b = nullptr;
            if (std::strcmp(stage, "inp_stage") == 0) {
                // The stage activation is a LEAF, not a graph node.
                // Compare the baseline's HTP-bound input against the exact
                // HTP buffer the Phone-local Graph consumed. If this row
                // already differs, downstream attention is not the cause.
                for (const auto & in : reference->second->inputs) {
                    if (in.source == nullptr || in.target == nullptr) {
                        continue;
                    }
                    const std::string input_name(in.source->name);
                    const std::string suffix("#inp_stage");
                    const bool name_match =
                        input_name == "inp_stage" ||
                        input_name.find("#inp_stage#") !=
                            std::string::npos ||
                        (input_name.size() >= suffix.size() &&
                         input_name.compare(input_name.size() - suffix.size(),
                                            suffix.size(), suffix) == 0);
                    if (!name_match) { continue; }
                    if (a != nullptr && a != in.target) {
                        ambiguous_ref = true;
                        break;
                    }
                    a = in.target;
                }
                b = local->second->built.input;
            } else {
                a = find_named(reference->second->graph,
                               stage, ambiguous_ref);
                b = find_named(local->second->built.graph,
                               stage, ambiguous_local);
            }
            if (ambiguous_ref || ambiguous_local) {
                row.state = "AMBIGUOUS_STAGE_LABEL";
            } else if (!a || !b) {
                row.state = !a ? "MISSING_REFERENCE_STAGE" :
                    "MISSING_LOCAL_STAGE";
            } else if (a->type != GGML_TYPE_F32 ||
                    b->type != GGML_TYPE_F32 ||
                    !ggml_are_same_shape(a, b) ||
                    !ggml_is_contiguous(a) ||
                    !ggml_is_contiguous(b) ||
                    a->buffer == nullptr || b->buffer == nullptr ||
                    ggml_nbytes(a) == 0 ||
                    ggml_nbytes(a) > 128ULL * 1024 * 1024) {
                row.state = "UNSUPPORTED_STAGE_LAYOUT";
            } else {
                const size_t bytes = ggml_nbytes(a);
                const size_t count = bytes / sizeof(float);
                std::vector<float> ref_values(count);
                std::vector<float> local_values(count);
                ggml_backend_tensor_get(a, ref_values.data(), 0, bytes);
                ggml_backend_tensor_get(b, local_values.data(), 0, bytes);
                row.count = count;
                if (!ggml_phone_qwen3::compare_outputs(
                        ref_values.data(), local_values.data(),
                        count, row.parity)) {
                    row.state = "NONFINITE_STAGE_DATA";
                } else if (row.parity.reference_rms == 0.0 &&
                           row.parity.candidate_rms == 0.0 &&
                           std::strcmp(stage, "inp_stage") != 0) {
                    // Fused HTP kernels may never materialize some
                    // intermediates even when their metadata is present.
                    // Two untouched zero buffers are not parity proof.
                    row.state = "ZERO_INTERMEDIATE_UNVERIFIED";
                } else {
                    row.state = "MEASURED";
                }
            }
            records.push_back(std::move(row));
        }
        return records;
    }

    // Called after an input RUN has fully ended while HTP is serialized.
    // Shadow graphs never contribute to decode KV, so release their scratch
    // and KV immediately instead of reserving Phone HTP RAM until next RUN.
    void release_owned_htp_graphs() {
        if (owned_graphs_.empty() && owned_kv_.empty() &&
                !owned_session_scratch_) { return; }
        const auto reg = backend_ != nullptr ?
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_)) :
            nullptr;
        if (reg != nullptr) {
            using clear_fn = void (*)(ggml_backend_t);
            auto clear = reinterpret_cast<clear_fn>(
                ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_hexagon_clear_fixed_graph_cache"));
            if (clear) { clear(backend_); }
        }
        owned_graphs_.clear();
        owned_kv_.clear();  // Drop layer references after cached nodes.
        owned_session_scratch_.reset();
        owned_session_scratch_run_id_ = 0;
        owned_scratch_live_bytes_ = 0;
        owned_scratch_peak_bytes_ = 0;
    }

    // Capture only immutable weight-source metadata while the RPC graph
    // registry is locked. The async worker must not retain graph/tensor
    // pointers: a subsequent GRAPH_REGISTER may reallocate graph storage.
    // Actual OpenCL buffers are kept alive separately through preload.
    static bool capture_weight_sources(
            const ggml_cgraph * source,
            std::vector<ggml_tensor> & snapshots,
            std::string & reason) {
        reason.clear();
        snapshots.clear();
        if (source == nullptr || source->n_nodes <= 0) {
            reason = "HTP_PRELOAD_INVALID_GRAPH";
            return false;
        }
        std::unordered_set<const ggml_tensor *> visited;
        std::unordered_set<std::string> keys;
        bool valid = true;
        std::function<void(const ggml_tensor *)> scan =
            [&](const ggml_tensor * t) {
                if (t == nullptr || !valid ||
                        !visited.insert(t).second) {
                    return;
                }
                if (t->op == GGML_OP_NONE && t->view_src == nullptr &&
                        is_weight(t) && !is_kv(t)) {
                    if (t->buffer == nullptr || t->data == nullptr ||
                            !ggml_is_contiguous(t)) {
                        reason = std::string("HTP_PRELOAD_INVALID_WEIGHT:") +
                                 t->name;
                        valid = false;
                        return;
                    }
                    if (keys.insert(storage_key(t, false)).second) {
                        // ggml_tensor is a plain C struct. Keep buffer/data,
                        // name, layout and OpenCL extra; never dereference
                        // src/view pointers in the detached snapshot.
                        snapshots.push_back(*t);
                    }
                }
                if (t->view_src != nullptr) {
                    scan(t->view_src);
                }
                for (const ggml_tensor * src : t->src) {
                    scan(src);
                }
            };
        for (int i = 0; i < source->n_nodes && valid; ++i) {
            scan(source->nodes[i]);
        }
        if (!valid) {
            snapshots.clear();
            return false;
        }
        if (snapshots.empty()) {
            reason = "HTP_PRELOAD_NO_WEIGHTS";
            return false;
        }
        return true;
    }

    // Does not dereference the original RPC graph: suitable for the dedicated
    // asynchronous worker. Caller serializes HTP access with run()/KV_SYNC.
    bool preload_weights(const std::vector<ggml_tensor> & snapshots,
                         ggml_backend_t source_backend,
                         std::string & reason,
                         weight_preload_stats & stats) {
        reason.clear();
        stats = {};
        if (backend_ == nullptr || source_backend == nullptr ||
                snapshots.empty()) {
            reason = "HTP_PRELOAD_INVALID_SOURCE";
            return false;
        }
        std::vector<const ggml_tensor *> missing;
        for (const ggml_tensor & snapshot : snapshots) {
            const std::string key = storage_key(&snapshot, false);
            if (persistent_.find(key) != persistent_.end()) {
                ++stats.reused_weights;
            } else if (has_model_weight(&snapshot)) {
                ++stats.reused_weights;
                ++stats.model_hits;
            } else {
                missing.push_back(&snapshot);
            }
        }
        if (missing.empty()) {
            return true;
        }

        // Wait for any earlier GPU weight uploads before copying to HTP.
        const int64_t sync_begin_us = ggml_time_us();
        ggml_backend_synchronize(source_backend);
        stats.sync_ms = (ggml_time_us() - sync_begin_us) / 1000.0;

        const int64_t copy_begin_us = ggml_time_us();
        for (const ggml_tensor * src : missing) {
            if (persistent_copy(src, false, reason) == nullptr) {
                stats.copy_ms = (ggml_time_us() - copy_begin_us) / 1000.0;
                return false;
            }
            ++stats.new_weights;
            stats.new_bytes += ggml_nbytes(src);
        }
        stats.copy_ms = (ggml_time_us() - copy_begin_us) / 1000.0;
        return true;
    }

    // Legacy synchronous test remains available for A/B comparisons.
    bool preload_weights(const ggml_cgraph * source,
                         ggml_backend_t source_backend,
                         std::string & reason,
                         weight_preload_stats & stats) {
        std::vector<ggml_tensor> snapshots;
        if (!capture_weight_sources(source, snapshots, reason)) {
            stats = {};
            return false;
        }
        return preload_weights(snapshots, source_backend, reason, stats);
    }

    // A separate HTP graph is registered for each PC Chunk UID. Its topology,
    // KV views, op_params and input destinations remain fixed for the RUN.
    // Different graphs share a preallocated HTP activation arena because
    // HTP execution is serialized (no compute/prepare overlap on that arena).
    //
    // Caller locks HTP before graph_compute_mutex. Only use registered source
    // graphs for which model weights have already been made resident.
    bool register_chunk(uint64_t uid, const ggml_cgraph * source,
                        const ggml_tensor * output,
                        std::string & reason, double & prepare_ms,
                        size_t & arena_bytes, bool & arena_reused) {
        reason.clear();
        prepare_ms = 0.0;
        arena_bytes = 0;
        arena_reused = false;
        if (uid == 0 || source == nullptr || source->n_nodes <= 0 ||
                output == nullptr || backend_ == nullptr ||
                registered_graphs_.size() >= 256) {
            reason = "HTP_FIXED_REGISTER_INVALID";
            return false;
        }
        if (registered_graphs_.count(uid)) {
            reason = "HTP_FIXED_DUPLICATE_UID";
            return false;
        }
        const int64_t begin_us = ggml_time_us();
        // Never snapshot a weight that the PC has not finished uploading.
        // The existing async preload/legacy execution remains the fallback.
        std::unordered_set<const ggml_tensor *> visited;
        bool weights_ready = true;
        std::function<void(const ggml_tensor *)> check =
            [&](const ggml_tensor * t) {
            if (t == nullptr || !visited.insert(t).second) { return; }
            if (t->op == GGML_OP_NONE && t->view_src == nullptr &&
                    is_weight(t) && !is_kv(t) &&
                    !has_model_weight(t) &&
                    persistent_.count(storage_key(t, false)) == 0) {
                weights_ready = false;
            }
            if (t->view_src != nullptr) { check(t->view_src); }
            for (const ggml_tensor * src : t->src) { check(src); }
        };
        for (int i = 0; i < source->n_nodes; ++i) { check(source->nodes[i]); }
        if (!weights_ready) {
            reason = "HTP_FIXED_WEIGHTS_NOT_RESIDENT";
            return false;
        }

        auto prepared = std::make_unique<registered_graph>();
        prepared->source = source;
        prepared->source_output = output;
        const size_t n_tensors = source->visited_hash_set.size + 64;
        const size_t mem_bytes =
            ggml_tensor_overhead() * n_tensors * 2 +
            ggml_graph_overhead_custom(source->size, false) + 4096;
        ggml_init_params params = {mem_bytes, nullptr, true};
        prepared->ctx.reset(ggml_init(params));
        if (!prepared->ctx) {
            reason = "HTP_FIXED_CONTEXT_ALLOC";
            return false;
        }

        std::unordered_map<const ggml_tensor *, ggml_tensor *> mapped;
        bool valid = true;
        std::function<ggml_tensor *(const ggml_tensor *)> mirror =
            [&](const ggml_tensor * t) -> ggml_tensor * {
            if (t == nullptr || !valid) { return nullptr; }
            const auto found = mapped.find(t);
            if (found != mapped.end()) { return found->second; }
            const bool kv = is_kv(t);
            if (t->op == GGML_OP_NONE && t->view_src == nullptr &&
                    (is_weight(t) || kv)) {
                // KV storage is allocated during registration, but its initial
                // OpenCL contents are copied at first compute. PC may still
                // reset/populate canonical KV after TASK_REGISTER.
                ggml_tensor * cached = persistent_copy(
                    t, kv, reason, nullptr, !kv);
                if (cached == nullptr) { valid = false; return nullptr; }
                mapped.emplace(t, cached);
                if (kv) {
                    prepared->kv_sources.emplace_back(storage_key(t, true), t);
                }
                return cached;
            }
            ggml_tensor * copy = ggml_dup_tensor(prepared->ctx.get(), t);
            if (copy == nullptr) {
                reason = "HTP_FIXED_DUP_TENSOR";
                valid = false;
                return nullptr;
            }
            mapped.emplace(t, copy);
            copy->op = t->op;
            copy->flags = t->flags;
            std::memcpy(copy->nb, t->nb, sizeof(copy->nb));
            std::memcpy(copy->op_params, t->op_params,
                        sizeof(copy->op_params));
            ggml_set_name(copy, t->name);
            if (t->view_src != nullptr) {
                copy->view_src = mirror(t->view_src);
                copy->view_offs = t->view_offs;
                if (copy->view_src == nullptr) {
                    valid = false;
                    return nullptr;
                }
            }
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (t->src[i] == nullptr) { continue; }
                copy->src[i] = mirror(t->src[i]);
                if (copy->src[i] == nullptr) {
                    valid = false;
                    return nullptr;
                }
            }
            if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
                prepared->inputs.push_back({
                    t, copy, t->buffer, t->data
                });
            }
            return copy;
        };
        ggml_cgraph * graph = ggml_new_graph_custom(
            prepared->ctx.get(), source->size, false);
        if (graph == nullptr) {
            reason = "HTP_FIXED_GRAPH_ALLOC";
            return false;
        }
        prepared->graph = graph;
        for (int i = 0; i < source->n_nodes && valid; ++i) {
            ggml_tensor * cloned = mirror(source->nodes[i]);
            if (cloned == nullptr) { break; }
            ggml_build_forward_expand(graph, cloned);
        }
        auto out = mapped.find(output);
        if (!valid || out == mapped.end() || graph->n_nodes == 0) {
            if (reason.empty()) { reason = "HTP_FIXED_MIRROR_INCOMPLETE"; }
            return false;
        }
        prepared->output = out->second;
        if (!ggml_are_same_layout(prepared->output, output)) {
            reason = "HTP_FIXED_OUTPUT_LAYOUT";
            return false;
        }
        for (int i = 0; i < graph->n_nodes; ++i) {
            if (!ggml_backend_supports_op(backend_, graph->nodes[i])) {
                reason = std::string("HTP_FIXED_UNSUPPORTED_OP:") +
                    graph->nodes[i]->name;
                return false;
            }
        }
        // A SET_ROWS result must remain a VIEW of the same persistent KV.
        for (int i = 0; i < source->n_nodes; ++i) {
            const ggml_tensor * t = source->nodes[i];
            if (t->op != GGML_OP_SET_ROWS || t->src[2] == nullptr) { continue; }
            auto result = mapped.find(t);
            auto base = mapped.find(t->src[2]);
            if (result == mapped.end() || base == mapped.end() ||
                    result->second->view_src == nullptr) {
                reason = "HTP_FIXED_SET_ROWS_VIEW";
                return false;
            }
        }

        // Plan fixed offsets in context allocation order. Views get their
        // canonical parent's address, not independent arena allocations.
        const auto buft = ggml_backend_get_default_buffer_type(backend_);
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            reason = "HTP_FIXED_BAD_ALIGNMENT";
            return false;
        }
        size_t offset = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(prepared->ctx.get());
             t != nullptr;
             t = ggml_get_next_tensor(prepared->ctx.get(), t)) {
            if (t->view_src != nullptr) {
                prepared->views.push_back(t);
            } else if (t->data == nullptr) {
                const size_t bytes = ggml_backend_buft_get_alloc_size(buft, t);
                if (offset > SIZE_MAX - (alignment - 1) ||
                        bytes > SIZE_MAX - offset - (alignment - 1)) {
                    reason = "HTP_FIXED_SIZE_OVERFLOW";
                    return false;
                }
                offset = (offset + alignment - 1) & ~(alignment - 1);
                prepared->roots.push_back({ t, offset });
                offset += bytes;
            }
        }
        if (offset == 0 || offset > SIZE_MAX - alignment) {
            reason = "HTP_FIXED_NO_ACTIVATION_STORAGE";
            return false;
        }
        const size_t needed = offset + alignment;
        registered_arena * chosen = nullptr;
        for (auto & candidate : arenas_) {
            if (candidate->capacity >= needed &&
                    (chosen == nullptr ||
                     candidate->capacity < chosen->capacity)) {
                chosen = candidate.get();
            }
        }
        if (chosen == nullptr) {
            // Power-of-two size class preserves addresses of previously
            // registered graphs: a larger tail never relocates an active plan.
            size_t capacity = 4096;
            while (capacity < needed && capacity <= SIZE_MAX / 2) {
                capacity *= 2;
            }
            if (capacity < needed ||
                    capacity > ggml_backend_buft_get_max_size(buft)) {
                reason = "HTP_FIXED_ARENA_SIZE_LIMIT";
                return false;
            }
            auto next = std::make_unique<registered_arena>();
            next->buffer.reset(ggml_backend_buft_alloc_buffer(buft, capacity));
            if (!next->buffer) {
                reason = "HTP_FIXED_ARENA_ALLOC_FAILED";
                return false;
            }
            next->capacity = capacity;
            chosen = next.get();
            arenas_.push_back(std::move(next));
        } else {
            arena_reused = true;
        }
        prepared->arena = chosen;
        arena_bytes = chosen->capacity;
        const size_t base = reinterpret_cast<size_t>(
            ggml_backend_buffer_get_base(chosen->buffer.get()));
        if (base == 0) {
            reason = "HTP_FIXED_ARENA_NO_BASE";
            return false;
        }
        const size_t padding = (alignment - (base & (alignment - 1))) &
            (alignment - 1);
        for (const auto & binding : prepared->roots) {
            ggml_tensor * t = binding.first;
            if (padding > chosen->capacity ||
                    binding.second > chosen->capacity - padding ||
                    ggml_backend_buft_get_alloc_size(buft, t) >
                        chosen->capacity - padding - binding.second) {
                reason = "HTP_FIXED_ARENA_BOUNDS";
                return false;
            }
            if (ggml_backend_tensor_alloc(chosen->buffer.get(), t,
                    reinterpret_cast<void *>(
                        base + padding + binding.second)) !=
                    GGML_STATUS_SUCCESS) {
                reason = "HTP_FIXED_TENSOR_BIND";
                return false;
            }
        }
        // Registration is allowed to encounter a VIEW before its parent in
        // metadata order. Resolve views recursively in dependency order.
        std::unordered_set<ggml_tensor *> visiting;
        std::function<bool(ggml_tensor *)> init_view =
            [&](ggml_tensor * t) {
            if (t->buffer != nullptr && t->data != nullptr) { return true; }
            if (t->view_src == nullptr || !visiting.insert(t).second) {
                return false;
            }
            bool ok = init_view(t->view_src) &&
                ggml_backend_view_init(t) == GGML_STATUS_SUCCESS;
            visiting.erase(t);
            return ok;
        };
        for (ggml_tensor * t : prepared->views) {
            if (!init_view(t)) {
                reason = "HTP_FIXED_VIEW_BIND";
                return false;
            }
        }
        for (const auto & item : prepared->inputs) {
            if (item.source->buffer == nullptr ||
                    item.source->data == nullptr ||
                    item.target->buffer == nullptr ||
                    !ggml_is_contiguous(item.source)) {
                reason = std::string("HTP_FIXED_INPUT_INVALID:") +
                    item.source->name;
                return false;
            }
        }
        for (int i = 0; i < source->n_nodes; ++i) {
            const ggml_tensor * op = source->nodes[i];
            if (op->op != GGML_OP_SET_ROWS || op->src[2] == nullptr) { continue; }
            const auto result = mapped.find(op);
            const auto kv = mapped.find(op->src[2]);
            if (result == mapped.end() || kv == mapped.end() ||
                    result->second->data != kv->second->data ||
                    result->second->buffer != kv->second->buffer) {
                reason = "HTP_FIXED_KV_ALIAS";
                return false;
            }
        }
        // High bit reserves a dedicated backend graph-cache namespace for
        // persistent fixed Chunk graphs. Never reuse within server lifetime.
        if (next_fixed_uid_ == 0 ||
                next_fixed_uid_ >= (UINT64_C(1) << 63)) {
            reason = "HTP_FIXED_UID_EXHAUSTED";
            return false;
        }
        graph->uid = (UINT64_C(1) << 63) | next_fixed_uid_++;
        // Compile fused HTP opnodes and fixed kernel parameters now, not
        // during the first Chunk compute. Every referenced Tensor address is
        // already bound to either persistent KV/weights or the arena pool.
        const auto reg = ggml_backend_dev_backend_reg(
            ggml_backend_get_device(backend_));
        using compile_fn = bool (*)(ggml_backend_t, ggml_cgraph *);
        auto compile = reg != nullptr ? reinterpret_cast<compile_fn>(
            ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_hexagon_precompile_fixed_graph")) :
            nullptr;
        if (compile == nullptr || !compile(backend_, graph)) {
            reason = "HTP_FIXED_PLAN_PRECOMPILE";
            return false;
        }
        registered_graphs_.emplace(uid, std::move(prepared));
        prepare_ms = (ggml_time_us() - begin_us) / 1000.0;
        return true;
    }

    bool has_registered_chunk(uint64_t uid) const {
        return registered_graphs_.count(uid) != 0;
    }

    bool run_registered_chunk(uint64_t uid, ggml_cgraph * source,
                              ggml_tensor * output, std::string & reason,
                              double & stage_ms, double & compute_ms,
                              double & output_ms,
                              stage_profile_stats * profile = nullptr,
                              const ggml_tensor * ab_source = nullptr,
                              std::vector<float> * ab_input_snapshot = nullptr,
                              double * ab_capture_ms = nullptr) {
        reason.clear();
        stage_ms = compute_ms = output_ms = 0.0;
        if (profile != nullptr) { *profile = {}; }
        if ((ab_source == nullptr) != (ab_input_snapshot == nullptr) ||
                (ab_capture_ms != nullptr && ab_input_snapshot == nullptr)) {
            reason = "HTP_FIXED_AB_INCOMPLETE_SNAPSHOT_CONTRACT";
            return false;
        }
        if (ab_input_snapshot != nullptr) {
            ab_input_snapshot->clear();
        }
        if (ab_capture_ms != nullptr) { *ab_capture_ms = 0.0; }
        const auto it = registered_graphs_.find(uid);
        if (it == registered_graphs_.end()) {
            reason = "HTP_FIXED_UID_NOT_FOUND";
            return false;
        }
        registered_graph & item = *it->second;
        if (item.source != source || item.source_output != output) {
            reason = "HTP_FIXED_SOURCE_CHANGED";
            return false;
        }
        const int64_t start_us = ggml_time_us();
        // Keep canonical OpenCL KV writeback target fresh and defer the first
        // KV upload until the producer's runtime OpenCL writes are complete.
        for (const auto & binding : item.kv_sources) {
            const auto found = persistent_.find(binding.first);
            if (found == persistent_.end() ||
                    found->second->tensor == nullptr) {
                reason = "HTP_FIXED_KV_GONE";
                return false;
            }
            found->second->original = binding.second;
            if (deferred_kv_.count(binding.first)) {
                const int64_t t0 = profile != nullptr ? ggml_time_us() : 0;
                ggml_backend_tensor_copy(binding.second,
                                         found->second->tensor);
                if (profile != nullptr) {
                    profile->kv_bind_ms +=
                        (ggml_time_us() - t0) / 1000.0;
                    ++profile->kv_new;
                }
                deferred_kv_.erase(binding.first);
            } else if (profile != nullptr) {
                ++profile->kv_reused;
            }
        }
        if (profile != nullptr) {
            profile->persistent_bind_ms = profile->kv_bind_ms;
            profile->graph_nodes = static_cast<size_t>(item.graph->n_nodes);
            profile->input_tensors = item.inputs.size();
        }
        const int64_t copy_begin = ggml_time_us();
        const ggml_tensor * htp_snapshot_target = nullptr;
        for (const auto & in : item.inputs) {
            if (in.source->data != in.source_data ||
                    in.source->buffer != in.source_buffer ||
                    !ggml_are_same_layout(in.source, in.target)) {
                reason = "HTP_FIXED_INPUT_BINDING_DRIFT";
                return false;
            }
            ggml_backend_tensor_copy(in.source, in.target);
            if (ab_input_snapshot != nullptr && in.source == ab_source) {
                if (htp_snapshot_target != nullptr) {
                    reason = "HTP_FIXED_AB_MULTIPLE_STAGE_INPUTS";
                    return false;
                }
                htp_snapshot_target = in.target;
            }
        }
        if (ab_input_snapshot != nullptr) {
            // Read exactly what the baseline HTP Graph will consume.
            // Tensor inputs can be aliased/reused by the legacy Graph,
            // so this must happen BEFORE the first compute.
            if (htp_snapshot_target == nullptr ||
                    ab_source->type != GGML_TYPE_F32 ||
                    htp_snapshot_target->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(htp_snapshot_target) ||
                    !ggml_is_contiguous(ab_source) ||
                    !ggml_are_same_layout(ab_source,
                                          htp_snapshot_target) ||
                    ggml_nbytes(htp_snapshot_target) == 0 ||
                    ggml_nbytes(htp_snapshot_target) >
                        ggml_phone_owned::k_max_activation_bytes) {
                reason = "HTP_FIXED_AB_STAGE_INPUT_NOT_FOUND_OR_INVALID";
                return false;
            }
            const size_t bytes = ggml_nbytes(htp_snapshot_target);
            ab_input_snapshot->resize(bytes / sizeof(float));
            const int64_t capture_begin_us = ggml_time_us();
            ggml_backend_synchronize(backend_);
            ggml_backend_tensor_get(htp_snapshot_target,
                                    ab_input_snapshot->data(), 0, bytes);
            if (ab_capture_ms != nullptr) {
                *ab_capture_ms =
                    (ggml_time_us() - capture_begin_us) / 1000.0;
            }
            for (float x : *ab_input_snapshot) {
                if (!std::isfinite(x)) {
                    reason = "HTP_FIXED_AB_NONFINITE_BASELINE_INPUT";
                    return false;
                }
            }
        }
        const int64_t compute_begin = ggml_time_us();
        stage_ms = (compute_begin - start_us) / 1000.0;
        if (profile != nullptr) {
            profile->input_copy_ms =
                (compute_begin - copy_begin) / 1000.0;
            profile->other_ms = std::max(0.0, stage_ms -
                profile->input_copy_ms - profile->persistent_bind_ms);
        }
        if (ggml_backend_graph_compute(backend_, item.graph) !=
                GGML_STATUS_SUCCESS) {
            reason = "HTP_FIXED_GRAPH_COMPUTE";
            return false;
        }
        ggml_backend_synchronize(backend_);
        const int64_t compute_end = ggml_time_us();
        compute_ms = (compute_end - compute_begin) / 1000.0;
        ggml_backend_tensor_copy(item.output, output);
        output_ms = (ggml_time_us() - compute_end) / 1000.0;
        return true;
    }

    // Invalidate backend plans BEFORE releasing their referenced tensors/KV.
    // The HTP backend proc is optional for older libraries, so fixed-graph
    // registration is enabled only when that invalidation hook exists.
    bool fixed_graph_cache_supported() const {
        if (backend_ == nullptr) { return false; }
        const auto reg = ggml_backend_dev_backend_reg(
            ggml_backend_get_device(backend_));
        return reg != nullptr &&
            ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_hexagon_clear_fixed_graph_cache") != nullptr &&
            ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_hexagon_precompile_fixed_graph") != nullptr;
    }

    // Caller holds the server's single Phone graph-compute mutex. Only one
    // full-region execution is in progress at any moment, on either device.
    bool run(ggml_cgraph * source, ggml_tensor * output,
             std::string & reason, double & stage_ms,
             double & compute_ms, double & output_ms,
             stage_profile_stats * stage_profile = nullptr,
             uint64_t trace_run = 0, uint32_t trace_region = 0,
             int64_t trace_layer = -1, int64_t trace_chunk = -1) {
        reason.clear();
        stage_ms = compute_ms = output_ms = 0;
        if (stage_profile != nullptr) { *stage_profile = {}; }
        if (backend_ == nullptr || source == nullptr || output == nullptr) {
            reason = "MISSING_HTP_BACKEND_OR_GRAPH";
            return false;
        }
        if (source->n_nodes <= 0 || source->visited_hash_set.size == 0) {
            reason = "EMPTY_GRAPH";
            return false;
        }
        const bool trace = graph_prep_trace_enabled();
        const char * trace_backend = ggml_backend_name(backend_);
        const int64_t start_us = ggml_time_us();
        if (trace) {
            graph_prep_trace_mark("PREP", "LEGACY_PREP_BEGIN",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, start_us);
        }
        const size_t graph_size = source->size;
        const size_t n_tensors = source->visited_hash_set.size + 64;
        const size_t mem_bytes =
            ggml_tensor_overhead() * n_tensors * 2 +
            ggml_graph_overhead_custom(graph_size, false) + 4096;
        ggml_init_params params = {mem_bytes, nullptr, true};
        ggml_context_ptr ctx { ggml_init(params) };
        if (!ctx) {
            reason = "HTP_GRAPH_CONTEXT_ALLOC";
            return false;
        }
        const int64_t context_end_us = ggml_time_us();
        if (stage_profile != nullptr) {
            stage_profile->context_create_ms =
                (context_end_us - start_us) / 1000.0;
        }
        if (trace) {
            graph_prep_trace_span("PREP", "LEGACY_CONTEXT_CREATE",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, start_us, context_end_us, mem_bytes);
        }
        const int64_t mirror_begin_us =
            (stage_profile != nullptr || trace) ? context_end_us : 0;
        std::unordered_map<const ggml_tensor *, ggml_tensor *> mapped;
        std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> inputs;
        bool valid = true;
        std::function<ggml_tensor *(const ggml_tensor *)> mirror =
            [&](const ggml_tensor * t) -> ggml_tensor * {
            if (t == nullptr || !valid) {
                return nullptr;
            }
            const auto found = mapped.find(t);
            if (found != mapped.end()) {
                return found->second;
            }
            // Weight/KV allocation is persistent across different Chunk UIDs;
            // intermediate activations and per-Chunk inputs are not.
            if (t->op == GGML_OP_NONE && t->view_src == nullptr &&
                    (is_weight(t) || is_kv(t))) {
                const bool kv = is_kv(t);
                const int64_t bind_begin_us =
                    stage_profile != nullptr ? ggml_time_us() : 0;
                bool new_persistent = false;
                ggml_tensor * cached = persistent_copy(
                    t, kv, reason,
                    stage_profile != nullptr ? &new_persistent : nullptr);
                if (stage_profile != nullptr) {
                    const double bind_ms =
                        (ggml_time_us() - bind_begin_us) / 1000.0;
                    stage_profile->persistent_bind_ms += bind_ms;
                    if (kv) {
                        stage_profile->kv_bind_ms += bind_ms;
                        if (new_persistent) {
                            ++stage_profile->kv_new;
                        } else if (cached != nullptr) {
                            ++stage_profile->kv_reused;
                        }
                    } else {
                        stage_profile->weight_bind_ms += bind_ms;
                    }
                }
                if (cached == nullptr) {
                    valid = false;
                    return nullptr;
                }
                mapped.emplace(t, cached);
                return cached;
            }
            ggml_tensor * copy = ggml_dup_tensor(ctx.get(), t);
            if (copy == nullptr) {
                reason = "HTP_DUP_TENSOR";
                valid = false;
                return nullptr;
            }
            mapped.emplace(t, copy);
            copy->op = t->op;
            copy->flags = t->flags;
            std::memcpy(copy->nb, t->nb, sizeof(copy->nb));
            std::memcpy(copy->op_params, t->op_params,
                        sizeof(copy->op_params));
            ggml_set_name(copy, t->name);
            if (t->view_src != nullptr) {
                copy->view_src = mirror(t->view_src);
                copy->view_offs = t->view_offs;
                if (copy->view_src == nullptr) {
                    valid = false;
                    return nullptr;
                }
            }
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (t->src[i] == nullptr) {
                    continue;
                }
                copy->src[i] = mirror(t->src[i]);
                if (copy->src[i] == nullptr) {
                    valid = false;
                    return nullptr;
                }
            }
            if (t->op == GGML_OP_NONE && t->view_src == nullptr) {
                inputs.emplace_back(t, copy);
            }
            return copy;
        };
        ggml_cgraph * graph =
            ggml_new_graph_custom(ctx.get(), graph_size, false);
        if (graph == nullptr) {
            reason = "HTP_GRAPH_ALLOC";
            return false;
        }
        for (int i = 0; i < source->n_nodes && valid; ++i) {
            ggml_tensor * cloned = mirror(source->nodes[i]);
            if (cloned == nullptr) {
                break;
            }
            ggml_build_forward_expand(graph, cloned);
        }
        const auto out = mapped.find(output);
        if (!valid || out == mapped.end() || graph->n_nodes == 0) {
            if (reason.empty()) {
                reason = "HTP_GRAPH_MIRROR_INCOMPLETE";
            }
            return false;
        }
        const int64_t mirror_end_us = ggml_time_us();
        if (stage_profile != nullptr) {
            const double mirror_wall_ms =
                (mirror_end_us - mirror_begin_us) / 1000.0;
            stage_profile->graph_mirror_ms = std::max(
                0.0, mirror_wall_ms - stage_profile->persistent_bind_ms);
            stage_profile->graph_nodes = static_cast<size_t>(graph->n_nodes);
            stage_profile->input_tensors = inputs.size();
        }
        if (trace) {
            graph_prep_trace_span("PREP", "LEGACY_GRAPH_MIRROR",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, mirror_begin_us, mirror_end_us);
        }
        const int64_t alloc_begin_us =
            (stage_profile != nullptr || trace) ? mirror_end_us : 0;
        ggml_backend_buffer_ptr temporary {
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend_)
        };
        if (!temporary) {
            reason = "HTP_STAGE_BUFFER_ALLOC";
            return false;
        }
        const int64_t alloc_end_us = ggml_time_us();
        if (stage_profile != nullptr) {
            stage_profile->temporary_alloc_ms =
                (alloc_end_us - alloc_begin_us) / 1000.0;
        }
        if (trace) {
            graph_prep_trace_span("PREP", "LEGACY_TEMP_BUFFER_ALLOC",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, alloc_begin_us, alloc_end_us);
        }
        const int64_t input_begin_us =
            (stage_profile != nullptr || trace) ? alloc_end_us : 0;
        for (const auto & item : inputs) {
            if (item.first->data == nullptr || item.second->buffer == nullptr ||
                    !ggml_is_contiguous(item.first)) {
                reason = std::string("HTP_INPUT_INVALID:") + item.first->name;
                return false;
            }
            ggml_backend_tensor_copy(item.first, item.second);
        }
        const int64_t input_end_us = ggml_time_us();
        if (stage_profile != nullptr) {
            stage_profile->input_copy_ms =
                (input_end_us - input_begin_us) / 1000.0;
        }
        if (trace) {
            graph_prep_trace_span("PREP", "LEGACY_INPUT_COPY",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, input_begin_us, input_end_us);
        }
        const int64_t check_begin_us =
            (stage_profile != nullptr || trace) ? input_end_us : 0;
        for (int i = 0; i < graph->n_nodes; ++i) {
            const ggml_tensor * op = graph->nodes[i];
            if (!ggml_backend_supports_op(backend_, op)) {
                reason = std::string("HTP_OP_UNSUPPORTED:") + op->name +
                         ":" + ggml_op_desc(op);
                return false;
            }
        }
        const int64_t compute_begin_us = ggml_time_us();
        stage_ms = (compute_begin_us - start_us) / 1000.0;
        if (stage_profile != nullptr) {
            stage_profile->op_check_ms =
                (compute_begin_us - check_begin_us) / 1000.0;
            const double accounted_ms =
                stage_profile->context_create_ms +
                stage_profile->graph_mirror_ms +
                stage_profile->persistent_bind_ms +
                stage_profile->temporary_alloc_ms +
                stage_profile->input_copy_ms +
                stage_profile->op_check_ms;
            stage_profile->other_ms = std::max(0.0, stage_ms - accounted_ms);
        }
        if (trace) {
            graph_prep_trace_span("PREP", "LEGACY_OP_CHECK",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, check_begin_us, compute_begin_us);
            graph_prep_trace_span("PREP", "LEGACY_PREP_TOTAL",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, start_us, compute_begin_us);
            graph_prep_trace_mark("PREP", "GRAPH_READY", trace_backend,
                trace_run, trace_region, trace_layer, trace_chunk,
                compute_begin_us);
            graph_prep_trace_mark("COMPUTE", "NPU_COMPUTE_BEGIN",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, compute_begin_us);
        }
        if (ggml_backend_graph_compute(backend_, graph) !=
                GGML_STATUS_SUCCESS) {
            reason = "HTP_GRAPH_COMPUTE_FAILED";
            return false;
        }
        ggml_backend_synchronize(backend_);
        const int64_t compute_end_us = ggml_time_us();
        compute_ms = (compute_end_us - compute_begin_us) / 1000.0;
        if (trace) {
            graph_prep_trace_span("COMPUTE", "NPU_COMPUTE_SYNC",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, compute_begin_us, compute_end_us);
        }
        // ggml_set_rows(ctx, base_cache, updates, indices) creates a VIEW
        // of the base cache; legacy op source order is updates=src[0],
        // indices=src[1], base_cache=src[2]. The mirrored SET_ROWS must
        // therefore alias the HTP-owned persistent cache allocation, not
        // copy the output into the indices tensor after execution.
        for (int i = 0; i < source->n_nodes; ++i) {
            const ggml_tensor * op = source->nodes[i];
            if (op->op != GGML_OP_SET_ROWS || op->src[2] == nullptr) {
                continue;
            }
            const auto result = mapped.find(op);
            const auto base = mapped.find(op->src[2]);
            if (result == mapped.end() || base == mapped.end() ||
                    result->second->buffer != base->second->buffer ||
                    result->second->data != base->second->data) {
                reason = "HTP_SET_ROWS_KV_ALIAS_MISMATCH";
                return false;
            }
        }
        // Keep immutable OpenCL output allocation / P2C contract unchanged.
        if (!ggml_are_same_layout(out->second, output)) {
            reason = "HTP_OUTPUT_LAYOUT_MISMATCH";
            return false;
        }
        const int64_t output_copy_begin_us = trace ? ggml_time_us() : 0;
        ggml_backend_tensor_copy(out->second, output);
        const int64_t output_copy_end_us = ggml_time_us();
        output_ms = (output_copy_end_us - compute_end_us) / 1000.0;
        if (trace) {
            graph_prep_trace_span("COMPUTE", "OUTPUT_COPY",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, output_copy_begin_us, output_copy_end_us);
            graph_prep_trace_span("TOTAL", "LEGACY_CHUNK_TOTAL",
                trace_backend, trace_run, trace_region, trace_layer,
                trace_chunk, start_us, output_copy_end_us);
        }
        return true;
    }

    // Copy NPU-owned KV to the canonical RPC-visible OpenCL buffer exactly
    // once at the end of prefill, before legacy decode may use those layers.
    bool synchronize_kv(std::string & reason, size_t & n_bytes) {
        reason.clear();
        n_bytes = 0;
        if (backend_ == nullptr) {
            return true;
        }
        ggml_backend_synchronize(backend_);
        for (auto & [key, entry] : persistent_) {
            if (!entry->kv || deferred_kv_.count(key) != 0) {
                // Fixed Chunk registration allocates KV storage early.
                // A never-executed graph must not write uninitialized HTP
                // KV bytes back to the canonical OpenCL decode cache.
                continue;
            }
            if (entry->tensor == nullptr || entry->original == nullptr ||
                    entry->original->buffer == nullptr ||
                    !ggml_are_same_layout(entry->tensor, entry->original)) {
                reason = "HTP_KV_SNAPSHOT_INVALID";
                return false;
            }
            // The RPC graph owns this mutable OpenCL KV tensor. We keep
            // only a const view for identity/layout checks, but this is the
            // explicit end-of-prefill writeback destination.
            ggml_backend_tensor_copy(entry->tensor,
                                     const_cast<ggml_tensor *>(entry->original));
            n_bytes += ggml_nbytes(entry->tensor);
        }
        return true;
    }

    void reset_kv() {
        // This is called at a new RUN boundary while HTP and Graph locks are
        // held. Cached Hexagon nodes point to the per-Chunk tensor metadata.
        const auto reg = backend_ != nullptr ?
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_)) :
            nullptr;
        if (reg != nullptr) {
            using clear_fn = void (*)(ggml_backend_t);
            auto clear = reinterpret_cast<clear_fn>(
                ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_hexagon_clear_fixed_graph_cache"));
            if (clear != nullptr) { clear(backend_); }
        }
        registered_graphs_.clear();
        owned_graphs_.clear();  // Hexagon cached nodes already invalidated.
        owned_kv_.clear();      // Drop layer references before the arena.
        owned_session_scratch_.reset();
        owned_session_scratch_run_id_ = 0;
        owned_scratch_live_bytes_ = 0;
        owned_scratch_peak_bytes_ = 0;
        deferred_kv_.clear();
        for (auto it = persistent_.begin(); it != persistent_.end();) {
            it = it->second->kv ? persistent_.erase(it) : ++it;
        }
        // Keep standalone scratch arenas resident across RUNs; only graph
        // metadata and per-Prompt KV are invalidated. Their addresses stay
        // stable until server teardown.
    }

    bool has_backend() const { return backend_ != nullptr; }

private:
    struct persistent_tensor {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        ggml_tensor * tensor = nullptr;
        const ggml_tensor * original = nullptr;
        bool kv = false;
    };

    static bool is_weight(const ggml_tensor * t) {
        if (t == nullptr) { return false; }
        return std::strstr(t->name, ".weight") != nullptr ||
               std::strstr(t->name, ".bias") != nullptr ||
               ggml_is_quantized(t->type);
    }

    static bool is_kv(const ggml_tensor * t) {
        if (t == nullptr) { return false; }
        return std::strstr(t->name, "cache_k_l") != nullptr ||
               std::strstr(t->name, "cache_v_l") != nullptr;
    }

    static std::string model_weight_key(const ggml_tensor * t) {
        // Meta RPC may namespace a weight leaf as
        // "Meta(CPU,RPC0)#blk.19.attn_q.weight", whereas the local GGUF
        // loader returns "blk.19.attn_q.weight". Match the canonical
        // layer-scoped suffix, but still require equal type and layout.
        const std::string name(t->name);
        const size_t at = name.find("blk.");
        std::string key = "MODEL:";
        key += at == std::string::npos ? name : name.substr(at);
        key += ":" + std::to_string(static_cast<int>(t->type));
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            key += ":" + std::to_string(t->ne[d]);
        }
        return key;
    }

    bool has_model_weight(const ggml_tensor * t) const {
        if (!is_weight(t) || is_kv(t)) { return false; }
        const auto it = model_weights_.find(model_weight_key(t));
        // GGUF weight metadata must have the same canonical layout as
        // the first RPC Graph's original tensor, or fall back to copying.
        return it != model_weights_.end() &&
            ggml_are_same_layout(it->second->tensor, t);
    }

    static std::string storage_key(const ggml_tensor * t, bool kv) {
        const size_t buffer = reinterpret_cast<size_t>(t->buffer);
        const size_t data = reinterpret_cast<size_t>(t->data);
        return std::string(kv ? "KV:" : "W:") +
               std::to_string(buffer) + ":" + std::to_string(data) +
               ":" + std::to_string(static_cast<int>(t->type)) +
               ":" + std::to_string(t->ne[0]) +
               ":" + std::to_string(t->ne[1]) +
               ":" + std::to_string(t->ne[2]) +
               ":" + std::to_string(t->ne[3]);
    }

    ggml_tensor * persistent_copy(const ggml_tensor * src, bool kv,
                                  std::string & reason,
                                  bool * created = nullptr,
                                  bool initialize_from_source = true) {
        if (created != nullptr) { *created = false; }
        if (src->buffer == nullptr || src->data == nullptr ||
                !ggml_is_contiguous(src)) {
            reason = std::string("HTP_PERSISTENT_SOURCE_INVALID:") + src->name;
            return nullptr;
        }
        const std::string key = storage_key(src, kv);
        const auto found = persistent_.find(key);
        if (found != persistent_.end()) {
            if (kv) {
                found->second->original = src;
            }
            return found->second->tensor;
        }
        if (!kv && has_model_weight(src)) {
            return model_weights_.at(model_weight_key(src))->tensor;
        }
        auto entry = std::make_unique<persistent_tensor>();
        ggml_init_params params = {
            ggml_tensor_overhead() * 4, nullptr, true
        };
        entry->ctx.reset(ggml_init(params));
        if (!entry->ctx) {
            reason = "HTP_PERSISTENT_CTX_ALLOC";
            return nullptr;
        }
        entry->tensor = ggml_dup_tensor(entry->ctx.get(), src);
        if (!entry->tensor) {
            reason = "HTP_PERSISTENT_DUP";
            return nullptr;
        }
        std::memcpy(entry->tensor->nb, src->nb,
                    sizeof(entry->tensor->nb));
        ggml_set_name(entry->tensor, src->name);
        const auto dev = ggml_backend_get_device(backend_);
        ggml_backend_buffer_type_t buft =
            ggml_backend_dev_buffer_type(dev);
        if (!kv && ggml_is_quantized(src->type)) {
            if (repack_buft_ == nullptr) {
                reason = "HTP_QUANT_REPACK_UNAVAILABLE";
                return nullptr;
            }
            buft = repack_buft_;
        }
        entry->buffer.reset(
            ggml_backend_alloc_ctx_tensors_from_buft(
                entry->ctx.get(), buft));
        if (!entry->buffer) {
            reason = "HTP_PERSISTENT_BUFFER_ALLOC";
            return nullptr;
        }
        if (!kv) {
            ggml_backend_buffer_set_usage(
                entry->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        if (initialize_from_source) {
            ggml_backend_tensor_copy(src, entry->tensor);
        } else if (kv) {
            deferred_kv_.insert(key);
        }
        // Weight preload may use a detached, short-lived metadata snapshot.
        // Only KV needs the canonical OpenCL destination for final sync.
        entry->original = kv ? src : nullptr;
        entry->kv = kv;
        ggml_tensor * result = entry->tensor;
        persistent_.emplace(key, std::move(entry));
        if (created != nullptr) { *created = true; }
        return result;
    }

    struct registered_input {
        const ggml_tensor * source = nullptr;
        ggml_tensor * target = nullptr;
        ggml_backend_buffer_t source_buffer = nullptr;
        const void * source_data = nullptr;
    };
    struct registered_arena {
        ggml_backend_buffer_ptr buffer;
        size_t capacity = 0;
    };
    struct registered_graph {
        ggml_context_ptr ctx;
        ggml_cgraph * graph = nullptr;
        const ggml_cgraph * source = nullptr;
        const ggml_tensor * source_output = nullptr;
        ggml_tensor * output = nullptr;
        registered_arena * arena = nullptr;
        std::vector<registered_input> inputs;
        std::vector<std::pair<std::string, const ggml_tensor *>> kv_sources;
        std::vector<std::pair<ggml_tensor *, size_t>> roots;
        std::vector<ggml_tensor *> views;
    };
    // Arenas are declared BEFORE graph entries so graphs are destroyed first
    // in the C++ destruction sequence; HTP weights/KV outlive the entries.
    std::vector<std::unique_ptr<registered_arena>> arenas_;
    std::unordered_map<uint64_t, std::unique_ptr<registered_graph>>
        registered_graphs_;
    std::unordered_set<std::string> deferred_kv_;
    uint64_t next_fixed_uid_ = 1;

    ggml_backend_t backend_ = nullptr;  // non-owning; RPC server owns it
    ggml_backend_buffer_type_t repack_buft_ = nullptr;
    std::unordered_map<std::string, std::unique_ptr<persistent_tensor>>
        persistent_;
    // Dedicated model-lifetime cache, never reset by a new Prompt.
    std::unordered_map<std::string, std::unique_ptr<persistent_tensor>>
        model_weights_;

    struct owned_layer_kv {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        // Private or session-shared scratch outlives all fixed-UID Chunk
        // graph entries. Immutable weights and persistent F16 KV never alias.
        std::shared_ptr<ggml_backend_buffer> scratch_buffer;
        ggml_phone_owned::region_plan plan {};
        uint32_t next_chunk = 0;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        // Graphless mode owns the imported canonical OpenCL K/V metadata;
        // PC still owns the underlying physical buffers until RUN END.
        ggml_context_ptr canonical_ctx;
        bool graphless_identity_slots = false;
        bool htp_only_prefill = false;
        // Legacy mode uses non-owning RPC Graph leaf pointers instead.
        const ggml_tensor * canonical_k = nullptr;
        const ggml_tensor * canonical_v = nullptr;
    };
    // Caller owns the HTP Session lock. Precompile-time side inputs can be
    // overwritten by subsequent Chunk Graph registrations and executions
    // after scratch reuse, even though graph nodes retain fixed addresses.
    bool refresh_owned_chunk_side_inputs(
            const ggml_phone_owned::region_plan & plan, uint32_t chunk,
            const ggml_phone_qwen3::graph_result & g,
            std::string & reason) {
        if (!g.positions || !g.k_indices || !g.v_indices || !g.mask ||
                !g.positions->buffer || !g.k_indices->buffer ||
                !g.v_indices->buffer || !g.mask->buffer) {
            reason = "PHONE_OWNED_HTP_SIDE_INPUTS_NOT_ALLOCATED";
            return false;
        }
        ggml_phone_qwen3::side_inputs side {};
        const char * why = "NONE";
        if (!ggml_phone_qwen3::make_side_inputs(plan, chunk, side, why)) {
            reason = std::string("PHONE_OWNED_HTP_SIDE_INPUTS:") + why;
            return false;
        }
        const size_t position_bytes =
            side.positions.size() * sizeof(int32_t);
        const size_t index_bytes =
            side.k_indices.size() * sizeof(int64_t);
        const size_t mask_bytes =
            side.causal_mask_f16.size() * sizeof(uint16_t);
        if (side.v_indices.size() != side.k_indices.size() ||
                ggml_nbytes(g.positions) != position_bytes ||
                ggml_nbytes(g.k_indices) != index_bytes ||
                ggml_nbytes(g.v_indices) != index_bytes ||
                ggml_nbytes(g.mask) != mask_bytes) {
            reason = "PHONE_OWNED_HTP_SIDE_INPUT_LAYOUT_CHANGED";
            return false;
        }
        ggml_backend_tensor_set(
            g.positions, side.positions.data(), 0, position_bytes);
        ggml_backend_tensor_set(
            g.k_indices, side.k_indices.data(), 0, index_bytes);
        ggml_backend_tensor_set(
            g.v_indices, side.v_indices.data(), 0, index_bytes);
        ggml_backend_tensor_set(
            g.mask, side.causal_mask_f16.data(), 0, mask_bytes);
        return true;
    }

    struct owned_chunk_graph {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buffer;
        ggml_phone_qwen3::graph_result built {};
        const ggml_tensor * canonical_k_indices = nullptr;
        const ggml_tensor * canonical_v_indices = nullptr;
    };
    // Stable, run-scoped arena for this executor/session. Declare before KV
    // and graph maps so cached nodes are cleared first, then graph metadata,
    // then layer references, then the arena itself. No cross-session sharing.
    std::shared_ptr<ggml_backend_buffer> owned_session_scratch_;
    uint64_t owned_session_scratch_run_id_ = 0;
    std::map<std::pair<uint64_t, uint32_t>,
             std::unique_ptr<owned_layer_kv>> owned_kv_;
    std::map<std::tuple<uint64_t, uint32_t, uint32_t>,
             std::unique_ptr<owned_chunk_graph>> owned_graphs_;
    uint64_t next_owned_uid_ = 1;
    // Session-local sum across the distinct Region scratch buffers.
    // All accesses occur with the executor's owning HTP Session lock held.
    size_t owned_scratch_live_bytes_ = 0;
    size_t owned_scratch_peak_bytes_ = 0;
};

}  // namespace ggml_phone_npu_serial

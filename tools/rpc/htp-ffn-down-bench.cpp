// Isolated Qwen3-32B projection HTP diagnostic (default: FFN-down + residual).
// Usage: htp-ffn-down-bench q4_k|q6_k [tokens=192] [repeats=10] [role=ffn_down] [kc=0]
// kc=0 or full K preserves the original graph; smaller kc is an opt-in graph-level K-split diagnostic.
// Split at quantization-block boundaries, use strided activation views, and accumulate in FP32.
// Roles match the real Qwen3-32B projection shapes; preserve fused residual
// ADD for attn_output and ffn_down. No change to production kernels.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) { throw std::runtime_error(message); }
}

static float random_value(uint32_t & state, float scale) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (float(state >> 8) / 16777216.0f * 2.0f - 1.0f) * scale;
}

struct projection_case {
    const char * role;
    int64_t k;
    int64_t n;
    bool residual;
};

static constexpr projection_case projections[] = {
    {"attn_q",       5120,  8192, false},
    {"attn_k",       5120,  1024, false},
    {"attn_v",       5120,  1024, false},
    {"attn_output",  8192,  5120, true},
    {"ffn_gate",     5120, 25600, false},
    {"ffn_up",       5120, 25600, false},
    {"ffn_down",    25600,  5120, true},
};

int main(int argc, char ** argv) {
    try {
        if (argc < 2 || argc > 6 ||
                (std::strcmp(argv[1], "q4_k") && std::strcmp(argv[1], "q6_k"))) {
            std::fprintf(stderr, "usage: %s q4_k|q6_k [tokens=192] [repeats=10] [attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down] [kc=0]\n", argv[0]);
            return 2;
        }
        const ggml_type type = std::strcmp(argv[1], "q4_k") == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
        const int64_t m = argc > 2 ? std::stoll(argv[2]) : 192;
        const int repeats = argc > 3 ? std::stoi(argv[3]) : 10;
        const char * role = argc > 4 ? argv[4] : "ffn_down";
        const projection_case * p = nullptr;
        for (const auto & candidate : projections) {
            if (std::strcmp(candidate.role, role) == 0) { p = &candidate; break; }
        }
        check(p != nullptr, "unknown projection role");
        const int64_t k = p->k, n = p->n;
        const bool add_residual = p->residual;
        std::fprintf(stderr, "[HTP_PROJ_BENCH] role=%s type=%s M=%lld K=%lld N=%lld residual=%d\n",
                     role, argv[1], (long long)m, (long long)k, (long long)n, int(add_residual));
        check(m >= 1 && m <= 512 && repeats >= 1 && repeats <= 100, "invalid tokens/repeats");
        const int64_t requested_kc = argc > 5 ? std::stoll(argv[5]) : 0;
        const int64_t kc = requested_kc == 0 ? k : requested_kc;
        check(kc > 0 && kc <= k && k % kc == 0 && kc % ggml_blck_size(type) == 0,
              "kc must divide K and align to the quantization block size");
        const int n_splits = int(k / kc);
        check(n_splits <= 10, "at most 10 K segments in diagnostic");
        check(n_splits == 1 || std::strcmp(role, "ffn_down") == 0, "K-split only supported for ffn_down diagnostic");
        std::fprintf(stderr, "[HTP_KSPLIT_BENCH] phase=CONFIG role=%s type=%s M=%lld K=%lld N=%lld kc=%lld splits=%d act_stride_bytes=%lld accum=f32\n",
                     role, argv[1], (long long)m, (long long)k, (long long)n,
                     (long long)kc, n_splits, (long long)(k*sizeof(float)));

        ggml_backend_load_all();
        ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
        check(dev != nullptr, "HTP0 not found; no CPU fallback");
        using backend_ptr = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
        backend_ptr backend(ggml_backend_dev_init(dev, nullptr), ggml_backend_free);
        check(bool(backend), "HTP0 init failed");

        using extra_bufts_fn = ggml_backend_buffer_type_t * (*)(ggml_backend_dev_t);
        auto extra = reinterpret_cast<extra_bufts_fn>(ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts"));
        auto types = extra ? extra(dev) : nullptr;
        check(types && types[0], "HTP repack buffer unavailable; use HOSTBUF=1");
        check(std::strstr(ggml_backend_buft_name(types[0]), "REPACK") != nullptr, "unexpected weight buffer type");

        using ctx_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
        const ggml_init_params params = {256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true};
        ctx_ptr wc(ggml_init(params), ggml_free), ctx(ggml_init(params), ggml_free);
        check(bool(wc) && bool(ctx), "metadata allocation failed");
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, m);
        auto * r = add_residual ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, m) : nullptr;
        ggml_set_name(x, std::strcmp(role, "ffn_down") == 0 ? "ffn_swiglu-0" : "projection_input-0");
        if (r) { ggml_set_name(r, "ffn_inp-0"); }

        // One separately repacked weight tensor per K segment. The original
        // quantized blocks are copied later, never re-quantized.
        // Activation is a view of the full FP32 input; its row stride stays K.
        std::vector<ggml_tensor *> weights;
        std::vector<ggml_tensor *> compute_ops;
        ggml_tensor * y = r;
        for (int si = 0; si < n_splits; ++si) {
            const std::string suffix = n_splits == 1 ? "" : ".ks" + std::to_string(si);
            auto * w = ggml_new_tensor_2d(wc.get(), type, kc, n);
            ggml_set_name(w, (std::string("blk.0.") + role + ".weight" + suffix).c_str());
            weights.push_back(w);
            auto * xi = x;
            if (n_splits > 1) {
                xi = ggml_view_2d(ctx.get(), x, kc, m, x->nb[1], size_t(si*kc)*sizeof(float));
                ggml_set_name(xi, (std::string("ffn_swiglu-0") + suffix).c_str());
            }
            auto * mm = ggml_mul_mat(ctx.get(), w, xi);
            ggml_set_name(mm, (std::string(role) + "-0" + suffix).c_str());
            compute_ops.push_back(mm);
            if (y) {
                // Build the running sum before the next partial matmul to
                // permit MUL_MAT+ADD fusion. Residual is added exactly once.
                y = n_splits == 1 ? ggml_add(ctx.get(), mm, y) : ggml_add(ctx.get(), y, mm);
                ggml_set_name(y, (std::string("l_out-0") + suffix).c_str());
                compute_ops.push_back(y);
            } else {
                y = mm;
            }
        }

        using buf_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
        buf_ptr wb(ggml_backend_alloc_ctx_tensors_from_buft(wc.get(), types[0]), ggml_backend_buffer_free);
        check(bool(wb), "weight allocation failed");
        ggml_backend_buffer_set_usage(wb.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        buf_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        check(bool(buf), "activation allocation failed");
        for (auto * op : compute_ops) {
            check(ggml_backend_supports_op(backend.get(), op), "unsupported projection/accumulation op");
        }

        // Identical deterministic FP32 inputs across Q4_K and Q6_K.
        // Quantize one logical row at a time to avoid a 500 MiB float weight copy.
        std::fprintf(stderr, "[HTP_FFN_BENCH] phase=SETUP type=%s M=%lld K=%lld N=%lld weight_bytes=%zu\n",
                     argv[1], (long long)m, (long long)k, (long long)n, ggml_row_size(type, k)*size_t(n));
        uint32_t state = 0x31415926u;
        const size_t row_bytes = ggml_row_size(type, k);
        std::vector<uint8_t> qw(row_bytes*size_t(n));
        std::vector<float> row(k), act(k*m), residual(add_residual ? n*m : 0), out(n*m);
        for (int64_t i = 0; i < n; ++i) {
            for (float & v : row) { v = random_value(state, 0.03f); }
            check(ggml_quantize_chunk(type, row.data(), qw.data()+i*row_bytes, 0, 1, k, nullptr) == row_bytes,
                  "quantize size mismatch");
        }
        for (float & v : act) { v = random_value(state, 0.25f); }
        for (float & v : residual) { v = random_value(state, 0.1f); }
        // Preserve full-row quantization. Slice only on whole quant blocks.
        // Upload each segment once outside the timed loop, like model load.
        const size_t segment_row_bytes = ggml_row_size(type, kc);
        check(segment_row_bytes*size_t(n_splits) == row_bytes, "K split byte mismatch");
        if (n_splits == 1) {
            ggml_backend_tensor_set(weights[0], qw.data(), 0, qw.size());
        } else {
            std::vector<uint8_t> part(segment_row_bytes*size_t(n));
            for (int si = 0; si < n_splits; ++si) {
                for (int64_t i = 0; i < n; ++i) {
                    std::memcpy(part.data() + i*segment_row_bytes,
                                qw.data() + i*row_bytes + si*segment_row_bytes, segment_row_bytes);
                }
                check(ggml_nbytes(weights[si]) == part.size(), "split tensor size mismatch");
                ggml_backend_tensor_set(weights[si], part.data(), 0, part.size());
            }
        }
        ggml_backend_tensor_set(x, act.data(), 0, act.size()*sizeof(float));
        if (add_residual) { ggml_backend_tensor_set(r, residual.data(), 0, residual.size()*sizeof(float)); }
        ggml_backend_synchronize(backend.get());

        auto * graph = ggml_new_graph_custom(ctx.get(), 128, false);
        ggml_build_forward_expand(graph, y);
        // Split graphs have one extra VIEW node per segment.
        const int expected_nodes = int(compute_ops.size()) + (n_splits > 1 ? n_splits : 0);
        check(ggml_graph_n_nodes(graph) == expected_nodes, "unexpected projection graph node count");
        std::fprintf(stderr, "[HTP_KSPLIT_BENCH] phase=GRAPH splits=%d graph_nodes=%d compute_nodes=%zu\n",
                     n_splits, ggml_graph_n_nodes(graph), compute_ops.size());
        std::vector<double> times;
        for (int i = -2; i < repeats; ++i) {
            std::fprintf(stderr, "[HTP_FFN_BENCH] phase=BEGIN type=%s iteration=%d warmup=%d\n", argv[1], i, i < 0);
            const int64_t start = ggml_time_us();
            check(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "graph compute failed");
            ggml_backend_synchronize(backend.get());
            const double ms = (ggml_time_us()-start)/1000.0;
            std::fprintf(stderr, "[HTP_FFN_BENCH] phase=END type=%s iteration=%d warmup=%d host_ms=%.3f\n",
                         argv[1], i, i < 0, ms);
            if (i >= 0) { times.push_back(ms); }
        }
        ggml_backend_tensor_get(y, out.data(), 0, out.size()*sizeof(float));
        for (float v : out) { check(std::isfinite(v), "nonfinite output"); }
        // Sample 128 output coordinates against the original quantized weights,
        // not against unquantized weights or against the other quantization.
        auto to_float = ggml_get_type_traits(type)->to_float;
        check(to_float != nullptr, "missing dequantizer");
        double sse = 0, signal = 0;
        for (int i = 0; i < 128; ++i) {
            const int64_t a = (i*73 + 13) % m, b = (i*157 + 19) % n;
            to_float(qw.data()+b*row_bytes, row.data(), k);
            double ref = add_residual ? residual[a*n+b] : 0.0;
            for (int64_t j = 0; j < k; ++j) { ref += double(row[j])*act[a*k+j]; }
            const double err = double(out[a*n+b])-ref;
            if (std::strcmp(role, "ffn_down") == 0) {
                std::fprintf(stderr, "[HTP_KSPLIT_SAMPLE] i=%d token=%lld col=%lld out=%.9g ref=%.12g\n",
                             i, (long long)a, (long long)b, double(out[a*n+b]), ref);
            }
            sse += err*err;
            signal += ref*ref;
        }
        std::sort(times.begin(), times.end());
        const size_t t = times.size()/2;
        const double median = times.size()%2 ? times[t] : (times[t-1]+times[t])/2;
        const double nmse = sse/std::max(signal, 1e-30);
        std::fprintf(stderr, "[HTP_FFN_BENCH] phase=SUMMARY type=%s M=%lld K=%lld N=%lld repeats=%d kc=%lld splits=%d min_ms=%.3f median_ms=%.3f max_ms=%.3f sample_nmse=%.8g status=%s\n",
                     argv[1], (long long)m, (long long)k, (long long)n, repeats, (long long)kc, n_splits,
                     times.front(), median, times.back(), nmse, nmse <= 0.002 ? "PASS" : "FAIL");
        return nmse <= 0.002 ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[HTP_FFN_BENCH] status=FAIL reason=%s\n", e.what());
        return 1;
    }
}

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef BENCH_HTP
static constexpr bool phone_mode = true;
#else
static constexpr bool phone_mode = false;
#endif

using namespace std;
using context_ptr = unique_ptr<ggml_context, decltype(&ggml_free)>;
using buffer_ptr = unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

static void check(bool ok, const string & msg) {
    if (!ok) {
        throw runtime_error(msg);
    }
}

static vector<int> numbers(const string & s, int lo, int hi) {
    vector<int> out;
    istringstream input(s);
    string part;
    while (getline(input, part, ',')) {
        size_t end = 0;
        int n = stoi(part, &end);
        check(end == part.size() && n >= lo && n <= hi, "invalid number: " + part);
        out.push_back(n);
    }
    check(!out.empty() && s.back() != ',', "invalid list: " + s);
    return out;
}

struct matrix {
    string role;
    ggml_type type;
    int k, n;
    vector<char> bytes;
};

// Gate/up keep whole output rows. Down keeps a block-aligned prefix of each row.
static vector<char> shard(const matrix & w, int k, int n, bool suffix) {
    check(k > 0 && n > 0 && k <= w.k && n <= w.n && k % ggml_blck_size(w.type) == 0,
          "invalid quantization boundary for " + w.role);
    const size_t stride = ggml_row_size(w.type, w.k);
    const size_t width = ggml_row_size(w.type, k);
    const size_t offset = suffix ? (w.n - n) * stride + (stride - width) : 0;
    vector<char> packed(width * n);
    for (int i = 0; i < n; ++i) {
        memcpy(packed.data() + i * width, w.bytes.data() + offset + i * stride, width);
    }
    return packed;
}

static vector<float> input_data(ggml_tensor * x) {
    mt19937 rng(42);
    normal_distribution<float> dist(0.0f, 1.0f);
    vector<float> data(ggml_nelements(x));
    for (float & v : data) {
        v = dist(rng);
    }
    return data;
}

static void bench(ggml_backend_t backend, ostream & csv, const vector<matrix> & weights,
                  int layer, int m, int phone, int warm, int reps) {
    const bool ffn = weights.size() == 3;
    const int width = 256 * (phone_mode ? phone : 100 - phone);
    if (phone_mode) {
        cerr << "HTP layer=" << layer << " M=" << m << " phone_pct=" << phone << endl;
    }
    context_ptr ctx(ggml_init({2*1024*1024, nullptr, true}), ggml_free);
    check(ctx != nullptr, "ggml_init failed");
    auto * c = ctx.get();
    context_ptr params(phone_mode ? ggml_init({65536, nullptr, true}) : nullptr, ggml_free);
    check(!phone_mode || params != nullptr, "weight context allocation failed");
    auto tensor = [c](int k, int n) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n); };
    auto * x = tensor(weights.front().k, m);
    auto * down_input = ffn ? tensor(width, m) : nullptr;
    vector<ggml_tensor *> w, outputs;
    vector<string> labels, types;
    for (const auto & a : weights) {
        const bool down = a.role == "ffn_down";
        w.push_back(ggml_new_tensor_2d(phone_mode ? params.get() : c, a.type, down ? width : a.k, ffn && !down ? width : a.n));
        outputs.push_back(ggml_mul_mat(c, w.back(), down ? down_input : x));
        labels.push_back(a.role);
        types.emplace_back(ggml_type_name(a.type));
    }
    if (ffn) {
        auto * act = ggml_swiglu_split(c, outputs[0], outputs[1]);
        outputs.push_back(ggml_mul_mat(c, w[2], act));
        labels.push_back("ffn_chain");
        types.push_back(types[0] + "/" + types[1] + "/" + types[2]);
    }
    // HTP accepts K-quants only in its device-specific repack buffer.
    buffer_ptr repacked(nullptr, ggml_backend_buffer_free);
    if (phone_mode) {
        auto * dev = ggml_backend_get_device(backend);
        auto extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts"));
        auto ** bufts = extra ? extra(dev) : nullptr;
        check(bufts && bufts[0], "HTP repack unavailable, set GGML_HEXAGON_HOSTBUF=1");
        repacked.reset(ggml_backend_alloc_ctx_tensors_from_buft(params.get(), bufts[0]));
        check(bool(repacked), "HTP weight allocation failed");
        ggml_backend_buffer_set_usage(repacked.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend), ggml_backend_buffer_free);
    check(buf != nullptr, "activation allocation failed");
    for (size_t i = 0; i < w.size(); ++i) {
        auto data = shard(weights[i], int(w[i]->ne[0]), int(w[i]->ne[1]), phone_mode);
        check(data.size() == ggml_nbytes(w[i]), "packed weight size mismatch");
        ggml_backend_tensor_set(w[i], data.data(), 0, data.size());
    }
    for (auto * in : {x, down_input}) {
        if (in) {
            auto data = input_data(in);
            ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));
        }
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto * g = ggml_new_graph_custom(c, 64, false);
        ggml_build_forward_expand(g, outputs[i]);
        for (int j = 0; j < ggml_graph_n_nodes(g); ++j) {
            check(ggml_backend_supports_op(backend, ggml_graph_node(g, j)), "unsupported op: " + labels[i]);
        }
        vector<double> times;
        ggml_backend_synchronize(backend);
        for (int j = -warm; j < reps; ++j) {
            auto t0 = chrono::steady_clock::now();
            auto status = ggml_backend_graph_compute(backend, g);
            double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
            check(status == GGML_STATUS_SUCCESS, "compute failed: " + labels[i]);
            if (j >= 0) {
                times.push_back(ms);
            }
        }
        vector<float> result(ggml_nelements(outputs[i]));
        ggml_backend_tensor_get(outputs[i], result.data(), 0, ggml_nbytes(outputs[i]));
        double energy = 0;
        for (float v : result) {
            energy += double(v) * v;
        }
        check(isfinite(energy) && energy > 0, "invalid output: " + labels[i]);
        sort(times.begin(), times.end());
        double med = (times[(reps-1)/2] + times[reps/2]) / 2;
        csv << ggml_backend_name(backend) << ',' << layer << ',' << m << ',' << labels[i] << ',' << types[i] << ',';
        if (ffn) {
            csv << phone << ',' << width;
        } else {
            csv << ',';
        }
        csv << ',' << (i < w.size() ? w[i]->ne[0] : 5120) << ',' << outputs[i]->ne[0]
            << ',' << warm << ',' << reps << ',' << times.front() << ',' << med << ',' << times.back()
            << ',' << sqrt(energy / result.size()) << endl;
        check(bool(csv), "CSV write failed");
        cerr << "layer=" << layer << " M=" << m << " " << labels[i] << (phone_mode ? " npu_ff=" : " gpu_ff=")
             << (ffn ? width : 0) << " median_ms=" << med << '\n';
    }
}

int main(int argc, char ** argv) try {
    if (argc < 3 || argc > 9) {
        cerr << "Usage: " << argv[0] << " MODEL.gguf OUTPUT.csv [layers] [tokens] [phone_pct] [warmup] [repeats] [device]\n";
        return 2;
    }
    auto layers = numbers(argc > 3 ? argv[3] : "0", 0, 63);
    auto tokens = numbers(argc > 4 ? argv[4] : "128,192,256,512,1024", 1, 8192);
    auto shares = phone_mode ? numbers(argc > 5 ? argv[5] : "5,10,15,20,25,30,40,50", 1, 100)
                             : numbers(argc > 5 ? argv[5] : "0,10,20,25,30,40,50", 0, 99);
    auto scalar = [](const string & s, int lo) {
        auto v = numbers(s, lo, 10000);
        check(v.size() == 1, "expected a scalar");
        return v.front();
    };
    int warm = scalar(argc > 6 ? argv[6] : "2", 0);
    int reps = scalar(argc > 7 ? argv[7] : "5", 1);
    string device = argc > 8 ? argv[8] : (phone_mode ? "HTP0" : "CUDA0");
    check(device.find(phone_mode ? "HTP" : "CUDA") == 0, "unexpected device: " + device);
    ggml_backend_load_all();
    unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name(device.c_str(), nullptr), ggml_backend_free);
    check(bool(backend), "backend unavailable: " + device);
    cerr << ggml_backend_dev_description(ggml_backend_get_device(backend.get())) << '\n';

    ggml_context * raw = nullptr;
    unique_ptr<gguf_context, decltype(&gguf_free)> meta(
        gguf_init_from_file(argv[1], {true, &raw}), gguf_free);
    check(meta && raw, "cannot read GGUF metadata");
    context_ptr tensors(raw, ggml_free);
    ifstream file(argv[1], ios::binary);
    check(bool(file), "cannot open model");
    check(!ifstream(argv[2]).good(), "output exists, choose a new CSV");
    ofstream csv(argv[2]);
    check(bool(csv), "cannot create CSV");
    csv << fixed << setprecision(6)
        << "device,layer,tokens,op,weight_type,phone_pct," << (phone_mode ? "npu_ff" : "gpu_ff")
        << ",k,n,warmup,repeats,min_ms,median_ms,max_ms,output_rms\n";
    for (int layer : layers) {
        auto read_weight = [&](const string & role, int k, int n) {
            string key = "blk." + to_string(layer) + "." + role + ".weight";
            auto * t = ggml_get_tensor(raw, key.c_str());
            auto id = gguf_find_tensor(meta.get(), key.c_str());
            check(t && id >= 0 && t->ne[0] == k && t->ne[1] == n && ggml_is_matrix(t),
                  "missing tensor or unexpected Qwen3-32B shape: " + key);
            matrix a{role, t->type, k, n, vector<char>(ggml_nbytes(t))};
            file.seekg(gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id));
            check(bool(file.read(a.bytes.data(), a.bytes.size())), "short read: " + key);
            return a;
        };
        for (string role : {"attn_q", "attn_k", "attn_v", "attn_output"}) {
            if (phone_mode) {
                break;
            }
            const bool wo = role == "attn_output";
            vector<matrix> attn;
            attn.push_back(read_weight(role, wo ? 8192 : 5120, wo ? 5120 : (role == "attn_q" ? 8192 : 1024)));
            for (int m : tokens) {
                bench(backend.get(), csv, attn, layer, m, 0, warm, reps);
            }
        }
        vector<matrix> ffn;
        ffn.push_back(read_weight("ffn_gate", 5120, 25600));
        ffn.push_back(read_weight("ffn_up", 5120, 25600));
        ffn.push_back(read_weight("ffn_down", 25600, 5120));
        for (int m : tokens) {
            for (int pct : shares) {
                bench(backend.get(), csv, ffn, layer, m, pct, warm, reps);
            }
        }
    }
    return 0;
} catch (const exception & e) {
    cerr << "error: " << e.what() << '\n';
    return 1;
}

// g++ -std=c++17 -Iggml/include -Iggml/src/ggml-rpc tests/jupiter-llama70b.cpp -o /tmp/test70 && /tmp/test70
#include "phone-qwen3-local-builder.h"
#include <cassert>

int main() {
    using namespace ggml_phone_owned;
    region_plan p {};
    p.version = k_multi_plan_version;
    p.flags = flags_for_layers(8, true) | k_flag_shared_rope;
    p.run_id = p.p2c_run_id = 1;
    p.layer = 72;
    p.total_tokens = p.n_kv = p.kv_capacity = 2048;
    p.chunk_tokens = 256;
    p.n_embd = 8192;
    p.n_heads = 64;
    p.n_heads_kv = 8;
    p.head_dim = 128;
    p.rope_type = k_rope_norm;
    p.kv_type = k_f16;
    p.n_ctx_orig = 8192;
    p.rms_norm_eps = 1e-5f;
    p.rope_freq_base = 500000;
    p.rope_freq_scale = 1;
    const char * why = nullptr;
    assert(validate(p, why));
    auto last = single_layer_plan(p, 7);
    assert(last.layer == 79 && validate(last, why));
    last.flags &= ~k_flag_shared_rope;
    assert(!validate(last, why));

    auto shape = [](int x, int y = 1) {
        ggml_tensor t {};
        t.type = GGML_TYPE_F32;
        t.ne[0] = x;
        t.ne[1] = y;
        t.ne[2] = t.ne[3] = 1;
        return t;
    };
    auto norm = shape(8192), q = shape(8192, 8192), kv = shape(8192, 1024);
    auto up = shape(8192, 28672), down = shape(28672, 8192), freq = shape(64);
    ggml_phone_qwen3::layer_weights w {};
    w.attn_norm = w.ffn_norm = &norm;
    w.wq = w.wo = &q;
    w.wk = w.wv = &kv;
    w.ffn_gate = w.ffn_up = &up;
    w.ffn_down = &down;
    assert(!validate_weights(p, w, why));
    w.rope_factors = &freq;
    assert(validate_weights(p, w, why));
    freq.ne[0] = 63;
    assert(!validate_weights(p, w, why));

    p.n_embd = 5120;
    p.layer = 32;
    p.n_heads = 32;
    p.flags = flags_for_layers(8, true);
    assert(validate(p, why));
    p.flags = flags_for_layers(8);
    p.n_heads = 64;
    p.rope_type = k_rope_neox;
    assert(validate(p, why));
}

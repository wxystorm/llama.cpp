#include "models.h"
#include "llama-kv-cache.h"
#include "llama-impl.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

void llama_model_qwen3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    switch (hparams.n_layer()) {
        case 28: type = hparams.n_embd == 1024 ? LLM_TYPE_0_6B : LLM_TYPE_1_7B; break;
        case 36: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_8B; break;
        case 40: type = LLM_TYPE_14B; break;
        case 64: type = LLM_TYPE_32B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // output rerank head
    cls_out = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), {n_embd, hparams.n_cls_out}, TENSOR_NOT_REQUIRED);

    // output embedding projection
    dense_2_out_layers   = create_tensor(tn(LLM_TENSOR_DENSE_2_OUT, "weight"), {n_embd, hparams.n_embd_out()}, TENSOR_NOT_REQUIRED);
    dense_2_out_layers_b = create_tensor(tn(LLM_TENSOR_DENSE_2_OUT, "bias"),   {hparams.n_embd_out()        }, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_gqa, n_embd_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_qwen3::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_backbone();

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

ggml_tensor * llama_model_qwen3::graph::build_backbone() {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Kcur, "Kcur_normed", il);

            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    if (skip_lens_enabled) {
        // The main graph is unchanged. Build additional speculative paths using
        // original historical KV and private copies for the current token.
        GGML_ASSERT(n_tokens == 1 && n_outputs == 1 && n_layer >= 16 && cparams.kv_unified);
        const auto * kv = inp_attn->mctx;
        const int L = n_layer;
        const char * tail_env = std::getenv("LLAMA_LOGIT_LENS_TAIL_LAYERS");
        GGML_ASSERT(!tail_env || std::strcmp(tail_env, "2") == 0 || std::strcmp(tail_env, "3") == 0 || std::strcmp(tail_env, "4") == 0 || std::strcmp(tail_env, "6") == 0 || std::strcmp(tail_env, "8") == 0);
        const int tail = tail_env ? std::atoi(tail_env) : 2;
        const char * mixed_env = std::getenv("LLAMA_LOGIT_LENS_TAIL_MIXED");
        const bool mixed = mixed_env && std::strcmp(mixed_env, "1") == 0;
        GGML_ASSERT(!mixed || tail == 4 || tail == 6 || tail == 8);
        std::vector<int> depths = {L/2-2, 5*L/8, 3*L/4, 13*L/16, 7*L/8, 15*L/16, L-tail};
        if (tail == 8) {
            depths.push_back(9*L/16);  // 36/64
            depths.push_back(11*L/16); // 44/64
        }
        for (auto & d : depths) { d = std::min(d, L-tail); }
        std::sort(depths.begin(), depths.end());
        depths.erase(std::unique(depths.begin(), depths.end()), depths.end());

        auto private_kv = [&](ggml_tensor * cache, ggml_tensor * current, int il, bool transposed) {
            // All indices refer to the same physical cells in the unified cache.
            // Materialize a new tensor even when the cache view is contiguous.
            // SET_ROWS writes ONLY into that new allocation, never into the real cache.
            if (transposed) {
                cache = ggml_permute(ctx0, cache, 2, 1, 0, 3);
            }
            GGML_ASSERT(cache->ne[3] == 1 && current->ne[2] == 1 && current->ne[3] == 1);
            GGML_ASSERT(cache->ne[0] == current->ne[0] && cache->ne[1] == current->ne[1]);
            GGML_ASSERT(cache->type == GGML_TYPE_F16 || cache->type == GGML_TYPE_F32);
            const int64_t D = cache->ne[0], H = cache->ne[1], N = cache->ne[2];
            auto * scratch = ggml_cont(ctx0, cache);
            cb(scratch, "skip_tail_private_kv", il);
            scratch = ggml_reshape_2d(ctx0, scratch, D*H, N);
            auto * row = ggml_cont_2d(ctx0, current, D*H, 1);
            auto * written = ggml_set_rows(ctx0, scratch, row, inp_attn->get_k_idxs());
            return ggml_reshape_4d(ctx0, written, D, H, N, 1);
        };

        auto tail_ffn = [&](ggml_tensor * h, int il) {
            const auto & layer = model.layers[il];
            auto * z = build_norm(h, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
            z = build_ffn(z,
                    layer.ffn_up,   nullptr, layer.ffn_up_s,
                    layer.ffn_gate, nullptr, layer.ffn_gate_s,
                    layer.ffn_down, nullptr, layer.ffn_down_s,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            return build_cvec(ggml_add(ctx0, h, z), il);
        };
        auto tail_attn = [&](ggml_tensor * h, int il) {
            const auto & layer = model.layers[il];
            auto * norm = build_norm(h, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            auto [q, k, v] = build_qkv(layer, norm, n_embd_head, n_head, n_head_kv, il);
            q = build_rope(build_norm(q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il), inp_pos, il);
            k = build_rope(build_norm(k, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il), inp_pos, il);

            if (inp_attn->self_k_rot[il]) {
                q = llama_mul_mat_hadamard(ctx0, q, inp_attn->self_k_rot[il]);
                k = llama_mul_mat_hadamard(ctx0, k, inp_attn->self_k_rot[il]);
            }
            if (inp_attn->self_v_rot[il]) {
                v = llama_mul_mat_hadamard(ctx0, v, inp_attn->self_v_rot[il]);
            }
            auto * k_cache = kv->get_k(ctx0, il);
            auto * v_cache = kv->get_v(ctx0, il);
            k = private_kv(k_cache, k, il, false);
            v = private_kv(v_cache, v, il, v_cache->nb[1] > v_cache->nb[2]);
            auto * a = build_attn_mha(q, k, v, nullptr, inp_attn->self_attn_mask.raw,
                    inp_attn->self_attn_mask.rows, nullptr, nullptr, 0, 1.0f/sqrtf(float(n_embd_head)), il);
            if (inp_attn->self_v_rot[il]) {
                a = llama_mul_mat_hadamard(ctx0, a, inp_attn->self_v_rot[il]);
            }
            a = build_lora_mm(layer.wo, a, layer.wo_s);
            if (layer.wo_b) { a = ggml_add(ctx0, a, layer.wo_b); }
            return ggml_add(ctx0, h, a);
        };

        // For depth d, t_layer_inp[d] is the original output after d blocks.
        // Four baseline predictions plus optional attention-only prefix of the tail followed by two full blocks.
        // L-tail/full tail is a positive control: no blocks actually skipped.
        for (int d : depths) {
            auto * h = res->get_layer_inp(d);
            GGML_ASSERT(h && h->ne[1] == 1);
            auto * f = h;
            auto * a = h;
            auto * full = h;
            ggml_tensor * mix = nullptr;
            for (int il = L-tail; il < L; ++il) {
                f = tail_ffn(f, il);
                auto * a_res = tail_attn(a, il);
                // Both paths share the first attention result.
                full = tail_ffn(il == L-tail ? a_res : tail_attn(full, il), il);
                if (mixed && il >= L-2) {
                    // Reuse the first tail-1 attention results (through layer L-1).
                    // Then execute FFN of layer L-1 and the full last layer.
                    mix = tail_ffn(il == L-2 ? a_res : tail_attn(mix, il), il);
                }
                a = build_cvec(a_res, il);
            }
            logit_lens_states.push_back(h);
            logit_lens_states.push_back(f);
            logit_lens_states.push_back(a);
            logit_lens_states.push_back(full);
            if (mixed) {
                GGML_ASSERT(mix);
                logit_lens_states.push_back(mix);
            }
        }
        // Original final residual supplies a batched-head numerical control.
        logit_lens_states.push_back(cur);
    }

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    return cur;
}

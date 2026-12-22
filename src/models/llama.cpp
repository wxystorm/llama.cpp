#include "llama-hybrid.h"
#include "models.h"

#include <cstdlib>
#include <cstdio>

static int llama_ffn_chunk_count() {
    constexpr int default_chunks = 2;
    const char *  value          = std::getenv("LLAMA_CHUNKS");
    if (value == nullptr) {
        return default_chunks;
    }

    const int chunks = std::atoi(value);
    return chunks > 0 ? chunks : default_chunks;
}

static int llama_prefill_ffn_chunk_count() {
    const char * value = std::getenv("LLAMA_PREFILL_CHUNKS");

    // 0 = 不启用新的 Prefill token pipeline
    if (value == nullptr) {
        return 0;
    }

    return std::max(1, std::atoi(value));
}

void llama_model_llama::load_arch_hparams(llama_model_loader & ml) {
    uint32_t n_vocab = 0;
    ml.get_key(LLM_KV_VOCAB_SIZE, n_vocab, false) || ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab, false);

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    if (hparams.n_expert == 8) {
        switch (hparams.n_layer()) {
            case 32:
                type = LLM_TYPE_8x7B;
                break;
            case 56:
                type = LLM_TYPE_8x22B;
                break;
            default:
                type = LLM_TYPE_UNKNOWN;
        }
    } else {
        switch (hparams.n_layer()) {
            case 16:
                type = LLM_TYPE_1B;
                break;  // Llama 3.2 1B
            case 22:
                type = LLM_TYPE_1B;
                break;
            case 26:
                type = LLM_TYPE_3B;
                break;
            case 28:
                type = LLM_TYPE_3B;
                break;  // Llama 3.2 3B
            case 30:
                type = LLM_TYPE_256M;
                break;  // smoldocling 256M
            // granite uses a vocab with len 49152
            case 32:
                type = n_vocab == 49152 ? LLM_TYPE_3B : (n_vocab < 40000 ? LLM_TYPE_7B : LLM_TYPE_8B);
                break;
            case 36:
                type = LLM_TYPE_8B;
                break;  // granite
            case 40:
                type = LLM_TYPE_13B;
                break;
            case 48:
                type = LLM_TYPE_34B;
                break;
            case 60:
                type = LLM_TYPE_30B;
                break;
            case 80:
                type = hparams.n_head() == hparams.n_head_kv() ? LLM_TYPE_65B : LLM_TYPE_70B;
                break;
            default:
                type = LLM_TYPE_UNKNOWN;
        }
    }
}

void llama_model_llama::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    // Interior cycle regions receive hidden rows directly. Retain the table
    // on a tied terminal head to support TENSOR_DUPLICATED.
    const bool skip_embedding = dual_begin() > 0 && (dual_split() > 0 ||
        (params.dual_pc_region && ml->get_weight("output.weight")));
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab },
                             skip_embedding ? TENSOR_SKIP : 0);

    // Skip remote blocks (including optional scales and packed QKV) before
    // creating tensors. Account for them like the loader's TENSOR_SKIP path.
    if (dual_split()) {
        for (const auto & entry : ml->weights_map) {
            int il = -1;
            const bool shared_rope = dual_split() == -n_layer &&
                (entry.first == "rope_freqs.weight" || entry.first == "rope_factors_long.weight" ||
                 entry.first == "rope_factors_short.weight");
            if (shared_rope || (std::sscanf(entry.first.c_str(), "blk.%d.", &il) == 1 && !owns_block(il))) {
                ml->size_data -= ggml_nbytes(entry.second.tensor);
                ++ml->n_created;
            }
        }
    }

    // output
    const int skip_head = dual_split() > 0 ? TENSOR_SKIP : 0;
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, skip_head);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | skip_head);
    // if output is NULL, init from the input tok embed
    if (!skip_head && output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        if (!owns_block(i)) { continue; }
        auto & layer = layers[i];  //一个层的张量目录

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        // optional bias tensors
        layer.wo_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", i), { n_embd }, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);

        if (hparams.rope_scaling_type_train == LLAMA_ROPE_SCALING_TYPE_LONGROPE) {
            layer.rope_long  = create_tensor(tn(LLM_TENSOR_ROPE_FACTORS_LONG, "weight", i), { n_rot / 2 },
                                             TENSOR_NOT_REQUIRED | (i != dual_begin() ? TENSOR_DUPLICATED : 0));
            layer.rope_short = create_tensor(tn(LLM_TENSOR_ROPE_FACTORS_SHORT, "weight", i), { n_rot / 2 },
                                             TENSOR_NOT_REQUIRED | (i != dual_begin() ? TENSOR_DUPLICATED : 0));
        } else {
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), { n_rot / 2 },
                                             TENSOR_NOT_REQUIRED | (i != dual_begin() ? TENSOR_DUPLICATED : 0));
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i), { n_embd, n_ff }, 0);

            // optional MLP bias
            layer.ffn_gate_b = create_tensor(tn(LLM_TENSOR_FFN_GATE, "bias", i), { n_ff }, TENSOR_NOT_REQUIRED);
            layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", i), { n_embd }, TENSOR_NOT_REQUIRED);
            layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", i), { n_ff }, TENSOR_NOT_REQUIRED);
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), { n_embd, n_expert }, 0);
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), { n_embd, n_ff, n_expert },
                                                TENSOR_NOT_REQUIRED);
            layer.ffn_down_exps =
                create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), { n_ff, n_embd, n_expert }, 0);
            layer.ffn_up_exps = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i), { n_embd, n_ff, n_expert }, 0);

            // For Granite MoE Shared
            if (hparams.n_ff_shexp > 0) {
                layer.ffn_gate_shexp =
                    create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), { n_embd, hparams.n_ff_shexp }, 0);
                layer.ffn_up_shexp =
                    create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i), { n_embd, hparams.n_ff_shexp }, 0);
                layer.ffn_down_shexp =
                    create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), { hparams.n_ff_shexp, n_embd }, 0);
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_llama::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph<false>>(*this, params);
}

template <bool embed>
llama_model_llama::graph<embed>::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    const bool stage_graph       = params.hybrid_layer_end >= 0;
    const int split = model.dual_split();
    GGML_ASSERT(!split || !stage_graph);
    const int  layer_begin       = stage_graph ? params.hybrid_layer_begin : model.dual_begin();
    const int  layer_end         = stage_graph ? params.hybrid_layer_end : (split > 0 ? split : n_layer);
    const bool hidden_input      = stage_graph && params.hybrid_hidden_input;
    const bool build_output_head = split <= 0 && (!stage_graph || params.hybrid_output_head);
    const bool embedding_only    = stage_graph && params.hybrid_embedding_only;
    // The final PC head is a legal zero-layer interval: consume the last
    // Region's F32 hidden state and apply only RMSNorm and LM projection.
    const bool head_only = split == -n_layer || (stage_graph && layer_begin == n_layer &&
        layer_end == n_layer && hidden_input && build_output_head &&
        !embedding_only);

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);
    GGML_ASSERT(layer_begin >= 0 &&
                (layer_begin < layer_end || head_only) &&
                layer_end <= n_layer);
    GGML_ASSERT(layer_begin == 0 || hidden_input || split != 0);
    GGML_ASSERT(!build_output_head || layer_end == n_layer);
    GGML_ASSERT(!hidden_input || (ubatch.token == nullptr && ubatch.embd != nullptr));
    GGML_ASSERT(!embedding_only || (layer_begin == 0 && !hidden_input));

    if (head_only) {
        ggml_tensor * head = build_inp_stage();
        head = build_norm(head, model.output_norm, NULL, LLM_NORM_RMS, -1);
        cb(head, "result_norm", -1);
        res->t_embd = head;
        head = build_lora_mm(model.output, head, model.output_s);
        cb(head, "result_output", -1);
        res->t_logits = head;
        ggml_build_forward_expand(gf, head);
        return;
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;
    ggml_tensor * inpL_attn_norm = nullptr;
    llm_graph_qkv inpL_qkv       = { nullptr, nullptr, nullptr };

    inpL = (hidden_input || !model.tok_embd) ? build_inp_stage() : build_inp_embd(model.tok_embd);

    if (embedding_only) {
        if (!ggml_is_contiguous(inpL)) {
            inpL = ggml_cont(ctx0, inpL);
            cb(inpL, "embedding_prelude_cont", -1);
        }
        res->t_stage_output = inpL;
        ggml_build_forward_expand(gf, inpL);
        return;
    }

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    using inp_attn_type = std::conditional_t<embed, llm_graph_input_attn_no_cache, llm_graph_input_attn_kv>;

    inp_attn_type * inp_attn = nullptr;
    if constexpr (embed) {
        inp_attn = build_attn_inp_no_cache();
    } else {
        inp_attn = build_attn_inp_kv();
    }
    // 选择不同的模式，embed为true说明是embedding模式，embed为false说明是普通的decoder模式
    const float kq_scale =
        hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * inp_out_ids = build_output_head ? build_inp_out_ids() : nullptr;
    // transformer layers
    for (int il = layer_begin; il < layer_end; ++il) {
        res->t_layer_inp[il] = inpL;
        // 把当前层的输入保存到结果中，方便后续使用
        // inpl是当前的输入hidden states
        ggml_tensor * inpSA  = inpL;
        // inpsa把本层输入另存一份，后续会在ffn中使用
        // norm
        if (inpL_attn_norm != nullptr) {
            cur = inpL_attn_norm;
        } else {
            cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        }
        cb(cur, "attn_norm", il);
        //归一化
        // self-attention
        {
            // rope freq factors for llama3; may return nullptr for llama2 and other models
            ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

            // compute Q and K and RoPE them
            ggml_tensor * Qcur;
            ggml_tensor * Kcur;
            ggml_tensor * Vcur;
            if (inpL_qkv.q != nullptr) {
                Qcur     = inpL_qkv.q;
                Kcur     = inpL_qkv.k;
                Vcur     = inpL_qkv.v;
                inpL_qkv = { nullptr, nullptr, nullptr };
            } else {
                auto qkv = build_qkv(model.layers[il], cur, n_embd_head, n_head, n_head_kv, il);
                Qcur     = qkv.q;
                Kcur     = qkv.k;
                Vcur     = qkv.v;
            }
            //计算Q、K、V，并进行RoPE处理
            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, rope_factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);
            //这里和下面进行位置编码
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, rope_factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                                 ext_factor, attn_factor, beta_fast, beta_slow);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);
            // 普通的llama不会启用
            if (hparams.use_kq_norm) {
                // Llama4TextL2Norm
                Qcur = ggml_rms_norm(ctx0, Qcur, hparams.f_norm_rms_eps);
                Kcur = ggml_rms_norm(ctx0, Kcur, hparams.f_norm_rms_eps);
                cb(Qcur, "Qcur_normed", il);
                cb(Kcur, "Kcur_normed", il);
            }
            //计算self-attention的输出
            cur = build_attn(inp_attn, model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s, Qcur, Kcur,
                             Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            // 如果是最后一层，并且有输出id，那么就把当前的输出和输入都取出对应的行
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);
        // 残差连接
        // feed-forward network (non-MoE)
        if (model.layers[il].ffn_gate_inp == nullptr) {
            cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            const int                     n_chunks               = std::min<int64_t>(llama_ffn_chunk_count(), n_embd);
            const llama_hybrid_layer_mode hybrid_mode            = model.hybrid_layer_mode(il);
            const bool                    use_decode_chunked_ffn = !embed && n_tokens == 1 &&
                                                model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                                                hybrid_mode == llama_hybrid_layer_mode::TENSOR_SPLIT && n_chunks >= 1 &&
                                                loras->empty() && cvec->tensor_for(il) == nullptr;
            const int64_t n_ffn_tokens = cur->ne[1];

            // Match the validated MoE directional path: Region Ring stage
            // graphs carry their own macro chunk and fixed layouts intentionally
            // may not have a global Tensor runtime plan.  C2P/P2C must therefore
            // use the stage chunk first, falling back to the legacy global plan
            // only for non-stage/full-graph execution.
            const int planned_chunk_tokens =
                stage_graph && params.hybrid_chunk_tokens > 0 ?
                    params.hybrid_chunk_tokens :
                    llama_hybrid_runtime_prefill_chunk_tokens();
            const int n_prefill_chunks = planned_chunk_tokens > 0 ?
                (n_ffn_tokens + planned_chunk_tokens - 1) / planned_chunk_tokens :
                std::min<int64_t>(llama_prefill_ffn_chunk_count(), n_ffn_tokens);

            const bool use_prefill_chunked_ffn =
                !embed && n_tokens > 1 && n_ffn_tokens > 1 && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                llama_hybrid_layer_mode_uses_split_ffn_chunks(hybrid_mode) && n_prefill_chunks >= 1 && loras->empty() &&
                cvec->tensor_for(il) == nullptr;
            if (stage_graph &&
                    llama_hybrid_layer_mode_directional_tensor(hybrid_mode) &&
                    std::getenv("GGML_META_PIPELINE_DEBUG") != nullptr) {
                LLAMA_LOG_ERROR(
                    "[DENSE_DIRECTIONAL_STAGE] arch=llama layer=%d "
                    "layers=[%d,%d) tokens=%lld outer_chunk=%d "
                    "planned_chunk=%d n_prefill_chunks=%d chunked=%d status=READY\n",
                    il, layer_begin, layer_end, n_tokens,
                    params.hybrid_chunk_tokens,
                    planned_chunk_tokens,
                    n_prefill_chunks,
                    use_prefill_chunked_ffn ? 1 : 0);
            }


            if (use_decode_chunked_ffn) {
                ggml_tensor * ffn_hidden =
                    build_ffn(cur, model.layers[il].ffn_up, model.layers[il].ffn_up_b, model.layers[il].ffn_up_s,
                              model.layers[il].ffn_gate, model.layers[il].ffn_gate_b, model.layers[il].ffn_gate_s,
                              nullptr, nullptr, nullptr, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);

                std::vector<ggml_tensor *> hidden_chunks;
                std::vector<ggml_tensor *> norm_pre_chunks;
                hidden_chunks.reserve(n_chunks);
                norm_pre_chunks.reserve(n_chunks);

                ggml_tensor * sum_sq = nullptr;
                ggml_tensor * q_acc  = nullptr;
                ggml_tensor * k_acc  = nullptr;
                ggml_tensor * v_acc  = nullptr;

                const llama_layer * next_layer = il + 1 < n_layer ? &model.layers[il + 1] : nullptr;
                const bool          prepare_next_layer =
                    next_layer != nullptr && model.hybrid_layer_mode(il + 1) != llama_hybrid_layer_mode::PHONE_ONLY;
                auto can_slice_input = [&](const ggml_tensor * weight) {
                    if (weight == nullptr || weight->ne[0] != n_embd) {
                        return false;
                    }
                    const int64_t block_size = ggml_blck_size(weight->type);
                    for (int i = 0; i <= n_chunks; ++i) {
                        if ((n_embd * i / n_chunks) % block_size != 0) {
                            return false;
                        }
                    }
                    return true;
                };
                const bool use_partial_qkv = prepare_next_layer && next_layer->wqkv == nullptr &&
                                             can_slice_input(next_layer->wq) && can_slice_input(next_layer->wk) &&
                                             can_slice_input(next_layer->wv);

                for (int i = 0; i < n_chunks; ++i) {
                    const int64_t offset = n_embd * i / n_chunks;
                    const int64_t end    = n_embd * (i + 1) / n_chunks;
                    const int64_t length = end - offset;

                    ggml_tensor * down =
                        ggml_view_2d(ctx0, model.layers[il].ffn_down, model.layers[il].ffn_down->ne[0], length,
                                     model.layers[il].ffn_down->nb[1], offset * model.layers[il].ffn_down->nb[1]);
                    ggml_tensor *     out        = build_lora_mm(down, ffn_hidden);
                    const std::string chunk_name = "ffn_down_chunk_" + std::to_string(i);
                    cb(out, chunk_name.c_str(), il);

                    if (model.layers[il].ffn_down_b != nullptr) {
                        ggml_tensor * bias = ggml_view_1d(ctx0, model.layers[il].ffn_down_b, length,
                                                          offset * model.layers[il].ffn_down_b->nb[0]);
                        out                = ggml_add(ctx0, out, bias);
                    }
                    if (model.layers[il].ffn_down_s != nullptr) {
                        out = ggml_mul(ctx0, out, model.layers[il].ffn_down_s);
                    }

                    ggml_tensor * residual =
                        ggml_view_2d(ctx0, ffn_inp, length, ffn_inp->ne[1], ffn_inp->nb[1], offset * ffn_inp->nb[0]);
                    ggml_tensor * hidden = ggml_add(ctx0, out, residual);
                    cb(hidden, "ffn_out_chunk", il);
                    hidden_chunks.push_back(hidden);

                    ggml_tensor * chunk_sum_sq = ggml_sum_rows(ctx0, ggml_sqr(ctx0, hidden));
                    sum_sq = sum_sq == nullptr ? chunk_sum_sq : ggml_add(ctx0, sum_sq, chunk_sum_sq);

                    if (prepare_next_layer) {
                        ggml_tensor * norm_weight = ggml_view_1d(ctx0, model.layers[il + 1].attn_norm, length,
                                                                 offset * model.layers[il + 1].attn_norm->nb[0]);
                        ggml_tensor * norm_pre    = ggml_mul(ctx0, hidden, norm_weight);
                        norm_pre_chunks.push_back(norm_pre);

                        if (use_partial_qkv) {
                            auto build_partial = [&](ggml_tensor * weight) {
                                const int64_t bs = ggml_blck_size(weight->type);

                                GGML_ASSERT(offset % bs == 0);
                                GGML_ASSERT(length % bs == 0);

                                const size_t view_offs = (offset / bs) * weight->nb[0];

                                ggml_tensor * weight_chunk =
                                    ggml_view_2d(ctx0, weight, length, weight->ne[1], weight->nb[1], view_offs);

                                return build_lora_mm(weight_chunk, norm_pre);
                            };

                            ggml_tensor * q_part = build_partial(next_layer->wq);
                            ggml_tensor * k_part = build_partial(next_layer->wk);
                            ggml_tensor * v_part = build_partial(next_layer->wv);
                            cb(q_part, "Qcur_partial", il + 1);
                            cb(k_part, "Kcur_partial", il + 1);
                            cb(v_part, "Vcur_partial", il + 1);

                            q_acc = q_acc == nullptr ? q_part : ggml_add(ctx0, q_acc, q_part);
                            k_acc = k_acc == nullptr ? k_part : ggml_add(ctx0, k_acc, k_part);
                            v_acc = v_acc == nullptr ? v_part : ggml_add(ctx0, v_acc, v_part);
                        }
                    }
                }

                cur = hidden_chunks[0];
                for (int i = 1; i < n_chunks; ++i) {
                    cur = ggml_concat(ctx0, cur, hidden_chunks[i], 0);
                }

                if (prepare_next_layer) {
                    inpL_attn_norm = norm_pre_chunks[0];
                    for (int i = 1; i < n_chunks; ++i) {
                        inpL_attn_norm = ggml_concat(ctx0, inpL_attn_norm, norm_pre_chunks[i], 0);
                    }
                    ggml_tensor * rms = ggml_scale_bias(ctx0, sum_sq, 1.0f / n_embd, hparams.f_norm_rms_eps);
                    rms               = ggml_sqrt(ctx0, rms);
                    inpL_attn_norm    = ggml_div(ctx0, inpL_attn_norm, rms);
                    cb(inpL_attn_norm, "next_attn_norm", il);

                    if (use_partial_qkv) {
                        auto finish_projection = [&](ggml_tensor * acc, ggml_tensor * scale, ggml_tensor * bias,
                                                     int64_t n_heads, const char * name) {
                            ggml_tensor * projection = ggml_div(ctx0, acc, rms);
                            if (scale != nullptr) {
                                projection = ggml_mul(ctx0, projection, scale);
                            }
                            if (bias != nullptr) {
                                projection = ggml_add(ctx0, projection, bias);
                            }
                            if (hparams.f_clamp_kqv > 0.0f) {
                                projection = ggml_clamp(ctx0, projection, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
                            }
                            projection = ggml_reshape_3d(ctx0, projection, n_embd_head, n_heads, n_tokens);
                            cb(projection, name, il + 1);
                            return projection;
                        };

                        inpL_qkv = {
                            finish_projection(q_acc, next_layer->wq_s, next_layer->wq_b, n_head, "Qcur_prepared"),
                            finish_projection(k_acc, next_layer->wk_s, next_layer->wk_b, n_head_kv, "Kcur_prepared"),
                            finish_projection(v_acc, next_layer->wv_s, next_layer->wv_b, n_head_kv, "Vcur_prepared"),
                        };
                    }
                } else {
                    inpL_attn_norm = nullptr;
                    inpL_qkv       = { nullptr, nullptr, nullptr };
                }
            } else if (use_prefill_chunked_ffn) {
                std::vector<ggml_tensor *> down_chunks;
                down_chunks.reserve(n_prefill_chunks);
                const std::vector<int> chunk_sizes = planned_chunk_tokens > 0 ?
                    llama_hybrid_split_by_chunk_size((int) n_ffn_tokens, planned_chunk_tokens) :
                    llama_hybrid_split_chunks((int) n_ffn_tokens, n_prefill_chunks);
                GGML_ASSERT((int) chunk_sizes.size() == n_prefill_chunks);
                int64_t token_begin = 0;

                for (int i = 0; i < n_prefill_chunks; ++i) {
                    const int64_t token_count = chunk_sizes[i];
                    const int64_t token_end   = token_begin + token_count;

                    GGML_ASSERT(token_begin >= 0);
                    GGML_ASSERT(token_end <= cur->ne[1]);
                    GGML_ASSERT(token_count > 0);

                    ggml_tensor * ffn_norm_chunk =
                        ggml_view_2d(ctx0, cur, cur->ne[0], token_count, cur->nb[1], token_begin * cur->nb[1]);

                    const std::string norm_name = "prefill_ffn_norm_chunk_" + std::to_string(i);

                    if (llama_hybrid_layer_mode_directional_tensor(hybrid_mode)) {
                        ffn_norm_chunk->flags |= GGML_TENSOR_FLAG_META_SEND_READY;
                    }
                    cb(ffn_norm_chunk, norm_name.c_str(), il);

                    ggml_tensor * down_chunk =
                        build_ffn(ffn_norm_chunk, model.layers[il].ffn_up, model.layers[il].ffn_up_b,
                                  model.layers[il].ffn_up_s, model.layers[il].ffn_gate, model.layers[il].ffn_gate_b,
                                  model.layers[il].ffn_gate_s, model.layers[il].ffn_down, model.layers[il].ffn_down_b,
                                  model.layers[il].ffn_down_s, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                    const std::string down_name = "prefill_ffn_down_chunk_" + std::to_string(i);
                    if (llama_hybrid_layer_mode_directional_tensor(hybrid_mode)) {
                        down_chunk->flags |= GGML_TENSOR_FLAG_META_SEND_PARTIAL;
                    }
                    cb(down_chunk, down_name.c_str(), il);
                    down_chunks.push_back(down_chunk);
                    token_begin = token_end;
                }

                GGML_ASSERT(!down_chunks.empty());
                cur = down_chunks.back();
                for (int i = (int) down_chunks.size() - 2; i >= 0; --i) {
                    cur = ggml_concat(ctx0, down_chunks[i], cur, 1);
                }
                cur            = ggml_add(ctx0, cur, ffn_inp);
                inpL_attn_norm = nullptr;
                inpL_qkv       = { nullptr, nullptr, nullptr };
            } else {
                cur = build_ffn(cur, model.layers[il].ffn_up, model.layers[il].ffn_up_b, model.layers[il].ffn_up_s,
                                model.layers[il].ffn_gate, model.layers[il].ffn_gate_b, model.layers[il].ffn_gate_s,
                                model.layers[il].ffn_down, model.layers[il].ffn_down_b, model.layers[il].ffn_down_s,
                                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                cur = ggml_add(ctx0, cur, ffn_inp);
                inpL_attn_norm = nullptr;
                inpL_qkv       = { nullptr, nullptr, nullptr };
            }
            cb(cur, "ffn_out", il);
            // 构建普通FFN
        } else {
            // MoE branch
            cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_moe_ffn(
                cur, model.layers[il].ffn_gate_inp, model.layers[il].ffn_up_exps, model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps, nullptr, n_expert, n_expert_used, LLM_FFN_SILU, true,
                hparams.expert_weights_scale, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il, nullptr, nullptr,
                model.layers[il].ffn_up_exps_s, model.layers[il].ffn_gate_exps_s, model.layers[il].ffn_down_exps_s);
            cb(cur, "ffn_moe_out", il);
        }
        if (model.layers[il].ffn_gate_inp != nullptr) {
            cur            = ggml_add(ctx0, cur, ffn_inp);
            inpL_attn_norm = nullptr;
            inpL_qkv       = { nullptr, nullptr, nullptr };
            cb(cur, "ffn_out", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    if (split > 0) {
        res->t_embd = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }
    if (!build_output_head) {
        res->t_stage_output = cur;
        ggml_build_forward_expand(gf, cur);
        return;
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if constexpr (!embed) {
        // lm_head
        cur = build_lora_mm(model.output, cur, model.output_s);

        cb(cur, "result_output", -1);
        res->t_logits = cur;
    }

    ggml_build_forward_expand(gf, cur);
    //创建计算图节点，没有真正的计算，只是把计算图构建出来，后续会在llm_graph_context::compute()中进行计算
}

template struct llama_model_llama::graph<false>;
template struct llama_model_llama::graph<true>;

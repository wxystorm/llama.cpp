// Opt-in FFN-down experiments. D/P preserve the original synchronous HVX
// producer; E uses asynchronous dequant and a separate accumulator worker pool.
// HMX retains its own queue. Each worker pool permits one outstanding batch.
// Weight and partial-output slots have independent lifetimes; activation slots
// are keyed by K-group and are not reused until their HMX consumers retire.
#ifndef HMX_KSPLIT_STREAM_H
#define HMX_KSPLIT_STREAM_H

typedef struct {
    uint8_t *raw;
    __fp16 *deq, *part, *act;
    hmx_matmul_job_t job;
    tiled_dequantize_state_t deq_state;
    int ki, col, cols;
} hmx_stream_slot_t;

static void stream_trace_start(struct htp_context *ctx, int id, unsigned info) {
    htp_trace_event_start(&ctx->trace[0], id, info & 0x7fff);
}
static void stream_trace_stop(struct htp_context *ctx, int id, unsigned info) {
    htp_trace_event_stop(&ctx->trace[0], id, info & 0x7fff);
}

#define HTP_STREAM_PROBE_REPS 16
typedef struct {
    hmx_matmul_job_t job;
    struct htp_context *ctx;
    uint16_t info;
} hmx_stream_probe_job_t;
static void stream_probe_hmx_worker(void *arg) {
    hmx_stream_probe_job_t *p = arg;
    struct htp_thread_trace *tr = &p->ctx->trace[HTP_MAX_NTHREADS];
    htp_trace_event_start(tr, HTP_TRACE_EVT_D_PROBE_HMX, p->info);
    for (int i = 0; i < HTP_STREAM_PROBE_REPS; ++i) hmx_matmul_worker_fn(&p->job);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_D_PROBE_HMX, p->info);
}

static bool stream_probe_dma(struct htp_context *ctx, const float *activation, float *dst) {
    uint8_t *v = (uint8_t *)ctx->vtcm_base;
    const int sizes[] = {2, 8, 32, 128, 512, 1024};
    for (unsigned i = 0; i < sizeof(sizes)/sizeof(sizes[0]); ++i) {
        const size_t bytes = (size_t)sizes[i]*1024;
        if (bytes > ctx->vtcm_size) continue;
        // Reuse known valid, aligned operator buffers. Rotate 3 DDR ranges.
        // Probe-only writes to dst are overwritten by the real operation.
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_DMA_IN, sizes[i]);
        for (int r = 0; r < HTP_STREAM_PROBE_REPS; ++r) {
            if (!dma_queue_push_single_1d(ctx->dma[0],
                    dma_make_ptr(v, (const uint8_t *)activation + (r%3)*bytes), bytes)) return false;
            dma_queue_pop(ctx->dma[0]);
        }
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_DMA_IN, sizes[i]);
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_DMA_OUT, sizes[i]);
        for (int r = 0; r < HTP_STREAM_PROBE_REPS; ++r) {
            if (!dma_queue_push_single_1d(ctx->dma[0],
                    dma_make_ptr((uint8_t *)dst + (r%3)*bytes, v), bytes)) return false;
            dma_queue_pop(ctx->dma[0]);
        }
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_DMA_OUT, sizes[i]);
    }
    return true;
}

static void stream_retire(struct htp_context *ctx, hmx_stream_slot_t *slot,
                          float *accum, float *dst, const float *residual,
                          int j, int nj, int nk, int m, int nc, int region_n,
                          int dst_stride, uint32_t residual_stride, int add_threads) {
    const int ki = j/nj;
    const int col = (j%nj)*nc;
    const int cols = hex_smin(nc, region_n-col);
    stream_trace_start(ctx, HTP_TRACE_EVT_D_HMX_WAIT, j);
    hmx_queue_pop(ctx->hmx_queue);
    stream_trace_stop(ctx, HTP_TRACE_EVT_D_HMX_WAIT, j);
    stream_trace_start(ctx, HTP_TRACE_EVT_D_ADD, j);
    ksplit_fp32_epilogue(ctx, slot->part, accum+(size_t)m*col,
                         dst+col, residual ? residual+col : NULL,
                         m, cols, dst_stride, residual_stride, ki==0, ki==nk-1, add_threads);
    stream_trace_stop(ctx, HTP_TRACE_EVT_D_ADD, j);
}

// Submit tiled dequantization to the producer lane without blocking the HTP
// dispatch thread. The state lives in the weight slot until worker_pool_wait().
static AEEResult stream_dequant_submit(struct htp_context *ctx, hmx_stream_slot_t *slot,
                                       const uint8_t *raw, __fp16 *deq, int n_cols,
                                       int k_block, size_t row_stride, int weight_type,
                                       int n_k_tiles, struct fastdiv_values n_k_tiles_div,
                                       worker_callback_t worker, int n_threads) {
    tiled_dequantize_state_t *state = &slot->deq_state;
    const size_t n_col_tiles = n_cols / HTP_MM_HMX_TILE_N_COLS;
    const size_t n_tot_tiles = n_col_tiles * n_k_tiles;
    const size_t tiles_per_task = n_threads == 1 ? n_tot_tiles : hmx_ceil_div(n_tot_tiles, n_threads);
    state->n_tasks = (n_tot_tiles + tiles_per_task - 1) / tiles_per_task;
    state->n_tot_tiles = n_tot_tiles;
    state->n_tiles_per_task = tiles_per_task;
    state->dst = deq;
    state->src = raw;
    state->n_cols = n_cols;
    state->k_block = k_block;
    state->row_stride = row_stride;
    state->weight_type = weight_type;
    state->n_k_tiles = n_k_tiles;
    state->n_k_tiles_div = n_k_tiles_div;
    state->traces = ctx->trace; // Producer lane owns trace slots [0, producer_threads).
    state->ctx = ctx;
    state->tile_size = htp_mm_get_weight_tile_size(weight_type);
    state->aligned_tile_size = htp_mm_get_weight_aligned_tile_size(weight_type);
    const int tasks = hex_smin((int)state->n_tasks, n_threads);
    return worker_pool_run_func_async(ctx->worker_pool, worker, state, tasks);
}

static void stream_hmx_worker(void *arg) {
    hmx_stream_slot_t *slot = (hmx_stream_slot_t *)arg;
    hmx_matmul_worker_fn(&slot->job);
}


static int hmx_mm_stream_run(struct htp_context *ctx, float *dst, const float *residual,
                              const float *activation, const uint8_t *weight,
                              int m, int k, int n, int act_stride, int dst_stride,
                              uint32_t residual_stride, int wtype, int kc, int nc,
                              int region_n, int at, int tile_size, unsigned cfg) {
    const int slots = htp_mm_stream_slots(cfg);
    const int dq = htp_mm_stream_deq(cfg);
    const int add = htp_mm_stream_add(cfg);
    const int nk = k/kc, nj = hmx_ceil_div(region_n, nc), count = nk*nj;
    const int kt = kc/32;
    const size_t row_stride = (size_t)kt*tile_size/32;
    const struct fastdiv_values kt_div = init_fastdiv_values(kt);
    const size_t a_bytes = hex_align_up((size_t)m*kc*2, HTP_MM_HMX_TILE_SIZE);
    const size_t q_bytes = hex_align_up((size_t)(kc/32)*(nc/32)*tile_size, HTP_MM_HMX_TILE_SIZE);
    const size_t w_bytes = hex_align_up((size_t)kc*nc*2, HTP_MM_HMX_TILE_SIZE);
    const size_t o_bytes = hex_align_up((size_t)m*nc*2, HTP_MM_HMX_TILE_SIZE);
    const size_t acc_bytes = htp_mm_ksplit_acc_bytes(HTP_MM_KSPLIT_STREAM,m,region_n);
    if ((unsigned)(slots+2) >= hmx_queue_capacity(ctx->hmx_queue)) return HTP_STATUS_KSPLIT_QUEUE;
#if __HVX_ARCH__ >= 75
    if ((unsigned)(slots+1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#else
    if ((unsigned)(slots*(nc/32)+1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#endif
    // Probe only, before any real operator state. Do not modify aliased inputs.
    if (htp_mm_stream_probe(cfg)) {
        const uintptr_t d = (uintptr_t)dst, a = (uintptr_t)activation, r = (uintptr_t)residual;
        const size_t dlen = (size_t)m*dst_stride*sizeof(float);
        const size_t alen = (size_t)m*act_stride*sizeof(float);
        const size_t rlen = residual ? ((size_t)(m-1)*residual_stride+n)*sizeof(float) : 0;
        if (dlen < 3*1024*1024 || (d < a+alen && a < d+dlen) ||
                (residual && d < r+rlen && r < d+dlen)) return HTP_STATUS_KSPLIT_ALIGNMENT;
        if (!stream_probe_dma(ctx, activation, dst)) goto fail;
    }
    float *accum = (float *)ctx->vtcm_base;
    uint8_t *p = (uint8_t *)ctx->vtcm_base + acc_bytes;
    __fp16 *scales = (__fp16 *)p;
    p += HTP_MM_HMX_TILE_SIZE;
    hmx_stream_slot_t ring[HTP_MM_STREAM_MAX_SLOTS];
    for (int i=0; i<slots; ++i) {
        ring[i].act = (__fp16 *)p; p += a_bytes;
        ring[i].raw = p; p += q_bytes;
        ring[i].deq = (__fp16 *)p; p += w_bytes;
        ring[i].part = (__fp16 *)p; p += o_bytes;
    }
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    worker_callback_t dequant = wtype == HTP_TYPE_Q6_K ? dequantize_tiled_worker_loop_q6_k :
                                                         dequantize_tiled_worker_loop_q4_1;

    hmx_stream_probe_job_t probe = { .ctx = ctx, .info = 1 };
    if (htp_mm_stream_probe(cfg)) {
        // P uses real repacked weights and real HVX/HMX kernels. All inputs
        // are resident for isolated HMX/dequant/add tests. No probe result
        // is used as the real output.
        if (!ksplit_push_weight(ctx->dma[0],ring[0].raw,weight,0,nc,0,kc,k,tile_size)) goto fail;
        ksplit_pop_weight(ctx->dma[0], nc);
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_ACT, HTP_STREAM_PROBE_REPS);
        for(int r=0;r<HTP_STREAM_PROBE_REPS;++r)
            transfer_activation_chunk_threaded(ctx,ring[0].act,activation,m,kc,act_stride,at,kc,NULL,0);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_ACT, HTP_STREAM_PROBE_REPS);
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_DEQ, HTP_STREAM_PROBE_REPS);
        for(int r=0;r<HTP_STREAM_PROBE_REPS;++r)
            dequantize_tiled_weight_chunk_to_fp16_tiles(ctx,ring[0].deq,ring[0].raw,nc,kc,row_stride,wtype,kt,kt_div,dequant,dq);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_DEQ, HTP_STREAM_PROBE_REPS);
        hmx_matmul_job_init(&probe.job,ring[0].part,ring[0].act,ring[0].deq,scales,m/32,nc/32,kt);
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_HMX_WAIT, 1);
        if (!hmx_queue_push(ctx->hmx_queue,hmx_queue_make_desc(stream_probe_hmx_worker,&probe))) goto fail;
        hmx_queue_pop(ctx->hmx_queue);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_HMX_WAIT, 1);
        ksplit_fp32_epilogue(ctx,ring[0].part,accum,dst,NULL,m,nc,dst_stride,0,true,false,add);
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_ADD, HTP_STREAM_PROBE_REPS);
        for(int r=0;r<HTP_STREAM_PROBE_REPS;++r)
            ksplit_fp32_epilogue(ctx,ring[0].part,accum,dst,NULL,m,nc,dst_stride,0,false,false,add);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_ADD, HTP_STREAM_PROBE_REPS);
        // HMX writes part[0], HVX reads part[1] and dequantizes into deq[1].
        // Independent VTCM regions, same VTCM hardware. The two HVX tasks
        // are interleaved by one producer, not two competing worker pools.
        memcpy(ring[1].part,ring[0].part,o_bytes);
        probe.info = 2;
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_MIX, HTP_STREAM_PROBE_REPS);
        if (!hmx_queue_push(ctx->hmx_queue,hmx_queue_make_desc(stream_probe_hmx_worker,&probe))) goto fail;
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_DEQ, HTP_STREAM_PROBE_REPS);
        for(int r=0;r<HTP_STREAM_PROBE_REPS;++r)
            dequantize_tiled_weight_chunk_to_fp16_tiles(ctx,ring[1].deq,ring[0].raw,nc,kc,row_stride,wtype,kt,kt_div,dequant,dq);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_DEQ, HTP_STREAM_PROBE_REPS);
        stream_trace_start(ctx, HTP_TRACE_EVT_D_PROBE_ADD, HTP_STREAM_PROBE_REPS);
        for(int r=0;r<HTP_STREAM_PROBE_REPS;++r)
            ksplit_fp32_epilogue(ctx,ring[1].part,accum,dst,NULL,m,nc,dst_stride,0,false,false,add);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_ADD, HTP_STREAM_PROBE_REPS);
        hmx_queue_pop(ctx->hmx_queue);
        stream_trace_stop(ctx, HTP_TRACE_EVT_D_PROBE_MIX, HTP_STREAM_PROBE_REPS);
    }

    for (int region=0;region<n;region+=region_n) {
        float *rdst = dst+region;
        const float *rres = residual ? residual+region : NULL;
        // Flatten K-group x N-chunk within the output region. No queue
        // drain at a K boundary. The region stays resident in FP32.
        for(int j=0;j<hex_smin(slots,count);++j) {
            const int col = (j%nj)*nc;
            const int cols = hex_smin(nc,region_n-col);
            if(!ksplit_push_weight(ctx->dma[0],ring[j].raw,weight,region+col,cols,(j/nj)*kc,kc,k,tile_size)) goto fail;
        }
        for (int j=0;j<count;++j) {
            const int s = j%slots;
            const int ki = j/nj, col=(j%nj)*nc, cols=hex_smin(nc,region_n-col);
            hmx_stream_slot_t *slot=&ring[s];
            if (j>=slots)
                stream_retire(ctx,slot,accum,rdst,rres,j-slots,nj,nk,m,nc,region_n,dst_stride,residual_stride,add);
            // At most slots jobs outstanding. A K-group modulo slots is
            // never overwritten while its earlier HMX consumers are live.
            __fp16 *act=ring[ki%slots].act;
            if (j%nj==0) {
                stream_trace_start(ctx, HTP_TRACE_EVT_D_ACT, j);
                transfer_activation_chunk_threaded(ctx,act,activation+ki*kc,m,kc,act_stride,at,kc,NULL,0);
                stream_trace_stop(ctx, HTP_TRACE_EVT_D_ACT, j);
            }
            stream_trace_start(ctx, HTP_TRACE_EVT_D_DMA_WAIT, j);
            ksplit_pop_weight(ctx->dma[0],cols);
            stream_trace_stop(ctx, HTP_TRACE_EVT_D_DMA_WAIT, j);
            stream_trace_start(ctx, HTP_TRACE_EVT_D_DEQ, j);
            dequantize_tiled_weight_chunk_to_fp16_tiles(ctx,slot->deq,slot->raw,cols,kc,row_stride,wtype,kt,kt_div,dequant,dq);
            stream_trace_stop(ctx, HTP_TRACE_EVT_D_DEQ, j);
            // Raw bytes no longer needed; prefetch independently of FP16.
            if (j+slots<count) {
                const int next=j+slots, next_col=(next%nj)*nc;
                if(!ksplit_push_weight(ctx->dma[0],slot->raw,weight,region+next_col,
                    hex_smin(nc,region_n-next_col),(next/nj)*kc,kc,k,tile_size)) goto fail;
            }
            hmx_matmul_job_init(&slot->job,slot->part,act,slot->deq,scales,m/32,cols/32,kt);
            if(!hmx_queue_push(ctx->hmx_queue,hmx_queue_make_desc(hmx_matmul_worker_fn,&slot->job))) goto fail;
        }
        for(int j=hex_smax(0,count-slots);j<count;++j)
            stream_retire(ctx,&ring[j%slots],accum,rdst,rres,j,nj,nk,m,nc,region_n,dst_stride,residual_stride,add);
    }
    return 0;
fail:
    while (!dma_queue_empty(ctx->dma[0])) dma_queue_pop(ctx->dma[0]);
    while (!hmx_queue_empty(ctx->hmx_queue)) hmx_queue_pop(ctx->hmx_queue);
    FARF(ERROR,"FFN-down stream queue failure");
    return HTP_STATUS_KSPLIT_QUEUE;
}


// E mode: asynchronous HVX producer and accumulator lanes.
// The producer remains the HTP dispatch thread and uses ctx->worker_pool for
// activation conversion / asynchronous dequantization. A dedicated worker pool
// executes FP32 accumulation. HMX remains on its existing queue thread.
// One extra partial-output slot allows HMX to write while the previous partial
// is consumed by the accumulator lane.
static int hmx_mm_stream_async_run(struct htp_context *ctx, float *dst, const float *residual,
                                   const float *activation, const uint8_t *weight,
                                   int m, int k, int n, int act_stride, int dst_stride,
                                   uint32_t residual_stride, int wtype, int kc, int nc,
                                   int region_n, int at, int tile_size, unsigned cfg) {
    const int slots = htp_mm_stream_slots(cfg);
    const int dq = htp_mm_stream_deq(cfg);
    const int add = htp_mm_stream_add(cfg);
    const int producer_threads = hex_smax(at, dq);
    if (slots < 2 || slots > HTP_MM_STREAM_MAX_SLOTS ||
        dq < 1 || add < 1 || producer_threads + add > (int)ctx->n_threads) {
        return HTP_STATUS_KSPLIT_THREADS;
    }

    const int part_slots = slots + 1;
    const int nk = k / kc;
    const int nj = hmx_ceil_div(region_n, nc);
    const int count = nk * nj;
    const int kt = kc / 32;
    const size_t row_stride = (size_t)kt * tile_size / 32;
    const struct fastdiv_values kt_div = init_fastdiv_values(kt);
    const size_t a_bytes = hex_align_up((size_t)m * kc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t q_bytes = hex_align_up((size_t)(kc / 32) * (nc / 32) * tile_size, HTP_MM_HMX_TILE_SIZE);
    const size_t w_bytes = hex_align_up((size_t)kc * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t o_bytes = hex_align_up((size_t)m * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t acc_bytes = htp_mm_ksplit_acc_bytes(HTP_MM_KSPLIT_STREAM_ASYNC, m, region_n);
    const size_t total = htp_mm_stream_async_vtcm_size(m, kc, nc, region_n, slots, tile_size);

    if (total > ctx->vtcm_size) {
        FARF(ERROR, "FFN-down async stream VTCM budget: need=%zu available=%zu", total, ctx->vtcm_size);
        return HTP_STATUS_KSPLIT_BUDGET;
    }
    if ((unsigned)(slots + 2) >= hmx_queue_capacity(ctx->hmx_queue)) return HTP_STATUS_KSPLIT_QUEUE;
#if __HVX_ARCH__ >= 75
    if ((unsigned)(slots + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#else
    if ((unsigned)(slots * (nc / 32) + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#endif

    if (ctx->accum_pool != NULL && ctx->accum_pool_threads != (uint32_t)add) {
        worker_pool_release(&ctx->accum_pool);
        ctx->accum_pool_threads = 0;
    }
    if (ctx->accum_pool == NULL) {
        if (worker_pool_init(&ctx->accum_pool, add) != AEE_SUCCESS) {
            FARF(ERROR, "FFN-down async stream: unable to initialize accumulator worker pool");
            return HTP_STATUS_KSPLIT_THREADS;
        }
        ctx->accum_pool_threads = (uint32_t)add;
    }
    worker_pool_context_t accum_pool = ctx->accum_pool;
    if (accum_pool == NULL) return HTP_STATUS_KSPLIT_THREADS;

    // DMA may overlap activation preparation in D2. Its queue normally shares
    // trace[0] with producer worker 0, so disable only DMA event recording for
    // this operator to keep the per-lane trace records race-free.
    struct htp_thread_trace *saved_dma_trace = ctx->dma[0]->trace;
    ctx->dma[0]->trace = NULL;

    float *accum = (float *)ctx->vtcm_base;
    uint8_t *p = (uint8_t *)ctx->vtcm_base + acc_bytes;
    __fp16 *scales = (__fp16 *)p;
    p += HTP_MM_HMX_TILE_SIZE;

    hmx_stream_slot_t ring[HTP_MM_STREAM_MAX_SLOTS];
    __fp16 *part_ring[HTP_MM_STREAM_MAX_SLOTS + 1];
    for (int i = 0; i < slots; ++i) {
        ring[i].act = (__fp16 *)p; p += a_bytes;
        ring[i].raw = p; p += q_bytes;
        ring[i].deq = (__fp16 *)p; p += w_bytes;
        ring[i].part = NULL;
        ring[i].ki = ring[i].col = ring[i].cols = 0;
    }
    for (int i = 0; i < part_slots; ++i) {
        part_ring[i] = (__fp16 *)p;
        p += o_bytes;
    }

    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    worker_callback_t dequant = wtype == HTP_TYPE_Q6_K
        ? dequantize_tiled_worker_loop_q6_k
        : dequantize_tiled_worker_loop_q4_1;

    ksplit_fp32_epilogue_t add_state;
    bool add_busy = false;
    bool deq_busy = false;
    

    for (int region = 0; region < n; region += region_n) {
        float *rdst = dst + region;
        const float *rres = residual ? residual + region : NULL;

        // Prime the DMA ring. Each descriptor fills the raw buffer belonging
        // to the corresponding weight slot.
        for (int j = 0; j < hex_smin(slots, count); ++j) {
            const int col = (j % nj) * nc;
            const int cols = hex_smin(nc, region_n - col);
            if (!ksplit_push_weight(ctx->dma[0], ring[j].raw, weight,
                                    region + col, cols, (j / nj) * kc,
                                    kc, k, tile_size)) goto fail;
        }

        for (int j = 0; j < count; ++j) {
            hmx_stream_slot_t *slot = &ring[j % slots];
            hmx_stream_slot_t *retired = NULL;

            // The oldest HMX job owns this weight slot. Pop it before
            // reusing raw/dequantized weight storage.
            if (j >= slots) {
                const struct hmx_queue_desc done = hmx_queue_pop(ctx->hmx_queue);
                retired = (hmx_stream_slot_t *)done.data;
                if (done.func != stream_hmx_worker || retired == NULL) goto fail;
            }

            const int ki = j / nj;
            const int col = (j % nj) * nc;
            const int cols = hex_smin(nc, region_n - col);
            __fp16 *act = ring[ki % slots].act;

            // Activation is prepared once per K group and reused for all N
            // chunks in that group. This synchronous producer work can overlap
            // an outstanding accumulator batch on the separate pool.
            if (j % nj == 0) {
                transfer_activation_chunk_threaded(ctx, act, activation + ki * kc,
                                                   m, kc, act_stride, at, kc, NULL, 0);
            }

            ksplit_pop_weight(ctx->dma[0], cols);

            // Start current dequantization asynchronously. While it runs, the
            // previous partial can be accumulated by the independent HVX pool.
            if (stream_dequant_submit(ctx, slot, slot->raw, slot->deq, cols, kc,
                                      row_stride, wtype, kt, kt_div, dequant, dq) != AEE_SUCCESS) goto fail;
            deq_busy = true;

            if (retired != NULL) {
                // Only one accumulation batch is outstanding in this first
                // D2 version. Wait for it while the current dequant continues.
                if (add_busy) {
                    worker_pool_wait(accum_pool);
                    add_busy = false;
                }

                add_state.partial = retired->part;
                add_state.accum = accum + (size_t)m * retired->col;
                add_state.dst = rdst + retired->col;
                add_state.residual = rres ? rres + retired->col : NULL;
                add_state.ntiles = (m / 32) * (retired->cols / 32);
                add_state.nct = retired->cols / 32;
                add_state.dst_stride = dst_stride;
                add_state.residual_stride = residual_stride;
                add_state.first = retired->ki == 0;
                add_state.last = retired->ki == nk - 1;
                add_state.traces = &ctx->trace[producer_threads]; // Accumulator lane has disjoint trace slots.

                if (ksplit_fp32_epilogue_submit(accum_pool, &add_state, add) != AEE_SUCCESS) goto fail;
                add_busy = true;
            }

            worker_pool_wait(ctx->worker_pool);
            deq_busy = false;

            // The extra partial slot means the newly submitted accumulator
            // reads a different buffer from the one HMX is about to write.
            slot->part = part_ring[j % part_slots];
            slot->ki = ki;
            slot->col = col;
            slot->cols = cols;
            hmx_matmul_job_init(&slot->job, slot->part, act, slot->deq, scales,
                                m / 32, cols / 32, kt);
            if (!hmx_queue_push(ctx->hmx_queue,
                                hmx_queue_make_desc(stream_hmx_worker, slot))) goto fail;

            // The raw buffer is no longer needed after dequantization. Prefetch
            // the next K/N job into it while HMX consumes the FP16 buffer.
            if (j + slots < count) {
                const int next = j + slots;
                const int next_col = (next % nj) * nc;
                if (!ksplit_push_weight(ctx->dma[0], slot->raw, weight,
                                        region + next_col,
                                        hex_smin(nc, region_n - next_col),
                                        (next / nj) * kc, kc, k, tile_size)) goto fail;
            }
        }

        // Drain the final HMX jobs and their corresponding asynchronous adds.
        for (int j = hex_smax(0, count - slots); j < count; ++j) {
            const struct hmx_queue_desc done = hmx_queue_pop(ctx->hmx_queue);
            hmx_stream_slot_t *retired = (hmx_stream_slot_t *)done.data;
            if (done.func != stream_hmx_worker || retired == NULL) goto fail;

            if (add_busy) {
                worker_pool_wait(accum_pool);
                add_busy = false;
            }

            add_state.partial = retired->part;
            add_state.accum = accum + (size_t)m * retired->col;
            add_state.dst = rdst + retired->col;
            add_state.residual = rres ? rres + retired->col : NULL;
            add_state.ntiles = (m / 32) * (retired->cols / 32);
            add_state.nct = retired->cols / 32;
            add_state.dst_stride = dst_stride;
            add_state.residual_stride = residual_stride;
            add_state.first = retired->ki == 0;
            add_state.last = retired->ki == nk - 1;
            add_state.traces = &ctx->trace[producer_threads];

            if (ksplit_fp32_epilogue_submit(accum_pool, &add_state, add) != AEE_SUCCESS) goto fail;
            add_busy = true;
        }

        if (add_busy) {
            worker_pool_wait(accum_pool);
            add_busy = false;
        }
    }

    ctx->dma[0]->trace = saved_dma_trace;
    return 0;

fail:
    if (deq_busy) worker_pool_wait(ctx->worker_pool);
    if (add_busy) worker_pool_wait(accum_pool);
    while (!dma_queue_empty(ctx->dma[0])) dma_queue_pop(ctx->dma[0]);
    while (!hmx_queue_empty(ctx->hmx_queue)) hmx_queue_pop(ctx->hmx_queue);
    ctx->dma[0]->trace = saved_dma_trace;
    FARF(ERROR, "FFN-down async stream queue failure");
    return HTP_STATUS_KSPLIT_QUEUE;
}



// D3 FIFO slots. Producer batches and accumulator batches are independent
// asynchronous FIFO submissions; each batch owns its state until completion.
typedef struct {
    uint8_t *raw;
    __fp16 *deq;
    __fp16 *act;
    __fp16 *part;
    hmx_matmul_job_t job;
    tiled_dequantize_state_t deq_state;
    activation_transfer_task_state_t act_state;
    worker_pool_async_batch_t deq_batch;
    worker_pool_async_batch_t act_batch;
    int deq_submitted;
    int act_submitted;
    int act_ki;
    int ki, col, cols, part_idx;
} hmx_stream_fifo_weight_slot_t;

typedef struct {
    ksplit_fp32_epilogue_t epilogue;
    worker_pool_async_batch_t batch;
    uint32_t remaining;
    uint32_t *next_k;
    uint32_t expected_k;
    uint32_t *abort_flag;
    int busy;
} hmx_stream_fifo_accum_slot_t;

typedef struct {
    __fp16 *data;
    hmx_stream_fifo_accum_slot_t accum;
} hmx_stream_fifo_partial_slot_t;

static void stream_fifo_hmx_worker(void *arg) {
    hmx_stream_fifo_weight_slot_t *slot = (hmx_stream_fifo_weight_slot_t *)arg;
    hmx_matmul_worker_fn(&slot->job);
}

static void stream_fifo_accum_worker(unsigned int n, unsigned int i, void *arg) {
    hmx_stream_fifo_accum_slot_t *slot = (hmx_stream_fifo_accum_slot_t *)arg;
    // The dispatcher enforces the K dependency before submission. Never
    // occupy an accumulator worker while waiting for another queued batch.
    if (__atomic_load_n(slot->abort_flag, __ATOMIC_ACQUIRE) != 0) return;

    ksplit_fp32_epilogue_worker(n, i, &slot->epilogue);
    if (__atomic_sub_fetch(&slot->remaining, 1u, __ATOMIC_ACQ_REL) == 0) {
        __atomic_store_n(slot->next_k, slot->expected_k + 1u, __ATOMIC_RELEASE);
    }
}

static AEEResult stream_fifo_submit_dequant(struct htp_context *ctx,
                                             hmx_stream_fifo_weight_slot_t *slot,
                                             int n_cols, int kc, size_t row_stride,
                                             int wtype, int n_k_tiles,
                                             struct fastdiv_values n_k_tiles_div,
                                             worker_callback_t worker, int n_threads) {
    tiled_dequantize_state_t *state = &slot->deq_state;
    const size_t n_col_tiles = n_cols / HTP_MM_HMX_TILE_N_COLS;
    const size_t n_tot_tiles = n_col_tiles * n_k_tiles;
    const size_t tiles_per_task = n_threads == 1 ? n_tot_tiles : hmx_ceil_div(n_tot_tiles, n_threads);
    state->n_tasks = (n_tot_tiles + tiles_per_task - 1) / tiles_per_task;
    state->n_tot_tiles = n_tot_tiles;
    state->n_tiles_per_task = tiles_per_task;
    state->dst = slot->deq;
    state->src = slot->raw;
    state->n_cols = n_cols;
    state->k_block = kc;
    state->row_stride = row_stride;
    state->weight_type = wtype;
    state->n_k_tiles = n_k_tiles;
    state->n_k_tiles_div = n_k_tiles_div;
    state->traces = NULL; // Multiple batches may execute concurrently on this pool.
    state->ctx = ctx;
    state->tile_size = htp_mm_get_weight_tile_size(wtype);
    state->aligned_tile_size = htp_mm_get_weight_aligned_tile_size(wtype);
    const int tasks = hex_smin((int)state->n_tasks, n_threads);
    __atomic_store_n(&slot->deq_batch.pending, 0u, __ATOMIC_RELEASE);
    return worker_pool_submit_func_async(ctx->worker_pool, worker, state, tasks, &slot->deq_batch);
}

static AEEResult stream_fifo_submit_activation(struct htp_context *ctx,
                                                hmx_stream_fifo_weight_slot_t *slot,
                                                const float *activation, int m, int kc,
                                                int act_stride, int act_threads) {
    activation_transfer_task_state_t *state = &slot->act_state;
    const size_t chunks_per_task = act_threads == 1 ? (size_t)m : 32;
    state->n_tot_chunks = m;
    state->n_chunks_per_task = chunks_per_task;
    state->n_tasks = (m + chunks_per_task - 1) / chunks_per_task;
    state->dst = slot->act;
    state->src = activation + slot->act_ki * kc;
    state->k_block = kc;
    state->k_stride = act_stride;
    state->k_valid = kc;
    state->traces = NULL;
    state->ctx = ctx;
    state->vtcm_f32_act = NULL;
    state->vtcm_f32_act_bytes_per_thread = 0;
    state->dma_step_rows = 2;
    state->dma_step_rows_shift = 1;
    const int tasks = hex_smin(act_threads, (int)state->n_tasks);
    __atomic_store_n(&slot->act_batch.pending, 0u, __ATOMIC_RELEASE);
    return worker_pool_submit_func_async(ctx->worker_pool, transfer_activation_chunk_worker_fn,
                                         state, tasks, &slot->act_batch);
}

static AEEResult stream_fifo_submit_accum(struct htp_context *ctx,
                                           hmx_stream_fifo_partial_slot_t *partial,
                                           const __fp16 *part, float *accum,
                                           float *dst, const float *residual,
                                           uint32_t *next_k, uint32_t ki,
                                           hmx_stream_fifo_partial_slot_t *previous,
                                           int m, int nc, int dst_stride,
                                           uint32_t residual_stride,
                                           bool first, bool last, int add_threads,
                                           uint32_t *abort_flag) {
    hmx_stream_fifo_accum_slot_t *slot = &partial->accum;
    if (slot->busy) return AEE_EBADSTATE;
    if (__atomic_load_n(next_k, __ATOMIC_ACQUIRE) != ki) {
        // Only the preceding K partial for this output column is a dependency.
        // A reused slot implies its preceding batch has already completed.
        if (previous == NULL || !previous->accum.busy ||
            previous->accum.next_k != next_k ||
            previous->accum.expected_k + 1u != ki) {
            FARF(ERROR, "D3 K dependency missing: expected=%u ready=%u", ki,
                 __atomic_load_n(next_k, __ATOMIC_ACQUIRE));
            return AEE_EBADSTATE;
        }
        worker_pool_async_batch_wait(&previous->accum.batch);
        if (__atomic_load_n(next_k, __ATOMIC_ACQUIRE) != ki) return AEE_EBADSTATE;
    }
    slot->epilogue = (ksplit_fp32_epilogue_t) {
        .partial = part, .accum = accum, .dst = dst, .residual = residual,
        .ntiles = (m / 32) * (nc / 32), .nct = nc / 32,
        .dst_stride = dst_stride, .residual_stride = residual_stride,
        .first = first, .last = last, .traces = NULL,
    };
    slot->remaining = (uint32_t)add_threads;
    slot->next_k = next_k;
    slot->expected_k = ki;
    slot->abort_flag = abort_flag;
    __atomic_store_n(&slot->batch.pending, 0u, __ATOMIC_RELEASE);
    const AEEResult ret = worker_pool_submit_func_async(ctx->accum_pool,
        stream_fifo_accum_worker, slot, add_threads, &slot->batch);
    if (ret == AEE_SUCCESS) slot->busy = 1;
    return ret;
}

static int hmx_mm_stream_fifo_run(struct htp_context *ctx, float *dst, const float *residual,
                                  const float *activation, const uint8_t *weight,
                                  int m, int k, int n, int act_stride, int dst_stride,
                                  uint32_t residual_stride, int wtype, int kc, int nc,
                                  int region_n, int at, int tile_size, unsigned cfg) {
    const int slots = htp_mm_stream_slots(cfg);
    const int dq = htp_mm_stream_deq(cfg);
    const int add = htp_mm_stream_add(cfg);
    const int add_depth = htp_mm_stream_add_depth(cfg);
    const int producer_threads = hex_smax(at, dq);
    const int part_slots = slots + add_depth;
    const int nk = k / kc;
    const int nj = hmx_ceil_div(region_n, nc);
    const int count = nk * nj;
    const int kt = kc / 32;
    const size_t row_stride = (size_t)kt * tile_size / 32;
    const struct fastdiv_values kt_div = init_fastdiv_values(kt);
    const size_t a_bytes = hex_align_up((size_t)m * kc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t q_bytes = hex_align_up((size_t)(kc / 32) * (nc / 32) * tile_size, HTP_MM_HMX_TILE_SIZE);
    const size_t w_bytes = hex_align_up((size_t)kc * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t o_bytes = hex_align_up((size_t)m * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);
    const size_t acc_bytes = htp_mm_ksplit_acc_bytes(HTP_MM_KSPLIT_STREAM_FIFO, m, region_n);
    const size_t total = htp_mm_stream_fifo_vtcm_size(m, kc, nc, region_n, slots,
                                                       add_depth, tile_size);
    if (slots < 2 || slots > HTP_MM_STREAM_MAX_SLOTS || add_depth < 1 || add_depth > 7 ||
        producer_threads + add > (int)ctx->n_threads || nj > 160) {
        return HTP_STATUS_KSPLIT_THREADS;
    }
    if (total > ctx->vtcm_size) return HTP_STATUS_KSPLIT_BUDGET;
    if ((unsigned)(slots + 2) >= hmx_queue_capacity(ctx->hmx_queue)) return HTP_STATUS_KSPLIT_QUEUE;
#if __HVX_ARCH__ >= 75
    if ((unsigned)(slots + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#else
    if ((unsigned)(slots * (nc / 32) + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#endif

    if (ctx->accum_pool != NULL && ctx->accum_pool_threads != (uint32_t)add) {
        worker_pool_release(&ctx->accum_pool);
        ctx->accum_pool_threads = 0;
    }
    if (ctx->accum_pool == NULL) {
        if (worker_pool_init(&ctx->accum_pool, add) != AEE_SUCCESS) {
            FARF(ERROR, "FFN-down D3: unable to initialize accumulator FIFO workers");
            return HTP_STATUS_KSPLIT_THREADS;
        }
        ctx->accum_pool_threads = (uint32_t)add;
    }
    if (worker_pool_set_async_limit(ctx->worker_pool, producer_threads) != AEE_SUCCESS) {
        return HTP_STATUS_KSPLIT_THREADS;
    }

    float *accum = (float *)ctx->vtcm_base;
    uint8_t *p = (uint8_t *)ctx->vtcm_base + acc_bytes;
    __fp16 *scales = (__fp16 *)p;
    p += HTP_MM_HMX_TILE_SIZE;

    hmx_stream_fifo_weight_slot_t ring[HTP_MM_STREAM_MAX_SLOTS];
    hmx_stream_fifo_partial_slot_t partial_ring[HTP_MM_STREAM_MAX_SLOTS + 7];
    memset(ring, 0, sizeof(ring));
    memset(partial_ring, 0, sizeof(partial_ring));
    for (int i = 0; i < slots; ++i) {
        ring[i].act = (__fp16 *)p; p += a_bytes;
        ring[i].raw = p; p += q_bytes;
        ring[i].deq = (__fp16 *)p; p += w_bytes;
        ring[i].act_ki = -1;
    }
    for (int i = 0; i < part_slots; ++i) {
        partial_ring[i].data = (__fp16 *)p;
        p += o_bytes;
    }

    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    worker_callback_t dequant = wtype == HTP_TYPE_Q6_K
        ? dequantize_tiled_worker_loop_q6_k
        : dequantize_tiled_worker_loop_q4_1;
    uint32_t abort_flag = 0;
    // Keep dependency storage alive on error paths until all callbacks drain.
    uint32_t next_k[160];

    for (int region = 0; region < n; region += region_n) {
        float *rdst = dst + region;
        const float *rres = residual ? residual + region : NULL;
        for (int c = 0; c < nj; ++c) __atomic_store_n(&next_k[c], 0u, __ATOMIC_RELAXED);
        for (int i = 0; i < slots; ++i) ring[i].act_ki = -1;
        FARF(HIGH, "D3 FIFO region=%d begin slots=%d parts=%d dq=%d add=%d", region, slots, part_slots, dq, add);

        // Prime the raw-weight DMA ring.
        const int initial = hex_smin(slots, count);
        for (int j = 0; j < initial; ++j) {
            const int col = (j % nj) * nc;
            const int cols = hex_smin(nc, region_n - col);
            if (!ksplit_push_weight(ctx->dma[0], ring[j].raw, weight,
                                    region + col, cols, (j / nj) * kc,
                                    kc, k, tile_size)) goto fail;
        }

        // Prepare the first activation group and queue the first dequant batches.
        ring[0].act_ki = 0;
        if (stream_fifo_submit_activation(ctx, &ring[0], activation, m, kc,
                                          act_stride, at) != AEE_SUCCESS) goto fail;
        ring[0].act_submitted = 1;
        FARF(HIGH, "D3 FIFO initial activation submitted");
        for (int j = 0; j < initial; ++j) {
            const int col = (j % nj) * nc;
            const int cols = hex_smin(nc, region_n - col);
            ksplit_pop_weight(ctx->dma[0], cols);
            ring[j].ki = j / nj;
            ring[j].col = col;
            ring[j].cols = cols;
            if (stream_fifo_submit_dequant(ctx, &ring[j], cols, kc, row_stride,
                                           wtype, kt, kt_div, dequant, dq) != AEE_SUCCESS) goto fail;
            ring[j].deq_submitted = 1;
        }
        FARF(HIGH, "D3 FIFO initial dequant batches submitted");

        for (int j = 0; j < count; ++j) {
            hmx_stream_fifo_weight_slot_t *slot = &ring[j % slots];
            if (j >= slots) {
                const struct hmx_queue_desc done = hmx_queue_pop(ctx->hmx_queue);
                hmx_stream_fifo_weight_slot_t *retired = (hmx_stream_fifo_weight_slot_t *)done.data;
                if (done.func != stream_fifo_hmx_worker || retired == NULL) goto fail;
                hmx_stream_fifo_partial_slot_t *partial = &partial_ring[retired->part_idx];
                const int prev_job = (retired->ki - 1) * nj + retired->col / nc;
                hmx_stream_fifo_partial_slot_t *previous = retired->ki > 0
                    ? &partial_ring[prev_job % part_slots] : NULL;
                if (stream_fifo_submit_accum(ctx, partial, retired->part,
                        accum + (size_t)m * retired->col, rdst + retired->col,
                        rres ? rres + retired->col : NULL, &next_k[retired->col / nc],
                        retired->ki, previous, m, retired->cols, dst_stride, residual_stride,
                        retired->ki == 0, retired->ki == nk - 1, add, &abort_flag) != AEE_SUCCESS) goto fail;
            }

            const int ki = j / nj;
            const int col = (j % nj) * nc;
            const int cols = hex_smin(nc, region_n - col);

            // Activation is prepared once per K group and shared by all N chunks.
            hmx_stream_fifo_weight_slot_t *act_slot = &ring[ki % slots];
            if (j % nj == 0 && act_slot->act_ki != ki) {
                if (act_slot->act_submitted) {
                    worker_pool_async_batch_wait(&act_slot->act_batch);
                    act_slot->act_submitted = 0;
                }
                act_slot->act_ki = ki;
                if (stream_fifo_submit_activation(ctx, act_slot, activation, m, kc,
                                                  act_stride, at) != AEE_SUCCESS) goto fail;
                act_slot->act_submitted = 1;
            }

            if (j >= slots) {
                ksplit_pop_weight(ctx->dma[0], cols);
                slot->ki = ki;
                slot->col = col;
                slot->cols = cols;
                if (stream_fifo_submit_dequant(ctx, slot, cols, kc, row_stride,
                                               wtype, kt, kt_div, dequant, dq) != AEE_SUCCESS) goto fail;
                slot->deq_submitted = 1;
            }

            if (slot->deq_submitted) {
                worker_pool_async_batch_wait(&slot->deq_batch);
                slot->deq_submitted = 0;
            }
            if (j % nj == 0 && act_slot->act_submitted) {
                worker_pool_async_batch_wait(&act_slot->act_batch);
                act_slot->act_submitted = 0;
            }

            const int part_idx = j % part_slots;
            hmx_stream_fifo_partial_slot_t *partial = &partial_ring[part_idx];
            if (partial->accum.busy) {
                worker_pool_async_batch_wait(&partial->accum.batch);
                partial->accum.busy = 0;
            }

            slot->ki = ki;
            slot->col = col;
            slot->cols = cols;
            slot->part_idx = part_idx;
            slot->part = partial->data;
            hmx_matmul_job_init(&slot->job, slot->part, act_slot->act, slot->deq,
                                scales, m / 32, cols / 32, kt);
            if (!hmx_queue_push(ctx->hmx_queue,
                                hmx_queue_make_desc(stream_fifo_hmx_worker, slot))) goto fail;
            if (j == 0) {
                FARF(HIGH, "D3 FIFO first HMX job submitted");
            }

            // The raw buffer is free after dequantization, even while HMX reads
            // the independent FP16 buffer. Prefetch the next job for this slot.
            if (j + slots < count) {
                const int next = j + slots;
                const int next_col = (next % nj) * nc;
                if (!ksplit_push_weight(ctx->dma[0], slot->raw, weight,
                        region + next_col, hex_smin(nc, region_n - next_col),
                        (next / nj) * kc, kc, k, tile_size)) goto fail;
            }
        }

        // Drain HMX in FIFO order and submit every final partial to the add lane.
        for (int j = hex_smax(0, count - slots); j < count; ++j) {
            const struct hmx_queue_desc done = hmx_queue_pop(ctx->hmx_queue);
            hmx_stream_fifo_weight_slot_t *retired = (hmx_stream_fifo_weight_slot_t *)done.data;
            if (done.func != stream_fifo_hmx_worker || retired == NULL) goto fail;
            hmx_stream_fifo_partial_slot_t *partial = &partial_ring[retired->part_idx];
            const int prev_job = (retired->ki - 1) * nj + retired->col / nc;
            hmx_stream_fifo_partial_slot_t *previous = retired->ki > 0
                ? &partial_ring[prev_job % part_slots] : NULL;
            if (stream_fifo_submit_accum(ctx, partial, retired->part,
                    accum + (size_t)m * retired->col, rdst + retired->col,
                    rres ? rres + retired->col : NULL, &next_k[retired->col / nc],
                    retired->ki, previous, m, retired->cols, dst_stride, residual_stride,
                    retired->ki == 0, retired->ki == nk - 1, add, &abort_flag) != AEE_SUCCESS) goto fail;
        }

        for (int i = 0; i < part_slots; ++i) {
            if (partial_ring[i].accum.busy) {
                worker_pool_async_batch_wait(&partial_ring[i].accum.batch);
                partial_ring[i].accum.busy = 0;
            }
        }
    }

    worker_pool_set_async_limit(ctx->worker_pool, ctx->n_threads);
    worker_pool_set_async_limit(ctx->accum_pool, add);
    FARF(HIGH, "D3 FIFO complete");
    return 0;

fail:
    __atomic_store_n(&abort_flag, 1u, __ATOMIC_RELEASE);
    for (int i = 0; i < slots; ++i) {
        if (ring[i].deq_submitted) worker_pool_async_batch_wait(&ring[i].deq_batch);
        if (ring[i].act_submitted) worker_pool_async_batch_wait(&ring[i].act_batch);
    }
    for (int i = 0; i < part_slots; ++i) {
        if (partial_ring[i].accum.busy) worker_pool_async_batch_wait(&partial_ring[i].accum.batch);
    }
    while (!dma_queue_empty(ctx->dma[0])) dma_queue_pop(ctx->dma[0]);
    while (!hmx_queue_empty(ctx->hmx_queue)) hmx_queue_pop(ctx->hmx_queue);
    worker_pool_set_async_limit(ctx->worker_pool, ctx->n_threads);
    worker_pool_set_async_limit(ctx->accum_pool, add);
    FARF(ERROR, "FFN-down D3 FIFO queue failure");
    return HTP_STATUS_KSPLIT_QUEUE;
}

#endif

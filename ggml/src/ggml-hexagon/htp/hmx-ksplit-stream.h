// Opt-in FFN-down experiments. D/P preserve the original synchronous HVX
// producer; E uses asynchronous dequant and a separate accumulator worker pool.
// F uses coordinator-owned bounded rings with one active batch per HVX lane.
// G keeps the D2/E producer and uses independent queued accumulator batches.
// HMX retains its own queue; the multi-batch accumulator has per-batch tokens.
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
    int part_idx, job_index;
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
    FARF(ERROR, "[G_HMX_WORKER_BEGIN] job=%d ki=%d col=%d part=%d slot=%p",
         slot->job_index, slot->ki, slot->col, slot->part_idx, slot);
    hmx_matmul_worker_fn(&slot->job);
    FARF(ERROR, "[G_HMX_WORKER_END] job=%d ki=%d col=%d part=%d slot=%p",
         slot->job_index, slot->ki, slot->col, slot->part_idx, slot);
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
    if (ctx->accum_pool != NULL &&
        (ctx->accum_pool_threads != (uint32_t)add || ctx->accum_pool_async)) {
        worker_pool_release(&ctx->accum_pool);
        ctx->accum_pool_threads = 0;
        ctx->accum_pool_async = false;
    }
    if (ctx->accum_pool == NULL) {
        if (worker_pool_init(&ctx->accum_pool, add) != AEE_SUCCESS) {
            FARF(ERROR, "FFN-down async stream: unable to initialize accumulator worker pool");
            return HTP_STATUS_KSPLIT_THREADS;
        }
        ctx->accum_pool_threads = (uint32_t)add;
        ctx->accum_pool_async = false;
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




// D3.1 G mode: keep the proven D2/E producer (one outstanding dequant batch),
// but submit independent accumulator batches to the multi-batch FIFO pool.
// A column's K batches are serialized by the coordinator; different columns
// can remain queued/running concurrently.

typedef struct {
    __fp16 *data;
    ksplit_fp32_epilogue_t state;
    worker_pool_batch_t batch;
    int busy;
    int in_hmx;
    int job_index;
    int ki;
    int col_idx;
} hmx_stream_add_slot_t;

static void stream_multibatch_wait_add(hmx_stream_add_slot_t *slot, int *completed) {
    if (!slot->busy) return;
    FARF(ERROR, "[G_ADD_WAIT_BEGIN] job=%d col=%d ki=%d part=%p pending=%u completed=%d",
         slot->job_index, slot->col_idx, slot->ki, slot->data,
         __atomic_load_n(&slot->batch.pending, __ATOMIC_ACQUIRE), *completed);
    worker_pool_batch_wait(&slot->batch);
    FARF(ERROR, "[G_ADD_WAIT_END] job=%d col=%d ki=%d part=%p pending=%u",
         slot->job_index, slot->col_idx, slot->ki, slot->data,
         __atomic_load_n(&slot->batch.pending, __ATOMIC_ACQUIRE));
    slot->busy = 0;
    ++(*completed);
}

static AEEResult stream_multibatch_submit_add(struct htp_context *ctx,
                                               worker_pool_context_t accum_pool,
                                               hmx_stream_add_slot_t *partial_ring,
                                               int part_slots,
                                               int *last_slot_by_col,
                                               hmx_stream_slot_t *retired,
                                               int nk, int m, int nc,
                                               int dst_stride,
                                               uint32_t residual_stride,
                                               float *accum, float *dst,
                                               const float *residual,
                                               int add_threads, int producer_threads,
                                               int *add_submitted, int *add_completed) {
    if (retired->part_idx < 0 || retired->part_idx >= part_slots) return AEE_EBADSTATE;
    hmx_stream_add_slot_t *slot = &partial_ring[retired->part_idx];
    FARF(ERROR, "[G_ADD_RETIRE] job=%d ki=%d col=%d part=%d busy=%d in_hmx=%d slot_job=%d",
         retired->job_index, retired->ki, retired->col, retired->part_idx,
         slot->busy, slot->in_hmx, slot->job_index);
    if (!slot->in_hmx || slot->job_index != retired->job_index) return AEE_EBADSTATE;
    slot->in_hmx = 0;

    const int col_idx = retired->col / nc;
    const int prev_idx = last_slot_by_col[col_idx];
    if (prev_idx >= 0 && prev_idx != retired->part_idx) {
        hmx_stream_add_slot_t *prev = &partial_ring[prev_idx];
        if (prev->busy && prev->col_idx == col_idx && prev->ki < retired->ki) {
            stream_multibatch_wait_add(prev, add_completed);
        }
    }
    if (slot->busy) stream_multibatch_wait_add(slot, add_completed);

    slot->state.partial = retired->part;
    slot->state.accum = accum + (size_t)m * retired->col;
    slot->state.dst = dst + retired->col;
    slot->state.residual = residual ? residual + retired->col : NULL;
    slot->state.ntiles = (m / 32) * (retired->cols / 32);
    slot->state.nct = retired->cols / 32;
    slot->state.dst_stride = dst_stride;
    slot->state.residual_stride = residual_stride;
    slot->state.first = retired->ki == 0;
    slot->state.last = retired->ki == nk - 1;
    slot->state.traces = &ctx->trace[producer_threads];
    slot->ki = retired->ki;
    slot->col_idx = col_idx;
    slot->job_index = retired->job_index;

    const int tasks = hex_smin(slot->state.ntiles, add_threads);
    FARF(ERROR, "[G_ADD_SUBMIT_BEGIN] job=%d col=%d ki=%d part=%d tasks=%d pool_pending=%u",
         retired->job_index, col_idx, retired->ki, retired->part_idx, tasks,
         worker_pool_async_pending(accum_pool));
    if (worker_pool_submit_func_async(accum_pool, ksplit_fp32_epilogue_worker,
                                      &slot->state, tasks, &slot->batch) != AEE_SUCCESS) {
        FARF(ERROR, "FFN-down G: accumulator FIFO submit failed job=%d col=%d k=%d pending=%u",
             retired->job_index, col_idx, retired->ki, worker_pool_async_pending(accum_pool));
        return AEE_EBADSTATE;
    }
    slot->busy = 1;
    last_slot_by_col[col_idx] = retired->part_idx;
    FARF(ERROR, "[G_ADD_SUBMIT_END] job=%d col=%d ki=%d part=%d token_pending=%u pool_pending=%u",
         retired->job_index, col_idx, retired->ki, retired->part_idx,
         __atomic_load_n(&slot->batch.pending, __ATOMIC_ACQUIRE),
         worker_pool_async_pending(accum_pool));
    if (*add_submitted == 0) {
        FARF(ERROR, "FFN-down G: first accumulator batch submitted job=%d tasks=%d",
             retired->job_index, tasks);
    }
    ++(*add_submitted);
    return AEE_SUCCESS;
}

static int hmx_mm_stream_multibatch_run(struct htp_context *ctx, float *dst, const float *residual,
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
    const size_t acc_bytes = htp_mm_ksplit_acc_bytes(HTP_MM_KSPLIT_STREAM_MULTIBATCH, m, region_n);
    const size_t total = htp_mm_stream_fifo_vtcm_size(m, kc, nc, region_n, slots,
                                                       add_depth, tile_size);
    if (slots < 2 || slots > HTP_MM_STREAM_MAX_SLOTS || add_depth < 1 || add_depth > 7 ||
        dq < 1 || add < 1 || producer_threads + add > (int)ctx->n_threads || nj > 160) {
        return HTP_STATUS_KSPLIT_THREADS;
    }
    if (total > ctx->vtcm_size) return HTP_STATUS_KSPLIT_BUDGET;
    if ((unsigned)(slots + 2) >= hmx_queue_capacity(ctx->hmx_queue)) return HTP_STATUS_KSPLIT_QUEUE;
#if __HVX_ARCH__ >= 75
    if ((unsigned)(slots + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#else
    if ((unsigned)(slots * (nc / 32) + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#endif

    FARF(ERROR, "[G_ENTER] kc=%d nc=%d slots=%d add_depth=%d part_slots=%d jobs=%d regions=%d",
         kc, nc, slots, add_depth, part_slots, count, n / region_n);
    if (ctx->accum_pool != NULL &&
        (ctx->accum_pool_threads != (uint32_t)add || !ctx->accum_pool_async)) {
        worker_pool_release(&ctx->accum_pool);
        ctx->accum_pool_threads = 0;
        ctx->accum_pool_async = false;
    }
    if (ctx->accum_pool == NULL) {
        if (worker_pool_init_async(&ctx->accum_pool, add) != AEE_SUCCESS) {
            FARF(ERROR, "FFN-down G: unable to initialize multi-batch accumulator pool");
            return HTP_STATUS_KSPLIT_THREADS;
        }
        ctx->accum_pool_threads = (uint32_t)add;
        ctx->accum_pool_async = true;
    }
    worker_pool_context_t accum_pool = ctx->accum_pool;
    if (accum_pool == NULL) return HTP_STATUS_KSPLIT_THREADS;
    FARF(ERROR, "[G_POOL_READY] threads=%d queue_capacity=%u pool=%p",
         add, WORKER_POOL_ASYNC_QUEUE_CAPACITY, accum_pool);

    struct htp_thread_trace *saved_dma_trace = ctx->dma[0]->trace;
    ctx->dma[0]->trace = NULL;

    float *accum = (float *)ctx->vtcm_base;
    uint8_t *p = (uint8_t *)ctx->vtcm_base + acc_bytes;
    __fp16 *scales = (__fp16 *)p;
    p += HTP_MM_HMX_TILE_SIZE;

    hmx_stream_slot_t ring[HTP_MM_STREAM_MAX_SLOTS];
    hmx_stream_add_slot_t partial_ring[HTP_MM_STREAM_MAX_SLOTS + 7];
    memset(ring, 0, sizeof(ring));
    memset(partial_ring, 0, sizeof(partial_ring));
    for (int i = 0; i < slots; ++i) {
        ring[i].act = (__fp16 *)p; p += a_bytes;
        ring[i].raw = p; p += q_bytes;
        ring[i].deq = (__fp16 *)p; p += w_bytes;
        ring[i].part = NULL;
        ring[i].part_idx = -1;
        ring[i].job_index = -1;
    }
    for (int i = 0; i < part_slots; ++i) {
        partial_ring[i].data = (__fp16 *)p;
        p += o_bytes;
        partial_ring[i].batch.pending = 0;
    }

    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    worker_callback_t dequant = wtype == HTP_TYPE_Q6_K
        ? dequantize_tiled_worker_loop_q6_k : dequantize_tiled_worker_loop_q4_1;

    int add_submitted = 0;
    int add_completed = 0;
    for (int region = 0; region < n; region += region_n) {
        float *rdst = dst + region;
        const float *rres = residual ? residual + region : NULL;
        int last_slot_by_col[160];
        for (int c = 0; c < nj; ++c) last_slot_by_col[c] = -1;
        add_submitted = 0;
        add_completed = 0;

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

            FARF(ERROR, "[G_LOOP_BEGIN] region=%d j=%d ring_slot=%d pool_pending=%u",
                 region, j, j % slots, worker_pool_async_pending(accum_pool));
            if (j >= slots) {
                FARF(ERROR, "[G_HMX_WAIT_BEGIN] region=%d j=%d expected_job=%d",
                     region, j, j - slots);
                const struct hmx_queue_desc done = hmx_queue_pop(ctx->hmx_queue);
                retired = (hmx_stream_slot_t *)done.data;
                FARF(ERROR, "[G_HMX_WAIT_END] region=%d j=%d done_func=%p done_data=%p job=%d",
                     region, j, done.func, done.data,
                     retired ? retired->job_index : -1);
                if (done.func != stream_hmx_worker || retired == NULL) goto fail;
            }

            const int ki = j / nj;
            const int col = (j % nj) * nc;
            const int cols = hex_smin(nc, region_n - col);
            __fp16 *act = ring[ki % slots].act;

            if (j % nj == 0) {
                transfer_activation_chunk_threaded(ctx, act, activation + ki * kc,
                                                   m, kc, act_stride, at, kc, NULL, 0);
            }

            FARF(ERROR, "[G_DEQ_SUBMIT_BEGIN] region=%d j=%d ki=%d col=%d ring_slot=%d cols=%d",
                 region, j, ki, col, j % slots, cols);
            ksplit_pop_weight(ctx->dma[0], cols);
            if (stream_dequant_submit(ctx, slot, slot->raw, slot->deq, cols, kc,
                                      row_stride, wtype, kt, kt_div, dequant, dq) != AEE_SUCCESS) goto fail;
            FARF(ERROR, "[G_DEQ_SUBMIT_END] region=%d j=%d ki=%d col=%d",
                 region, j, ki, col);

            // Submit the retired partial immediately. Only a previous K batch
            // for the same output column is awaited; other columns stay queued.
            if (retired != NULL) {
                if (stream_multibatch_submit_add(ctx, accum_pool, partial_ring,
                        part_slots, last_slot_by_col, retired, nk, m, nc,
                        dst_stride, residual_stride, accum, rdst, rres,
                        add, producer_threads, &add_submitted, &add_completed) != AEE_SUCCESS) goto fail;
            }

            // The producer remains D2/E: one dequant batch at a time.
            FARF(ERROR, "[G_DEQ_WAIT_BEGIN] region=%d j=%d ki=%d col=%d",
                 region, j, ki, col);
            worker_pool_wait(ctx->worker_pool);
            FARF(ERROR, "[G_DEQ_WAIT_END] region=%d j=%d ki=%d col=%d",
                 region, j, ki, col);

            const int part_idx = j % part_slots;
            hmx_stream_add_slot_t *partial = &partial_ring[part_idx];
            if (partial->busy) {
                FARF(ERROR, "[G_PARTIAL_REUSE_WAIT] region=%d j=%d part=%d old_job=%d",
                     region, j, part_idx, partial->job_index);
                stream_multibatch_wait_add(partial, &add_completed);
            }
            if (partial->in_hmx) {
                FARF(ERROR, "[G_PARTIAL_STILL_HMX] region=%d j=%d part=%d old_job=%d",
                     region, j, part_idx, partial->job_index);
                goto fail;
            }
            partial->in_hmx = 1;
            partial->job_index = j;

            slot->part = partial->data;
            slot->part_idx = part_idx;
            slot->job_index = j;
            slot->ki = ki;
            slot->col = col;
            slot->cols = cols;
            hmx_matmul_job_init(&slot->job, slot->part, act, slot->deq, scales,
                                m / 32, cols / 32, kt);
            FARF(ERROR, "[G_HMX_SUBMIT_BEGIN] region=%d job=%d ki=%d col=%d part=%d ring_slot=%d",
                 region, j, ki, col, part_idx, j % slots);
            if (!hmx_queue_push(ctx->hmx_queue,
                                hmx_queue_make_desc(stream_hmx_worker, slot))) goto fail;
            FARF(ERROR, "[G_HMX_SUBMIT_END] region=%d job=%d ki=%d col=%d part=%d",
                 region, j, ki, col, part_idx);
            if (j == 0) {
                FARF(ERROR, "FFN-down G: first HMX job submitted");
            }

            if (j + slots < count) {
                const int next = j + slots;
                const int next_col = (next % nj) * nc;
                if (!ksplit_push_weight(ctx->dma[0], slot->raw, weight,
                                        region + next_col,
                                        hex_smin(nc, region_n - next_col),
                                        (next / nj) * kc, kc, k, tile_size)) goto fail;
            }
        }

        for (int j = hex_smax(0, count - slots); j < count; ++j) {
            FARF(ERROR, "[G_DRAIN_HMX_WAIT_BEGIN] region=%d drain_j=%d", region, j);
            const struct hmx_queue_desc done = hmx_queue_pop(ctx->hmx_queue);
            hmx_stream_slot_t *retired = (hmx_stream_slot_t *)done.data;
            FARF(ERROR, "[G_DRAIN_HMX_WAIT_END] region=%d drain_j=%d job=%d",
                 region, j, retired ? retired->job_index : -1);
            if (done.func != stream_hmx_worker || retired == NULL) goto fail;
            if (stream_multibatch_submit_add(ctx, accum_pool, partial_ring,
                    part_slots, last_slot_by_col, retired, nk, m, nc,
                    dst_stride, residual_stride, accum, rdst, rres,
                    add, producer_threads, &add_submitted, &add_completed) != AEE_SUCCESS) goto fail;
        }

        for (int i = 0; i < part_slots; ++i) {
            if (partial_ring[i].in_hmx) goto fail;
            if (partial_ring[i].busy) stream_multibatch_wait_add(&partial_ring[i], &add_completed);
        }
        FARF(ERROR, "[G_REGION_COMPLETE] region=%d submitted=%d completed=%d pool_pending=%u",
             region, add_submitted, add_completed, worker_pool_async_pending(accum_pool));
        if (add_submitted != count || add_completed != count) goto fail;
    }

    ctx->dma[0]->trace = saved_dma_trace;
    FARF(ERROR, "[G_COMPLETE] jobs=%d", add_completed);
    return 0;

fail:
    worker_pool_wait(ctx->worker_pool);
    for (int i = 0; i < part_slots; ++i) {
        if (partial_ring[i].busy) stream_multibatch_wait_add(&partial_ring[i], &add_completed);
    }
    while (!dma_queue_empty(ctx->dma[0])) dma_queue_pop(ctx->dma[0]);
    while (!hmx_queue_empty(ctx->hmx_queue)) hmx_queue_pop(ctx->hmx_queue);
    ctx->dma[0]->trace = saved_dma_trace;
    FARF(ERROR, "FFN-down G multi-batch queue failure");
    return HTP_STATUS_KSPLIT_QUEUE;
}

// D3-S: retain the proven E-mode worker pool and move queued work to the
// coordinator. A queue entry is represented by its monotonically increasing
// job index. Only the coordinator mutates ownership counters or descriptors.
// No new futex protocol, per-worker spin lock, or K dependency busy-wait.
//
// Weight ring: raw can be reused after dequant, FP16 W after HMX retirement.
// Partial ring: HMX reserves a slot at issue and releases it after add.
// Global FIFO retirement/accumulation preserves per-column K order.

static bool stream_fifo_dma_ready(dma_queue *q, int cols) {
#if __HVX_ARCH__ >= 75
    (void)cols;
    const unsigned int need = 1;
#else
    const unsigned int need = cols / 32;
#endif
    if (dma_queue_depth(q) < need) return false;
    for (unsigned int i = 0; i < need; ++i) {
        const volatile dma_descriptor_2d *d = &q->desc[(q->pop_idx + i) & q->idx_mask];
        if (!d->done) return false;
    }
    return true;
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
    const size_t total = htp_mm_stream_fifo_vtcm_size(m, kc, nc, region_n, slots, add_depth, tile_size);
    if (slots < 2 || slots > HTP_MM_STREAM_MAX_SLOTS || add_depth < 1 || add_depth > 7 ||
        at < 1 || dq < 1 || add < 1 || producer_threads + add > (int)ctx->n_threads) {
        return HTP_STATUS_KSPLIT_THREADS;
    }
    if (total > ctx->vtcm_size) return HTP_STATUS_KSPLIT_BUDGET;
    if ((unsigned)(slots + 2) >= hmx_queue_capacity(ctx->hmx_queue)) return HTP_STATUS_KSPLIT_QUEUE;
#if __HVX_ARCH__ >= 75
    if ((unsigned)(slots + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#else
    if ((unsigned)(slots * (nc / 32) + 1) >= dma_queue_capacity(ctx->dma[0])) return HTP_STATUS_KSPLIT_DMA_CAP;
#endif

    // ERROR severity intentionally survives the release FARF macro. These
    // diagnostic messages are not kernel errors unless labeled stall/failure.
    FARF(ERROR, "D3S enter slots=%d parts=%d jobs=%d dq=%d add=%d", slots, part_slots, count, dq, add);
    if (ctx->accum_pool != NULL &&
        (ctx->accum_pool_threads != (uint32_t)add || ctx->accum_pool_async)) {
        worker_pool_release(&ctx->accum_pool);
        ctx->accum_pool_threads = 0;
        ctx->accum_pool_async = false;
    }
    if (ctx->accum_pool == NULL) {
        if (worker_pool_init(&ctx->accum_pool, add) != AEE_SUCCESS) {
            FARF(ERROR, "D3S accumulator pool initialization failed");
            return HTP_STATUS_KSPLIT_THREADS;
        }
        ctx->accum_pool_threads = (uint32_t)add;
        ctx->accum_pool_async = false;
    }
    worker_pool_context_t accum_pool = ctx->accum_pool;
    if (accum_pool == NULL) return HTP_STATUS_KSPLIT_THREADS;
    FARF(ERROR, "D3S pool ready");

    // Same trace ownership as E: producer and accumulator have disjoint
    // logical trace lanes. The coordinator does not share DMA trace[0].
    struct htp_thread_trace *saved_dma_trace = ctx->dma[0]->trace;
    ctx->dma[0]->trace = NULL;

    float *accum = (float *)ctx->vtcm_base;
    uint8_t *p = (uint8_t *)ctx->vtcm_base + acc_bytes;
    __fp16 *scales = (__fp16 *)p;
    p += HTP_MM_HMX_TILE_SIZE;
    hmx_stream_slot_t ring[HTP_MM_STREAM_MAX_SLOTS];
    __fp16 *part_ring[HTP_MM_STREAM_MAX_SLOTS + 7];
    memset(ring, 0, sizeof(ring));
    for (int i = 0; i < slots; ++i) {
        ring[i].act = (__fp16 *)p; p += a_bytes;
        ring[i].raw = p; p += q_bytes;
        ring[i].deq = (__fp16 *)p; p += w_bytes;
    }
    for (int i = 0; i < part_slots; ++i) {
        part_ring[i] = (__fp16 *)p; p += o_bytes;
    }

    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00));
    worker_callback_t dequant = wtype == HTP_TYPE_Q6_K
        ? dequantize_tiled_worker_loop_q6_k : dequantize_tiled_worker_loop_q4_1;

    // Each lane has precisely one submitted batch; queued descriptors are
    // implicit in the ring counters. States remain live until completion.
    enum { PROD_IDLE, PROD_ACT, PROD_DEQ } producer = PROD_IDLE;
    bool add_busy = false;
    activation_transfer_task_state_t act_state;
    ksplit_fp32_epilogue_t add_state;

    for (int region = 0; region < n; region += region_n) {
        float *rdst = dst + region;
        const float *rres = residual ? residual + region : NULL;
        int prefetched = 0, prepared = 0, issued = 0, retired = 0, added = 0;
        int act_ready_ki = -1;
        uint32_t idle_polls = 0;
        uint64_t idle_since = 0;
        bool stall_reported = false;

        while (added < count) {
            bool progress = false;

            // Harvest completed HVX batches without blocking either lane.
            if (producer != PROD_IDLE && worker_pool_done(ctx->worker_pool)) {
                if (producer == PROD_ACT) {
                    act_ready_ki = prepared / nj;
                } else {
                    ++prepared;
                }
                producer = PROD_IDLE;
                progress = true;
            }
            if (add_busy && worker_pool_done(accum_pool)) {
                ++added;
                add_busy = false;
                progress = true;
            }

            // Retire completed HMX descriptors only; never block on a queue
            // item while another ready stage could be submitted.
            while (retired < issued && !hmx_queue_empty(ctx->hmx_queue)) {
                struct hmx_queue *q = ctx->hmx_queue;
                if (!atomic_load(&q->desc[q->idx_pop].done)) break;
                const struct hmx_queue_desc done = hmx_queue_pop_one(q);
                const uint32_t sig = (uint32_t)done.func;
                if (sig <= HMX_QUEUE_KILL) {
                    progress = true;
                    continue;
                }
                if (done.func != stream_hmx_worker || done.data != &ring[retired % slots]) goto fail;
                ++retired;
                progress = true;
            }

            // A completed HMX partial is a queued add task. The accumulator
            // consumes these strictly in order, with no worker-side dependency.
            if (!add_busy && added < retired) {
                const int ki = added / nj;
                const int col = (added % nj) * nc;
                const int cols = hex_smin(nc, region_n - col);
                add_state = (ksplit_fp32_epilogue_t) {
                    .partial = part_ring[added % part_slots],
                    .accum = accum + (size_t)m * col,
                    .dst = rdst + col,
                    .residual = rres ? rres + col : NULL,
                    .ntiles = (m / 32) * (cols / 32), .nct = cols / 32,
                    .dst_stride = dst_stride, .residual_stride = residual_stride,
                    .first = ki == 0, .last = ki == nk - 1,
                    .traces = &ctx->trace[producer_threads],
                };
                if (ksplit_fp32_epilogue_submit(accum_pool, &add_state, add) != AEE_SUCCESS) goto fail;
                add_busy = true;
                progress = true;
            }

            // Issue all ready FP16 weight blocks while partial storage exists.
            while (issued < prepared && issued - added < part_slots) {
                const int ki = issued / nj;
                const int col = (issued % nj) * nc;
                const int cols = hex_smin(nc, region_n - col);
                hmx_stream_slot_t *slot = &ring[issued % slots];
                slot->part = part_ring[issued % part_slots];
                hmx_matmul_job_init(&slot->job, slot->part, ring[ki % slots].act,
                                    slot->deq, scales, m / 32, cols / 32, kt);
                if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(stream_hmx_worker, slot))) goto fail;
                if (issued == 0) {
                    FARF(ERROR, "D3S first HMX submitted region=%d", region);
                }
                ++issued;
                progress = true;
            }

            // Raw storage is independent of W storage. Refill raw slots as
            // soon as the previous dequant has completed.
            while (prefetched < count && prefetched - prepared < slots) {
                const int col = (prefetched % nj) * nc;
                const int cols = hex_smin(nc, region_n - col);
                if (!ksplit_push_weight(ctx->dma[0], ring[prefetched % slots].raw, weight,
                        region + col, cols, (prefetched / nj) * kc, kc, k, tile_size)) goto fail;
                ++prefetched;
                progress = true;
            }

            // Submit producer work as early as possible, independent of the
            // add backlog. Reuse an activation slot only after every HMX
            // consumer of its previous K group has retired.
            if (producer == PROD_IDLE && prepared < count && prepared - retired < slots) {
                const int ki = prepared / nj;
                const int col = (prepared % nj) * nc;
                const int cols = hex_smin(nc, region_n - col);
                if (act_ready_ki != ki) {
                    if (ki < slots || retired >= (ki - slots + 1) * nj) {
                        const size_t chunks = at == 1 ? (size_t)m : 32;
                        act_state = (activation_transfer_task_state_t) {
                            .dst = ring[ki % slots].act, .src = activation + ki * kc,
                            .n_tasks = (m + chunks - 1) / chunks,
                            .n_tot_chunks = m, .n_chunks_per_task = chunks,
                            .k_block = kc, .k_stride = act_stride, .k_valid = kc,
                            .traces = ctx->trace, .ctx = ctx,
                            .vtcm_f32_act = NULL, .vtcm_f32_act_bytes_per_thread = 0,
                            .dma_step_rows = 2, .dma_step_rows_shift = 1,
                        };
                        const int tasks = hex_smin(at, (int)act_state.n_tasks);
                        if (worker_pool_run_func_async(ctx->worker_pool, transfer_activation_chunk_worker_fn,
                                                       &act_state, tasks) != AEE_SUCCESS) goto fail;
                        producer = PROD_ACT;
                        progress = true;
                    }
                } else if (prepared < prefetched && stream_fifo_dma_ready(ctx->dma[0], cols)) {
                    hmx_stream_slot_t *slot = &ring[prepared % slots];
                    ksplit_pop_weight(ctx->dma[0], cols);
                    if (stream_dequant_submit(ctx, slot, slot->raw, slot->deq, cols, kc, row_stride,
                                              wtype, kt, kt_div, dequant, dq) != AEE_SUCCESS) goto fail;
                    producer = PROD_DEQ;
                    progress = true;
                }
            }

            if (progress) {
                idle_polls = 0;
                stall_reported = false;
            } else {
                // Poll DMA with the same memory barrier used by dma_queue_pop.
                if (!dma_queue_empty(ctx->dma[0])) {
                    (void)dmpoll();
                }
                if (idle_polls == 0) idle_since = HAP_perf_get_qtimer_count();
                ++idle_polls;
                if (!stall_reported && (idle_polls & 1023u) == 0 &&
                    HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - idle_since) >= 250000u) {
                    FARF(ERROR, "D3S stall region=%d raw=%d deq=%d issue=%d retire=%d add=%d producer=%d act_ki=%d add_busy=%d",
                         region, prefetched, prepared, issued, retired, added, (int)producer, act_ready_ki, (int)add_busy);
                    stall_reported = true;
                }
                hex_pause();
            }
        }
    }
    ctx->dma[0]->trace = saved_dma_trace;
    FARF(ERROR, "D3S complete");
    return 0;

fail:
    // Preserve descriptor and stack lifetimes on failure; never return while
    // a worker is still reading them or HMX/DMA still own VTCM.
    if (producer != PROD_IDLE) worker_pool_wait(ctx->worker_pool);
    if (add_busy) worker_pool_wait(accum_pool);
    while (!dma_queue_empty(ctx->dma[0])) dma_queue_pop(ctx->dma[0]);
    while (!hmx_queue_empty(ctx->hmx_queue)) hmx_queue_pop(ctx->hmx_queue);
    ctx->dma[0]->trace = saved_dma_trace;
    FARF(ERROR, "D3S queue failure");
    return HTP_STATUS_KSPLIT_QUEUE;
}

#endif

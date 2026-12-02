// Opt-in FFN-down experiment. Included after existing K-split helpers.
// No production-path change. One producer uses the existing synchronous HVX
// worker pool; HMX has its own queue. Never submit nested worker_pool calls.
// All slots have independent raw/FP16/partial storage. Activation slots are
// keyed by K-group; retire before reuse. Direct DDR HVX activation preparation
// avoids interfering with the outstanding weight DMA queue.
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
    state->traces = NULL; // D2 uses main-thread span events; avoid trace-slot sharing with the add lane.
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
#endif

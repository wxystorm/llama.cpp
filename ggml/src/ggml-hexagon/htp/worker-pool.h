#ifndef HTP_WORKER_POOL_H
#define HTP_WORKER_POOL_H

// MACRO enables function to be visible in shared-library case.
#define WORKERPOOL_API __attribute__((visibility("default")))

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// signature of callbacks to be invoked by worker threads
typedef void (*worker_callback_t)(unsigned int n, unsigned int i, void *);

/// Typedef of worker_pool context
typedef void * worker_pool_context_t;

/// descriptor for requested callback
typedef struct {
    worker_callback_t func;
    void *            data;
} worker_pool_job_t;

// Completion token for one asynchronous batch. Initialize with
// WORKER_POOL_BATCH_INIT and keep alive until pending reaches zero.
typedef struct {
    volatile uint32_t pending;
} worker_pool_batch_t;

#define WORKER_POOL_BATCH_INIT { 0 }
#define WORKER_POOL_ASYNC_QUEUE_CAPACITY 128

#define WORKER_THREAD_STACK_SZ  (2 * 16384)

/// Maximum supported number of worker threads.
#define MAX_NUM_WORKERS 10

#if __HVX_ARCH__ > 79
#define WORKER_POOL_POLL_COUNT  2000
#else
#define WORKER_POOL_POLL_COUNT  1
#endif

// Initialize worker pool.
WORKERPOOL_API AEEResult worker_pool_init(worker_pool_context_t * context, uint32_t n_threads);

// Initialize a pool dedicated to multi-batch asynchronous submissions.
// Legacy synchronous and single-batch APIs are intentionally disabled on it.
WORKERPOOL_API AEEResult worker_pool_init_async(worker_pool_context_t * context, uint32_t n_threads);
WORKERPOOL_API AEEResult worker_pool_set_async_mode(worker_pool_context_t context, int enabled);

// Initialize worker pool with custom stack size
WORKERPOOL_API AEEResult worker_pool_init_with_stack_size(worker_pool_context_t * context,
                                                          uint32_t                n_threads,
                                                          uint32_t                stack_size);

// Kill worker threads and release worker pool resources
WORKERPOOL_API void worker_pool_release(worker_pool_context_t * context);

// Run jobs with the worker pool.
WORKERPOOL_API AEEResult worker_pool_run_jobs(worker_pool_context_t context, worker_pool_job_t * job, unsigned int n);

WORKERPOOL_API AEEResult worker_pool_run_func(worker_pool_context_t context,
                                              worker_callback_t     func,
                                              void *                data,
                                              unsigned int          n);

// Asynchronous batch API. One outstanding batch per pool; all n jobs run on pool workers.
WORKERPOOL_API AEEResult worker_pool_run_jobs_async(worker_pool_context_t context, worker_pool_job_t * job, unsigned int n);
WORKERPOOL_API AEEResult worker_pool_run_func_async(worker_pool_context_t context,
                                                    worker_callback_t     func,
                                                    void *                data,
                                                    unsigned int          n);
WORKERPOOL_API int worker_pool_done(worker_pool_context_t context);
WORKERPOOL_API AEEResult worker_pool_wait(worker_pool_context_t context);

// Submit independent batches to the bounded FIFO. Multiple batches may remain
// in flight concurrently; each batch has its own completion token. The queue
// holds at most WORKER_POOL_ASYNC_QUEUE_CAPACITY waiting jobs (running jobs are
// not counted against this capacity). A full queue returns AEE_EBADSTATE;
// retry after polling or waiting for an existing batch. Keep batch and data
// storage alive until worker_pool_batch_done(batch) becomes true. Jobs from
// different batches may execute and complete out of order.
WORKERPOOL_API AEEResult worker_pool_submit_jobs_async(worker_pool_context_t context,
                                                        worker_pool_job_t * jobs,
                                                        unsigned int n,
                                                        worker_pool_batch_t * batch);
WORKERPOOL_API AEEResult worker_pool_submit_func_async(worker_pool_context_t context,
                                                        worker_callback_t func,
                                                        void * data,
                                                        unsigned int n,
                                                        worker_pool_batch_t * batch);
WORKERPOOL_API int worker_pool_batch_done(const worker_pool_batch_t * batch);
WORKERPOOL_API AEEResult worker_pool_batch_wait(worker_pool_batch_t * batch);
WORKERPOOL_API unsigned int worker_pool_async_pending(worker_pool_context_t context);

WORKERPOOL_API AEEResult worker_pool_set_thread_priority(worker_pool_context_t context, unsigned int prio);
WORKERPOOL_API AEEResult worker_pool_get_thread_priority(worker_pool_context_t context, unsigned int * prio);
WORKERPOOL_API AEEResult worker_pool_retrieve_thread_id(worker_pool_context_t context, unsigned int * tids);

#ifdef __cplusplus
}
#endif

#endif  // #ifndef HTP_WORKER_POOL_H

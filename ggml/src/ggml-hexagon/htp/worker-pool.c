#include "worker-pool.h"
#include "hex-utils.h"

#include <qurt.h>
#include <qurt_hvx.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HAP_farf.h"

#define LOWEST_USABLE_QURT_PRIO (254)

struct worker_pool_s;

// internal structure kept in thread-local storage per instance of worker pool
typedef struct {
    struct worker_pool_s * pool;
    unsigned int           id;
} worker_context_t;

// internal structure kept in thread-local storage per instance of worker pool
typedef struct worker_pool_s {
    worker_pool_job_t job[MAX_NUM_WORKERS];      // list of job descriptors
    qurt_thread_t     thread[MAX_NUM_WORKERS];   // thread ID's of the workers
    worker_context_t  context[MAX_NUM_WORKERS];  // worker contexts
    void *            stack[MAX_NUM_WORKERS];    // thread stack pointers
    unsigned int      n_threads;                 // number of workers in this pool

    atomic_uint seqn;                            // seqno used to detect new jobs
    atomic_uint next_job;                        // next job index
    atomic_uint n_pending;                       // number of pending jobs
    atomic_uint n_jobs;                          // number of current jobs
    atomic_bool killed;                          // threads need to exit

    // Bounded FIFO for independent asynchronous batches.
    struct worker_pool_async_job_s * async_jobs_ptr; // dynamically allocated queue storage
    uint32_t async_head, async_tail;
    atomic_flag async_lock;
    atomic_uint async_active;
    atomic_uint async_limit;
    atomic_bool async_enabled;
    atomic_uint async_done_seq; // Completion notification for the dispatcher, not workers.
} worker_pool_t;

#define WORKER_POOL_ASYNC_QUEUE_CAPACITY 256

typedef struct worker_pool_async_job_s {
    worker_callback_t func;
    void *data;
    worker_pool_async_batch_t *batch;
    unsigned int n;
    unsigned int i;
} worker_pool_async_job_t;

static void worker_pool_main(void * context) {
    worker_context_t * me   = (worker_context_t *) context;
    worker_pool_t *    pool = me->pool;

    FARF(HIGH, "worker-pool: thread %u started", me->id);

    unsigned int prev_seqn = 0;
    unsigned int poll_cnt  = WORKER_POOL_POLL_COUNT;
    while (!atomic_load(&pool->killed)) {
        // Sample the notification before testing the queue predicate. A
        // publication after the sample changes seqn, preventing a lost wake.
        const unsigned int seqn = atomic_load(&pool->seqn);
        if (atomic_load(&pool->async_enabled)) {
            worker_pool_async_job_t job;
            int have_job = 0;
            // Fixed eligible worker IDs keep the producer lane within its
            // assigned HVX width, even across many queued batches.
            if (me->id < atomic_load(&pool->async_limit)) {
                while (atomic_flag_test_and_set_explicit(&pool->async_lock, memory_order_acquire)) {
                    hex_pause();
                }
                if (atomic_load(&pool->async_enabled) &&
                    me->id < atomic_load(&pool->async_limit) &&
                    pool->async_head != pool->async_tail) {
                    job = pool->async_jobs_ptr[pool->async_head % WORKER_POOL_ASYNC_QUEUE_CAPACITY];
                    pool->async_head++;
                    atomic_fetch_add(&pool->async_active, 1);
                    have_job = 1;
                }
                atomic_flag_clear_explicit(&pool->async_lock, memory_order_release);
            }
            if (have_job) {
                job.func(job.n, job.i, job.data);
                atomic_fetch_sub(&pool->async_active, 1);
                // Once pending reaches zero, the caller can reuse the token.
                // Do not dereference job.batch again after this decrement.
                if (__atomic_sub_fetch(&job.batch->pending, 1u, __ATOMIC_ACQ_REL) == 0) {
                    atomic_fetch_add(&pool->async_done_seq, 1);
                    qurt_futex_wake(&pool->async_done_seq, 1);
                }
                continue;
            }
            // No FIFO work for this worker. Do not interpret FIFO notifications
            // as a legacy batch. Drop any retained HVX context before sleeping.
            prev_seqn = seqn;
            poll_cnt = WORKER_POOL_POLL_COUNT;
            qurt_hvx_unlock();
            if (!atomic_load(&pool->killed)) qurt_futex_wait(&pool->seqn, seqn);
            continue;
        }

        if (seqn == prev_seqn) {
            // drop HVX context while spinning
            if (poll_cnt > 1 && poll_cnt == WORKER_POOL_POLL_COUNT) {
                qurt_hvx_unlock();
            }
            if (--poll_cnt) {
                hex_pause();
                continue;
            }
            if (!atomic_load(&pool->killed)) qurt_futex_wait(&pool->seqn, prev_seqn);
            poll_cnt = WORKER_POOL_POLL_COUNT;
            continue;
        }

        prev_seqn = seqn;
        poll_cnt  = WORKER_POOL_POLL_COUNT;

        // New job
        unsigned int n = atomic_load(&pool->n_jobs);
        unsigned int i = atomic_fetch_add(&pool->next_job, 1);
        if (i >= n) {
            // Spurious wakeup
            continue;
        }

        pool->job[i].func(n, i, pool->job[i].data);

        atomic_fetch_sub(&pool->n_pending, 1);
    }

    FARF(HIGH, "worker-pool: thread %u stopped", me->id);
}

AEEResult worker_pool_init_with_stack_size(worker_pool_context_t * context, uint32_t n_threads, uint32_t stack_size) {
    int err = 0;

    if (NULL == context) {
        FARF(ERROR, "NULL context passed to worker_pool_init().");
        return AEE_EBADPARM;
    }

    // Allocations
    int size = (stack_size * n_threads) + (sizeof(worker_pool_t));

    unsigned char * mem_blob = (unsigned char *) malloc(size);
    if (!mem_blob) {
        FARF(ERROR, "Could not allocate memory for worker pool!!");
        return AEE_ENOMEMORY;
    }

    worker_pool_t * me = (worker_pool_t *) (mem_blob + stack_size * n_threads);

    // name for the first worker, useful in debugging threads
    char name[19];
    snprintf(name, 12, "0x%8x:", (int) me);
    strcat(name, "worker0");
    me->n_threads = n_threads;

    // initializations
    for (unsigned int i = 0; i < me->n_threads; i++) {
        me->stack[i]  = NULL;
        me->thread[i] = 0;

        me->context[i].id   = i;
        me->context[i].pool = me;
    }

    // initialize job queue
    me->n_pending = 0;
    me->n_jobs    = 0;
    me->next_job  = 0;
    me->seqn      = 0;
    me->killed    = 0;
    me->async_jobs_ptr = (worker_pool_async_job_t *) calloc(WORKER_POOL_ASYNC_QUEUE_CAPACITY, sizeof(worker_pool_async_job_t));
    if (me->async_jobs_ptr == NULL) {
        free(mem_blob);
        *context = NULL;
        return AEE_ENOMEMORY;
    }
    me->async_head = 0;
    me->async_tail = 0;
    atomic_flag_clear(&me->async_lock);
    atomic_store(&me->async_active, 0);
    atomic_store(&me->async_limit, n_threads);
    atomic_store(&me->async_enabled, 0);
    atomic_store(&me->async_done_seq, 0);

    // launch the workers
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);

    for (unsigned int i = 0; i < me->n_threads; i++) {
        // set up stack
        me->stack[i] = mem_blob;
        mem_blob += stack_size;
        qurt_thread_attr_set_stack_addr(&attr, me->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, stack_size);

        // set up name
        qurt_thread_attr_set_name(&attr, name);
        name[17] = (name[17] + 1);
        // name threads context:worker0, context:worker1, .. (recycle at 9, but num threads should be less than that anyway)
        if (name[17] > '9') {
            name[17] = '0';
        }

        // set up priority - by default, match the creating thread's prio
        int prio = qurt_thread_get_priority(qurt_thread_get_id());

        if (prio < 1) {
            prio = 1;
        }
        if (prio > LOWEST_USABLE_QURT_PRIO) {
            prio = LOWEST_USABLE_QURT_PRIO;
        }

        qurt_thread_attr_set_priority(&attr, prio);

        // launch
        err = qurt_thread_create(&me->thread[i], &attr, worker_pool_main, (void *) &me->context[i]);
        if (err) {
            FARF(ERROR, "Could not launch worker threads!");
            worker_pool_release((worker_pool_context_t *) &me);
            return AEE_EQURTTHREADCREATE;
        }
    }
    *context = (worker_pool_context_t *) me;
    return AEE_SUCCESS;
}

AEEResult worker_pool_init(worker_pool_context_t * context, uint32_t n_threads) {
    return worker_pool_init_with_stack_size(context, n_threads, WORKER_THREAD_STACK_SZ);
}

// clean up worker pool
void worker_pool_release(worker_pool_context_t * context) {
    worker_pool_t * me = (worker_pool_t *) *context;

    // if no worker pool exists, return error.
    if (NULL == me) {
        return;
    }

    atomic_store(&me->killed, 1);
    atomic_fetch_add(&me->seqn, 1);
    qurt_futex_wake(&me->seqn, me->n_threads);

    // de-initializations
    for (unsigned int i = 0; i < me->n_threads; i++) {
        if (me->thread[i]) {
            int status;
            (void) qurt_thread_join(me->thread[i], &status);
        }
    }

    free(me->async_jobs_ptr);

    // free allocated memory (were allocated as a single buffer starting at stack[0])
    if (me->stack[0]) {
        free(me->stack[0]);
    }

    *context = NULL;
}

// run jobs
AEEResult worker_pool_run_jobs(worker_pool_context_t context, worker_pool_job_t * job, unsigned int n) {
    worker_pool_t * me = (worker_pool_t *) context;
    if (NULL == me) {
        FARF(ERROR, "worker-pool: invalid context");
        return AEE_EBADPARM;
    }

    if (n > me->n_threads) {
        FARF(ERROR, "worker-pool: invalid number of jobs %u for n-threads %u", n, me->n_threads);
        return AEE_EBADPARM;
    }

    memcpy(me->job, job, sizeof(worker_pool_job_t) * n);

    if (n > 1) {
        atomic_store(&me->next_job, 1);
        atomic_store(&me->n_jobs, n);
        atomic_store(&me->n_pending, n - 1);

        // wake up workers
        atomic_fetch_add(&me->seqn, 1);
        qurt_futex_wake(&me->seqn, n - 1);
    }

    // main thread runs job #0
    me->job[0].func(n, 0, me->job[0].data);

    if (n > 1) {
        while (atomic_load(&me->n_pending))
            ;
    }

    return 0;
}

// run func
AEEResult worker_pool_run_func(worker_pool_context_t context, worker_callback_t func, void * data, unsigned int n) {
    worker_pool_job_t job[n];

    for (unsigned int i = 0; i < n; i++) {
        job[i].func = func;
        job[i].data = data;
    }

    return worker_pool_run_jobs(context, job, n);
}

// Submit one asynchronous batch. The caller must wait before reusing the pool
// or any data referenced by the job descriptors. Unlike the synchronous API,
// all jobs (including job 0) execute on pool worker threads.
AEEResult worker_pool_run_jobs_async(worker_pool_context_t context, worker_pool_job_t * job, unsigned int n) {
    worker_pool_t * me = (worker_pool_t *) context;
    if (NULL == me || NULL == job || n == 0) {
        FARF(ERROR, "worker-pool: invalid async job request");
        return AEE_EBADPARM;
    }
    if (n > me->n_threads) {
        FARF(ERROR, "worker-pool: invalid async job count %u for n-threads %u", n, me->n_threads);
        return AEE_EBADPARM;
    }
    if (atomic_load(&me->n_pending) != 0) {
        FARF(ERROR, "worker-pool: async batch submitted while previous batch is active");
        return AEE_EBADSTATE;
    }

    memcpy(me->job, job, sizeof(worker_pool_job_t) * n);
    atomic_store(&me->next_job, 0);
    atomic_store(&me->n_jobs, n);
    atomic_store(&me->n_pending, n);

    atomic_fetch_add(&me->seqn, 1);
    qurt_futex_wake(&me->seqn, n);
    return AEE_SUCCESS;
}

AEEResult worker_pool_run_func_async(worker_pool_context_t context, worker_callback_t func,
                                     void * data, unsigned int n) {
    if (func == NULL || n == 0) return AEE_EBADPARM;
    worker_pool_job_t job[n];
    for (unsigned int i = 0; i < n; ++i) {
        job[i].func = func;
        job[i].data = data;
    }
    return worker_pool_run_jobs_async(context, job, n);
}


// Submit one batch to the bounded FIFO. Multiple batches may be queued while
// earlier batches execute. Queue publication is protected by a short spin lock.
AEEResult worker_pool_submit_func_async(worker_pool_context_t context,
                                        worker_callback_t func,
                                        void *data,
                                        unsigned int n,
                                        worker_pool_async_batch_t *batch) {
    worker_pool_t *me = (worker_pool_t *) context;
    if (me == NULL || func == NULL || batch == NULL || n == 0 || n > me->n_threads) {
        FARF(ERROR, "worker-pool: invalid async FIFO submission");
        return AEE_EBADPARM;
    }

    while (atomic_flag_test_and_set_explicit(&me->async_lock, memory_order_acquire)) {
        hex_pause();
    }
    const uint32_t used = me->async_tail - me->async_head;
    if (used + n > WORKER_POOL_ASYNC_QUEUE_CAPACITY) {
        atomic_flag_clear_explicit(&me->async_lock, memory_order_release);
        return AEE_EBADSTATE;
    }

    if (__atomic_load_n(&batch->pending, __ATOMIC_ACQUIRE) != 0 || atomic_load(&me->n_pending) != 0) {
        atomic_flag_clear_explicit(&me->async_lock, memory_order_release);
        return AEE_EBADSTATE;
    }
    batch->pool = context;
    __atomic_store_n(&batch->pending, n, __ATOMIC_RELEASE);
    worker_pool_async_job_t *queue = (worker_pool_async_job_t *) me->async_jobs_ptr;
    for (unsigned int i = 0; i < n; ++i) {
        worker_pool_async_job_t *job = &queue[(me->async_tail + i) % WORKER_POOL_ASYNC_QUEUE_CAPACITY];
        job->func = func;
        job->data = data;
        job->batch = batch;
        job->n = n;
        job->i = i;
    }
    me->async_tail += n;
    atomic_store(&me->async_enabled, 1);
    atomic_flag_clear_explicit(&me->async_lock, memory_order_release);

    atomic_fetch_add(&me->seqn, 1);
    // A subset of pool workers is eligible; waking only n arbitrary sleepers
    // could wake exclusively ineligible workers.
    qurt_futex_wake(&me->seqn, me->n_threads);
    return AEE_SUCCESS;
}

AEEResult worker_pool_set_async_limit(worker_pool_context_t context, unsigned int limit) {
    worker_pool_t *me = (worker_pool_t *) context;
    if (me == NULL || limit == 0 || limit > me->n_threads) return AEE_EBADPARM;
    while (atomic_flag_test_and_set_explicit(&me->async_lock, memory_order_acquire)) {
        hex_pause();
    }
    const int busy = atomic_load(&me->async_active) != 0 || me->async_head != me->async_tail;
    if (!busy) {
        atomic_store(&me->async_limit, limit);
        atomic_store(&me->async_enabled, 0);
    }
    atomic_flag_clear_explicit(&me->async_lock, memory_order_release);
    if (busy) return AEE_EBADSTATE;
    atomic_fetch_add(&me->seqn, 1);
    qurt_futex_wake(&me->seqn, me->n_threads);
    return AEE_SUCCESS;
}

int worker_pool_async_batch_done(const worker_pool_async_batch_t *batch) {
    return batch == NULL || __atomic_load_n(&batch->pending, __ATOMIC_ACQUIRE) == 0;
}

AEEResult worker_pool_async_batch_wait(worker_pool_async_batch_t *batch) {
    if (batch == NULL) return AEE_EBADPARM;
    if (__atomic_load_n(&batch->pending, __ATOMIC_ACQUIRE) == 0) return AEE_SUCCESS;
    worker_pool_t *me = (worker_pool_t *)batch->pool;
    if (me == NULL) return AEE_EBADPARM;
    // The dispatcher must not reserve a vector context or spin on a CPU
    // while the HVX workers that will complete this token are runnable.
    qurt_hvx_unlock();
    for (;;) {
        const unsigned int seq = atomic_load(&me->async_done_seq);
        if (__atomic_load_n(&batch->pending, __ATOMIC_ACQUIRE) == 0) return AEE_SUCCESS;
        qurt_futex_wait(&me->async_done_seq, seq);
    }
}

AEEResult worker_pool_wait(worker_pool_context_t context) {
    worker_pool_t * me = (worker_pool_t *) context;
    if (NULL == me) return AEE_EBADPARM;
    while (atomic_load(&me->n_pending) != 0) {
        hex_pause();
    }
    return AEE_SUCCESS;
}

AEEResult worker_pool_set_thread_priority(worker_pool_context_t context, unsigned int prio) {
    worker_pool_t * me = (worker_pool_t *) context;

    // if no worker pool exists, return error.
    if (!me) {
        return AEE_ENOMORE;
    }

    int result = AEE_SUCCESS;
    if (prio < 1) {
        prio = 1;
    }
    if (prio > LOWEST_USABLE_QURT_PRIO) {
        prio = LOWEST_USABLE_QURT_PRIO;
    }

    for (unsigned int i = 0; i < me->n_threads; i++) {
        int res = qurt_thread_set_priority(me->thread[i], (unsigned short) prio);
        if (0 != res) {
            result = AEE_EBADPARM;
            FARF(ERROR, "QURT failed to set priority of thread %d, ERROR = %d", me->thread[i], res);
        }
    }

    return result;
}

AEEResult worker_pool_retrieve_thread_id(worker_pool_context_t context, unsigned int * tids) {
    worker_pool_t * me = (worker_pool_t *) context;
    if (!me) {
        FARF(ERROR, "worker-pool: invalid context");
        return AEE_EBADPARM;
        ;
    }

    for (int i = 0; i < me->n_threads; i++) {
        tids[i] = me->thread[i];
    }

    return AEE_SUCCESS;
}

AEEResult worker_pool_get_thread_priority(worker_pool_context_t context, unsigned int * prio) {
    worker_pool_t * me = (worker_pool_t *) context;
    if (!me) {
        FARF(ERROR, "worker-pool: invalid context");
        return AEE_EBADPARM;
    }

    int priority = qurt_thread_get_priority(me->thread[0]);
    if (priority > 0) {
        *prio = priority;
        return 0;
    } else {
        *prio = 0;
        return AEE_EBADSTATE;
    }
}

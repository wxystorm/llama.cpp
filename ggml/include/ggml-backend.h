#pragma once

#include "ggml.h"
#include "ggml-alloc.h"

#ifdef GGML_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BACKEND_BUILD
#            define GGML_BACKEND_API __declspec(dllexport) extern
#        else
#            define GGML_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
    typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
    typedef struct ggml_backend_event * ggml_backend_event_t;
    typedef struct ggml_backend * ggml_backend_t;
    typedef void * ggml_backend_graph_plan_t;
    typedef struct ggml_backend_reg * ggml_backend_reg_t;
    typedef struct ggml_backend_device * ggml_backend_dev_t;


    //
    // Backend buffer type
    //

    GGML_API const char *          ggml_backend_buft_name          (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer  (ggml_backend_buffer_type_t buft, size_t size);
    GGML_API size_t                ggml_backend_buft_get_alignment (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_max_size  (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    GGML_API bool                  ggml_backend_buft_is_host       (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_dev_t    ggml_backend_buft_get_device    (ggml_backend_buffer_type_t buft);

    //
    // Backend buffer
    //

    enum ggml_backend_buffer_usage {
        GGML_BACKEND_BUFFER_USAGE_ANY = 0,
        GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    GGML_API const char *                   ggml_backend_buffer_name          (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_free          (ggml_backend_buffer_t buffer);
    GGML_API void *                         ggml_backend_buffer_get_base      (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_size      (ggml_backend_buffer_t buffer);
    GGML_API enum ggml_status               ggml_backend_buffer_init_tensor   (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    GGML_API size_t                         ggml_backend_buffer_get_alignment (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_max_size  (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor);
    GGML_API void                           ggml_backend_buffer_clear         (ggml_backend_buffer_t buffer, uint8_t value);
    GGML_API bool                           ggml_backend_buffer_is_host       (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_set_usage     (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage     (ggml_backend_buffer_t buffer);
    GGML_API ggml_backend_buffer_type_t     ggml_backend_buffer_get_type      (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_reset         (ggml_backend_buffer_t buffer);

    // tensor copy between different backends
    GGML_API void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst);

    //
    // Backend (stream)
    //

    GGML_API ggml_guid_t  ggml_backend_guid(ggml_backend_t backend);
    GGML_API const char * ggml_backend_name(ggml_backend_t backend);
    GGML_API void         ggml_backend_free(ggml_backend_t backend);

    GGML_API ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend);
    GGML_API ggml_backend_buffer_t      ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size);
    GGML_API size_t                     ggml_backend_get_alignment(ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_get_max_size(ggml_backend_t backend);

    GGML_API void ggml_backend_tensor_set_async   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get_async   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d_async(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    GGML_API void ggml_backend_tensor_set   (      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get   (const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d(      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_memset(      struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    GGML_API void ggml_backend_synchronize(ggml_backend_t backend);

    GGML_API ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API void                      ggml_backend_graph_plan_free  (ggml_backend_t backend, ggml_backend_graph_plan_t plan);

    GGML_API enum ggml_status ggml_backend_graph_plan_compute (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
    GGML_API enum ggml_status ggml_backend_graph_compute      (ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    GGML_API bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op);
    GGML_API bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft);
    GGML_API bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    GGML_API void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

    GGML_API ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend);

    //
    // Events
    //

    GGML_API ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device);
    GGML_API void                 ggml_backend_event_free(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend);
    GGML_API void                 ggml_backend_event_synchronize(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event);

    //
    // Backend device
    //

    enum ggml_backend_dev_type {
        // CPU device using system memory
        GGML_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        GGML_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        GGML_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        GGML_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        GGML_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct ggml_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
    };

    // all the device properties
    struct ggml_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum ggml_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct ggml_backend_dev_caps caps;
    };

    GGML_API const char *                  ggml_backend_dev_name(ggml_backend_dev_t device);
    GGML_API const char *                  ggml_backend_dev_description(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total);
    GGML_API enum ggml_backend_dev_type    ggml_backend_dev_type(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props);
    GGML_API ggml_backend_reg_t            ggml_backend_dev_backend_reg(ggml_backend_dev_t device);
    GGML_API ggml_backend_t                ggml_backend_dev_init(ggml_backend_dev_t device, const char * params);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_t         ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    GGML_API bool                          ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op);
    GGML_API bool                          ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft);
    GGML_API bool                          ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op);

    //
    // Backend (reg)
    //

    GGML_API const char *       ggml_backend_reg_name(ggml_backend_reg_t reg);
    GGML_API size_t             ggml_backend_reg_dev_count(ggml_backend_reg_t reg);
    GGML_API ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index);
    GGML_API void *             ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using ggml_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*ggml_backend_comm_init_t)(ggml_backend_t * backends, size_t n_backends);
    typedef void   (*ggml_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*ggml_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct ggml_tensor ** tensors);

    // Split buffer type for tensor parallelism (old)
    typedef ggml_backend_buffer_type_t   (*ggml_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*ggml_backend_set_n_threads_t)(ggml_backend_t backend, int n_threads);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef ggml_backend_buffer_type_t * (*ggml_backend_dev_get_extra_bufts_t)(ggml_backend_dev_t device);
    // Set the abort callback for the backend
    typedef void                         (*ggml_backend_set_abort_callback_t)(ggml_backend_t backend, ggml_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct ggml_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct ggml_backend_feature * (*ggml_backend_get_features_t)(ggml_backend_reg_t reg);

    //
    // Backend registry
    //

    GGML_API void ggml_backend_register(ggml_backend_reg_t reg);

    GGML_API void ggml_backend_device_register(ggml_backend_dev_t device);

    // Backend (reg) enumeration
    GGML_API size_t             ggml_backend_reg_count(void);
    GGML_API ggml_backend_reg_t ggml_backend_reg_get(size_t index);
    GGML_API ggml_backend_reg_t ggml_backend_reg_by_name(const char * name);

    // Device enumeration
    GGML_API size_t             ggml_backend_dev_count(void);
    GGML_API ggml_backend_dev_t ggml_backend_dev_get(size_t index);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_name(const char * name);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type);

    // Direct backend (stream) initialization
    // = ggml_backend_dev_init(ggml_backend_dev_by_name(name), params)
    GGML_API ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(type), params)
    GGML_API ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(GPU) OR ggml_backend_dev_by_type(CPU), NULL)
    GGML_API ggml_backend_t ggml_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    GGML_API ggml_backend_reg_t ggml_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    GGML_API void               ggml_backend_unload(ggml_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    GGML_API void               ggml_backend_load_all(void);
    GGML_API void               ggml_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = ggml_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct ggml_tensor * node = ggml_mul_mat(ctx, ...);
        ggml_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        ggml_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            ggml_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once ggml_free is called)
        ggml_backend_sched_reset(sched); // clear the allocation of the previous graph
        ggml_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        ggml_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        ggml_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via ggml_backend_alloc_ctx_tensors
    }
    */

    typedef struct ggml_backend_sched * ggml_backend_sched_t;

    // Evaluation callback for each node in the graph (set with ggml_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data);

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    GGML_API ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    GGML_API void                 ggml_backend_sched_free(ggml_backend_sched_t sched);

    // Initialize backend buffers from a measure graph
    GGML_API void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched,
                                                  struct ggml_cgraph * measure_graph,
                                                  size_t *             sizes);
    GGML_API bool ggml_backend_sched_reserve(ggml_backend_sched_t sched,
                                             struct ggml_cgraph * measure_graph);  // returns success

    GGML_API int            ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched);
    GGML_API ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    GGML_API int            ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched);
    GGML_API ggml_backend_t ggml_backend_sched_get_split_backend(ggml_backend_sched_t sched, int split_id);
    GGML_API const char *   ggml_backend_sched_get_split_first_node_name(ggml_backend_sched_t sched, int split_id);
    GGML_API enum ggml_op   ggml_backend_sched_get_split_first_node_op(ggml_backend_sched_t sched, int split_id);
    // Advisory resource mask for one Scheduler split. Bit i corresponds to
    // ggml_backend_sched_get_backend(sched, i). The mask includes the split
    // compute Backend and all source Backends for cross-backend inputs.
    // Bit 63 indicates an input whose Backend cannot be resolved. This is
    // for ownership diagnostics, NOT proof of safe concurrent execution:
    // internal Meta/RPC resources and graph allocator state are not covered.
    GGML_API uint64_t       ggml_backend_sched_get_split_resource_mask(ggml_backend_sched_t sched, int split_id);
    // Source-backend mask for inputs whose prepare_split() path may explicitly
    // synchronize/read producer backend state. User INPUT tensors are omitted:
    // prepare_split() only waits on the destination backend before copying
    // those immutable inputs. Bit 63 means the source backend is unresolved.
    GGML_API uint64_t       ggml_backend_sched_get_split_prepare_sync_mask(ggml_backend_sched_t sched, int split_id);
    // Same as prepare_sync_mask, but immutable weight inputs are omitted.
    // Region Ring uses this to avoid taking the CPU compute gate merely to
    // read CPU-canonical model weights for CUDA staging.
    GGML_API uint64_t       ggml_backend_sched_get_split_mutable_sync_mask(ggml_backend_sched_t sched, int split_id);

    // Cache cross-backend weight copies in the Scheduler's destination
    // allocation. When enabled, weight copies are marked persistent. A normal
    // sched_reset() clears the cache; reset_preserve_weight_cache() rebuilds
    // transient graph state while retaining canonical-weight -> Bank offsets.
    GGML_API void           ggml_backend_sched_set_weight_cache(ggml_backend_sched_t sched, bool enabled);
    GGML_API bool           ggml_backend_sched_get_weight_cache(ggml_backend_sched_t sched);
    GGML_API size_t         ggml_backend_sched_get_last_weight_upload_bytes(ggml_backend_sched_t sched);
    GGML_API size_t         ggml_backend_sched_get_last_weight_cache_hit_bytes(ggml_backend_sched_t sched);
    GGML_API int64_t        ggml_backend_sched_get_last_weight_stage_cpu_copy_us(ggml_backend_sched_t sched);
    GGML_API size_t         ggml_backend_sched_get_last_weight_stage_chunks(ggml_backend_sched_t sched);
    GGML_API size_t         ggml_backend_sched_get_weight_stage_slot_size(ggml_backend_sched_t sched);
    GGML_API bool           ggml_backend_sched_weight_stage_is_pinned(ggml_backend_sched_t sched);
    GGML_API size_t         ggml_backend_sched_get_weight_cache_buffer_size(ggml_backend_sched_t sched);
    GGML_API int            ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched);

    GGML_API ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched,
                                                                           ggml_backend_t       backend);
    GGML_API size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend);

    GGML_API void           ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched,
                                                                  struct ggml_tensor * node,
                                                                  ggml_backend_t       backend);
    GGML_API ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched,
                                                                  struct ggml_tensor * node);

    // Split graph without allocating it
    GGML_API void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    GGML_API bool             ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched,
                                                             struct ggml_cgraph * graph);  // returns success
    // Prepare or compute one split of the currently allocated graph. Split ranges are [first_split, last_split).
    // Opt-in client-clock timing for split preparation (not GPU kernel time).
    // LLAMA_REGION_RING_PREPARE_BREAKDOWN=1; zeroed if disabled.
    struct ggml_backend_sched_prepare_breakdown {
        int64_t  total_us;
        int64_t  target_wait_call_us;
        int64_t  source_sync_us;
        int64_t  copy_call_us;
        uint64_t copy_bytes;
        uint64_t copy_calls;
    };
    // Opt-in, thread-local instrumentation for one Scheduler tensor_copy_call.
    // No terminal output is emitted from the copy hot path. RPC client setters
    // annotate the active copy with APPLY/SET outcomes; the caller receives
    // one aggregate event when the enclosing copy call finishes.
    enum ggml_backend_sched_copy_rpc_kind {
        GGML_BACKEND_SCHED_COPY_RPC_APPLY_OK,
        GGML_BACKEND_SCHED_COPY_RPC_APPLY_MISS,
        GGML_BACKEND_SCHED_COPY_RPC_SET,
        GGML_BACKEND_SCHED_COPY_RPC_HASH_HIT,
        GGML_BACKEND_SCHED_COPY_RPC_FUSED,
    };
    struct ggml_backend_sched_copy_trace {
        const char * src_name;
        const char * dst_name;
        uint32_t split;
        uint64_t logical_bytes;
        int64_t call_us;
        uint64_t rpc_apply_bytes;
        uint64_t rpc_set_bytes;
        uint64_t rpc_hash_hit_bytes;
        uint32_t rpc_apply_calls;
        uint32_t rpc_apply_misses;
        uint32_t rpc_set_calls;
        uint32_t rpc_hash_hit_calls;
        uint32_t rpc_fused_calls;
        int64_t rpc_apply_us;
        int64_t rpc_apply_miss_us;
        int64_t rpc_set_us;
        int64_t rpc_hash_hit_us;
        int64_t rpc_fused_us;
        uint8_t src_is_host;
        uint8_t dst_is_host;
    };
    typedef void (*ggml_backend_sched_copy_trace_callback)(
        void * user_data, const struct ggml_backend_sched_copy_trace * event);
    GGML_API void ggml_backend_sched_copy_trace_set_callback(
        ggml_backend_sched_copy_trace_callback callback, void * user_data);
    GGML_API bool ggml_backend_sched_copy_trace_active(void);
    GGML_API void ggml_backend_sched_copy_trace_rpc_note(
        enum ggml_backend_sched_copy_rpc_kind kind, size_t bytes,
        int64_t call_us);

    GGML_API void ggml_backend_sched_get_last_prepare_breakdown(
        ggml_backend_sched_t sched, struct ggml_backend_sched_prepare_breakdown * stats);
    GGML_API enum ggml_status ggml_backend_sched_prepare_split(ggml_backend_sched_t sched, int split_id);
    // Exact pre-registration only: send dynamic side inputs to the Phone,
    // but do not write the upstream hidden tensor before its PUSH arrives.
    GGML_API enum ggml_status ggml_backend_sched_prepare_split_skip_input(
        ggml_backend_sched_t sched, int split_id, const char * input_name);
    // Weight-prefetch helper: enqueue only immutable host weights for one split
    // onto a separate destination backend stream. The caller synchronizes
    // upload_backend before publishing the Bank as ready.
    GGML_API enum ggml_status ggml_backend_sched_prepare_split_weights_async(
        ggml_backend_sched_t sched, int split_id, ggml_backend_t upload_backend);
    // Same upload, but use staging_owner's pinned ring. Region Ring passes one
    // shared owner for both GPU Banks because there is one dedicated prefetch
    // worker and one transfer stream.
    GGML_API enum ggml_status ggml_backend_sched_prepare_split_weights_staged_async(
        ggml_backend_sched_t sched, int split_id, ggml_backend_t upload_backend,
        ggml_backend_sched_t staging_owner);
    // Direct upload from a caller-owned, immutable weight source. Collect all
    // missing host weights across splits, group by blk.N., and notify after
    // submitting a whole layer. The source owner MUST keep bytes alive until
    // the recorded upload-stream event completes (not just submission).
    typedef const void * (*ggml_backend_sched_weight_source_t)(const struct ggml_tensor * weight, void * user_data);
    typedef void (*ggml_backend_sched_weight_layer_done_t)(int layer, ggml_backend_t upload_backend, void * user_data);
    GGML_API enum ggml_status ggml_backend_sched_prepare_weights_layered_async(
        ggml_backend_sched_t sched, ggml_backend_t upload_backend,
        ggml_backend_sched_weight_source_t source,
        ggml_backend_sched_weight_layer_done_t layer_done, void * user_data);
    GGML_API enum ggml_status ggml_backend_sched_compute_split(ggml_backend_sched_t sched, int split_id);
    GGML_API enum ggml_status ggml_backend_sched_compute_range(ggml_backend_sched_t sched,
                                                               int                  first_split,
                                                               int                  last_split);
    GGML_API enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched,
                                                                     struct ggml_cgraph * graph);
    GGML_API void             ggml_backend_sched_synchronize(ggml_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    GGML_API void                 ggml_backend_sched_reset(ggml_backend_sched_t sched);
    // Weight-cache schedulers may rebuild graph metadata for a new token shape
    // while retaining already uploaded immutable weights in persistent arenas.
    GGML_API void                 ggml_backend_sched_reset_preserve_weight_cache(ggml_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    GGML_API void                 ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data);

    //
    // Meta backend
    //

#define GGML_BACKEND_META_MAX_DEVICES 16
#define GGML_BACKEND_META_MAX_LAYER_TIMINGS 512

    // Experimental Phone-owned prefill. Per-thread action: 0=normal,
    // 1=register exact Phone Full graph (no execution), 2=wait for the
    // registered graph to finish instead of issuing GRAPH_COMPUTE.
    GGML_API void ggml_backend_meta_phone_auto_context(
        int action, uint64_t run_id, uint32_t region, uint32_t chunk);
    GGML_API uint64_t ggml_backend_meta_phone_auto_registered_uid();
    // Scope compact Meta scratch-tensor contexts to Phone autonomous graph
    // pre-registration. Other Meta allocations retain their normal budget.
    GGML_API void ggml_backend_meta_phone_auto_compact_alloc(bool enabled);

    enum ggml_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        GGML_BACKEND_SPLIT_AXIS_0 = 0,
        GGML_BACKEND_SPLIT_AXIS_1 = 1,
        GGML_BACKEND_SPLIT_AXIS_2 = 2,
        GGML_BACKEND_SPLIT_AXIS_3 = 3,

        GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        GGML_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum

        // for internal bookkeeping only:
        GGML_BACKEND_SPLIT_AXIS_NONE    = 98,
        GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    GGML_API const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis);

    struct ggml_backend_meta_split_state {
        enum ggml_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < GGML_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to ggml_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        int64_t  ne[16*GGML_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct ggml_backend_meta_split_state(*ggml_backend_meta_get_split_state_t)(const struct ggml_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // TODO: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    struct ggml_backend_meta_tensor_profile {
        int64_t attn_us;
        int64_t pc_ffn_us;
        int64_t h2d_us;
        int64_t phone_us;
        int64_t d2h_us;
        int64_t reduce_us;
        int64_t wait_us;
        int64_t compute_wall_us;
        int64_t reduce_wall_us;
        int64_t meta_total_us;
        int64_t other_main_us;

        // Generic Meta graph timing. Unlike the fields above, these are
        // collected for every Meta graph_compute call, including generalized
        // staged MoE execution.
        int64_t graph_compute_count;
        int64_t graph_rebuild_count;
        int64_t graph_total_us;
        int64_t graph_rebuild_us;
        int64_t graph_execute_us;
        int64_t graph_other_us;
        // Subset of graph_execute_us: Phone Full Region graph assembly.
        int64_t graph_phone_full_assemble_us;

        // Generic per-simple-backend compute timing accumulated inside Meta.
        // Index 0 is the primary backend (PC CPU in the hybrid setup);
        // index 1 is the secondary backend (Phone/RPC).
        // These totals may overlap in wall time because Meta can execute
        // simple backends concurrently.
        int64_t simple_backend_count;
        int64_t simple_backend_compute_us[GGML_BACKEND_META_MAX_DEVICES];
        int64_t simple_backend_compute_calls[GGML_BACKEND_META_MAX_DEVICES];

        // Raw layer-scoped timing entries from Meta's subgraph loop.
        // Meta deliberately does not infer PC_ONLY / TENSOR_SPLIT / PHONE_ONLY
        // here. The caller owns the placement policy and classifies these
        // entries using the same source of truth that loaded the model.
        int64_t layer_timing_entries;
        int32_t layer_timing_first[GGML_BACKEND_META_MAX_LAYER_TIMINGS];
        int32_t layer_timing_last[GGML_BACKEND_META_MAX_LAYER_TIMINGS];
        int64_t layer_timing_pc_compute_us[GGML_BACKEND_META_MAX_LAYER_TIMINGS];
        int64_t layer_timing_phone_compute_us[GGML_BACKEND_META_MAX_LAYER_TIMINGS];
        int64_t layer_timing_copy_0to1_us[GGML_BACKEND_META_MAX_LAYER_TIMINGS];
        int64_t layer_timing_copy_1to0_us[GGML_BACKEND_META_MAX_LAYER_TIMINGS];
        int64_t layer_timing_wall_us[GGML_BACKEND_META_MAX_LAYER_TIMINGS];

        int64_t wave_layer_start_count;
        int64_t wave_ii_count;
        int64_t wave_ii_sum_us;
        int64_t wave_ii_median_us;
        int64_t wave_ii_min_us;
        int64_t wave_ii_max_us;
        int64_t wave_fill_us;
        int64_t wave_drain_us;
        int64_t wave_span_us;

        int64_t wave_early_ii_count;
        int64_t wave_early_ii_sum_us;
        int64_t wave_early_ii_median_us;
        int64_t wave_late_ii_count;
        int64_t wave_late_ii_sum_us;
        int64_t wave_late_ii_median_us;

        int64_t wave_early_layer_count;
        int64_t wave_early_compute_wall_us;
        int64_t wave_early_barrier_us;
        int64_t wave_late_layer_count;
        int64_t wave_late_compute_wall_us;
        int64_t wave_late_barrier_us;

        int64_t lane_reuse_wait_count;
        int64_t lane_reuse_wait_us;
        int64_t lane_reuse_wait_max_us;
        int64_t lane_reuse_wait_count_by_lane[2];
        int64_t lane_reuse_wait_us_by_lane[2];
        int64_t layer_barrier_wait_count;
        int64_t layer_barrier_wait_us;
        int64_t layer_barrier_wait_max_us;
        int64_t layer_barrier_wait_max_layer;
        int64_t layer_barrier_wait_max_pending;
        int64_t layer_barrier_wait_max_last_lane;

        // Snapshot-return timing reported by the RPC client.
        int64_t return_transfer_count;
        int64_t return_payload_bytes;
        int64_t return_request_us;
        int64_t return_ready_wait_us;
        int64_t return_recv_payload_us;
        int64_t return_rpc_total_us;

        // Ordinary RPC GET_TENSOR receive timing inside Meta graph compute.
        // First response/header wait can include Phone compute completion.
        int64_t rpc_tensor_get_count;
        int64_t rpc_tensor_get_bytes;
        int64_t rpc_tensor_get_request_us;
        int64_t rpc_tensor_get_header_wait_us;
        int64_t rpc_tensor_get_payload_recv_us;
        int64_t rpc_tensor_get_total_us;
    };

    // Read-only inspection of Meta's separately instantiated inner Backends.
    // The returned handles belong to Meta; callers must never free them.
    GGML_API bool           ggml_backend_is_meta(ggml_backend_t backend);
    GGML_API size_t         ggml_backend_meta_n_backends(ggml_backend_t meta_backend);
    GGML_API ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    // Non-owning per-device tensor view. Returns nullptr if no simple
    // allocation exists, rather than assuming Phone owns the output.
    GGML_API struct ggml_tensor * ggml_backend_meta_simple_tensor(const struct ggml_tensor * tensor, size_t index);

    // Thread-local, non-final Phone Full Arena return. -1 disables the mode.
    // Returns the previous layer so a worker can restore its prior scope.
    // Only the completed terminal l_out GET may be skipped; internal Meta
    // copies and the final Phone Region retain their normal behavior.
    GGML_API int  ggml_backend_meta_set_phone_full_stream_return_layer(int last_layer);
    GGML_API bool ggml_backend_meta_phone_full_stream_return_layer_matches(int layer);
    // Suppress only the terminal Phone->PC copy when the current thread's
    // non-final Phone Full stage is returning via the Arena stream.
    GGML_API bool ggml_backend_meta_phone_full_stream_skip_terminal_get(
        bool phone_to_pc, bool phone_owner_exit, bool final_subgraph);

    GGML_API bool ggml_backend_meta_tensor_profile_reset(ggml_backend_t backend);
    GGML_API bool ggml_backend_meta_set_tensor_phone_primary_layers(
        ggml_backend_t backend, int first_layer, int last_layer);
    // Sparse layer policy for Region Boundary V1. A non-zero mask entry means
    // the Tensor boundary's Attention/control owner is Phone (P2C).
    // Passing nullptr with n_layers == 0 clears the sparse policy.
    GGML_API bool ggml_backend_meta_set_tensor_phone_primary_layer_mask(
        ggml_backend_t backend, const uint8_t * mask, size_t n_layers);
    GGML_API bool ggml_backend_meta_set_tensor_c2p_layer_mask(
        ggml_backend_t backend, const uint8_t * mask, size_t n_layers);
    GGML_API bool ggml_backend_meta_set_tensor_p2c_layer_mask(
        ggml_backend_t backend, const uint8_t * mask, size_t n_layers);

    // Directional Region Ring P2C may finish its Phone producer before the
    // outer stage is allowed to publish downstream READY. Arm applies to the
    // next Meta graph_compute only. If that graph creates a deferred P2C
    // producer, take() returns a ticket and wait() performs the final host join
    // into the caller-owned stage output buffer.
    struct ggml_backend_meta_p2c_deferred_ticket {
        uint64_t id;
        size_t bytes;
    };
    GGML_API bool ggml_backend_meta_p2c_deferred_arm(
        ggml_backend_t backend);
    GGML_API bool ggml_backend_meta_p2c_deferred_take(
        ggml_backend_t backend,
        struct ggml_backend_meta_p2c_deferred_ticket * ticket);
    GGML_API bool ggml_backend_meta_p2c_deferred_wait(
        ggml_backend_t backend,
        uint64_t ticket,
        void * output,
        size_t bytes);

    // Shared PC CPU ready-task executor used by Region Ring. Task type is not
    // the primary priority key: BLOCKING_REDUCE wins first, then older causal
    // chunk, then urgency/type. CPU_FULL is intentionally non-preemptive in
    // V1 so an idle system keeps the original contiguous Region graph.
    enum ggml_backend_meta_cpu_task_kind {
        GGML_BACKEND_META_CPU_TASK_CPU_FULL = 0,
        GGML_BACKEND_META_CPU_TASK_TENSOR_PC_MAIN = 1,
        GGML_BACKEND_META_CPU_TASK_TENSOR_REMOTE_FFN = 2,
        // Final model postlude on PC (for example result_norm/result_output).
        // This is not a Tensor continuation and must not be counted as a
        // PC_MAIN/REMOTE_FFN preemption request.
        GGML_BACKEND_META_CPU_TASK_CPU_OUTPUT = 3,
    };
    enum ggml_backend_meta_cpu_task_urgency {
        GGML_BACKEND_META_CPU_URGENCY_BLOCKING_REDUCE = 0,
        GGML_BACKEND_META_CPU_URGENCY_ACTIVE_CONTINUATION = 1,
        GGML_BACKEND_META_CPU_URGENCY_CAUSAL_FRONTIER = 2,
        GGML_BACKEND_META_CPU_URGENCY_LOOKAHEAD = 3,
    };
    enum ggml_backend_meta_cpu_task_flags {
        GGML_BACKEND_META_CPU_TASK_FLAG_NONE = 0,
        // Keep the executor reserved for continuation_group after this task.
        // Used only for the C2P PC-main Router -> FFN split so a lookahead
        // CPU_FULL cannot slip between the two halves.
        GGML_BACKEND_META_CPU_TASK_FLAG_STICKY_CONTINUES = 1u << 0,
        // This is the final member of continuation_group and releases it.
        GGML_BACKEND_META_CPU_TASK_FLAG_STICKY_FINAL = 1u << 1,
    };
    struct ggml_backend_meta_cpu_task_desc {
        int32_t kind;
        int32_t urgency;
        int32_t chunk;
        int32_t layer;
        uint32_t flags;
        uint32_t reserved;
        uint64_t continuation_group;
    };
    typedef enum ggml_status (*ggml_backend_meta_cpu_task_fn_t)(
        void * user_data, uint64_t task_id);

    GGML_API uint64_t ggml_backend_meta_cpu_task_submit(
        ggml_backend_t backend,
        const struct ggml_backend_meta_cpu_task_desc * desc,
        ggml_backend_meta_cpu_task_fn_t fn,
        void * user_data);
    GGML_API enum ggml_status ggml_backend_meta_cpu_task_wait(
        ggml_backend_t backend, uint64_t task_id);
    GGML_API bool ggml_backend_meta_cpu_task_is_completed(
        ggml_backend_t backend, uint64_t task_id);
    GGML_API bool ggml_backend_meta_cpu_task_promote(
        ggml_backend_t backend, uint64_t task_id, int32_t urgency);
    // outer_chunk tags Meta-created PC_MAIN/REMOTE_FFN tasks with the Region
    // Ring causal chunk instead of the inner directional chunk (which is
    // commonly local chunk 0 for every macro block).
    GGML_API bool ggml_backend_meta_cpu_task_set_outer_chunk(
        ggml_backend_t backend, int32_t outer_chunk);
    // frontier < 0 disables lookahead gating. With frontier >= 0, CPU_FULL
    // tasks newer than frontier remain queued until PC_MAIN advances it.
    GGML_API bool ggml_backend_meta_cpu_task_set_frontier(
        ggml_backend_t backend, int32_t frontier);

    GGML_API bool ggml_backend_meta_tensor_profile_get(
        ggml_backend_t backend, struct ggml_backend_meta_tensor_profile * profile);

    //
    // Utils
    //

    struct ggml_backend_graph_copy {
        ggml_backend_buffer_t buffer;
        struct ggml_context * ctx_allocated;
        struct ggml_context * ctx_unallocated;
        struct ggml_cgraph * graph;
    };

    // Copy a graph to a different backend
    GGML_API struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph);
    GGML_API void                           ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy);

    typedef bool (*ggml_backend_eval_callback)(int node_index, struct ggml_tensor * t1, struct ggml_tensor * t2, void * user_data);

    // Compare the output of two backends
    GGML_API bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    GGML_API enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr);
    GGML_API enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor);

    // CPU buffer types are always available
    GGML_API ggml_backend_buffer_t      ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void);

#ifdef  __cplusplus
}
#endif

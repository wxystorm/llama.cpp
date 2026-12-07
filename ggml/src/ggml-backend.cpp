// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

struct ggml_alloc_size_trace_stats {
    int64_t calls                    = 0;
    int64_t aggregate_us             = 0;
    int64_t meta_calls               = 0;
    int64_t meta_us                  = 0;
    int64_t rpc_buft_calls           = 0;
    int64_t rpc_buft_us              = 0;
    int64_t rpc_remote_calls         = 0;
    int64_t rpc_remote_us            = 0;
    int64_t rpc_mul_mat_id_calls     = 0;
    int64_t rpc_mul_mat_id_us        = 0;
    int64_t rpc_flash_attn_calls     = 0;
    int64_t rpc_flash_attn_us        = 0;
    int64_t rpc_quantized_calls      = 0;
    int64_t rpc_quantized_us         = 0;
    int64_t max_rpc_buft_us          = 0;
    int64_t max_rpc_remote_us        = 0;
};

static thread_local bool ggml_alloc_size_trace_active = false;
static thread_local ggml_alloc_size_trace_stats ggml_alloc_size_trace_current {};

static void ggml_alloc_size_trace_begin() {
    ggml_alloc_size_trace_current = {};
    ggml_alloc_size_trace_active = true;
}

static ggml_alloc_size_trace_stats ggml_alloc_size_trace_end() {
    ggml_alloc_size_trace_active = false;
    return ggml_alloc_size_trace_current;
}

static void ggml_alloc_size_trace_log(
        const char * phase,
        int64_t wall_us,
        const ggml_alloc_size_trace_stats & s) {
    const bool timing_debug = getenv("GGML_ALLOC_TIMING_DEBUG") != NULL;
    if (!timing_debug && wall_us < 10000 && s.rpc_remote_calls == 0) {
        return;
    }

    const double avg_remote_ms =
        s.rpc_remote_calls > 0 ? (s.rpc_remote_us / 1000.0) / s.rpc_remote_calls : 0.0;
    const double avg_mul_mat_id_ms =
        s.rpc_mul_mat_id_calls > 0 ? (s.rpc_mul_mat_id_us / 1000.0) / s.rpc_mul_mat_id_calls : 0.0;
    const double remote_wall_pct =
        wall_us > 0 ? 100.0 * s.rpc_remote_us / wall_us : 0.0;

    GGML_LOG_DEBUG(
        "[RPC_GET_ALLOC_SIZE_SUM] phase=%s wall_ms=%.3f calls=%" PRId64 " aggregate_ms=%.3f "
        "meta_calls=%" PRId64 " meta_ms=%.3f rpc_buft_calls=%" PRId64 " rpc_buft_ms=%.3f "
        "remote_calls=%" PRId64 " remote_ms=%.3f avg_remote_ms=%.3f remote_wall_pct=%.1f "
        "mul_mat_id_calls=%" PRId64 " mul_mat_id_ms=%.3f avg_mul_mat_id_ms=%.3f "
        "flash_attn_calls=%" PRId64 " flash_attn_ms=%.3f quantized_calls=%" PRId64 " quantized_ms=%.3f "
        "max_rpc_buft_ms=%.3f max_remote_ms=%.3f\n",
        phase,
        wall_us / 1000.0,
        s.calls,
        s.aggregate_us / 1000.0,
        s.meta_calls,
        s.meta_us / 1000.0,
        s.rpc_buft_calls,
        s.rpc_buft_us / 1000.0,
        s.rpc_remote_calls,
        s.rpc_remote_us / 1000.0,
        avg_remote_ms,
        remote_wall_pct,
        s.rpc_mul_mat_id_calls,
        s.rpc_mul_mat_id_us / 1000.0,
        avg_mul_mat_id_ms,
        s.rpc_flash_attn_calls,
        s.rpc_flash_attn_us / 1000.0,
        s.rpc_quantized_calls,
        s.rpc_quantized_us / 1000.0,
        s.max_rpc_buft_us / 1000.0,
        s.max_rpc_remote_us / 1000.0);
}

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);

    const bool trace = ggml_alloc_size_trace_active;
    const int64_t begin_us = trace ? ggml_time_us() : 0;

    // get_alloc_size is optional, defaults to ggml_nbytes
    size_t size = ggml_nbytes(tensor);
    if (buft->iface.get_alloc_size) {
        size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));
    }

    if (trace) {
        const int64_t elapsed_us = ggml_time_us() - begin_us;
        auto & s = ggml_alloc_size_trace_current;
        s.calls += 1;
        s.aggregate_us += elapsed_us;

        const char * buft_name = ggml_backend_buft_name(buft);
        const bool is_meta = strncmp(buft_name, "Meta(", 5) == 0;
        const bool is_rpc  = strncmp(buft_name, "RPC", 3) == 0;

        if (is_meta) {
            s.meta_calls += 1;
            s.meta_us += elapsed_us;
        }

        if (is_rpc) {
            s.rpc_buft_calls += 1;
            s.rpc_buft_us += elapsed_us;
            s.max_rpc_buft_us = std::max(s.max_rpc_buft_us, elapsed_us);

            const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;
            const bool is_flash_attn = tensor->op == GGML_OP_FLASH_ATTN_EXT;
            const bool is_quantized_special =
                ggml_is_quantized(tensor->type) &&
                (tensor->ne[0] % 512 != 0) &&
                tensor->view_src == nullptr;
            const bool is_remote_query =
                is_mul_mat_id || is_flash_attn || is_quantized_special;

            if (is_remote_query) {
                s.rpc_remote_calls += 1;
                s.rpc_remote_us += elapsed_us;
                s.max_rpc_remote_us = std::max(s.max_rpc_remote_us, elapsed_us);
            }
            if (is_mul_mat_id) {
                s.rpc_mul_mat_id_calls += 1;
                s.rpc_mul_mat_id_us += elapsed_us;
            }
            if (is_flash_attn) {
                s.rpc_flash_attn_calls += 1;
                s.rpc_flash_attn_us += elapsed_us;
            }
            if (is_quantized_special) {
                s.rpc_quantized_calls += 1;
                s.rpc_quantized_us += elapsed_us;
            }
        }
    }

    return size;
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

static constexpr size_t GGML_SCHED_WEIGHT_STAGE_SLOT_SIZE =
    size_t(64) * 1024 * 1024;
static constexpr size_t GGML_SCHED_WEIGHT_STAGE_SLOTS = 2;

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor * inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_inputs;
    // graph view of this split
    struct ggml_cgraph graph;
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor * graph_inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_graph_inputs;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    // Optional persistent cache for offloaded immutable weights. Used by the
    // Region Ring GPU weight banks; disabled for all legacy schedulers.
    //
    // Weight identity must survive graph rebuilds: graph hash slots depend on
    // transient graph insertion order, while model weight tensor pointers are
    // stable. Keep a dedicated hash set for canonical weight tensors so a
    // token-shape rebuild can bind new tensor-copy metadata to the same
    // persistent CUDA offsets without re-uploading the weights.
    bool weight_cache_enabled = false;
    struct ggml_hash_set weight_hash_set;
    uint8_t * weight_cache_valid = nullptr;
    size_t * weight_cache_offsets = nullptr;
    ggml_backend_buffer_t weight_cache_buffers[GGML_SCHED_MAX_BACKENDS] = {};
    size_t weight_cache_capacity[GGML_SCHED_MAX_BACKENDS] = {};
    size_t weight_cache_used[GGML_SCHED_MAX_BACKENDS] = {};
    size_t last_weight_upload_bytes = 0;
    size_t last_weight_cache_hit_bytes = 0;

    bool prepare_breakdown_enabled = false;
    ggml_backend_sched_prepare_breakdown last_prepare_breakdown {};

    // Two fixed CUDA-pinned staging slots for Region Ring weight streaming.
    // Canonical model weights remain in mmap/pageable host storage.
    bool weight_stage_init_attempted = false;
    bool weight_stage_pinned = false;
    ggml_backend_dev_t weight_stage_device = nullptr;
    ggml_backend_buffer_t weight_stage_buffers[GGML_SCHED_WEIGHT_STAGE_SLOTS] = {};
    ggml_backend_event_t weight_stage_events[GGML_SCHED_WEIGHT_STAGE_SLOTS] = {};
    bool weight_stage_inflight[GGML_SCHED_WEIGHT_STAGE_SLOTS] = {};
    size_t weight_stage_next_slot = 0;
    int64_t last_weight_stage_cpu_copy_us = 0;
    size_t last_weight_stage_chunks = 0;

    int debug;

    // used for debugging graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)
#define weight_hash_id(tensor) ggml_hash_find_or_insert(&sched->weight_hash_set, tensor)
#define weight_cache_slot_id(id, backend_id, copy_id) ((id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id))
#define weight_copy_valid_id(id, backend_id, copy_id) sched->weight_cache_valid[weight_cache_slot_id(id, backend_id, copy_id)]
#define weight_copy_valid(tensor, backend_id, copy_id) weight_copy_valid_id(weight_hash_id(tensor), backend_id, copy_id)
#define weight_copy_offset_id(id, backend_id, copy_id) sched->weight_cache_offsets[weight_cache_slot_id(id, backend_id, copy_id)]
#define weight_copy_offset(tensor, backend_id, copy_id) weight_copy_offset_id(weight_hash_id(tensor), backend_id, copy_id)

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const struct ggml_tensor * src = tensor->src[i];
        if (src == NULL) {
            continue;
        }
        // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
        // not an ideal solution
        if (tensor->op != GGML_OP_ROPE && src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
            // Weight-cache schedulers intentionally decouple execution from
            // residency. CPU-host weights are canonical storage only; choose
            // the highest-priority backend that can execute the op and let the
            // scheduler create/cache a staged copy of the immutable weight.
            if (sched->weight_cache_enabled &&
                    src_backend_id == sched->n_backends - 1 &&
                    ggml_backend_buffer_is_host(src->buffer)) {
                for (int b = 0; b < src_backend_id; ++b) {
                    if (ggml_backend_supports_op(
                            sched->backends[b], tensor)) {
                        SET_CAUSE(tensor, "1.wcache");
                        return b;
                    }
                }
            }

            // Generic schedulers keep the original heuristic offload policy.
            if (sched->op_offload &&
                    src_backend_id == sched->n_backends - 1 &&
                    ggml_backend_buffer_is_host(src->buffer)) {
                for (int b = 0; b < src_backend_id; b++) {
                    if (ggml_backend_supports_op(
                            sched->backends[b], tensor) &&
                            ggml_backend_offload_op(
                                sched->backends[b], tensor)) {
                        SET_CAUSE(tensor, "1.off");
                        return b;
                    }
                }
            }
            SET_CAUSE(tensor, "1.wgt%d", i);
            return src_backend_id;
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (!sched->weight_cache_enabled &&
                        src->buffer != NULL &&
                        src->buffer->usage ==
                            GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id &&
                                !ggml_backend_sched_buffer_supported(
                                    sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                    // check if the split has too many inputs
                    // FIXME: count the number of inputs instead of only checking when full
                    if (split->n_inputs == GGML_SCHED_MAX_SPLIT_INPUTS) {
                        const size_t id = hash_id(src);
                        int src_backend_id = sched->hv_tensor_backend_ids[id];
                        bool supported = ggml_backend_sched_buffer_supported(sched, src, cur_backend_id);
                        if (src_backend_id != cur_backend_id && tensor_id_copy(id, cur_backend_id, 0) == NULL && !supported) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src->flags & GGML_TENSOR_FLAG_INPUT && sched->n_copies > 1) {
                    if (tensor_id_copy(src_id, src_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[src_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy;
                            if (c == sched->cur_copy) {
                                tensor_copy = src; // use the original tensor as the current copy
                            } else {
                                tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            ggml_set_input(tensor_copy);
                            ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            tensor_id_copy(src_id, src_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_graph_inputs = sched->n_graph_inputs++;
                        GGML_ASSERT(n_graph_inputs < GGML_SCHED_MAX_SPLIT_INPUTS);
                        sched->graph_inputs[n_graph_inputs] = src;
                    }
                }

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            const bool cached_weight =
                                sched->weight_cache_enabled &&
                                src->buffer != NULL &&
                                src->buffer->usage ==
                                    GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
                            if (cached_weight) {
                                GGML_ASSERT(sched->n_copies == 1);
                                const size_t weight_id =
                                    weight_hash_id(src);
                                size_t & cache_offset =
                                    weight_copy_offset_id(
                                        weight_id, cur_backend_id, c);
                                if (cache_offset == SIZE_MAX) {
                                    const size_t alignment =
                                        ggml_backend_buft_get_alignment(
                                            sched->bufts[cur_backend_id]);
                                    cache_offset = GGML_PAD(
                                        sched->weight_cache_used[
                                            cur_backend_id],
                                        alignment);
                                    sched->weight_cache_used[
                                        cur_backend_id] =
                                        cache_offset +
                                        ggml_backend_buft_get_alloc_size(
                                            sched->bufts[cur_backend_id],
                                            tensor_copy);
                                }
                            }
                            if (sched->n_copies > 1 || cached_weight) {
                                // Cached immutable weights will be rebound to
                                // a dedicated persistent arena after graph
                                // splitting. They must never share transient
                                // compute storage.
                                ggml_set_output(tensor_copy);
                                if (sched->n_copies > 1) {
                                    ggml_set_input(tensor_copy);
                                }
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        GGML_ASSERT(n_inputs < GGML_SCHED_MAX_SPLIT_INPUTS);
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;

        if (sched->weight_cache_enabled) {
            GGML_ASSERT(sched->n_copies == 1);

            bool cache_storage_reallocated = false;
            for (int b = 0; b < sched->n_backends; ++b) {
                const size_t required = sched->weight_cache_used[b];
                if (required == 0 ||
                        required <= sched->weight_cache_capacity[b]) {
                    continue;
                }

                ggml_backend_synchronize(sched->backends[b]);
                if (sched->weight_cache_buffers[b] != nullptr) {
                    ggml_backend_buffer_free(
                        sched->weight_cache_buffers[b]);
                    sched->weight_cache_buffers[b] = nullptr;
                    sched->weight_cache_capacity[b] = 0;
                }

                const size_t alignment =
                    ggml_backend_buft_get_alignment(sched->bufts[b]);
                const size_t alloc_size =
                    GGML_PAD(required, alignment);
                sched->weight_cache_buffers[b] =
                    ggml_backend_buft_alloc_buffer(
                        sched->bufts[b], alloc_size);
                if (sched->weight_cache_buffers[b] == nullptr) {
                    GGML_LOG_ERROR(
                        "[SCHED_WEIGHT_CACHE] backend=%d required=%zu "
                        "status=ALLOC_FAILED\n",
                        b, alloc_size);
                    GGML_ABORT(
                        "failed to allocate persistent weight cache");
                }
                ggml_backend_buffer_set_usage(
                    sched->weight_cache_buffers[b],
                    GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                sched->weight_cache_capacity[b] =
                    ggml_backend_buffer_get_size(
                        sched->weight_cache_buffers[b]);
                cache_storage_reallocated = true;

                GGML_LOG_DEBUG(
                    "[SCHED_WEIGHT_CACHE] backend=%d name=%s "
                    "capacity_mib=%.3f status=ALLOCATED\n",
                    b, ggml_backend_name(sched->backends[b]),
                    sched->weight_cache_capacity[b] / 1048576.0);
            }

            if (cache_storage_reallocated) {
                memset(
                    sched->weight_cache_valid, 0,
                    sched->weight_hash_set.size * sched->n_backends *
                        sched->n_copies * sizeof(uint8_t));
            }

            for (int si = 0; si < sched->n_splits; ++si) {
                struct ggml_backend_sched_split * cache_split =
                    &sched->splits[si];
                const int backend_id = cache_split->backend_id;
                ggml_backend_buffer_t cache_buffer =
                    sched->weight_cache_buffers[backend_id];
                if (cache_buffer == nullptr) {
                    continue;
                }
                void * cache_base =
                    ggml_backend_buffer_get_base(cache_buffer);

                for (int input_id = 0;
                     input_id < cache_split->n_inputs; ++input_id) {
                    ggml_tensor * input =
                        cache_split->inputs[input_id];
                    if (input->buffer == nullptr ||
                            ggml_backend_buffer_get_usage(
                                input->buffer) !=
                                GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        continue;
                    }

                    const size_t input_hash = hash_id(input);
                    const size_t weight_id = weight_hash_id(input);
                    ggml_tensor * input_cpy =
                        tensor_id_copy(
                            input_hash, backend_id, 0);
                    GGML_ASSERT(input_cpy != nullptr);
                    const size_t cache_offset =
                        weight_copy_offset_id(
                            weight_id, backend_id, 0);
                    GGML_ASSERT(cache_offset != SIZE_MAX);
                    GGML_ASSERT(
                        cache_offset +
                        ggml_backend_buft_get_alloc_size(
                            sched->bufts[backend_id],
                            input_cpy) <=
                        sched->weight_cache_capacity[backend_id]);

                    if (input_cpy->buffer == nullptr) {
                        const enum ggml_status alloc_status =
                            ggml_backend_tensor_alloc(
                                cache_buffer, input_cpy,
                                (char *) cache_base + cache_offset);
                        GGML_ASSERT(
                            alloc_status == GGML_STATUS_SUCCESS);
                    } else {
                        GGML_ASSERT(
                            input_cpy->buffer == cache_buffer);
                    }
                }
            }
        }

        // 打印每个split分配到哪里
        
            for (int i = 0; i < sched->n_splits; i++) {
                struct ggml_backend_sched_split * split = &sched->splits[i];
                GGML_LOG_INFO("SPLIT #%d: backend=%s, nodes=[%d, %d), n_inputs=%d\n", i,
                    ggml_backend_name(sched->backends[split->backend_id]), split->i_start, split->i_end, split->n_inputs);
            }
            
        
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + sched->n_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sched->n_copies;

    // remember the actual graph_size for performing reallocation checks later [GGML_SCHED_DEBUG_REALLOC]
    sched->debug_prev_graph_size = sched->debug_graph_size;
    sched->debug_graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        // Optimize this split of the graph. This needs to happen before we make graph_copy,
        // so they are in sync.
        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph);

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];
        }
    }

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set stable ids for all splits when the input graph has a stable id
    for (int i = 0; i < sched->n_splits; ++i) {
        if (graph->uid != 0) {
            uint64_t uid = graph->uid;
            uid ^= (uint64_t) (i + 1) * 0x9e3779b97f4a7c15ULL;
            uid ^= uid >> 30;
            uid *= 0xbf58476d1ce4e5b9ULL;
            uid ^= uid >> 27;
            uid *= 0x94d049bb133111ebULL;
            uid ^= uid >> 31;
            sched->splits[i].graph.uid = uid != 0 ? uid : ggml_graph_next_uid();
        } else {
            sched->splits[i].graph.uid = ggml_graph_next_uid();
        }
    }
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    const int64_t total_begin_us = ggml_time_us();

    const int64_t scan_begin_us = ggml_time_us();
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }
    const int64_t scan_us = ggml_time_us() - scan_begin_us;

    bool first_alloc_attempted = false;
    bool first_alloc_ok = false;
    int64_t first_alloc_us = 0;
    if (!backend_ids_changed) {
        first_alloc_attempted = true;
        ggml_alloc_size_trace_begin();
        const int64_t first_alloc_begin_us = ggml_time_us();
        first_alloc_ok = ggml_gallocr_alloc_graph(sched->galloc, &sched->graph);
        first_alloc_us = ggml_time_us() - first_alloc_begin_us;
        const auto first_alloc_trace = ggml_alloc_size_trace_end();
        ggml_alloc_size_trace_log("first_alloc", first_alloc_us, first_alloc_trace);
    }

    const bool need_realloc = backend_ids_changed || !first_alloc_ok;
    int64_t sync_us = 0;
    std::vector<int64_t> sync_backend_us((size_t) sched->n_backends, 0);
    int64_t reserve_us = 0;
    int64_t second_alloc_us = 0;
    bool reserve_ok = true;
    bool second_alloc_ok = true;

    // allocate graph
    if (need_realloc) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && sched->debug_prev_graph_size == sched->debug_graph_size;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->debug_graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        const int64_t sync_begin_us = ggml_time_us();
        for (int i = 0; i < sched->n_backends; i++) {
            const int64_t backend_sync_begin_us = ggml_time_us();
            ggml_backend_synchronize(sched->backends[i]);
            sync_backend_us[(size_t) i] = ggml_time_us() - backend_sync_begin_us;
        }
        sync_us = ggml_time_us() - sync_begin_us;

        ggml_alloc_size_trace_begin();
        const int64_t reserve_begin_us = ggml_time_us();
        reserve_ok = ggml_gallocr_reserve_n(
            sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
        reserve_us = ggml_time_us() - reserve_begin_us;
        const auto reserve_trace = ggml_alloc_size_trace_end();
        ggml_alloc_size_trace_log("reserve", reserve_us, reserve_trace);

        ggml_alloc_size_trace_begin();
        const int64_t second_alloc_begin_us = ggml_time_us();
        second_alloc_ok = ggml_gallocr_alloc_graph(sched->galloc, &sched->graph);
        second_alloc_us = ggml_time_us() - second_alloc_begin_us;
        const auto second_alloc_trace = ggml_alloc_size_trace_end();
        ggml_alloc_size_trace_log("second_alloc", second_alloc_us, second_alloc_trace);
        if (!second_alloc_ok) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
        }
    }

    const int64_t total_us = ggml_time_us() - total_begin_us;
    const bool timing_debug = getenv("GGML_ALLOC_TIMING_DEBUG") != NULL;
    if (timing_debug || total_us >= 10000) {
        GGML_LOG_DEBUG(
            "[SCHED_ALLOC_SPLITS] nodes=%d leafs=%d backends=%d backend_ids_changed=%d "
            "first_alloc_attempted=%d first_alloc_ok=%d need_realloc=%d reserve_ok=%d second_alloc_ok=%d "
            "total_ms=%.3f scan_ms=%.3f first_alloc_ms=%.3f sync_ms=%.3f reserve_ms=%.3f second_alloc_ms=%.3f\n",
            sched->graph.n_nodes,
            sched->graph.n_leafs,
            sched->n_backends,
            backend_ids_changed ? 1 : 0,
            first_alloc_attempted ? 1 : 0,
            first_alloc_ok ? 1 : 0,
            need_realloc ? 1 : 0,
            reserve_ok ? 1 : 0,
            second_alloc_ok ? 1 : 0,
            total_us / 1000.0,
            scan_us / 1000.0,
            first_alloc_us / 1000.0,
            sync_us / 1000.0,
            reserve_us / 1000.0,
            second_alloc_us / 1000.0);

        if (sync_us > 0) {
            for (int i = 0; i < sched->n_backends; ++i) {
                GGML_LOG_DEBUG(
                    "[SCHED_ALLOC_SYNC] backend=%d name=%s sync_ms=%.3f\n",
                    i,
                    ggml_backend_name(sched->backends[i]),
                    sync_backend_us[(size_t) i] / 1000.0);
            }
        }
    }

    // Preserve the original allocation semantics: reserve failure is diagnostic here;
    // the second allocation result determines success.
    return second_alloc_ok;
}

static void ggml_backend_sched_debug_tensor(
        ggml_backend_t backend,
        const ggml_tensor * tensor,
        const char * tag) {
    if (tensor == NULL || tensor->type != GGML_TYPE_F32 || tensor->buffer == NULL) {
        return;
    }

    if (ggml_backend_buffer_is_meta(tensor->buffer)) {
        printf("[NUMDBG_SKIP_META] %s tensor=%s bytes=%zu\n",
               tag, tensor->name, ggml_nbytes(tensor));
        return;
    }

    ggml_backend_synchronize(backend);

    const size_t n = ggml_nelements(tensor);
    std::vector<float> data(n);
    ggml_backend_tensor_get(tensor, data.data(), 0, n * sizeof(float));

    // 后面保持原样

    double sum = 0.0;
    double l2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = data[i];
        sum += x;
        l2 += x * x;
        max_abs = std::max(max_abs, std::abs(x));
    }

    printf(
        "[NUMDBG] %s tensor=%s n=%zu sum=%.9f l2=%.9f max=%.9f "
        "v0=%.9f v1=%.9f v2=%.9f v3=%.9f "
        "v4=%.9f v5=%.9f v6=%.9f v7=%.9f\n",
        tag, tensor->name, n, sum, std::sqrt(l2), max_abs, n > 0 ? data[0] : 0.0f, n > 1 ? data[1] : 0.0f,
        n > 2 ? data[2] : 0.0f, n > 3 ? data[3] : 0.0f, n > 4 ? data[4] : 0.0f, n > 5 ? data[5] : 0.0f,
        n > 6 ? data[6] : 0.0f, n > 7 ? data[7] : 0.0f);
}

static void ggml_backend_sched_free_weight_stage(
        ggml_backend_sched_t sched) {
    for (size_t i = 0; i < GGML_SCHED_WEIGHT_STAGE_SLOTS; ++i) {
        if (sched->weight_stage_events[i] != nullptr) {
            if (sched->weight_stage_inflight[i]) {
                ggml_backend_event_synchronize(
                    sched->weight_stage_events[i]);
            }
            ggml_backend_event_free(sched->weight_stage_events[i]);
            sched->weight_stage_events[i] = nullptr;
        }
        if (sched->weight_stage_buffers[i] != nullptr) {
            ggml_backend_buffer_free(sched->weight_stage_buffers[i]);
            sched->weight_stage_buffers[i] = nullptr;
        }
        sched->weight_stage_inflight[i] = false;
    }
    sched->weight_stage_device = nullptr;
    sched->weight_stage_next_slot = 0;
    sched->weight_stage_pinned = false;
}

static bool ggml_backend_sched_init_weight_stage(
        ggml_backend_sched_t sched,
        ggml_backend_t upload_backend) {
    ggml_backend_dev_t dev =
        ggml_backend_get_device(upload_backend);
    if (sched->weight_stage_pinned &&
            sched->weight_stage_device == dev) {
        return true;
    }
    if (sched->weight_stage_init_attempted) {
        return false;
    }
    sched->weight_stage_init_attempted = true;

    ggml_backend_buffer_type_t host_buft =
        ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        return false;
    }

    sched->weight_stage_device = dev;
    for (size_t i = 0; i < GGML_SCHED_WEIGHT_STAGE_SLOTS; ++i) {
        sched->weight_stage_buffers[i] =
            ggml_backend_buft_alloc_buffer(
                host_buft, GGML_SCHED_WEIGHT_STAGE_SLOT_SIZE);
        if (sched->weight_stage_buffers[i] == nullptr ||
                ggml_backend_buffer_get_type(
                    sched->weight_stage_buffers[i]) != host_buft ||
                ggml_backend_buffer_get_base(
                    sched->weight_stage_buffers[i]) == nullptr) {
            ggml_backend_sched_free_weight_stage(sched);
            return false;
        }

        sched->weight_stage_events[i] =
            ggml_backend_event_new(dev);
        if (sched->weight_stage_events[i] == nullptr) {
            ggml_backend_sched_free_weight_stage(sched);
            return false;
        }
    }

    sched->weight_stage_pinned = true;
    return true;
}

static void ggml_backend_sched_stage_weight_async(
        ggml_backend_sched_t sched,
        ggml_backend_t upload_backend,
        ggml_tensor * dst,
        const void * src,
        size_t bytes) {
    const uint8_t * src_bytes =
        static_cast<const uint8_t *>(src);

    for (size_t offset = 0; offset < bytes;
            offset += GGML_SCHED_WEIGHT_STAGE_SLOT_SIZE) {
        const size_t chunk_bytes =
            std::min(
                GGML_SCHED_WEIGHT_STAGE_SLOT_SIZE,
                bytes - offset);
        const size_t slot =
            sched->weight_stage_next_slot %
            GGML_SCHED_WEIGHT_STAGE_SLOTS;
        sched->weight_stage_next_slot =
            (slot + 1) % GGML_SCHED_WEIGHT_STAGE_SLOTS;

        if (sched->weight_stage_inflight[slot]) {
            ggml_backend_event_synchronize(
                sched->weight_stage_events[slot]);
            sched->weight_stage_inflight[slot] = false;
        }

        void * stage_ptr =
            ggml_backend_buffer_get_base(
                sched->weight_stage_buffers[slot]);
        const int64_t copy_begin_us = ggml_time_us();
        memcpy(stage_ptr, src_bytes + offset, chunk_bytes);
        sched->last_weight_stage_cpu_copy_us +=
            ggml_time_us() - copy_begin_us;

        ggml_backend_tensor_set_async(
            upload_backend, dst, stage_ptr,
            offset, chunk_bytes);
        ggml_backend_event_record(
            sched->weight_stage_events[slot],
            upload_backend);
        sched->weight_stage_inflight[slot] = true;
        ++sched->last_weight_stage_chunks;
    }
}

enum ggml_status ggml_backend_sched_prepare_split_weights_staged_async(
        ggml_backend_sched_t sched, int split_id,
        ggml_backend_t upload_backend,
        ggml_backend_sched_t staging_owner) {
    GGML_ASSERT(sched);
    GGML_ASSERT(upload_backend);
    GGML_ASSERT(staging_owner);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    GGML_ASSERT(sched->weight_cache_enabled);

    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];

    // The transfer backend is a second backend instance for the same device.
    // Its independent stream may upload Bank weights while the normal backend
    // computes from the other Bank.
    if (ggml_backend_get_device(upload_backend) !=
            ggml_backend_get_device(split_backend)) {
        return GGML_STATUS_FAILED;
    }

    sched->last_weight_upload_bytes = 0;
    sched->last_weight_cache_hit_bytes = 0;
    staging_owner->last_weight_stage_cpu_copy_us = 0;
    staging_owner->last_weight_stage_chunks = 0;
    // Direct source upload is the default for Region Ring GPU Bank refills.
    // Pinned staging previously added a 128 MiB host allocation and one
    // explicit CPU memcpy for every byte of streamed weights. With mmap
    // sources that memcpy can block on page faults and was observed to
    // dominate refill time. Keep the proven dual-slot path opt-in for A/B.
    const char * pinned_env = getenv("GGML_SCHED_WEIGHT_STAGE_PINNED");
    const bool pinned_requested =
        pinned_env != nullptr && strcmp(pinned_env, "1") == 0;
    const bool pinned_stage = pinned_requested &&
        ggml_backend_sched_init_weight_stage(
            staging_owner, upload_backend);

    for (int input_id = 0; input_id < split->n_inputs; ++input_id) {
        ggml_tensor * input = split->inputs[input_id];
        const bool immutable_host_weight =
            input->buffer != NULL &&
            ggml_backend_buffer_get_usage(input->buffer) ==
                GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_buffer_is_host(input->buffer);
        if (!immutable_host_weight) {
            continue;
        }

        ggml_tensor * input_cpy =
            tensor_copy(input, split_backend_id, sched->cur_copy);
        if (input_cpy == nullptr) {
            return GGML_STATUS_FAILED;
        }

        if (weight_copy_valid(
                input, split_backend_id, sched->cur_copy) != 0) {
            sched->last_weight_cache_hit_bytes += ggml_nbytes(input);
            continue;
        }

        // Default: pass the stable, immutable mmap/host source pointer
        // directly to the CUDA upload backend. The CUDA driver may perform
        // internal staging for pageable memory; lifetime remains valid
        // until the caller synchronizes upload_backend after the refill.
        // Opt-in: dual 64 MiB pinned staging slots and event-tracked memcpy.
        if (pinned_stage) {
            ggml_backend_sched_stage_weight_async(
                staging_owner, upload_backend, input_cpy,
                input->data, ggml_nbytes(input));
        } else {
            ggml_backend_tensor_set_async(
                upload_backend, input_cpy,
                input->data, 0, ggml_nbytes(input));
        }

        weight_copy_valid(
            input, split_backend_id, sched->cur_copy) = 1;
        sched->last_weight_upload_bytes += ggml_nbytes(input);
    }

    return GGML_STATUS_SUCCESS;
}

// Unlike the split helper this orders independent immutable copies across
// all splits by layer. A graph may reference tensors of a layer in multiple
// splits, so a split boundary alone is not a safe RAM-slot release boundary.
static int ggml_sched_weight_layer(const char * name) {
    if (strncmp(name, "blk.", 4) != 0) {
        return -1;
    }
    char * end = nullptr;
    const long n = strtol(name + 4, &end, 10);
    return end != name + 4 && *end == '.' && n >= 0 && n <= INT_MAX ? (int) n : -1;
}

enum ggml_status ggml_backend_sched_prepare_weights_layered_async(
        ggml_backend_sched_t sched, ggml_backend_t upload_backend,
        ggml_backend_sched_weight_source_t source,
        ggml_backend_sched_weight_layer_done_t layer_done, void * user_data) {
    GGML_ASSERT(sched && sched->weight_cache_enabled && upload_backend && source && layer_done);
    sched->last_weight_upload_bytes = 0;
    sched->last_weight_cache_hit_bytes = 0;

    struct upload_item {
        int layer;
        int backend_id;
        ggml_tensor * input;
        ggml_tensor * copy;
    };
    std::vector<upload_item> items;
    for (int s = 0; s < sched->n_splits; ++s) {
        const auto & split = sched->splits[s];
        const int b = split.backend_id;
        if (ggml_backend_get_device(sched->backends[b]) != ggml_backend_get_device(upload_backend)) {
            return GGML_STATUS_FAILED;
        }
        for (int i = 0; i < split.n_inputs; ++i) {
            ggml_tensor * input = split.inputs[i];
            if (!input->buffer ||
                    ggml_backend_buffer_get_usage(input->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                    !ggml_backend_buffer_is_host(input->buffer)) {
                continue;
            }
            ggml_tensor * copy = tensor_copy(input, b, sched->cur_copy);
            if (!copy) {
                return GGML_STATUS_FAILED;
            }
            items.push_back({ggml_sched_weight_layer(ggml_get_name(input)), b, input, copy});
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const upload_item & a, const upload_item & b) {
        return a.layer < b.layer;
    });

    size_t begin = 0;
    while (begin < items.size()) {
        const int layer = items[begin].layer;
        size_t end = begin;
        bool requested = false;
        while (end < items.size() && items[end].layer == layer) {
            const auto & item = items[end++];
            if (weight_copy_valid(item.input, item.backend_id, sched->cur_copy)) {
                sched->last_weight_cache_hit_bytes += ggml_nbytes(item.input);
                continue;
            }
            requested = true;
            const void * data = source(item.input, user_data);
            if (!data) {
                if (layer >= 0) {
                    layer_done(layer, upload_backend, user_data);
                }
                return GGML_STATUS_FAILED;
            }
            ggml_backend_tensor_set_async(upload_backend, item.copy, data, 0, ggml_nbytes(item.input));
            weight_copy_valid(item.input, item.backend_id, sched->cur_copy) = 1;
            sched->last_weight_upload_bytes += ggml_nbytes(item.input);
        }
        if (requested && layer >= 0) {
            layer_done(layer, upload_backend, user_data);
        }
        begin = end;
    }
    // Bank READY remains the responsibility of the caller after stream sync.
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_prepare_split_weights_async(
        ggml_backend_sched_t sched, int split_id,
        ggml_backend_t upload_backend) {
    return ggml_backend_sched_prepare_split_weights_staged_async(
        sched, split_id, upload_backend, sched);
}

// The copy callback is per host Worker thread, not global. RPC buffer setters
// annotate only a copy currently being measured in this same thread.
static thread_local ggml_backend_sched_copy_trace_callback ggml_copy_trace_callback = nullptr;
static thread_local void * ggml_copy_trace_user_data = nullptr;
static thread_local ggml_backend_sched_copy_trace * ggml_copy_trace_active = nullptr;

void ggml_backend_sched_copy_trace_set_callback(
        ggml_backend_sched_copy_trace_callback callback, void * user_data) {
    ggml_copy_trace_callback = callback;
    ggml_copy_trace_user_data = callback != nullptr ? user_data : nullptr;
    if (callback == nullptr) {
        // Also clear a partially unwound copy when its caller cancelled.
        ggml_copy_trace_active = nullptr;
    }
}

bool ggml_backend_sched_copy_trace_active(void) {
    return ggml_copy_trace_active != nullptr;
}

void ggml_backend_sched_copy_trace_rpc_note(
        enum ggml_backend_sched_copy_rpc_kind kind,
        size_t bytes, int64_t call_us) {
    auto * e = ggml_copy_trace_active;
    if (e == nullptr) {
        return; // no event allocation or clock reading without tracing
    }
    switch (kind) {
        case GGML_BACKEND_SCHED_COPY_RPC_APPLY_OK:
            ++e->rpc_apply_calls;
            e->rpc_apply_bytes += bytes;
            e->rpc_apply_us += call_us;
            break;
        case GGML_BACKEND_SCHED_COPY_RPC_APPLY_MISS:
            ++e->rpc_apply_misses;
            e->rpc_apply_miss_us += call_us;
            break;
        case GGML_BACKEND_SCHED_COPY_RPC_SET:
            ++e->rpc_set_calls;
            e->rpc_set_bytes += bytes;
            e->rpc_set_us += call_us;
            break;
        case GGML_BACKEND_SCHED_COPY_RPC_HASH_HIT:
            ++e->rpc_hash_hit_calls;
            e->rpc_hash_hit_bytes += bytes;
            e->rpc_hash_hit_us += call_us;
            break;
        case GGML_BACKEND_SCHED_COPY_RPC_FUSED:
            ++e->rpc_fused_calls;
            e->rpc_fused_us += call_us;
            break;
    }
}

// Set only by the PC pre-registration caller. Normal inference never skips
// any scheduler input; in particular it still handles PUSH_APPLY and KV masks.
static thread_local const char * ggml_sched_skip_input_name = nullptr;

enum ggml_status ggml_backend_sched_prepare_split_skip_input(
        ggml_backend_sched_t sched, int split_id, const char * input_name) {
    const char * previous = ggml_sched_skip_input_name;
    ggml_sched_skip_input_name = input_name;
    const ggml_status status = ggml_backend_sched_prepare_split(sched, split_id);
    ggml_sched_skip_input_name = previous;
    return status;
}

enum ggml_status ggml_backend_sched_prepare_split(ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);

    ggml_tensor *              prev_ids_tensor = nullptr;
    std::vector<int32_t>       ids;
    std::vector<ggml_bitset_t> used_ids;

    struct ggml_backend_sched_split * split            = &sched->splits[split_id];
    int                               split_backend_id = split->backend_id;
    ggml_backend_t                    split_backend    = sched->backends[split_backend_id];

    sched->last_weight_upload_bytes = 0;
    sched->last_weight_cache_hit_bytes = 0;

    auto & breakdown = sched->last_prepare_breakdown;
    breakdown = {};
    const bool profile = sched->prepare_breakdown_enabled;
    const int64_t profile_begin_us = profile ? ggml_time_us() : 0;

    // The event WAIT and event SYNCHRONIZE paths are deliberately distinct:
    // the former enqueues an ordering dependency, the latter blocks the host.
    auto target_wait = [&](bool enqueue_event_wait) {
        const int64_t begin_us = profile ? ggml_time_us() : 0;
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            if (enqueue_event_wait) {
                ggml_backend_event_wait(
                    split_backend, sched->events[split_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_event_synchronize(
                    sched->events[split_backend_id][sched->cur_copy]);
            }
        } else {
            ggml_backend_synchronize(split_backend);
        }
        if (profile) {
            breakdown.target_wait_call_us += ggml_time_us() - begin_us;
        }
    };
    auto source_sync = [&](ggml_backend_t source) {
        const int64_t begin_us = profile ? ggml_time_us() : 0;
        ggml_backend_synchronize(source);
        if (profile) {
            breakdown.source_sync_us += ggml_time_us() - begin_us;
        }
    };
    auto tensor_copy_call = [&](const ggml_tensor * src, ggml_tensor * dst) {
        const bool trace = ggml_copy_trace_callback != nullptr;
        ggml_backend_sched_copy_trace event {};
        ggml_backend_sched_copy_trace * previous = ggml_copy_trace_active;
        if (trace) {
            event.src_name = src->name;
            event.dst_name = dst->name;
            event.split = (uint32_t) split_id;
            event.logical_bytes = ggml_nbytes(src);
            event.src_is_host = src->buffer != nullptr && ggml_backend_buffer_is_host(src->buffer);
            event.dst_is_host = dst->buffer != nullptr && ggml_backend_buffer_is_host(dst->buffer);
            ggml_copy_trace_active = &event;
        }
        const int64_t begin_us = profile || trace ? ggml_time_us() : 0;
        ggml_backend_tensor_copy(src, dst);
        const int64_t elapsed_us = profile || trace ? ggml_time_us() - begin_us : 0;
        if (trace) {
            ggml_copy_trace_active = previous;
            event.call_us = elapsed_us;
            ggml_copy_trace_callback(ggml_copy_trace_user_data, &event);
        }
        if (profile) {
            breakdown.copy_call_us += elapsed_us;
            breakdown.copy_bytes += ggml_nbytes(src);
            ++breakdown.copy_calls;
        }
    };

    // copy the input tensors to the split backend
    for (int input_id = 0; input_id < split->n_inputs; input_id++) {
        ggml_backend_t       input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
        struct ggml_tensor * input         = split->inputs[input_id];
        // A pre-registered graph uses this destination only after Phone
        // receives its verified PUSH. Never send placeholder hidden bytes.
        if (ggml_sched_skip_input_name != nullptr &&
                std::strcmp(input->name, ggml_sched_skip_input_name) == 0) {
            continue;
        }
        struct ggml_tensor * input_cpy     = tensor_copy(input, split_backend_id, sched->cur_copy);
        const bool immutable_weight =
            input->buffer != NULL &&
            ggml_backend_buffer_get_usage(input->buffer) ==
                GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        if (sched->weight_cache_enabled && immutable_weight &&
                weight_copy_valid(
                    input, split_backend_id, sched->cur_copy) != 0) {
            sched->last_weight_cache_hit_bytes += ggml_nbytes(input);
            continue;
        }

        if (input->flags & GGML_TENSOR_FLAG_INPUT) {
            // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
            target_wait(false);
            tensor_copy_call(input, input_cpy);
        } else {
            // wait for the split backend to finish using the input before overwriting it
            target_wait(true);

            // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
            ggml_tensor * node = split->graph.nodes[0];
            if (!sched->weight_cache_enabled &&
                split->graph.n_nodes > 0 &&
                ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_host(input->buffer) &&
                ((node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID)
                 //|| (node->src[1] == input_cpy && node->op == GGML_OP_ADD_ID) /* GGML_OP_ADD_ID weights are small and not worth splitting */
                 )) {
                const int64_t n_expert    = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
                const size_t  expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];

                source_sync(input_backend);

                // get the ids
                ggml_tensor *  ids_tensor  = node->src[2];
                ggml_backend_t ids_backend = split_backend;

                // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
                // in that case, we use the original ids tensor
                for (int i = input_id + 1; i < split->n_inputs; i++) {
                    if (ids_tensor == tensor_copy(split->inputs[i], split_backend_id, sched->cur_copy)) {
                        ids_tensor  = split->inputs[i];
                        ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i]);
                        break;
                    }
                }

                if (ids_tensor != prev_ids_tensor) {
                    ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
                    ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
                    source_sync(ids_backend);

                    // find the used experts
                    used_ids.clear();
                    used_ids.resize(ggml_bitset_size(n_expert));
                    for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                        for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                            int32_t id = ids[i1 * ids_tensor->nb[1] / sizeof(int32_t) +
                                             i0 * ids_tensor->nb[0] / sizeof(int32_t)];
                            GGML_ASSERT(id >= 0 && id < n_expert);
                            ggml_bitset_set(used_ids.data(), id);
                        }
                    }

                    prev_ids_tensor = ids_tensor;
                }

                // group consecutive experts and copy them together
                auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                    const size_t expert_offset    = first_id * expert_size;
                    const size_t expert_size_copy = (last_id - first_id + 1) * expert_size;
                    const size_t padding          = std::min<size_t>(expert_size, 512);
                    const size_t padding_end      = last_id < n_expert - 1 ? padding : 0;

                    const int64_t copy_begin_us = profile ? ggml_time_us() : 0;
                    ggml_backend_tensor_set_async(
                        split_backend, input_cpy, (const uint8_t *) input->data + expert_offset, expert_offset,
                        // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                        // this is necessary for MMQ in the CUDA backend
                        expert_size_copy + padding_end);
                    if (profile) {
                        breakdown.copy_call_us += ggml_time_us() - copy_begin_us;
                        breakdown.copy_bytes += expert_size_copy + padding_end;
                        ++breakdown.copy_calls;
                    }
                };

                int id = 0;
                while (!ggml_bitset_get(used_ids.data(), id)) {
                    id++;
                }
                int32_t first_id = id;
                int32_t last_id  = first_id;

                for (++id; id < n_expert; ++id) {
                    if (!ggml_bitset_get(used_ids.data(), id)) {
                        continue;
                    }

                    if (id == last_id + 1) {
                        last_id = id;
                        continue;
                    }

                    copy_experts(first_id, last_id);

                    first_id = id;
                    last_id  = id;
                }
                copy_experts(first_id, last_id);
            } else {
                // Cached immutable host weights have no producer compute to
                // synchronize. Waiting on the CPU backend here would serialize
                // the independent CPU Region worker for no correctness reason.
                // Wait only until the destination Bank is writable, then copy
                // directly from canonical host storage into CUDA.
                const bool cached_host_weight =
                    sched->weight_cache_enabled &&
                    immutable_weight &&
                    ggml_backend_buffer_is_host(input->buffer);
                if (cached_host_weight) {
                    target_wait(false);
                    tensor_copy_call(input, input_cpy);
                } else {
                    bool copied_async = false;
                    if (split_backend->iface.cpy_tensor_async) {
                        const int64_t copy_begin_us = profile ? ggml_time_us() : 0;
                        copied_async = split_backend->iface.cpy_tensor_async(
                            input_backend, split_backend, input, input_cpy);
                        if (profile) {
                            breakdown.copy_call_us += ggml_time_us() - copy_begin_us;
                            if (copied_async) {
                                breakdown.copy_bytes += ggml_nbytes(input);
                                ++breakdown.copy_calls;
                            }
                        }
                    }
                    if (!copied_async) {
                        source_sync(input_backend);
                        target_wait(false);
                        tensor_copy_call(input, input_cpy);
                    }
                }
            }

            if (sched->weight_cache_enabled && immutable_weight) {
                weight_copy_valid(
                    input, split_backend_id, sched->cur_copy) = 1;
                sched->last_weight_upload_bytes += ggml_nbytes(input);
            }
        }
    }

    if (profile) {
        breakdown.total_us = ggml_time_us() - profile_begin_us;
    }

    if (getenv("GGML_META_PIPELINE_DEBUG") != NULL) {
        for (int node_id = 0; node_id < split->graph.n_nodes; ++node_id) {
            ggml_tensor * norm = split->graph.nodes[node_id];
            if (strcmp(norm->name, "norm-24") != 0) {
                continue;
            }

            ggml_tensor * src0 = norm->src[0];
            printf(
                "[EXT_INPUT] layer=24 norm=%s src0=%s "
                "src0_ptr=%p src0_buf=%p bytes=%zu\n",
                norm->name, src0 != NULL ? src0->name : "(null)", (void *) src0,
                src0 != NULL ? (void *) src0->buffer : NULL, src0 != NULL ? ggml_nbytes(src0) : 0);

            ggml_backend_sched_debug_tensor(split_backend, src0, "layer24 external norm input");
            break;
        }
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_compute_split(ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);

    struct ggml_backend_sched_split * split            = &sched->splits[split_id];
    int                               split_backend_id = split->backend_id;
    ggml_backend_t                    split_backend    = sched->backends[split_backend_id];

    if (!sched->callback_eval) {
        enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
        if (ec != GGML_STATUS_SUCCESS) {
            return ec;
        }
    } else {
        // similar to ggml_backend_compare_graph_backend
        for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
            struct ggml_tensor * t = split->graph.nodes[j0];

            // check if the user needs data from this node
            bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

            int j1 = j0;

            // determine the range [j0, j1] of nodes that can be computed together
            while (!need && j1 < split->graph.n_nodes - 1) {
                t    = split->graph.nodes[++j1];
                need = sched->callback_eval(t, true, sched->callback_eval_user_data);
            }

            struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }

            // TODO: pass backend to the callback, then the user can decide if they want to synchronize
            ggml_backend_synchronize(split_backend);

            if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                break;
            }

            j0 = j1;
        }
    }

    if (getenv("GGML_META_PIPELINE_DEBUG") != NULL) {
        for (int node_id = 0; node_id < split->graph.n_nodes; ++node_id) {
            ggml_tensor * output = split->graph.nodes[node_id];
            if (strcmp(output->name, "l_out-24") != 0) {
                continue;
            }

            printf(
                "[EXT_OUTPUT] layer=24 backend=%s tensor=%s ptr=%p "
                "buffer=%p bytes=%zu\n",
                ggml_backend_name(split_backend), output->name, (void *) output, (void *) output->buffer,
                ggml_nbytes(output));
            ggml_backend_sched_debug_tensor(split_backend, output, "layer24 external output");
            break;
        }
    }

    // record the event of this copy
    if (split->n_inputs > 0) {
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_compute_range(ggml_backend_sched_t sched, int first_split, int last_split) {
    GGML_ASSERT(sched);
    GGML_ASSERT(first_split >= 0);
    GGML_ASSERT(first_split <= last_split);
    GGML_ASSERT(last_split <= sched->n_splits);

    for (int split_id = first_split; split_id < last_split; ++split_id) {
        enum ggml_status status = ggml_backend_sched_prepare_split(sched, split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        status = ggml_backend_sched_compute_split(sched, split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    return ggml_backend_sched_compute_range(sched, 0, sched->n_splits);
}

ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t *             backends,
                                            ggml_backend_buffer_type_t * bufts,
                                            int                          n_backends,
                                            size_t                       graph_size,
                                            bool                         parallel,
                                            bool                         op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    const char * breakdown_env = getenv("LLAMA_REGION_RING_PREPARE_BREAKDOWN");
    sched->prepare_breakdown_enabled =
        breakdown_env != nullptr && strcmp(breakdown_env, "1") == 0;
    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->weight_hash_set = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
    const size_t weight_cache_slots =
        sched->weight_hash_set.size * sched->n_backends * sched->n_copies;
    sched->weight_cache_valid =
        (uint8_t *) calloc(weight_cache_slots, sizeof(uint8_t));
    sched->weight_cache_offsets =
        (size_t *) malloc(weight_cache_slots * sizeof(size_t));
    for (size_t i = 0; i < weight_cache_slots; ++i) {
        sched->weight_cache_offsets[i] = SIZE_MAX;
    }

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->debug_graph_size = 0;
    sched->debug_prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    ggml_hash_set_free(&sched->weight_hash_set);
    free(sched->splits);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->weight_cache_valid);
    free(sched->weight_cache_offsets);
    ggml_backend_sched_free_weight_stage(sched);
    for (int b = 0; b < sched->n_backends; ++b) {
        if (sched->weight_cache_buffers[b] != nullptr) {
            ggml_backend_buffer_free(sched->weight_cache_buffers[b]);
            sched->weight_cache_buffers[b] = nullptr;
        }
    }
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

static void ggml_backend_sched_reset_graph_state(
        ggml_backend_sched_t sched) {
    // Reset only transient graph assignments/allocation. Persistent weight
    // storage is intentionally untouched here.
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
    sched->last_weight_upload_bytes = 0;
    sched->last_weight_cache_hit_bytes = 0;
}

static void ggml_backend_sched_clear_weight_cache(
        ggml_backend_sched_t sched) {
    const size_t weight_cache_slots =
        sched->weight_hash_set.size * sched->n_backends *
            sched->n_copies;
    ggml_hash_set_reset(&sched->weight_hash_set);
    memset(
        sched->weight_cache_valid, 0,
        weight_cache_slots * sizeof(uint8_t));
    for (size_t i = 0; i < weight_cache_slots; ++i) {
        sched->weight_cache_offsets[i] = SIZE_MAX;
    }
    for (int b = 0; b < sched->n_backends; ++b) {
        sched->weight_cache_used[b] = 0;
    }
    sched->last_weight_upload_bytes = 0;
    sched->last_weight_cache_hit_bytes = 0;
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_clear_weight_cache(sched);
    ggml_backend_sched_reset_graph_state(sched);
}

void ggml_backend_sched_reset_preserve_weight_cache(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sched->weight_cache_enabled);
    ggml_backend_sched_reset_graph_state(sched);
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    const int64_t total_begin_us = ggml_time_us();

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    const int64_t split_begin_us = ggml_time_us();
    ggml_backend_sched_split_graph(sched, graph);
    const int64_t split_us = ggml_time_us() - split_begin_us;

    const int64_t alloc_splits_begin_us = ggml_time_us();
    const bool alloc_ok = ggml_backend_sched_alloc_splits(sched);
    const int64_t alloc_splits_us = ggml_time_us() - alloc_splits_begin_us;
    const int64_t total_us = ggml_time_us() - total_begin_us;

    const bool timing_debug = getenv("GGML_ALLOC_TIMING_DEBUG") != NULL;
    if (timing_debug || total_us >= 10000) {
        GGML_LOG_DEBUG(
            "[SCHED_ALLOC_BREAKDOWN] nodes=%d leafs=%d splits=%d backends=%d ok=%d "
            "total_ms=%.3f split_graph_ms=%.3f alloc_splits_ms=%.3f\n",
            graph->n_nodes,
            graph->n_leafs,
            sched->n_splits,
            sched->n_backends,
            alloc_ok ? 1 : 0,
            total_us / 1000.0,
            split_us / 1000.0,
            alloc_splits_us / 1000.0);
    }

    if (!alloc_ok) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

ggml_backend_t ggml_backend_sched_get_split_backend(ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    return sched->backends[sched->splits[split_id].backend_id];
}

const char * ggml_backend_sched_get_split_first_node_name(
        ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    const auto & graph = sched->splits[split_id].graph;
    return graph.n_nodes > 0 && graph.nodes[0] != nullptr ?
        graph.nodes[0]->name : "<empty>";
}

enum ggml_op ggml_backend_sched_get_split_first_node_op(
        ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    const auto & graph = sched->splits[split_id].graph;
    return graph.n_nodes > 0 && graph.nodes[0] != nullptr ?
        graph.nodes[0]->op : GGML_OP_NONE;
}

uint64_t ggml_backend_sched_get_split_resource_mask(ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    GGML_ASSERT(sched->n_backends > 0 && sched->n_backends < 64);

    const ggml_backend_sched_split & split = sched->splits[split_id];
    GGML_ASSERT(split.backend_id >= 0 && split.backend_id < sched->n_backends);
    uint64_t mask = UINT64_C(1) << split.backend_id;

    // prepare_split() may synchronize or copy from a producer backend even
    // when that backend does not execute a node in this split. Account for
    // every such input source, not just the compute backend.
    for (int i = 0; i < split.n_inputs; ++i) {
        ggml_backend_t src = ggml_backend_sched_get_tensor_backend(sched, split.inputs[i]);
        if (src == nullptr) {
            mask |= UINT64_C(1) << 63;
            continue;
        }
        const int src_id = ggml_backend_sched_backend_id(sched, src);
        if (src_id < 0 || src_id >= sched->n_backends) {
            mask |= UINT64_C(1) << 63;
        } else {
            mask |= UINT64_C(1) << src_id;
        }
    }
    return mask;
}

uint64_t ggml_backend_sched_get_split_prepare_sync_mask(
        ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    GGML_ASSERT(sched->n_backends > 0 && sched->n_backends < 64);

    const ggml_backend_sched_split & split = sched->splits[split_id];
    uint64_t mask = 0;

    // GGML_TENSOR_FLAG_INPUT follows the first branch in prepare_split():
    // destination availability is synchronized, then the immutable user input
    // is copied. It does not synchronize the producer backend. Non-input
    // cross-backend tensors can enter the expert-staging or fallback-copy
    // paths, both of which may synchronize/read the producer backend.
    for (int i = 0; i < split.n_inputs; ++i) {
        ggml_tensor * input = split.inputs[i];
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) != 0) {
            continue;
        }

        ggml_backend_t src =
            ggml_backend_sched_get_tensor_backend(sched, input);
        if (src == nullptr) {
            mask |= UINT64_C(1) << 63;
            continue;
        }
        const int src_id = ggml_backend_sched_backend_id(sched, src);
        if (src_id < 0 || src_id >= sched->n_backends) {
            mask |= UINT64_C(1) << 63;
        } else {
            mask |= UINT64_C(1) << src_id;
        }
    }
    return mask;
}

uint64_t ggml_backend_sched_get_split_mutable_sync_mask(
        ggml_backend_sched_t sched, int split_id) {
    GGML_ASSERT(sched);
    GGML_ASSERT(split_id >= 0 && split_id < sched->n_splits);
    GGML_ASSERT(sched->n_backends > 0 && sched->n_backends < 64);

    const ggml_backend_sched_split & split = sched->splits[split_id];
    uint64_t mask = 0;
    for (int i = 0; i < split.n_inputs; ++i) {
        ggml_tensor * input = split.inputs[i];
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) != 0) {
            continue;
        }
        if (input->buffer != NULL &&
                ggml_backend_buffer_get_usage(input->buffer) ==
                    GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        ggml_backend_t src =
            ggml_backend_sched_get_tensor_backend(sched, input);
        if (src == nullptr) {
            mask |= UINT64_C(1) << 63;
            continue;
        }
        const int src_id = ggml_backend_sched_backend_id(sched, src);
        if (src_id < 0 || src_id >= sched->n_backends) {
            mask |= UINT64_C(1) << 63;
        } else {
            mask |= UINT64_C(1) << src_id;
        }
    }
    return mask;
}

void ggml_backend_sched_set_weight_cache(
        ggml_backend_sched_t sched, bool enabled) {
    GGML_ASSERT(sched);
    if (sched->weight_cache_enabled == enabled) {
        return;
    }
    GGML_ASSERT(!enabled || sched->n_copies == 1);
    sched->weight_cache_enabled = enabled;

    ggml_backend_sched_clear_weight_cache(sched);
    for (int b = 0; b < sched->n_backends; ++b) {
        if (!enabled && sched->weight_cache_buffers[b] != nullptr) {
            ggml_backend_buffer_free(sched->weight_cache_buffers[b]);
            sched->weight_cache_buffers[b] = nullptr;
            sched->weight_cache_capacity[b] = 0;
        }
    }
    sched->last_weight_upload_bytes = 0;
    sched->last_weight_cache_hit_bytes = 0;
}

bool ggml_backend_sched_get_weight_cache(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->weight_cache_enabled;
}

size_t ggml_backend_sched_get_last_weight_upload_bytes(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->last_weight_upload_bytes;
}

size_t ggml_backend_sched_get_last_weight_cache_hit_bytes(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->last_weight_cache_hit_bytes;
}

void ggml_backend_sched_get_last_prepare_breakdown(
        ggml_backend_sched_t sched, ggml_backend_sched_prepare_breakdown * stats) {
    GGML_ASSERT(sched != nullptr && stats != nullptr);
    *stats = sched->last_prepare_breakdown;
}

int64_t ggml_backend_sched_get_last_weight_stage_cpu_copy_us(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->last_weight_stage_cpu_copy_us;
}

size_t ggml_backend_sched_get_last_weight_stage_chunks(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->last_weight_stage_chunks;
}

size_t ggml_backend_sched_get_weight_stage_slot_size(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return GGML_SCHED_WEIGHT_STAGE_SLOT_SIZE;
}

bool ggml_backend_sched_weight_stage_is_pinned(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->weight_stage_pinned;
}

size_t ggml_backend_sched_get_weight_cache_buffer_size(
        ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    size_t total = 0;
    for (int b = 0; b < sched->n_backends; ++b) {
        if (sched->weight_cache_buffers[b] != nullptr) {
            total += ggml_backend_buffer_get_size(
                sched->weight_cache_buffers[b]);
        }
    }
    return total;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}

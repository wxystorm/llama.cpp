#include "ggml-rpc.h"
#include "phone-owned-jupiter-api.h"
#include "phone-npu-serial-executor.h"
#include "phone-owned-cache-policy.h"
#include "phone-owned-autonomous-queue.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "transport.h"

#include <array>
#include <iterator>  // std::size for the fixed RPC layer-device array
#include <cinttypes>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <thread>

static const char * RPC_DEBUG = std::getenv("GGML_RPC_DEBUG");

#define LOG_DBG(...) \
    do { if (RPC_DEBUG) GGML_LOG_DEBUG(__VA_ARGS__); } while (0)

static bool jupiter_prefill_enabled() {
    const char * value = std::getenv("LLAMA_JUPITER_PREFILL");
    return value != nullptr && std::atoi(value) != 0;
}

static bool jupiter_trace_enabled() {
    const char * value = std::getenv("LLAMA_JUPITER_TRACE");
    return value != nullptr && std::atoi(value) != 0;
}

// Independent, opt-in timing. Do not enable the synchronous q(x,y) profiler
// or the verbose Jupiter TRACE in formal Prefill benchmarks.
static bool jupiter_native_calibration_enabled() {
    const char * value = std::getenv("LLAMA_JUPITER_RESIDENT_NATIVE_CALIBRATION");
    return value && std::atoi(value) != 0;
}

static bool jupiter_timeline_enabled() {
    const char * value = std::getenv("LLAMA_JUPITER_TIMELINE");
    return value != nullptr && std::atoi(value) != 0;
}

// Opt-in asynchronous network send; the source is privately staged first.
static bool jupiter_async_c2p_enabled() {
    const char * value = std::getenv("LLAMA_JUPITER_ASYNC_C2P");
    return jupiter_prefill_enabled() && value != nullptr && std::atoi(value) != 0;
}

static bool jupiter_graph_prebuild_enabled() {
    const char * value = std::getenv("LLAMA_JUPITER_GRAPH_PREBUILD");
    return jupiter_prefill_enabled() && value != nullptr && std::atoi(value) != 0;
}

namespace fs = std::filesystem;

// macro for nicer error messages on server crash
#define RPC_STATUS_ASSERT(x) if (!(x)) GGML_ABORT("Remote RPC server crashed or returned malformed response")

// all RPC structures must be packed
#pragma pack(push, 1)
// ggml_tensor is serialized into rpc_tensor
struct rpc_tensor {
    uint64_t id; //服务端会根据id来重建图
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;    //张量节点要进行的计算
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    char padding[4]; //填充字段
};

static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");

// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_SET_TENSOR_FROM_LOCAL_FILE,
    RPC_CMD_JUPITER_EVENT_RECORD,
    RPC_CMD_JUPITER_EVENT_WAIT,
    RPC_CMD_JUPITER_SYNC,
    // Opt-in: construct/store a remote Graph without executing it.
    RPC_CMD_GRAPH_REGISTER,
    // Native Phone-owned HTP graph lifecycle (opt-in).
    RPC_CMD_PHONE_OWNED_PREPARE,
    RPC_CMD_PHONE_OWNED_RUN,
    RPC_CMD_PHONE_OWNED_RESET,
    // Phone-owned Prefill-only autonomous input queue and P2C return.
    RPC_CMD_PHONE_OWNED_AUTO_START,
    RPC_CMD_PHONE_OWNED_AUTO_PUSH,
    RPC_CMD_PHONE_OWNED_AUTO_P2C_WAIT,
    // Same START descriptor; final P2C reply adds a bounded profile footer.
    RPC_CMD_PHONE_OWNED_AUTO_START_PROFILE,
    RPC_CMD_COUNT,
};

static_assert(RPC_CMD_HELLO == 14, "RPC_CMD_HELLO must be always 14");
static_assert(RPC_CMD_SET_TENSOR_FROM_LOCAL_FILE == 17, "RPC_CMD_SET_TENSOR_FROM_LOCAL_FILE must be before Jupiter commands");
static_assert(RPC_CMD_JUPITER_EVENT_RECORD == 18, "Jupiter RPC command layout changed");

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t padding;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
    uint64_t graph_uid;
};

struct rpc_msg_jupiter_event_req {
    uint64_t event_id;
    uint64_t generation;
};

struct rpc_msg_jupiter_rsp {
    uint8_t ok;
};

struct rpc_msg_phone_owned_plan_req {
    uint32_t version;
    uint32_t flags;
    uint64_t run_id;
    uint64_t p2c_run_id;
    uint32_t region;
    uint32_t layer;
    uint32_t total_tokens;
    uint32_t chunk_tokens;
    uint32_t schedule_count;
    uint32_t schedule[16];
    uint32_t n_embd;
    uint32_t position_base;
    uint32_t kv_capacity;
    uint32_t n_heads;
    uint32_t n_heads_kv;
    uint32_t head_dim;
    uint32_t n_kv;
    uint32_t rope_type;
    uint32_t n_ctx_orig;
    uint32_t kv_type;
    float rms_norm_eps;
    float rope_freq_base;
    float rope_freq_scale;
    float rope_ext_factor;
    float rope_attn_factor;
    float rope_beta_fast;
    float rope_beta_slow;
};
static_assert(sizeof(rpc_msg_phone_owned_plan_req) == 176,
              "Jupiter Phone-owned plan wire ABI changed");

struct rpc_msg_phone_owned_prepare_req {
    rpc_msg_phone_owned_plan_req plan;
    uint32_t layer_devices[ggml_phone_owned::k_max_phone_layers_per_region];
};
struct rpc_msg_phone_owned_prepare_rsp {
    uint8_t ok;
    uint32_t graphs;
    double model_load_ms;
    double build_ms;
    double buffer_alloc_ms;
    double precompile_ms;
    double wall_ms;
};
struct rpc_msg_phone_owned_run_req {
    uint64_t run_id;
    uint32_t region;
    uint32_t chunk;
    uint32_t input_floats;
};
struct rpc_msg_phone_owned_run_rsp {
    uint8_t ok;
    uint32_t output_floats;
    uint32_t layers;
    uint32_t tokens;
    double upload_ms;
    double compute_ms;
    double output_copy_ms;
    double wall_ms;
};
// One record per completed local Chunk, not a PC-issued Graph command.
// All times are Phone-local; wire transfer and PC wait are not included.
struct rpc_msg_phone_owned_chunk_profile {
    uint32_t chunk;
    uint32_t tokens;
    uint32_t layers;
    uint32_t sessions;
    double upload_ms;
    double compute_ms;
    double output_copy_ms;
    double wall_ms;
};
static_assert(sizeof(rpc_msg_phone_owned_chunk_profile) == 48, "profile wire ABI");
static_assert(ggml_phone_owned::k_flag_shared_rope == GGML_RPC_PHONE_OWNED_SHARED_ROPE_FLAG, "RPC RoPE flag mismatch");
static_assert(ggml_phone_owned::k_flag_calibration ==
              GGML_RPC_PHONE_OWNED_CALIBRATION_FLAG, "calibration flag ABI");
struct rpc_msg_phone_owned_reset_req {
    uint64_t run_id;
};
struct rpc_msg_phone_owned_auto_start_req {
    uint64_t run_id;
    uint64_t p2c_run_id;
    uint32_t region;
    uint32_t max_in_flight;
};
struct rpc_msg_phone_owned_auto_push_req {
    uint64_t run_id;
    uint64_t p2c_run_id;
    uint32_t region;
    uint32_t chunk;
    uint32_t input_floats;
};
struct rpc_msg_phone_owned_auto_p2c_wait_req {
    uint64_t run_id;
    uint64_t p2c_run_id;
    uint32_t region;
};
static_assert(sizeof(rpc_msg_phone_owned_auto_start_req) == 24,
              "Phone-owned autonomous start ABI changed");
static_assert(sizeof(rpc_msg_phone_owned_auto_push_req) == 28,
              "Phone-owned autonomous push ABI changed");


struct rpc_msg_set_tensor_from_local_file_rsp {
    // 0:不支持本地文件加载
    // 1:已经成功处理
    // 2:处理失败
    uint8_t result;
 };
//新加的
struct rpc_msg_set_tensor_from_local_file_req {
    // 含远端目标 buffer/data、形状、类型、名称等
    rpc_tensor tensor;

    // 相对于本地完整源张量起点
    uint64_t src_offset;

    // 相对于远端目标 tensor.data 起点
    uint64_t dst_offset;

    // 每次复制的字节数
    uint64_t copy_size;

    // 复制次数
    uint64_t n_copies;

    // 相邻两次复制的源起点间距
    uint64_t src_stride;

    // 相邻两次复制的目标起点间距
    uint64_t dst_stride;
};

#pragma pack(pop)

// RPC data structures

static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_device_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    std::string description;
    std::unordered_set<uint64_t> graph_uids;
    // The legacy Jupiter UID describes topology/slot, not physical memory.
    // Keep the most recently registered binding for each topology.
    std::unordered_map<uint64_t, uint64_t> jupiter_graph_bindings;
};

struct ggml_backend_rpc_buffer_type_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    size_t      alignment;
    size_t      max_size;
};

struct jupiter_rpc_comm_worker;

struct ggml_backend_rpc_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    std::unique_ptr<jupiter_rpc_comm_worker> comm;
    // Legacy Jupiter must keep GRAPH and SYNC on the same ordered TCP stream.
    // The global lane cache holds weak_ptrs only, so it cannot own the socket.
    std::string legacy_compute_lane;
    socket_ptr legacy_compute_sock;
    std::mutex legacy_compute_mutex;
};

struct ggml_backend_rpc_event_context {
    std::string endpoint;
    uint64_t event_id;
    std::atomic<uint64_t> generation {0};
};

static std::atomic<uint64_t> g_jupiter_event_id {1};
static std::atomic<uint64_t> g_jupiter_legacy_compute_lane_id {1};
static std::atomic<uint64_t> g_rpc_buffer_generation {1};

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<socket_t> sock;
    void * base_ptr;
    uint64_t remote_ptr;
    std::string endpoint;
    // An allocator can reuse the same remote pointer and data address after
    // freeing a buffer. A fresh allocation must still invalidate bindings.
    uint64_t generation = g_rpc_buffer_generation.fetch_add(1);

    // Jupiter rebuilds the local llama graph for each ubatch so it can rotate
    // scheduler copies without globally synchronizing. The remote OpenCL tensor
    // metadata, however, is tied to the stable buffer/data layout. Cache those
    // layouts here so repeated graph builds do not emit hundreds of INIT_TENSOR
    // round trips.
    std::mutex init_mutex;
    std::unordered_set<uint64_t> initialized_layouts;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len) {
    const uint64_t fnv_prime = 0x100000001b3ULL;
    uint64_t hash = 0xcbf29ce484222325ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

static uint64_t jupiter_hash_bytes(uint64_t h, const void * data, size_t size) {
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= bytes[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static uint64_t jupiter_hash_cstr(uint64_t h, const char * str) {
    if (str == nullptr) {
        const uint8_t zero = 0;
        return jupiter_hash_bytes(h, &zero, sizeof(zero));
    }
    return jupiter_hash_bytes(h, str, std::strlen(str) + 1);
}

static uint64_t jupiter_tensor_layout_key(const rpc_tensor & tensor) {
    uint64_t h = 0xcbf29ce484222325ULL;
    h = jupiter_hash_bytes(h, &tensor.data, sizeof(tensor.data));
    h = jupiter_hash_bytes(h, &tensor.type, sizeof(tensor.type));
    h = jupiter_hash_bytes(h, tensor.ne, sizeof(tensor.ne));
    h = jupiter_hash_bytes(h, tensor.nb, sizeof(tensor.nb));
    h = jupiter_hash_bytes(h, &tensor.view_offs, sizeof(tensor.view_offs));
    h = jupiter_hash_cstr(h, tensor.name);
    return h != 0 ? h : 1;
}

static bool send_msg(socket_ptr sock, const void * msg, size_t msg_size) {
    if (!sock->send_data(&msg_size, sizeof(msg_size))) {
        return false;
    }
    return sock->send_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, void * msg, size_t msg_size) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != msg_size) {
        return false;
    }
    return sock->recv_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, std::vector<uint8_t> & input) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    try {
        input.resize(size);
    } catch (const std::bad_alloc & e) {
        GGML_LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    }
    return sock->recv_data(input.data(), size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {
    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    try {
        port = std::stoi(endpoint.substr(pos + 1));
    } catch (...) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// No response
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    uint8_t cmd_byte = cmd;
    if (!sock->send_data(&cmd_byte, sizeof(cmd_byte))) {
        return false;
    }
    if (!sock->send_data(&input_size, sizeof(input_size))) {
        return false;
    }
    if (!sock->send_data(input, input_size)) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!sock->recv_data(output, output_size)) {
        return false;
    }
    return true;
}

// RPC client-side implementation

// Performs HELLO handshake with transport auto-negotiation.
// Advertises local capabilities via conn_caps; if the server responds with
// matching capabilities, the socket is upgraded transparently.
static bool negotiate_hello(const std::shared_ptr<socket_t> & sock) {
    rpc_msg_hello_req request = {};
    rpc_msg_hello_rsp response = {};

    sock->get_caps(request.conn_caps);

    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);

    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor > RPC_PROTO_MINOR_VERSION) {
        GGML_LOG_ERROR("RPC server version mismatch: %d.%d.%d\n",
                       response.major, response.minor, response.patch);
        return false;
    }

    // Legacy Graph registration needs patch 4; all Phone-owned native
    // PREPARE commands now use an extended schedule-aware ABI (patch 7).
    // Keep older non-native Jupiter modes backwards-compatible.
    const bool native_phone_owned =
        std::getenv("LLAMA_JUPITER_PHONE_OWNED_NATIVE") != nullptr &&
        std::atoi(std::getenv("LLAMA_JUPITER_PHONE_OWNED_NATIVE")) != 0;
    const bool autonomous_phone_owned =
        std::getenv("LLAMA_JUPITER_PHONE_OWNED_AUTONOMOUS") != nullptr &&
        std::atoi(std::getenv("LLAMA_JUPITER_PHONE_OWNED_AUTONOMOUS")) != 0;
    const uint8_t required_patch = jupiter_native_calibration_enabled() ? 8 :
        (autonomous_phone_owned || native_phone_owned)
        ? 7 : jupiter_graph_prebuild_enabled() ? 4 : 0;
    if (required_patch != 0 &&
        (response.major != RPC_PROTO_MAJOR_VERSION ||
         response.minor != RPC_PROTO_MINOR_VERSION ||
         response.patch < required_patch)) {
        GGML_LOG_ERROR(
            "[JUPITER_PHONE_OWNED] phase=HELLO status=REJECT"
            " reason=PHONE_SERVER_REBUILD_REQUIRED"
            " phone_rpc=%u.%u.%u required_rpc=%u.%u.%u\n",
            (unsigned) response.major, (unsigned) response.minor,
            (unsigned) response.patch,
            (unsigned) RPC_PROTO_MAJOR_VERSION,
            (unsigned) RPC_PROTO_MINOR_VERSION,
            (unsigned) required_patch);
        return false;
    }

    sock->update_caps(response.conn_caps);
    return true;
}

static std::shared_ptr<socket_t> get_socket_lane(const std::string & endpoint, const char * lane) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    static std::unordered_map<std::string, std::weak_ptr<socket_t>> sockets;

    const std::string lane_name = lane != nullptr ? lane : "control";
    const std::string key = endpoint + "#" + lane_name;

    auto it = sockets.find(key);
    if (it != sockets.end()) {
        if (auto sock = it->second.lock()) {
            return sock;
        }
    }
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        GGML_LOG_ERROR("Failed to parse endpoint: %s\n", endpoint.c_str());
        return nullptr;
    }

    if (!rpc_transport_init()) {
        return nullptr;
    }
    auto sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        return nullptr;
    }
    if (!negotiate_hello(sock)) {
        return nullptr;
    }
    LOG_DBG("[%s] connected to %s lane=%s\n", __func__, endpoint.c_str(), lane_name.c_str());
    sockets[key] = sock;
    return sock;
}

static std::shared_ptr<socket_t> get_socket(const std::string & endpoint) {
    return get_socket_lane(endpoint, "control");
}

// The caller must hold legacy_compute_mutex. Keep a strong reference for
// the entire RPC backend lifetime: a SYNC sent on a fresh TCP connection
// cannot fence a GRAPH submitted on another connection.
static socket_ptr jupiter_legacy_compute_socket(ggml_backend_rpc_context * ctx) {
    if (!ctx->legacy_compute_sock) {
        GGML_ASSERT(!ctx->legacy_compute_lane.empty());
        ctx->legacy_compute_sock = get_socket_lane(
            ctx->endpoint, ctx->legacy_compute_lane.c_str());
    }
    return ctx->legacy_compute_sock;
}

// Serialize GRAPH and event-record commands with the legacy SYNC command.
// Non-Jupiter RPC retains its existing control-channel behavior.
static bool send_rpc_compute_cmd(ggml_backend_rpc_context * ctx, enum rpc_cmd cmd,
                                 const void * input, size_t input_size) {
    if (!jupiter_prefill_enabled()) {
        auto sock = get_socket(ctx->endpoint);
        return sock && send_rpc_cmd(sock, cmd, input, input_size);
    }
    std::lock_guard<std::mutex> lock(ctx->legacy_compute_mutex);
    auto sock = jupiter_legacy_compute_socket(ctx);
    return sock && send_rpc_cmd(sock, cmd, input, input_size);
}

static std::atomic<uint64_t> g_jupiter_comm_worker_id {1};

// Adapted from Region Ring's ggml_backend_meta_transfer_worker. Each
// command owns its wire payload, so scheduler slot reuse cannot race a send.
// The worker has its own transfer and compute sockets (same remote RPC
// tensor/graph registry). No new protocol opcode is needed.
struct jupiter_rpc_comm_worker {
    struct task {
        uint64_t id;
        std::function<bool(uint64_t)> run;
    };

    const std::string endpoint;
    const std::string transfer_lane;
    const std::string compute_lane;
    socket_ptr transfer_sock;
    socket_ptr compute_sock;
    std::mutex mutex;
    std::condition_variable ready_cv;
    std::condition_variable done_cv;
    std::condition_variable space_cv;
    std::deque<task> tasks;
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint64_t last_remote_synced = 0;
    bool stop = false;
    std::thread thread;
    std::mutex remote_sync_mutex;

    explicit jupiter_rpc_comm_worker(const std::string & ep) :
        endpoint(ep),
        transfer_lane("jupiter-c2p-" + std::to_string(g_jupiter_comm_worker_id.fetch_add(1))),
        compute_lane("jupiter-compute-" + transfer_lane),
        thread([this]() {
            std::unique_lock<std::mutex> lock(mutex);
            while (true) {
                ready_cv.wait(lock, [&] { return stop || !tasks.empty(); });
                if (stop && tasks.empty()) {
                    return;
                }
                task current = std::move(tasks.front());
                tasks.pop_front();
                space_cv.notify_all();
                lock.unlock();
                if (!current.run(current.id)) {
                    GGML_ABORT("Jupiter asynchronous C2P transport failed");
                }
                lock.lock();
                completed = current.id;
                done_cv.notify_all();
            }
        }) {
    }

    ~jupiter_rpc_comm_worker() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        ready_cv.notify_all();
        thread.join();
    }

    uint64_t enqueue(std::function<bool(uint64_t)> run) {
        std::unique_lock<std::mutex> lock(mutex);
        space_cv.wait(lock, [&] { return stop || tasks.size() < 32; });
        GGML_ASSERT(!stop);
        const uint64_t id = ++submitted;
        tasks.push_back({id, std::move(run)});
        ready_cv.notify_one();
        return id;
    }

    void flush() {
        std::unique_lock<std::mutex> lock(mutex);
        const uint64_t target = submitted;
        done_cv.wait(lock, [&] { return completed >= target; });
    }

    socket_ptr transfer_socket() {
        if (!transfer_sock) {
            transfer_sock = get_socket_lane(endpoint, transfer_lane.c_str());
        }
        return transfer_sock;
    }

    socket_ptr compute_socket() {
        if (!compute_sock) {
            compute_sock = get_socket_lane(endpoint, compute_lane.c_str());
        }
        return compute_sock;
    }

    bool fence_transfers(uint64_t task, uint64_t uid, const char * phase) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t t0 = timing ? ggml_time_us() : 0;
        const auto sock = transfer_socket();
        rpc_msg_jupiter_rsp rsp {};
        const bool ok = sock &&
            send_rpc_cmd(sock, RPC_CMD_JUPITER_SYNC, nullptr, 0,
                         &rsp, sizeof(rsp)) && rsp.ok == 1;
        if (timing) {
            GGML_LOG_INFO(
                "[JUPITER_TRANSFER_FENCE] task=%" PRIu64 " uid=%" PRIu64
                " phase=%s wait_ms=%.3f t_us=%" PRId64 " status=%s\n",
                task, uid, phase,
                (ggml_time_us() - t0)/1000.0, ggml_time_us(),
                ok ? "OK" : "FAIL");
        }
        return ok;
    }

    uint64_t enqueue_c2p(std::vector<uint8_t> payload, size_t bytes) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t queued_us = timing ? ggml_time_us() : 0;
        return enqueue([this, payload = std::move(payload), bytes, timing, queued_us](uint64_t task) {
            const int64_t begin_us = (timing || jupiter_trace_enabled()) ? ggml_time_us() : 0;
            const auto sock = transfer_socket();
            const int64_t send_begin_us = timing ? ggml_time_us() : 0;
            const bool ok = sock &&
                send_rpc_cmd(sock, RPC_CMD_SET_TENSOR, payload.data(), payload.size());
            const int64_t sent_us = (timing || jupiter_trace_enabled()) ? ggml_time_us() : 0;
            if (jupiter_trace_enabled()) {
                GGML_LOG_INFO("[JUPITER_COMM] action=C2P_SENT bytes=%zu send_ms=%.3f status=%s\n",
                              bytes, (sent_us - begin_us)/1000.0, ok ? "OK" : "FAIL");
            }
            if (timing) {
                GGML_LOG_INFO(
                    "[JUPITER_C2P_SEND] task=%" PRIu64 " bytes=%zu "
                    "queue_ms=%.3f socket_send_ms=%.3f t_us=%" PRId64 " status=%s\n",
                    task, bytes, (begin_us - queued_us)/1000.0,
                    (sent_us - send_begin_us)/1000.0, sent_us,
                    ok ? "OK" : "FAIL");
            }
            return ok;
        });
    }

    uint64_t enqueue_graph_recompute(rpc_msg_graph_recompute_req req, int slot) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t queued_us = timing ? ggml_time_us() : 0;
        return enqueue([this, req, slot, timing, queued_us](uint64_t task) {
            const int64_t start_us = timing ? ggml_time_us() : 0;
            const int64_t fence_begin_us = timing ? ggml_time_us() : 0;
            if (!fence_transfers(task, req.graph_uid, "GRAPH")) {
                return false;
            }
            const int64_t fence_end_us = timing ? ggml_time_us() : 0;
            const auto sock = compute_socket();
            const int64_t send_begin_us = timing ? ggml_time_us() : 0;
            const bool ok = sock &&
                send_rpc_cmd(sock, RPC_CMD_GRAPH_RECOMPUTE, &req, sizeof(req));
            if (timing) {
                const int64_t done_us = ggml_time_us();
                GGML_LOG_INFO(
                    "[JUPITER_GRAPH_DISPATCH] task=%" PRIu64 " uid=%" PRIu64
                    " slot=%d reused=1 queue_ms=%.3f transfer_fence_ms=%.3f "
                    "graph_send_ms=%.3f t_us=%" PRId64 " status=%s\n",
                    task, req.graph_uid, slot, (start_us - queued_us)/1000.0,
                    (fence_end_us - fence_begin_us)/1000.0,
                    (done_us - send_begin_us)/1000.0, done_us, ok ? "OK" : "FAIL");
            }
            return ok;
        });
    }

    uint64_t enqueue_graph_build(std::vector<uint8_t> payload, uint64_t uid, int slot) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t queued_us = timing ? ggml_time_us() : 0;
        return enqueue([this, payload = std::move(payload), uid, slot, timing, queued_us](uint64_t task) {
            const int64_t start_us = timing ? ggml_time_us() : 0;
            const int64_t fence_begin_us = timing ? ggml_time_us() : 0;
            if (!fence_transfers(task, uid, "GRAPH")) {
                return false;
            }
            const int64_t fence_end_us = timing ? ggml_time_us() : 0;
            const auto sock = compute_socket();
            const int64_t send_begin_us = timing ? ggml_time_us() : 0;
            const bool ok = sock &&
                send_rpc_cmd(sock, RPC_CMD_GRAPH_COMPUTE,
                             payload.data(), payload.size());
            if (timing) {
                const int64_t done_us = ggml_time_us();
                GGML_LOG_INFO(
                    "[JUPITER_GRAPH_DISPATCH] task=%" PRIu64 " uid=%" PRIu64
                    " slot=%d reused=0 queue_ms=%.3f transfer_fence_ms=%.3f "
                    "graph_send_ms=%.3f t_us=%" PRId64 " status=%s\n",
                    task, uid, slot, (start_us - queued_us)/1000.0,
                    (fence_end_us - fence_begin_us)/1000.0,
                    (done_us - send_begin_us)/1000.0, done_us, ok ? "OK" : "FAIL");
            }
            return ok;
        });
    }

    uint64_t enqueue_event(rpc_msg_jupiter_event_req req) {
        return enqueue([this, req](uint64_t /*task*/) {
            const auto sock = compute_socket();
            return sock && send_rpc_cmd(sock, RPC_CMD_JUPITER_EVENT_RECORD, &req, sizeof(req));
        });
    }

    bool synchronize_remote() {
        // The worker is the SOLE writer of compute_sock. Submitting a
        // synchronization as a FIFO task avoids corrupting the stream if
        // another thread is queuing the next graph or freeing a buffer.
        std::lock_guard<std::mutex> sync_lock(remote_sync_mutex);
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (submitted <= last_remote_synced) {
                return true;
            }
        }
        auto ok = std::make_shared<std::atomic<bool>>(false);
        const uint64_t ticket = enqueue([this, ok](uint64_t task) {
            // Backend synchronization must cover pending transfer-lane
            // writes even if no Phone graph has been submitted yet.
            if (!fence_transfers(task, 0, "SYNC")) {
                ok->store(false);
                return false;
            }
            const auto sock = compute_socket();
            rpc_msg_jupiter_rsp rsp {};
            const bool success = sock &&
                send_rpc_cmd(sock, RPC_CMD_JUPITER_SYNC, nullptr, 0,
                             &rsp, sizeof(rsp)) && rsp.ok == 1;
            ok->store(success);
            return success;
        });
        std::unique_lock<std::mutex> lock(mutex);
        done_cv.wait(lock, [&] { return completed >= ticket; });
        if (ok->load()) {
            last_remote_synced = ticket;
        }
        return ok->load();
    }
};

// Only Jupiter opt-in backends register here. Draining before RPC output reads
// and remote buffer destruction ensures a queued network send/graph cannot
// target storage that was freed or read prematurely. Worker threads never
// acquire this registry mutex, so waiting on their completion is safe.
static std::mutex g_jupiter_comm_registry_mutex;
static std::unordered_multimap<std::string, jupiter_rpc_comm_worker *>
    g_jupiter_comm_registry;

static void jupiter_comm_registry_add(
        const std::string & endpoint, jupiter_rpc_comm_worker * worker) {
    std::lock_guard<std::mutex> lock(g_jupiter_comm_registry_mutex);
    g_jupiter_comm_registry.emplace(endpoint, worker);
}

static void jupiter_comm_registry_remove(jupiter_rpc_comm_worker * worker) {
    std::lock_guard<std::mutex> lock(g_jupiter_comm_registry_mutex);
    for (auto it = g_jupiter_comm_registry.begin();
         it != g_jupiter_comm_registry.end();) {
        if (it->second == worker) {
            it = g_jupiter_comm_registry.erase(it);
        } else {
            ++it;
        }
    }
}

static void jupiter_comm_drain_endpoint(const std::string & endpoint) {
    std::lock_guard<std::mutex> lock(g_jupiter_comm_registry_mutex);
    const auto range = g_jupiter_comm_registry.equal_range(endpoint);
    for (auto it = range.first; it != range.second; ++it) {
        RPC_STATUS_ASSERT(it->second->synchronize_remote());
    }
}

static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer);

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    rpc_msg_buffer_get_base_req request = {ctx->remote_ptr};
    rpc_msg_buffer_get_base_rsp response;
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_BUFFER_GET_BASE, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}

static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}
// 将ggml_tensor序列化为rpc_tensor结构体，便于在RPC中传输
static rpc_tensor serialize_tensor(const ggml_tensor * tensor) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        result.buffer = ctx != nullptr ? ctx->remote_ptr : 0;
        result.data = reinterpret_cast<uint64_t>(tensor->data);
    } else {
        result.buffer = 0;
        result.data   = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // Avoid sending uninitialized data over the wire
    memset(result.name, 0, sizeof(result.name));
    memset(result.padding, 0, sizeof(result.padding));

    snprintf(result.name, GGML_MAX_NAME, "%s", tensor->name);
    return result;
}

static enum ggml_status ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA historically needed INIT_TENSOR only for a subset of quantized tensors.
    // OpenCL, however, attaches backend metadata through tensor->extra for every
    // allocated tensor. Jupiter initializes the first occurrence of each stable
    // remote layout, then reuses that metadata across later local graph rebuilds.
    const bool needs_remote_init =
            jupiter_prefill_enabled() ||
            (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr));

    if (!needs_remote_init) {
        return GGML_STATUS_SUCCESS;
    }

    rpc_msg_init_tensor_req request {};
    request.tensor = serialize_tensor(tensor);

    if (jupiter_prefill_enabled()) {
        const uint64_t layout_key = jupiter_tensor_layout_key(request.tensor);
        {
            std::lock_guard<std::mutex> lock(ctx->init_mutex);
            if (ctx->initialized_layouts.find(layout_key) != ctx->initialized_layouts.end()) {
                return GGML_STATUS_SUCCESS;
            }
        }

        bool status = send_rpc_cmd(ctx->sock, RPC_CMD_INIT_TENSOR,
                                   &request, sizeof(request), nullptr, 0);
        RPC_STATUS_ASSERT(status);

        {
            std::lock_guard<std::mutex> lock(ctx->init_mutex);
            ctx->initialized_layouts.insert(layout_key);
        }
        return GGML_STATUS_SUCCESS;
    }

    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_INIT_TENSOR,
                               &request, sizeof(request), nullptr, 0);
    RPC_STATUS_ASSERT(status);
    return GGML_STATUS_SUCCESS;
}

/*static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    if (size > HASH_THRESHOLD) {
        rpc_msg_set_tensor_hash_req request;
        request.tensor = rpc_tensor;
        request.offset = offset;
        request.hash = fnv_hash((const uint8_t*)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        bool status = send_rpc_cmd(ctx->sock, RPC_CMD_SET_TENSOR_HASH, &request, sizeof(request), &response, sizeof(response));
        // 发送的信息和接收的信息打印,比如发送接收多少字节
        //GGML_LOG_INFO("ggml_backend_rpc_buffer_set_tensor: sent %zu bytes, received %zu bytes\n", sizeof(request), sizeof(response));
        RPC_STATUS_ASSERT(status);
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
    }
    // input serialization format: | rpc_tensor | offset (8 bytes) | data (size bytes)
    size_t input_size = sizeof(rpc_tensor) + sizeof(uint64_t) + size;
    std::vector<uint8_t> input(input_size, 0);
    memcpy(input.data(), &rpc_tensor, sizeof(rpc_tensor));
    memcpy(input.data() + sizeof(rpc_tensor), &offset, sizeof(offset));
    memcpy(input.data() + sizeof(rpc_tensor) + sizeof(offset), data, size);
    //GGML_LOG_INFO("ggml_backend_rpc_buffer_set_tensor: sent %zu bytes\n", input.size());
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_SET_TENSOR, input.data(), input.size());
    RPC_STATUS_ASSERT(status);
}
*/
//用于判断是否需要传权重
static bool should_use_local_file_tensor(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->name[0] == '\0') {
        return false;
    }

    const char * name = tensor->name;

    // 第一阶段只处理模型权重，先不要处理 KV cache / 临时 tensor
    if (strncmp(name, "blk.", 4) == 0) {
        return true;
    }

    if (strcmp(name, "output.weight") == 0) {
        return true;
    }

    if (strcmp(name, "token_embd.weight") == 0) {
        return true;
    }

    return false;
}

static ggml_backend_local_file_result
ggml_backend_rpc_set_tensor_from_local_file_2d(
        ggml_tensor * tensor,
        uint64_t src_offset,
        uint64_t dst_offset,
        uint64_t copy_size,
        uint64_t n_copies,
        uint64_t src_stride,
        uint64_t dst_stride) {

    if (tensor == nullptr ||
        tensor->buffer == nullptr ||
        !ggml_backend_buffer_is_rpc(tensor->buffer)) {
        return GGML_BACKEND_LOCAL_FILE_NOT_SUPPORTED;
    }

    auto * ctx =
        static_cast<ggml_backend_rpc_buffer_context *>(
            tensor->buffer->context);

    rpc_msg_set_tensor_from_local_file_req request {};

    request.tensor      = serialize_tensor(tensor);
    request.src_offset  = src_offset;
    request.dst_offset  = dst_offset;
    request.copy_size   = copy_size;
    request.n_copies    = n_copies;
    request.src_stride  = src_stride;
    request.dst_stride  = dst_stride;

    rpc_msg_set_tensor_from_local_file_rsp response {};

    const bool status = send_rpc_cmd(
        ctx->sock,
        RPC_CMD_SET_TENSOR_FROM_LOCAL_FILE,
        &request,
        sizeof(request),
        &response,
        sizeof(response));

    if (!status) {
        return GGML_BACKEND_LOCAL_FILE_ERROR;
    }

    switch (response.result) {
        case 0:
            return GGML_BACKEND_LOCAL_FILE_NOT_SUPPORTED;
        case 1:
            return GGML_BACKEND_LOCAL_FILE_HANDLED;
        case 2:
            return GGML_BACKEND_LOCAL_FILE_ERROR;
        default:
            return GGML_BACKEND_LOCAL_FILE_ERROR;
    }
}
// 这个有问题
static void ggml_backend_rpc_buffer_set_tensor(
        ggml_backend_buffer_t buffer,
        ggml_tensor * tensor,
        const void * data,
        size_t offset,
        size_t size) {

    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(tensor != nullptr);
    GGML_ASSERT(data != nullptr || size == 0);

    auto * ctx =
        static_cast<ggml_backend_rpc_buffer_context *>(
            buffer->context);

    GGML_ASSERT(ctx != nullptr);

    const rpc_tensor serialized_tensor =
        serialize_tensor(tensor);

    /*
     * 保留原有哈希去重逻辑。
     * 服务端已经有相同数据时，无须再次传输。
     */
    if (size > HASH_THRESHOLD) {
        rpc_msg_set_tensor_hash_req request {};

        request.tensor = serialized_tensor;
        request.offset = static_cast<uint64_t>(offset);
        request.hash   = fnv_hash(
            static_cast<const uint8_t *>(data),
            size);

        rpc_msg_set_tensor_hash_rsp response {};

        const bool status = send_rpc_cmd(
            ctx->sock,
            RPC_CMD_SET_TENSOR_HASH,
            &request,
            sizeof(request),
            &response,
            sizeof(response));

        RPC_STATUS_ASSERT(status);

        if (response.result) {
            return;
        }
    }

    /*
     * 普通网络写入协议：
     *
     * | rpc_tensor | uint64_t offset | data[size] |
     */
    const uint64_t wire_offset =
        static_cast<uint64_t>(offset);

    const size_t input_size =
        sizeof(serialized_tensor) +
        sizeof(wire_offset) +
        size;

    std::vector<uint8_t> input(input_size);

    size_t cursor = 0;

    memcpy(
        input.data() + cursor,
        &serialized_tensor,
        sizeof(serialized_tensor));

    cursor += sizeof(serialized_tensor);

    memcpy(
        input.data() + cursor,
        &wire_offset,
        sizeof(wire_offset));

    cursor += sizeof(wire_offset);

    if (size > 0) {
        memcpy(
            input.data() + cursor,
            data,
            size);
    }

    const bool status = send_rpc_cmd(
        ctx->sock,
        RPC_CMD_SET_TENSOR,
        input.data(),
        input.size());

    RPC_STATUS_ASSERT(status);
}
static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (jupiter_async_c2p_enabled()) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t t0 = timing ? ggml_time_us() : 0;
        jupiter_comm_drain_endpoint(ctx->endpoint);
        if (timing) {
            const int64_t t1 = ggml_time_us();
            GGML_LOG_INFO(
                "[JUPITER_BUFFER_DRAIN] reason=FREE bytes=%zu "
                "buffer=%" PRIu64 " wait_ms=%.3f t_us=%" PRId64 "\n",
                ggml_backend_buffer_get_size(buffer), ctx->remote_ptr,
                (t1 - t0)/1000.0, t1);
        }
    }
    rpc_msg_free_buffer_req request = {ctx->remote_ptr};
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_FREE_BUFFER, &request, sizeof(request), nullptr, 0);
    RPC_STATUS_ASSERT(status);
    delete ctx;
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (jupiter_async_c2p_enabled()) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t t0 = timing ? ggml_time_us() : 0;
        jupiter_comm_drain_endpoint(ctx->endpoint);
        if (timing) {
            const int64_t t1 = ggml_time_us();
            GGML_LOG_INFO(
                "[JUPITER_BUFFER_DRAIN] reason=GET bytes=%zu tensor=%s "
                "wait_ms=%.3f t_us=%" PRId64 "\n",
                size, tensor->name, (t1 - t0)/1000.0, t1);
        }
    }
    rpc_msg_get_tensor_req request;
    request.tensor = serialize_tensor(tensor);
    request.offset = offset;
    request.size = size;
    GGML_LOG_INFO("ggml_backend_rpc_buffer_get_tensor: sent %zu bytes\n", sizeof(request));
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_GET_TENSOR, &request, sizeof(request), data, size);
    RPC_STATUS_ASSERT(status);
}

// Debug only: compare the host-visible bytes before/after the actual
// inter-session RPC copy. Equality does NOT prove the consumer DSP sees
// coherent cache lines. The caller's scheduler owns the synchronization.
static bool jupiter_rpc_copy_diag_flag(const char * name) {
    const char * value = std::getenv(name);
    return jupiter_prefill_enabled() && value && std::atoi(value) != 0;
}

static size_t jupiter_rpc_copy_nonfinite(const std::vector<float> & data) {
    return std::count_if(data.begin(), data.end(),
                         [](float v) { return !std::isfinite(v); });
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->sock != dst_ctx->sock) {
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        const bool audit = jupiter_rpc_copy_diag_flag("LLAMA_JUPITER_RPC_AUDIT_SESSION_COPY");
        const bool force_host = jupiter_rpc_copy_diag_flag("LLAMA_JUPITER_RPC_FORCE_HOST_SESSION_COPY");
        const size_t bytes = ggml_nbytes(src);
        const auto * src_buft = static_cast<const ggml_backend_rpc_buffer_type_context *>(
            ggml_backend_buffer_get_type(src_buffer)->context);
        const auto * dst_buft = static_cast<const ggml_backend_rpc_buffer_type_context *>(
            ggml_backend_buffer_get_type(dst_buffer)->context);
        const bool eligible = (audit || force_host) && src_buft && dst_buft &&
            src_buft->device != dst_buft->device && src->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
            ggml_is_contiguous(dst) && ggml_are_same_layout(src, dst) &&
            bytes > 0 && bytes <= (16u << 20) && bytes % sizeof(float) == 0;
        std::vector<float> before;
        if (eligible) {
            before.resize(bytes / sizeof(float));
            ggml_backend_tensor_get(src, before.data(), 0, bytes);
        }

        bool copied = false;
        const bool pc_staging = eligible && force_host;
        if (pc_staging) {
            // Deliberately route the same activation through the existing
            // GET/SET protocol rather than RPC_CMD_COPY_TENSOR. Never change
            // weights or non-contiguous layouts.
            ggml_backend_tensor_set(dst, before.data(), 0, bytes);
            copied = true;
        } else {
            rpc_msg_copy_tensor_req request;
            request.src = serialize_tensor(src);
            request.dst = serialize_tensor(dst);
            rpc_msg_copy_tensor_rsp response;
            bool status = send_rpc_cmd(ctx->sock, RPC_CMD_COPY_TENSOR, &request, sizeof(request), &response, sizeof(response));
            RPC_STATUS_ASSERT(status);
            copied = response.result != 0;
        }

        if (eligible && copied) {
            std::vector<float> after(before.size());
            ggml_backend_tensor_get(dst, after.data(), 0, bytes);
            const bool equal = std::memcmp(before.data(), after.data(), bytes) == 0;
            const uint64_t h_src = fnv_hash(reinterpret_cast<const uint8_t *>(before.data()), bytes);
            const uint64_t h_dst = fnv_hash(reinterpret_cast<const uint8_t *>(after.data()), bytes);
            GGML_LOG_INFO(
                "[JUPITER_RPC_COPY_AUDIT] src_device=%u dst_device=%u src=%s dst=%s"
                " rows=%" PRId64 " width=%" PRId64 " bytes=%zu path=%s"
                " src_nonfinite=%zu dst_nonfinite=%zu src_hash=%016" PRIx64
                " dst_hash=%016" PRIx64 " host_bytes=%s\n",
                src_buft->device, dst_buft->device, src->name, dst->name,
                ggml_nrows(src), src->ne[0], bytes,
                pc_staging ? "PC_STAGING" : "PHONE_COPY",
                jupiter_rpc_copy_nonfinite(before), jupiter_rpc_copy_nonfinite(after),
                h_src, h_dst, equal ? "MATCH" : "MISMATCH");
        } else if (eligible) {
            GGML_LOG_WARN("[JUPITER_RPC_COPY_AUDIT] src=%s dst=%s status=FALLBACK_UNAUDITED\n",
                          src->name, dst->name);
        }
        return copied;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_msg_buffer_clear_req request = {ctx->remote_ptr, value};
    bool status = send_rpc_cmd(ctx->sock, RPC_CMD_BUFFER_CLEAR, &request, sizeof(request), nullptr, 0);
    RPC_STATUS_ASSERT(status);
}

static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
};

static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    rpc_msg_alloc_buffer_req request = {buft_ctx->device, size};
    rpc_msg_alloc_buffer_rsp response;
    auto sock = get_socket(buft_ctx->endpoint);
    bool status = send_rpc_cmd(sock, RPC_CMD_ALLOC_BUFFER, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    if (response.remote_ptr != 0) {
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{sock, nullptr, response.remote_ptr, buft_ctx->endpoint},
            response.remote_size);
        return buffer;
    } else {
        return nullptr;
    }
}

static size_t get_alignment(const std::shared_ptr<socket_t> & sock, uint32_t device) {
    rpc_msg_get_alignment_req request = {device};
    rpc_msg_get_alignment_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_GET_ALIGNMENT, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    return response.alignment;
}

static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<socket_t> & sock, uint32_t device) {
    rpc_msg_get_max_size_req request = {device};
    rpc_msg_get_max_size_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_GET_MAX_SIZE, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    return response.max_size;
}

static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // ops that require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= tensor->op == GGML_OP_FLASH_ATTN_EXT;
    rpc_get |= tensor->op == GGML_OP_MUL_MAT_ID;
    // All quantized weights may use a backend-specific physical layout
    // (Hexagon tiles Q4_0/Q4_1/Q4_K/Q6_K/Q8_0/IQ4_NL/MXFP4).
    // Always ask the remote backend for its exact allocation footprint.
    // The old "ne0 % 512" heuristic silently underallocated some weights.
    rpc_get |= tensor->view_src == nullptr && ggml_is_quantized(tensor->type);

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
        auto sock = get_socket(buft_ctx->endpoint);

        rpc_msg_get_alloc_size_req request = {
            /*.device =*/ buft_ctx->device,
            /*.tensor =*/ serialize_tensor(tensor),
            /*.srcs   =*/ {},
        };

        // .get_alloc_size could be a function of the tensor's srcs, so we must serialize them as well
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            request.srcs[i] = serialize_tensor(tensor->src[i]);
        }

        // TODO: cache the alloc responses to avoid extra RPC calls?
        rpc_msg_get_alloc_size_rsp response;
        bool status = send_rpc_cmd(sock, RPC_CMD_GET_ALLOC_SIZE, &request, sizeof(request), &response, sizeof(response));
        RPC_STATUS_ASSERT(status);

        // When investigating HTP tiled-weight allocations, verify that the
        // Windows client really asks the Phone for the physical size. An old
        // Jupiter executable would silently use raw ggml_nbytes() for Q4_K.
        const char * trace = std::getenv("GGML_RPC_HTP_ALLOC_TRACE");
        if (trace != nullptr && trace[0] != '\0' &&
            std::strstr(tensor->name, trace) != nullptr) {
            GGML_LOG_INFO("[JUPITER_RPC_ALLOC] side=CLIENT tensor='%s' type=%s "
                          "logical_bytes=%zu remote_alloc_bytes=%" PRIu64 " "
                          "endpoint=%s device=%u\n",
                          tensor->name, ggml_type_name(tensor->type),
                          ggml_nbytes(tensor), response.alloc_size,
                          buft_ctx->endpoint.c_str(), buft_ctx->device);
        }

        return response.alloc_size;
    }

    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    if (rpc_ctx->comm) {
        RPC_STATUS_ASSERT(rpc_ctx->comm->synchronize_remote());
        jupiter_comm_registry_remove(rpc_ctx->comm.get());
    }
    delete rpc_ctx;
    delete backend;
}

static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    if (!jupiter_prefill_enabled()) {
        GGML_UNUSED(backend);
        return;
    }

    auto * rpc_ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    if (rpc_ctx->comm) {
        const bool timing = jupiter_timeline_enabled();
        const int64_t t0 = timing ? ggml_time_us() : 0;
        const bool ok = rpc_ctx->comm->synchronize_remote();
        if (timing) {
            const int64_t t1 = ggml_time_us();
            GGML_LOG_INFO(
                "[JUPITER_REMOTE_SYNC] reason=BACKEND wait_ms=%.3f "
                "t_us=%" PRId64 " status=%s\n",
                (t1 - t0)/1000.0, t1, ok ? "OK" : "FAIL");
        }
        RPC_STATUS_ASSERT(ok);
        return;
    }
    const bool timing = jupiter_timeline_enabled();
    const int64_t t0 = timing ? ggml_time_us() : 0;
    std::lock_guard<std::mutex> lock(rpc_ctx->legacy_compute_mutex);
    auto sock = jupiter_legacy_compute_socket(rpc_ctx);
    rpc_msg_jupiter_rsp response {};
    const bool status = sock && send_rpc_cmd(
        sock, RPC_CMD_JUPITER_SYNC, nullptr, 0, &response, sizeof(response));
    if (timing) {
        const int64_t t1 = ggml_time_us();
        GGML_LOG_INFO(
            "[JUPITER_REMOTE_SYNC] reason=LEGACY_BACKEND wait_ms=%.3f "
            "t_us=%" PRId64 " status=%s\n",
            (t1 - t0)/1000.0, t1,
            status && response.ok == 1 ? "OK" : "FAIL");
    }
    RPC_STATUS_ASSERT(status && response.ok == 1);
}

static void add_tensor(ggml_tensor * tensor, std::vector<rpc_tensor> & tensors, std::unordered_set<ggml_tensor*> & visited) {
    if (tensor == nullptr) {
        return;
    }
    if (visited.find(tensor) != visited.end()) {
        return;
    }
    visited.insert(tensor);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        add_tensor(tensor->src[i], tensors, visited);
    }
    add_tensor(tensor->view_src, tensors, visited);
    tensors.push_back(serialize_tensor(tensor));
}
// 将ggml_cgraph序列化为字节流，便于在RPC中传输
static uint64_t rpc_hash_u64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static uint64_t rpc_graph_jupiter_uid(const ggml_cgraph * cgraph, uint64_t * binding = nullptr) {
    // Build a pointer-independent topology signature. The DFS index captures
    // source/view relationships, while tensor names capture the scheduler slot
    // suffix (#0/#1). Shapes/op_params distinguish the short tail graph.
    std::unordered_map<const ggml_tensor *, uint32_t> tensor_index;
    std::vector<const ggml_tensor *> ordered;

    std::function<void(const ggml_tensor *)> visit = [&](const ggml_tensor * tensor) {
        if (tensor == nullptr || tensor_index.find(tensor) != tensor_index.end()) {
            return;
        }
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            visit(tensor->src[i]);
        }
        visit(tensor->view_src);
        const uint32_t index = (uint32_t) ordered.size();
        tensor_index.emplace(tensor, index);
        ordered.push_back(tensor);
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        visit(cgraph->nodes[i]);
    }

    uint64_t uid = 0xcbf29ce484222325ULL;
    uid = jupiter_hash_bytes(uid, &cgraph->n_nodes, sizeof(cgraph->n_nodes));
    const uint32_t tensor_count = (uint32_t) ordered.size();
    uid = jupiter_hash_bytes(uid, &tensor_count, sizeof(tensor_count));
    uint64_t bound = jupiter_hash_bytes(0xcbf29ce484222325ULL, &tensor_count, sizeof(tensor_count));

    for (const ggml_tensor * tensor : ordered) {
        // GRAPH_RECOMPUTE sends no tensors: the phone uses the pointers
        // from the previous GRAPH_COMPUTE/REGISTER. Include ALL leaves,
        // views, weights, KV and intermediate tensors in binding identity.
        if (binding) {
            uint64_t generation = 0, remote = 0, data = 0;
            if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
                const auto * buf = static_cast<const ggml_backend_rpc_buffer_context *>(
                    tensor->buffer->context);
                if (buf) {
                    generation = buf->generation;
                    remote = buf->remote_ptr;
                    data = reinterpret_cast<uint64_t>(tensor->data);
                }
            }
            bound = jupiter_hash_bytes(bound, &generation, sizeof(generation));
            bound = jupiter_hash_bytes(bound, &remote, sizeof(remote));
            bound = jupiter_hash_bytes(bound, &data, sizeof(data));
        }
        uid = jupiter_hash_bytes(uid, &tensor->type, sizeof(tensor->type));
        uid = jupiter_hash_bytes(uid, &tensor->op, sizeof(tensor->op));
        uid = jupiter_hash_bytes(uid, tensor->ne, sizeof(tensor->ne));
        uid = jupiter_hash_bytes(uid, tensor->nb, sizeof(tensor->nb));
        uid = jupiter_hash_bytes(uid, tensor->op_params, sizeof(tensor->op_params));
        uid = jupiter_hash_bytes(uid, &tensor->flags, sizeof(tensor->flags));
        uid = jupiter_hash_bytes(uid, &tensor->view_offs, sizeof(tensor->view_offs));
        uid = jupiter_hash_cstr(uid, tensor->name);

        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            uint32_t src_index = UINT32_MAX;
            if (tensor->src[i] != nullptr) {
                auto it = tensor_index.find(tensor->src[i]);
                GGML_ASSERT(it != tensor_index.end());
                src_index = it->second;
            }
            uid = jupiter_hash_bytes(uid, &src_index, sizeof(src_index));
        }

        uint32_t view_index = UINT32_MAX;
        if (tensor->view_src != nullptr) {
            auto it = tensor_index.find(tensor->view_src);
            GGML_ASSERT(it != tensor_index.end());
            view_index = it->second;
        }
        uid = jupiter_hash_bytes(uid, &view_index, sizeof(view_index));
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const auto it = tensor_index.find(cgraph->nodes[i]);
        GGML_ASSERT(it != tensor_index.end());
        uid = jupiter_hash_bytes(uid, &it->second, sizeof(it->second));
    }

    if (binding) {
        *binding = bound != 0 ? bound : 1;
    }
    return uid != 0 ? uid : 0x4a55504954455231ULL;
}

static bool rpc_jupiter_force_graph_build() {
    const char * value = std::getenv("LLAMA_JUPITER_RPC_FORCE_GRAPH_BUILD");
    return value && std::atoi(value) != 0;
}

static bool rpc_jupiter_binding_matches(
        const ggml_backend_rpc_device_context * ctx, uint64_t uid, uint64_t binding) {
    const auto it = ctx->jupiter_graph_bindings.find(uid);
    return it != ctx->jupiter_graph_bindings.end() && it->second == binding;
}

static int rpc_graph_jupiter_slot(const ggml_cgraph * cgraph) {
    auto slot_from_name = [](const char * name) -> int {
        if (name == nullptr) {
            return -1;
        }
        const size_t len = std::strlen(name);
        if (len >= 2 && name[len - 2] == '#' &&
            name[len - 1] >= '0' && name[len - 1] <= '9') {
            return name[len - 1] - '0';
        }
        return -1;
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        int slot = slot_from_name(node->name);
        if (slot >= 0) {
            return slot;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (node->src[j] != nullptr) {
                slot = slot_from_name(node->src[j]->name);
                if (slot >= 0) {
                    return slot;
                }
            }
        }
    }
    return -1;
}

static uint64_t rpc_graph_effective_uid(const ggml_cgraph * cgraph) {
    if (jupiter_prefill_enabled()) {
        return rpc_graph_jupiter_uid(cgraph);
    }

    if (cgraph->uid != 0) {
        return cgraph->uid;
    }

    uint64_t uid = 0x7bf5d03899c4e5b9ULL;
    uid = rpc_hash_u64(uid, (uint64_t) cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        uid = rpc_hash_u64(uid, (uint64_t) (uintptr_t) node);
        uid = rpc_hash_u64(uid, (uint64_t) node->op);
        uid = rpc_hash_u64(uid, (uint64_t) node->type);
        uid = rpc_hash_u64(uid, (uint64_t) (uintptr_t) node->view_src);
        for (int j = 0; j < GGML_MAX_DIMS; ++j) {
            uid = rpc_hash_u64(uid, (uint64_t) node->ne[j]);
            uid = rpc_hash_u64(uid, (uint64_t) node->nb[j]);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            uid = rpc_hash_u64(uid, (uint64_t) (uintptr_t) node->src[j]);
        }
    }
    return uid != 0 ? uid : 0x7bf5d03899c4e5b9ULL;
}

static void serialize_graph(uint32_t device, uint64_t graph_uid, const ggml_cgraph * cgraph, std::vector<uint8_t> & output) {
    uint32_t n_nodes = cgraph->n_nodes;
    std::vector<rpc_tensor> tensors;
    std::unordered_set<ggml_tensor*> visited;
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], tensors, visited);
    }
    // serialization format:
    // | device (4 bytes) | graph_uid (8 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    uint32_t n_tensors = tensors.size();
    int output_size = 2*sizeof(uint32_t) + sizeof(uint64_t) + n_nodes * sizeof(uint64_t) + sizeof(uint32_t) + n_tensors * sizeof(rpc_tensor);
    output.resize(output_size, 0);
    uint8_t * dest = output.data();
    memcpy(dest, &device, sizeof(device));
    dest += sizeof(device);
    memcpy(dest, &graph_uid, sizeof(graph_uid));
    dest += sizeof(graph_uid);
    memcpy(dest, &n_nodes, sizeof(n_nodes));
    dest += sizeof(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        memcpy(dest + i * sizeof(uint64_t), &cgraph->nodes[i], sizeof(uint64_t));
    }
    dest += n_nodes * sizeof(uint64_t);
    memcpy(dest, &n_tensors, sizeof(n_tensors));
    dest += sizeof(n_tensors);
    rpc_tensor * out_tensors = (rpc_tensor *)dest;
    memcpy(out_tensors, tensors.data(), n_tensors * sizeof(rpc_tensor));
}

// Applied only to a scheduler C2P activation copy. Capture the upstream
// tensor immediately (the graph scheduler may reuse its slot), then send
// through a private network worker. This first version overlaps SOCKET
// transmission, not source GPU->Host staging, with PC computation.
static bool ggml_backend_rpc_cpy_tensor_async(
        ggml_backend_t backend_src,
        ggml_backend_t backend_dst,
        const ggml_tensor * src,
        ggml_tensor * dst) {
    auto * ctx = static_cast<ggml_backend_rpc_context *>(backend_dst->context);
    if (!ctx->comm || !backend_src || !src || !dst ||
        ggml_backend_is_rpc(backend_src) ||
        !src->buffer || !dst->buffer ||
        !ggml_backend_buffer_is_rpc(dst->buffer) ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }

    // The serialized RPC tensor pins the destination's remote address;
    // no worker closure may dereference a scheduler graph tensor.
    const auto * dst_ctx =
        static_cast<const ggml_backend_rpc_buffer_context *>(dst->buffer->context);
    if (!dst_ctx) {
        return false;
    }

    const bool timing = jupiter_timeline_enabled();
    const bool trace = jupiter_trace_enabled();
    const int64_t t0 = (timing || trace) ? ggml_time_us() : 0;
    const size_t bytes = ggml_nbytes(src);
    const rpc_tensor remote_dst = serialize_tensor(dst);
    const uint64_t offset = 0;
    std::vector<uint8_t> payload(sizeof(remote_dst) + sizeof(offset) + bytes);
    std::memcpy(payload.data(), &remote_dst, sizeof(remote_dst));
    std::memcpy(payload.data() + sizeof(remote_dst), &offset, sizeof(offset));

    const int64_t t_alloc = timing ? ggml_time_us() : 0;
    ggml_backend_synchronize(backend_src);
    const int64_t t_sync = timing ? ggml_time_us() : 0;
    ggml_backend_tensor_get(src,
        payload.data() + sizeof(remote_dst) + sizeof(offset), 0, bytes);
    const int64_t t_read = timing ? ggml_time_us() : 0;

    const uint64_t task = ctx->comm->enqueue_c2p(std::move(payload), bytes);
    const int64_t t_queued = (timing || trace) ? ggml_time_us() : 0;
    if (trace) {
        GGML_LOG_INFO("[JUPITER_COMM] action=C2P_ENQUEUE task=%" PRIu64
                      " bytes=%zu stage_ms=%.3f status=OK\n",
                      task, bytes, (t_queued - t0)/1000.0);
    }
    if (timing) {
        GGML_LOG_INFO(
            "[JUPITER_C2P_STAGE] task=%" PRIu64 " bytes=%zu src=%s dst=%s "
            "backend=%s payload_alloc_ms=%.3f gpu_sync_ms=%.3f "
            "device_read_ms=%.3f enqueue_wait_ms=%.3f stage_ms=%.3f "
            "t_us=%" PRId64 "\n",
            task, bytes, src->name, dst->name,
            ggml_backend_name(backend_src),
            (t_alloc - t0)/1000.0, (t_sync - t_alloc)/1000.0,
            (t_read - t_sync)/1000.0, (t_queued - t_read)/1000.0,
            (t_queued - t0)/1000.0, t_queued);
    }
    return true;
}

// Invoked by the scheduler immediately after graph allocation, before any
// split executes or its dynamic inputs are copied. The Phone registers the
// shape/slot-specific graph but does not touch activation or KV data.
static bool ggml_backend_rpc_graph_prebuild(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (!jupiter_graph_prebuild_enabled()) {
        return true;
    }
    auto * ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    if (ctx->comm) {
        GGML_LOG_WARN("[JUPITER_GRAPH_PREBUILD] phase=PHONE_REGISTER status=SKIP_ASYNC_C2P\n");
        return true;
    }
    auto * dev = ggml_backend_get_device(backend);
    auto * dev_ctx = static_cast<ggml_backend_rpc_device_context *>(dev->context);
    uint64_t binding = 0;
    const bool jupiter = jupiter_prefill_enabled();
    const uint64_t uid = jupiter ? rpc_graph_jupiter_uid(cgraph, &binding) :
                                   rpc_graph_effective_uid(cgraph);
    if (dev_ctx->graph_uids.find(uid) != dev_ctx->graph_uids.end() &&
            (!jupiter || (!rpc_jupiter_force_graph_build() &&
                          rpc_jupiter_binding_matches(dev_ctx, uid, binding)))) {
        return true;
    }

    std::vector<uint8_t> payload;
    serialize_graph(ctx->device, uid, cgraph, payload);
    const int64_t t0 = ggml_time_us();
    std::lock_guard<std::mutex> lock(ctx->legacy_compute_mutex);
    const auto sock = jupiter_legacy_compute_socket(ctx);
    rpc_msg_jupiter_rsp rsp {};
    const bool ok = sock && send_rpc_cmd(
        sock, RPC_CMD_GRAPH_REGISTER, payload.data(), payload.size(),
        &rsp, sizeof(rsp)) && rsp.ok == 1;
    if (!ok) {
        GGML_LOG_ERROR("[JUPITER_GRAPH_PREBUILD] phase=PHONE_REGISTER uid=%" PRIu64
                       " status=FAILED (rebuild the Phone RPC server)\n", uid);
        return false;
    }
    dev_ctx->graph_uids.insert(uid);
    if (jupiter) {
        dev_ctx->jupiter_graph_bindings[uid] = binding;
    }
    GGML_LOG_INFO("[JUPITER_GRAPH_PREBUILD] phase=PHONE_REGISTER uid=%" PRIu64
                  " slot=%d nodes=%d bytes=%zu wall_ms=%.3f status=READY\n",
                  uid, rpc_graph_jupiter_slot(cgraph), cgraph->n_nodes,
                  payload.size(), (ggml_time_us() - t0)/1000.0);
    return true;
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    ggml_backend_dev_t rpc_dev = ggml_backend_get_device(backend);
    ggml_backend_rpc_device_context * rpc_dev_ctx = (ggml_backend_rpc_device_context *)rpc_dev->context;

    GGML_ASSERT(cgraph->n_nodes > 0);

    const bool timeline = jupiter_timeline_enabled();
    const int64_t graph_prepare_begin_us = timeline ? ggml_time_us() : 0;
    int64_t control_fence_us = 0;
    if (jupiter_prefill_enabled()) {
        // SET_TENSOR traffic uses the control/data lane while graph execution uses
        // the compute lane. Fence the control lane first so every activation write
        // for this microbatch is visible before the remote graph begins.
        rpc_msg_jupiter_rsp fence_response {};
        auto control_sock = get_socket(rpc_ctx->endpoint);
        const bool fence_ok = send_rpc_cmd(control_sock, RPC_CMD_JUPITER_SYNC,
                                           nullptr, 0,
                                           &fence_response, sizeof(fence_response));
        RPC_STATUS_ASSERT(fence_ok && fence_response.ok == 1);
        if (timeline) {
            control_fence_us = ggml_time_us() - graph_prepare_begin_us;
        }
    }

    const bool jupiter = jupiter_prefill_enabled();
    uint64_t binding = 0;
    const uint64_t graph_uid = jupiter ? rpc_graph_jupiter_uid(cgraph, &binding) :
                                         rpc_graph_effective_uid(cgraph);
    bool reuse = rpc_dev_ctx->graph_uids.find(graph_uid) != rpc_dev_ctx->graph_uids.end();
    const int jupiter_slot = jupiter ? rpc_graph_jupiter_slot(cgraph) : -1;
    if (jupiter) {
        const bool forced = rpc_jupiter_force_graph_build();
        const bool matched = rpc_jupiter_binding_matches(rpc_dev_ctx, graph_uid, binding);
        if (reuse && (forced || !matched)) {
            GGML_LOG_INFO("[JUPITER_GRAPH_BINDING] device=%u uid=%" PRIu64
                          " slot=%d action=REBUILD reason=%s binding=%" PRIu64 "\n",
                          rpc_ctx->device, graph_uid, jupiter_slot,
                          forced ? "FORCED_DIAGNOSTIC" : "REMOTE_BINDING_CHANGED", binding);
            reuse = false;
        }
    }
    // Register the replacement under the SAME topology UID; do not grow the
    // phone cache for each allocator address. The legacy compute lane orders
    // graph replacement and execution, including queued C2P mode.
    const auto remember_graph = [&] {
        rpc_dev_ctx->graph_uids.insert(graph_uid);
        if (jupiter) {
            rpc_dev_ctx->jupiter_graph_bindings[graph_uid] = binding;
        }
    };

    if (rpc_ctx->comm) {
        uint64_t task = 0;
        if (reuse) {
            const rpc_msg_graph_recompute_req request {
                rpc_ctx->device, graph_uid,
            };
            task = rpc_ctx->comm->enqueue_graph_recompute(request, jupiter_slot);
        } else {
            std::vector<uint8_t> input;
            serialize_graph(rpc_ctx->device, graph_uid, cgraph, input);
            task = rpc_ctx->comm->enqueue_graph_build(std::move(input), graph_uid, jupiter_slot);
            remember_graph();
        }
        if (timeline) {
            const int64_t t1 = ggml_time_us();
            GGML_LOG_INFO(
                "[JUPITER_GRAPH_PREPARE] task=%" PRIu64 " uid=%" PRIu64
                " slot=%d reused=%d nodes=%d control_fence_ms=%.3f "
                "graph_prepare_ms=%.3f t_us=%" PRId64 "\n",
                task, graph_uid, jupiter_slot, (int) reuse, cgraph->n_nodes,
                control_fence_us/1000.0,
                (t1 - graph_prepare_begin_us - control_fence_us)/1000.0, t1);
        }
        if (jupiter_trace_enabled()) {
            GGML_LOG_INFO("[JUPITER_COMM] action=PHONE_GRAPH_QUEUED task=%" PRIu64
                          " uid=%" PRIu64 " reused=%d slot=%d status=OK\n",
                          task, graph_uid, (int) reuse, jupiter_slot);
        }
        return GGML_STATUS_SUCCESS;
    }

    if (jupiter_prefill_enabled()) {
        GGML_LOG_INFO("[JUPITER_GRAPH_SLOT] slot=%d action=%s uid=%" PRIu64 " nodes=%d\n",
                      jupiter_slot, reuse ? "REUSE" : "BUILD", graph_uid, cgraph->n_nodes);
    }
    if (reuse) {
        rpc_msg_graph_recompute_req request;
        request.device = rpc_ctx->device;
        request.graph_uid = graph_uid;
        bool status = send_rpc_compute_cmd(
            rpc_ctx, RPC_CMD_GRAPH_RECOMPUTE, &request, sizeof(request));
        GGML_LOG_INFO(
            "[RPC_GRAPH] endpoint=%s device=%u graph=%p uid=%" PRIu64
            " nodes=%d tensors=reused bytes=%zu cmd=GRAPH_RECOMPUTE\n",
            rpc_ctx->endpoint.c_str(),
            rpc_ctx->device,
            (void *) cgraph,
            graph_uid,
            cgraph->n_nodes,
            sizeof(request));
        RPC_STATUS_ASSERT(status);
    } else {
        std::vector<uint8_t> input;
        serialize_graph(rpc_ctx->device, graph_uid, cgraph, input);
        bool status = send_rpc_compute_cmd(
            rpc_ctx, RPC_CMD_GRAPH_COMPUTE, input.data(), input.size());
        uint32_t n_tensors = 0;
        const size_t n_tensors_offset = 2*sizeof(uint32_t) + sizeof(uint64_t) + (size_t) cgraph->n_nodes*sizeof(uint64_t);
        if (input.size() >= n_tensors_offset + sizeof(n_tensors)) {
            memcpy(&n_tensors, input.data() + n_tensors_offset, sizeof(n_tensors));
        }
        // 打印发送和接收的字节数，计算图
        //GGML_LOG_INFO("ggml_backend_rpc_graph_compute: sent %zu bytes\n", input.size());
        GGML_LOG_INFO(
            "[RPC_GRAPH] endpoint=%s device=%u graph=%p uid=%" PRIu64
            " nodes=%d tensors=%u bytes=%zu cmd=GRAPH_COMPUTE\n",
            rpc_ctx->endpoint.c_str(),
            rpc_ctx->device,
            (void *) cgraph,
            graph_uid,
            cgraph->n_nodes,
            n_tensors,
            input.size());
        RPC_STATUS_ASSERT(status);
        remember_graph();
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto * rpc_ctx = static_cast<ggml_backend_rpc_context *>(backend->context);
    auto * event_ctx = static_cast<ggml_backend_rpc_event_context *>(event->context);
    const uint64_t generation = event_ctx->generation.fetch_add(1) + 1;

    rpc_msg_jupiter_event_req request {
        event_ctx->event_id,
        generation,
    };

    if (rpc_ctx->comm) {
        const uint64_t task = rpc_ctx->comm->enqueue_event(request);
        if (jupiter_trace_enabled()) {
            GGML_LOG_INFO("[JUPITER_COMM] action=EVENT_QUEUED task=%" PRIu64
                          " event=%" PRIu64 " generation=%" PRIu64 "\n",
                          task, request.event_id, request.generation);
        }
        return;
    }
    const bool status = send_rpc_compute_cmd(
        rpc_ctx, RPC_CMD_JUPITER_EVENT_RECORD, &request, sizeof(request));
    RPC_STATUS_ASSERT(status);

    if (jupiter_trace_enabled()) {
        GGML_LOG_INFO("[JUPITER_RPC_EVENT] action=RECORD event=%" PRIu64 " generation=%" PRIu64 "\n",
                      request.event_id, request.generation);
    }
}

static void ggml_backend_rpc_wait_event_context(ggml_backend_rpc_event_context * event_ctx) {
    const uint64_t generation = event_ctx->generation.load();
    if (generation == 0) {
        return;
    }

    rpc_msg_jupiter_event_req request {
        event_ctx->event_id,
        generation,
    };
    rpc_msg_jupiter_rsp response {};

    if (jupiter_trace_enabled()) {
        GGML_LOG_INFO("[JUPITER_RPC_EVENT] action=WAIT_BEGIN event=%" PRIu64 " generation=%" PRIu64 "\n",
                      request.event_id, request.generation);
    }

    auto sock = get_socket(event_ctx->endpoint);
    const bool status = send_rpc_cmd(sock, RPC_CMD_JUPITER_EVENT_WAIT,
                                     &request, sizeof(request),
                                     &response, sizeof(response));
    RPC_STATUS_ASSERT(status && response.ok == 1);

    if (jupiter_trace_enabled()) {
        GGML_LOG_INFO("[JUPITER_RPC_EVENT] action=WAIT_END event=%" PRIu64 " generation=%" PRIu64 "\n",
                      request.event_id, request.generation);
    }
}

static void ggml_backend_rpc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_UNUSED(backend);
    auto * event_ctx = static_cast<ggml_backend_rpc_event_context *>(event->context);
    ggml_backend_rpc_wait_event_context(event_ctx);
}

static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ ggml_backend_rpc_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .event_record            = */ ggml_backend_rpc_event_record,
    /* .event_wait              = */ ggml_backend_rpc_event_wait,
    /* .graph_optimize          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string buft_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(buft_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto sock = get_socket(endpoint);
    if (sock == nullptr) {
        GGML_LOG_ERROR("Failed to connect to %s\n", endpoint);
        return nullptr;
    }
    size_t alignment = get_alignment(sock, device);
    size_t max_size = get_max_size(sock, device);
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint  = */ endpoint,
        /* .device    = */ device,
        /* .name      = */ buft_name,
        /* .alignment = */ alignment,
        /* .max_size  = */ max_size
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ buft_ctx
    };
    buft_map[buft_name] = buft;
    return buft;
}

ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .endpoint       = */ endpoint,
        /* .device         = */ device,
        /* .name           = */ dev_name,
    };
    if (jupiter_prefill_enabled() && !jupiter_async_c2p_enabled()) {
        ctx->legacy_compute_lane = "jupiter-legacy-compute-" +
                std::to_string(g_jupiter_legacy_compute_lane_id.fetch_add(1));
    }
    if (jupiter_async_c2p_enabled()) {
        ctx->comm = std::make_unique<jupiter_rpc_comm_worker>(ctx->endpoint);
        jupiter_comm_registry_add(ctx->endpoint, ctx->comm.get());
        GGML_LOG_INFO("[JUPITER_COMM] mode=ASYNC_C2P_NETWORK status=ENABLED "
                      "source_staging=SYNC graph_submit=WORKER max_pending=32\n");
    }
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rpc_guid(),
        /* .iface   = */ ggml_backend_rpc_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ ctx
    };
    return backend;
}

bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

static void get_device_memory(const std::shared_ptr<socket_t> & sock, uint32_t device, size_t * free, size_t * total) {
    rpc_msg_get_device_memory_req request;
    request.device = device;
    rpc_msg_get_device_memory_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_GET_DEVICE_MEMORY, &request, sizeof(request), &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    *free = response.free_mem;
    *total = response.total_mem;
}

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto sock = get_socket(endpoint);
    if (sock == nullptr) {
        *free = 0;
        *total = 0;
        return;
    }
    get_device_memory(sock, device, free, total);
}


// Explicit field copies: the public C++ plan is not a packed wire ABI.
template <typename To, typename From>
static void jupiter_phone_owned_copy_plan(To & dst, const From & src) {
    dst.version = src.version;
    dst.flags = src.flags;
    dst.run_id = src.run_id;
    dst.p2c_run_id = src.p2c_run_id;
    dst.region = src.region;
    dst.layer = src.layer;
    dst.total_tokens = src.total_tokens;
    dst.chunk_tokens = src.chunk_tokens;
    dst.schedule_count = src.schedule_count;
    for (uint32_t i = 0; i < 16; ++i) { dst.schedule[i] = src.schedule[i]; }
    dst.n_embd = src.n_embd;
    dst.position_base = src.position_base;
    dst.kv_capacity = src.kv_capacity;
    dst.n_heads = src.n_heads;
    dst.n_heads_kv = src.n_heads_kv;
    dst.head_dim = src.head_dim;
    dst.n_kv = src.n_kv;
    dst.rope_type = src.rope_type;
    dst.n_ctx_orig = src.n_ctx_orig;
    dst.kv_type = src.kv_type;
    dst.rms_norm_eps = src.rms_norm_eps;
    dst.rope_freq_base = src.rope_freq_base;
    dst.rope_freq_scale = src.rope_freq_scale;
    dst.rope_ext_factor = src.rope_ext_factor;
    dst.rope_attn_factor = src.rope_attn_factor;
    dst.rope_beta_fast = src.rope_beta_fast;
    dst.rope_beta_slow = src.rope_beta_slow;
}


// Native Phone-owned HTP graph lifecycle. These functions are deliberately
// separate from the legacy GGML RPC Graph path, and do not change llama.cpp
// placement, output norm/head, or the canonical decode KV cache.
namespace ggml_jupiter_phone_owned {

bool prepare(const char * endpoint,
             const ggml_phone_owned::region_plan & plan,
             const std::vector<uint32_t> & layer_devices,
             prepare_stats & stats) {
    stats = {};
    const char * why = nullptr;
    const size_t count = ggml_phone_owned::layer_count(plan);
    const bool valid_plan = ggml_phone_owned::validate(plan, why);
    if (!endpoint || !valid_plan ||
            !ggml_phone_owned::valid_layer_device_count(plan, layer_devices.size())) {
        GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] prepare rejected: %s"
                       " layers=%zu mapped=%zu capacity=%u\n",
                       !valid_plan ? (why ? why : "INVALID_PLAN") :
                       "DEVICE_MAP_OR_ENDPOINT",
                       count, layer_devices.size(),
                       ggml_phone_owned::k_max_phone_layers_per_region);
        return false;
    }
    rpc_msg_phone_owned_prepare_req req {};
    jupiter_phone_owned_copy_plan(req.plan, plan);
    for (size_t i = 0; i < count; ++i) {
        req.layer_devices[i] = layer_devices[i];
    }
    auto sock = get_socket(endpoint);
    if (!sock) { return false; }
    rpc_msg_phone_owned_prepare_rsp rsp {};
    const bool received = send_rpc_cmd(
        sock, RPC_CMD_PHONE_OWNED_PREPARE, &req, sizeof(req),
        &rsp, sizeof(rsp));
    if (!received || !rsp.ok) {
        GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] prepare failed: run=%" PRIu64
                       " region=%u\n", plan.run_id, plan.region);
        return false;
    }
    stats.graphs = rsp.graphs;
    stats.model_load_ms = rsp.model_load_ms;
    stats.build_ms = rsp.build_ms;
    stats.buffer_alloc_ms = rsp.buffer_alloc_ms;
    stats.precompile_ms = rsp.precompile_ms;
    stats.wall_ms = rsp.wall_ms;
    return true;
}

bool run_chunk(const char * endpoint, uint64_t run_id,
               uint32_t region, uint32_t chunk,
               const float * input, size_t input_floats,
               std::vector<float> & output, run_stats & stats) {
    output.clear();
    stats = {};
    if (!endpoint || !input || !run_id || !input_floats ||
            input_floats > ggml_phone_owned::k_max_activation_bytes / sizeof(float) ||
            input_floats > UINT32_MAX) {
        return false;
    }
    const size_t data_bytes = input_floats * sizeof(float);
    std::vector<uint8_t> req(sizeof(rpc_msg_phone_owned_run_req) + data_bytes);
    rpc_msg_phone_owned_run_req header {
        run_id, region, chunk, static_cast<uint32_t>(input_floats)
    };
    std::memcpy(req.data(), &header, sizeof(header));
    std::memcpy(req.data() + sizeof(header), input, data_bytes);
    // Keep asynchronous Phone-owned RUN traffic off llama.cpp's control
    // socket: PC may issue model/scheduler RPC commands while this worker
    // computes a previous Chunk. Sharing the socket would interleave
    // request/response frames across threads.
    const char * async_env = std::getenv("LLAMA_JUPITER_PHONE_OWNED_ASYNC");
    const bool async = async_env && std::strcmp(async_env, "1") == 0;
    std::shared_ptr<socket_t> sock;
    if (async) {
        // Keep this connection alive across all Chunks in the same worker.
        // The global lane registry stores weak references, so an uncached
        // temporary socket would otherwise reconnect on every Chunk.
        static thread_local std::shared_ptr<socket_t> worker_socket;
        static thread_local std::string worker_endpoint;
        if (worker_endpoint != endpoint) {
            worker_socket.reset();
            worker_endpoint = endpoint;
        }
        if (!worker_socket) {
            worker_socket = get_socket_lane(endpoint, "phone-owned-async");
        }
        sock = worker_socket;
    } else {
        sock = get_socket(endpoint);
    }
    if (!sock || !send_rpc_cmd(sock, RPC_CMD_PHONE_OWNED_RUN,
                               req.data(), req.size())) {
        return false;
    }
    std::vector<uint8_t> response;
    if (!recv_msg(sock, response) ||
            response.size() < sizeof(rpc_msg_phone_owned_run_rsp)) {
        return false;
    }
    rpc_msg_phone_owned_run_rsp rsp {};
    std::memcpy(&rsp, response.data(), sizeof(rsp));
    const size_t output_bytes = size_t(rsp.output_floats) * sizeof(float);
    if (!rsp.ok || rsp.output_floats != input_floats ||
            output_bytes > ggml_phone_owned::k_max_activation_bytes ||
            response.size() != sizeof(rsp) + output_bytes) {
        return false;
    }
    output.resize(rsp.output_floats);
    std::memcpy(output.data(), response.data() + sizeof(rsp), output_bytes);
    stats.layers = rsp.layers;
    stats.tokens = rsp.tokens;
    stats.upload_ms = rsp.upload_ms;
    stats.compute_ms = rsp.compute_ms;
    stats.output_copy_ms = rsp.output_copy_ms;
    stats.wall_ms = rsp.wall_ms;
    return true;
}

bool auto_start(const char * endpoint, uint64_t run_id, uint64_t p2c_run_id,
                uint32_t region, uint32_t max_in_flight) {
    if (!endpoint || !run_id || !p2c_run_id || max_in_flight == 0 ||
            max_in_flight > 4) { return false; }
    const rpc_msg_phone_owned_auto_start_req req {
        run_id, p2c_run_id, region, max_in_flight
    };
    rpc_msg_jupiter_rsp rsp {};
    auto sock = get_socket(endpoint);
    const auto command = jupiter_native_calibration_enabled()
        ? RPC_CMD_PHONE_OWNED_AUTO_START_PROFILE : RPC_CMD_PHONE_OWNED_AUTO_START;
    return sock && send_rpc_cmd(
        sock, command, &req, sizeof(req), &rsp, sizeof(rsp)) && rsp.ok == 1;
}

bool auto_push(const char * endpoint, uint64_t run_id, uint64_t p2c_run_id,
               uint32_t region, uint32_t chunk,
               const float * input, size_t input_floats) {
    if (!endpoint || !run_id || !p2c_run_id || !input || !input_floats ||
            input_floats > ggml_phone_owned::k_max_activation_bytes/sizeof(float) ||
            input_floats > UINT32_MAX) { return false; }
    const rpc_msg_phone_owned_auto_push_req header {
        run_id, p2c_run_id, region, chunk, static_cast<uint32_t>(input_floats)
    };
    std::vector<uint8_t> payload(sizeof(header) + input_floats*sizeof(float));
    std::memcpy(payload.data(), &header, sizeof(header));
    std::memcpy(payload.data() + sizeof(header), input,
                input_floats*sizeof(float));
    // Preserve a dedicated, ordered input lane independently of the PC's
    // legacy RPC tensor/Graph control traffic. PUSH waits for queue capacity,
    // not for HTP execution.
    static thread_local socket_ptr push_socket;
    static thread_local std::string push_endpoint;
    if (push_endpoint != endpoint) {
        push_socket.reset();
        push_endpoint = endpoint;
    }
    if (!push_socket) {
        push_socket = get_socket_lane(endpoint, "phone-owned-auto-input");
    }
    rpc_msg_jupiter_rsp rsp {};
    return push_socket && send_rpc_cmd(
        push_socket, RPC_CMD_PHONE_OWNED_AUTO_PUSH,
        payload.data(), payload.size(), &rsp, sizeof(rsp)) && rsp.ok == 1;
}

bool auto_p2c_wait(const char * endpoint, uint64_t run_id,
                   uint64_t p2c_run_id, uint32_t region,
                   std::vector<float> & output, run_stats & stats) {
    output.clear();
    stats = {};
    if (!endpoint || !run_id || !p2c_run_id) { return false; }
    const rpc_msg_phone_owned_auto_p2c_wait_req req {
        run_id, p2c_run_id, region
    };
    // The Phone worker autonomously publishes final hidden states. This
    // dedicated P2C RPC blocks on the completion event (no polling).
    auto sock = get_socket_lane(endpoint, "phone-owned-auto-p2c");
    if (!sock || !send_rpc_cmd(
            sock, RPC_CMD_PHONE_OWNED_AUTO_P2C_WAIT, &req, sizeof(req))) {
        return false;
    }
    std::vector<uint8_t> response;
    if (!recv_msg(sock, response) ||
            response.size() < sizeof(rpc_msg_phone_owned_run_rsp)) {
        return false;
    }
    rpc_msg_phone_owned_run_rsp rsp {};
    std::memcpy(&rsp, response.data(), sizeof(rsp));
    if (!rsp.ok || !rsp.output_floats ||
            rsp.output_floats >
                ggml_phone_owned::k_max_activation_bytes / sizeof(float)) {
        return false;
    }
    const size_t payload_bytes = sizeof(rsp) + size_t(rsp.output_floats)*sizeof(float);
    if (!jupiter_native_calibration_enabled()) {
        if (response.size() != payload_bytes) { return false; }
    } else {
        uint32_t count = 0;
        if (response.size() < payload_bytes + sizeof(count)) { return false; }
        std::memcpy(&count, response.data() + payload_bytes, sizeof(count));
        if (!count || count > ggml_phone_owned::k_native_schedule_slots ||
                response.size() != payload_bytes + sizeof(count) +
                    size_t(count)*sizeof(rpc_msg_phone_owned_chunk_profile)) {
            return false;
        }
        uint32_t prefix = 0;
        for (uint32_t i = 0; i < count; ++i) {
            rpc_msg_phone_owned_chunk_profile item {};
            std::memcpy(&item, response.data() + payload_bytes + sizeof(count) +
                        i*sizeof(item), sizeof(item));
            if (item.chunk != i || !item.tokens || item.layers != rsp.layers ||
                    !item.sessions || item.sessions > 4 ||
                    item.sessions > item.layers ||
                    !std::isfinite(item.upload_ms) || item.upload_ms < 0 ||
                    !std::isfinite(item.compute_ms) || item.compute_ms <= 0 ||
                    !std::isfinite(item.output_copy_ms) || item.output_copy_ms < 0 ||
                    !std::isfinite(item.wall_ms) || item.wall_ms <= 0 ||
                    (i + 1 == count && item.tokens != rsp.tokens)) {
                return false;
            }
            GGML_LOG_INFO("[JUPITER_NATIVE_PHONE_PROFILE] run=%" PRIu64
                          " chunk=%u prefix=%u tokens=%u layers=%u sessions=%u"
                          " upload_ms=%.6f htp_ms=%.6f copy_ms=%.6f wall_ms=%.6f\n",
                          run_id, i, prefix, item.tokens, item.layers, item.sessions,
                          item.upload_ms, item.compute_ms, item.output_copy_ms, item.wall_ms);
            prefix += item.tokens;
        }
    }
    output.resize(rsp.output_floats);
    std::memcpy(output.data(), response.data() + sizeof(rsp),
                output.size()*sizeof(float));
    stats.layers = rsp.layers;
    stats.tokens = rsp.tokens;
    stats.upload_ms = rsp.upload_ms;
    stats.compute_ms = rsp.compute_ms;
    stats.output_copy_ms = rsp.output_copy_ms;
    stats.wall_ms = rsp.wall_ms;
    return true;
}

bool reset(const char * endpoint, uint64_t run_id) {
    if (!endpoint || !run_id) { return false; }
    auto sock = get_socket(endpoint);
    if (!sock) { return false; }
    rpc_msg_phone_owned_reset_req req { run_id };
    rpc_msg_jupiter_rsp rsp {};
    return send_rpc_cmd(sock, RPC_CMD_PHONE_OWNED_RESET,
                        &req, sizeof(req), &rsp, sizeof(rsp)) && rsp.ok;
}

} // namespace ggml_jupiter_phone_owned

// RPC server-side implementation
class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir, const ggml_rpc_local_tensor_source * tensor_source = nullptr)
        : backends(std::move(all_backends)), cache_dir(cache_dir) {
        stored_graphs.resize(backends.size());
        if (tensor_source != nullptr) {
            local_tensor_source = *tensor_source;
        }
    }
    ~rpc_server();

    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool set_tensor(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_compute(const std::vector<uint8_t> & input);
    bool graph_register(const std::vector<uint8_t> & input);
    bool graph_recompute(const rpc_msg_graph_recompute_req & request);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);
    bool set_tensor_from_local_file(const rpc_msg_set_tensor_from_local_file_req & request, rpc_msg_set_tensor_from_local_file_rsp & response); //新加的
    bool jupiter_event_record(const rpc_msg_jupiter_event_req & request);
    bool jupiter_event_wait(const rpc_msg_jupiter_event_req & request, rpc_msg_jupiter_rsp & response);
    bool jupiter_sync(rpc_msg_jupiter_rsp & response);
    bool phone_owned_prepare(const rpc_msg_phone_owned_prepare_req & req, rpc_msg_phone_owned_prepare_rsp & rsp);
    bool phone_owned_run(const std::vector<uint8_t> & request, std::vector<uint8_t> & response);
    bool phone_owned_auto_start(const rpc_msg_phone_owned_auto_start_req & req, bool profile = false);
    bool phone_owned_auto_push(std::vector<uint8_t> request);
    bool phone_owned_auto_p2c_wait(const rpc_msg_phone_owned_auto_p2c_wait_req & req,
                                    std::vector<uint8_t> & response);
    void phone_owned_auto_stop(uint64_t run_id);
    bool phone_owned_reset(const rpc_msg_phone_owned_reset_req & req);
    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph;
    };
private:
    bool graph_decode(const std::vector<uint8_t> & input, bool execute);
    bool get_cached_file(uint64_t hash, std::vector<uint8_t> & data);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    ggml_tensor * create_node(uint64_t id,
                              struct ggml_context * ctx,
                              const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                              std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map);


    struct remote_tensor_meta {
        ggml_backend_buffer_t buffer = nullptr;
        uint64_t data = 0;
        void * extra = nullptr;
    };

    void restore_tensor_extra(const rpc_tensor & serialized, ggml_tensor * tensor);
    void remember_tensor_extra(const rpc_tensor & serialized, const ggml_tensor * tensor);
    void forget_buffer_tensor_extras(ggml_backend_buffer_t buffer);

    std::vector<ggml_backend_t> backends;
    const char * cache_dir;
    std::unordered_set<ggml_backend_buffer_t> buffers;

    std::mutex tensor_meta_mutex;
    std::unordered_map<uint64_t, remote_tensor_meta> tensor_meta;
    std::unordered_map<uint64_t, remote_tensor_meta> tensor_meta_by_layout;

    // store computed graphs for each backend by graph uid
    std::vector<std::unordered_map<uint64_t, stored_graph>> stored_graphs;
    //新加的
    ggml_rpc_local_tensor_source local_tensor_source {};


    // One opt-in native Phone-owned run at a time. Legacy RPC Graphs remain
    // untouched. The pilot does not bind the production decode KV cache.
    struct phone_owned_chain {
        ggml_phone_owned::region_plan plan {};
        std::vector<uint32_t> devices;
        // Stable key of resident compiled Graphs; may differ from logical
        // plan.run_id after a warm PREPARE.
        uint64_t physical_run_id = 0;
        // Measured HTP Graph/Scratch/KV allocations, excluding immutable
        // model weights that are already cached separately per Session.
        uint64_t resident_bytes = 0;
        uint32_t next_chunk = 0;
    };
    std::mutex phone_owned_mutex;
    std::vector<std::unique_ptr<ggml_phone_npu_serial::full_region_executor>> phone_owned_executors;
    std::map<std::pair<uint64_t, uint32_t>, phone_owned_chain> phone_owned_chains;
    // Completed native executions have no active RPC run ID. Keep a
    // bounded generation of independently keyed, precompiled HTP templates.
    // The Hexagon fixed cache has only session-wide invalidation, so hitting
    // the capacity/budget boundary flushes this entire generation safely.
    // Exactly one chain may be active at a time.
    std::vector<phone_owned_chain> phone_owned_standby;

    struct phone_owned_auto_state {
        uint64_t run_id = 0;
        uint64_t p2c_run_id = 0;
        uint32_t region = 0;
        uint32_t n_embd = 0;
        ggml_phone_owned::region_plan plan {};
        uint32_t layer_count = 0;
        bool profile = false;
        std::shared_ptr<ggml_phone_autonomous::prefill_queue> queue;
    };
    std::mutex phone_owned_auto_mutex;
    std::shared_ptr<phone_owned_auto_state> phone_owned_auto_active;

    std::mutex jupiter_event_mutex;
    std::condition_variable jupiter_event_cv;
    std::unordered_map<uint64_t, uint64_t> jupiter_event_completed;
};

bool rpc_server::jupiter_event_record(const rpc_msg_jupiter_event_req & request) {
    {
        std::lock_guard<std::mutex> lock(jupiter_event_mutex);
        uint64_t & completed = jupiter_event_completed[request.event_id];
        completed = std::max(completed, request.generation);
    }
    jupiter_event_cv.notify_all();
    return true;
}

bool rpc_server::jupiter_event_wait(const rpc_msg_jupiter_event_req & request, rpc_msg_jupiter_rsp & response) {
    std::unique_lock<std::mutex> lock(jupiter_event_mutex);
    jupiter_event_cv.wait(lock, [&]() {
        auto it = jupiter_event_completed.find(request.event_id);
        return it != jupiter_event_completed.end() && it->second >= request.generation;
    });
    response.ok = 1;
    return true;
}

bool rpc_server::jupiter_sync(rpc_msg_jupiter_rsp & response) {
    // This command is sent on the compute lane. Reaching it means every graph
    // and event marker queued before it on that TCP stream has completed.
    response.ok = 1;
    return true;
}

void rpc_server::restore_tensor_extra(const rpc_tensor & serialized, ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(tensor_meta_mutex);

    auto it = tensor_meta.find(serialized.id);
    if (it != tensor_meta.end() &&
        it->second.buffer == tensor->buffer &&
        it->second.data == serialized.data) {
        tensor->extra = it->second.extra;
        return;
    }

    const uint64_t layout_key = jupiter_tensor_layout_key(serialized);
    auto layout = tensor_meta_by_layout.find(layout_key);
    if (layout != tensor_meta_by_layout.end() &&
        layout->second.buffer == tensor->buffer &&
        layout->second.data == serialized.data) {
        tensor->extra = layout->second.extra;
        return;
    }

    // OpenCL views reuse the parent tensor's extra. INIT_TENSOR for a view does
    // not carry a full server-side view_src object, but the serialized parent id
    // is stable and has already been initialized.
    if (serialized.view_src != 0) {
        auto parent = tensor_meta.find(serialized.view_src);
        if (parent != tensor_meta.end() &&
            parent->second.buffer == tensor->buffer) {
            tensor->extra = parent->second.extra;
        }
    }
}

void rpc_server::remember_tensor_extra(const rpc_tensor & serialized, const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(tensor_meta_mutex);
    const remote_tensor_meta meta {
        tensor->buffer,
        serialized.data,
        tensor->extra,
    };
    tensor_meta[serialized.id] = meta;
    tensor_meta_by_layout[jupiter_tensor_layout_key(serialized)] = meta;
}

void rpc_server::forget_buffer_tensor_extras(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> lock(tensor_meta_mutex);
    for (auto it = tensor_meta.begin(); it != tensor_meta.end();) {
        if (it->second.buffer == buffer) {
            it = tensor_meta.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = tensor_meta_by_layout.begin(); it != tensor_meta_by_layout.end();) {
        if (it->second.buffer == buffer) {
            it = tensor_meta_by_layout.erase(it);
        } else {
            ++it;
        }
    }
}

void rpc_server::hello(rpc_msg_hello_rsp & response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*(1 + GGML_MAX_SRC),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("Null tensor pointer passed to server get_alloc_size function.\n");
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (request.srcs[i].id != 0) {
            tensor->src[i] = deserialize_tensor(ctx, &request.srcs[i]);
        }
    }

    LOG_DBG("[%s] device: %d, buffer: %p, data: %p\n", __func__, dev_id, (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    } else {
        buft = tensor->buffer->buft;
    }

    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    const char * trace = std::getenv("GGML_RPC_HTP_ALLOC_TRACE");
    if (trace != nullptr && trace[0] != '\0' &&
        std::strstr(tensor->name, trace) != nullptr) {
        GGML_LOG_INFO("[JUPITER_RPC_ALLOC] side=PHONE tensor='%s' type=%s "
                      "logical_bytes=%zu physical_bytes=%" PRIu64 " "
                      "device=%u\n",
                      tensor->name, ggml_type_name(tensor->type),
                      ggml_nbytes(tensor), response.alloc_size, dev_id);
    }

    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        GGML_LOG_INFO("[%s] device: %d, size: %" PRIu64 " -> remote_ptr: %" PRIx64 ", remote_size: %" PRIu64 "\n", __func__, dev_id, request.size, response.remote_ptr, response.remote_size);
        buffers.insert(buffer);
    } else {
        //LOG_DBG("[%s] device: %d, size: %" PRIu64 " -> failed\n", __func__, dev_id, request.size);
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG("[%s] device: %d, alignment: %lu\n", __func__, dev_id, alignment);
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG("[%s] device: %d, max_size: %lu\n", __func__, dev_id, max_size);
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req & request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    forget_buffer_tensor_extras(buffer);
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req & request) {
    LOG_DBG("[%s] remote_ptr: %" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        GGML_LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}
// 把收到的rpc_tensor反序列化为ggml_tensor结构体
ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    // Validate tensor type before using it
    if (tensor->type >= GGML_TYPE_COUNT) {
        GGML_LOG_ERROR("[%s] invalid tensor type received: %u\n", __func__, tensor->type);
        return nullptr;
    }

    // Fix: Prevent division by zero if blck_size is 0 (e.g., deprecated types)
    if (ggml_blck_size((enum ggml_type)tensor->type) == 0) {
        GGML_LOG_ERROR("[%s] invalid tensor type received (blck_size is 0): %u\n", __func__, tensor->type);
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, (ggml_type) tensor->type,
        tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);

    // ggml_new_tensor_4d might fail if dimensions are invalid, although less likely to crash than invalid type
    if (result == nullptr) {
        GGML_LOG_ERROR("[%s] ggml_new_tensor_4d failed for type %u\n", __func__, tensor->type);
        return nullptr;
    }

    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result->nb[i] = tensor->nb[i];
    }
    result->buffer = reinterpret_cast<ggml_backend_buffer_t>(tensor->buffer);
    if (result->buffer && buffers.find(result->buffer) == buffers.end()) {
        result->buffer = nullptr;
    }

    if (result->buffer) {
        // require that the tensor data does not go beyond the buffer end
        uint64_t tensor_size = (uint64_t) ggml_nbytes(result);
        uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(result->buffer);
        uint64_t buffer_size = (uint64_t) ggml_backend_buffer_get_size(result->buffer);
        GGML_ASSERT(tensor->data + tensor_size >= tensor->data); // check for overflow
        GGML_ASSERT(tensor->data >= buffer_start && tensor->data + tensor_size <= buffer_start + buffer_size);
    }

    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);

    restore_tensor_extra(*tensor, result);
    return result;
}


bool rpc_server::set_tensor(const std::vector<uint8_t> & input) {
    // serialization format: | rpc_tensor | offset (8 bytes) | data (size bytes) |
    if (input.size() < sizeof(rpc_tensor) + sizeof(uint64_t)) {
        return false;
    }
    const rpc_tensor * in_tensor = (const rpc_tensor *)input.data();
    uint64_t offset;
    memcpy(&offset, input.data() + sizeof(rpc_tensor), sizeof(offset));
    const size_t size = input.size() - sizeof(rpc_tensor) - sizeof(offset);

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, in_tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    //打印张量信息，包括名字
    GGML_LOG_INFO("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu, name: '%s'\n",
                   __func__, (void*)tensor->buffer, tensor->data, offset, size, in_tensor->name);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (in_tensor->data + offset < p0 || in_tensor->data + offset >= p1 || size > (p1 - in_tensor->data - offset)) {
            GGML_LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu) out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, in_tensor->data, offset, size, p0, p1);
            return false;
        }
    }

    const void * data = input.data() + sizeof(rpc_tensor) + sizeof(offset);
    if (cache_dir && size > HASH_THRESHOLD) {
        uint64_t hash = fnv_hash((const uint8_t*)data, size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data, size);
        GGML_LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
    }
    ggml_backend_tensor_set(tensor, data, offset, size);
    remember_tensor_extra(*in_tensor, tensor);
    return true;
}

bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t> & data) {
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    std::error_code ec;
    if (!fs::exists(cache_file, ec)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    ifs.read((char *)data.data(), size);
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response)
{
    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %zu, hash: %" PRIx64 "\n",
            __func__, (void*)tensor->buffer, tensor->data, request.offset, size, request.hash);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0
         || request.tensor.data + request.offset >= p1
         || size > (p1 - request.tensor.data - request.offset)) {
            GGML_LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu, hash=0x%" PRIx64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, request.tensor.data, request.offset, size, request.hash, p0, p1);
            return false;
        }
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    remember_tensor_extra(request.tensor, tensor);
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req & request) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        GGML_LOG_ERROR("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p\n", __func__, (void*)tensor->buffer, tensor->data);

    ggml_backend_buffer_t buffer = tensor->buffer;
    if (!buffer) {
        GGML_LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        return false;
    }

    // For a view, OpenCL simply aliases the parent's extra. restore_tensor_extra()
    // already performed that lookup by serialized view_src id.
    if (request.tensor.view_src != 0 && tensor->extra != nullptr) {
        remember_tensor_extra(request.tensor, tensor);
        return true;
    }

    if (buffer->iface.init_tensor) {
        const ggml_status status = buffer->iface.init_tensor(buffer, tensor);
        if (status != GGML_STATUS_SUCCESS) {
            GGML_LOG_ERROR("[%s] backend init_tensor failed for '%s' with status=%d\n",
                           __func__, request.tensor.name, (int) status);
            return false;
        }
    }

    // Persist backend-specific metadata (notably OpenCL cl_mem + offset). The
    // ggml_tensor object above is temporary, but OpenCL owns the extra object in
    // the backend buffer context, so the pointer remains valid until buffer free.
    remember_tensor_extra(request.tensor, tensor);

    if (jupiter_trace_enabled()) {
        GGML_LOG_INFO("[JUPITER_RPC_TENSOR_INIT] id=%" PRIu64 " name='%s' extra=%p view=%" PRIu64 "\n",
                      request.tensor.id, request.tensor.name, tensor->extra, request.tensor.view_src);
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG("[%s] buffer: %p, data: %p, offset: %" PRIu64 ", size: %" PRIu64 "\n", __func__, (void*)tensor->buffer, tensor->data, request.offset, request.size);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0 ||
            request.tensor.data + request.offset >= p1 ||
            request.size > (p1 - request.tensor.data - request.offset)) {
                GGML_LOG_ERROR("[%s] requested tensor region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%" PRIu64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                               __func__, request.tensor.data, request.offset, request.size, p0, p1);
                return false;
        }
    }

    response.resize(request.size, 0);
    ggml_backend_tensor_get(tensor, response.data(), request.offset, request.size);
    return true;
}

bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response) {
    struct ggml_init_params params {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * src = deserialize_tensor(ctx, &request.src);
    ggml_tensor * dst = deserialize_tensor(ctx, &request.dst);
    if (src == nullptr || dst == nullptr || src->buffer == nullptr || dst->buffer == nullptr) {
        GGML_LOG_ERROR("[%s] error deserializing tensors\n", __func__);
        return false;
    }

    uint64_t src_size   = (uint64_t) ggml_nbytes(src);
    uint64_t dst_data   = (uint64_t) dst->data;
    uint64_t dst_base   = (uint64_t) ggml_backend_buffer_get_base(dst->buffer);
    uint64_t dst_buf_sz = (uint64_t) ggml_backend_buffer_get_size(dst->buffer);

    if (dst_data + src_size > dst_base + dst_buf_sz) {
        GGML_LOG_ERROR("[%s] out-of-bounds write in rpc_server::copy_tensor:\n"
                         "    write range : [0x%" PRIx64 ", 0x%" PRIx64 "]\n"
                         "    buffer base: [0x%" PRIx64 ", 0x%" PRIx64 "]\n",
                         __func__,
                         dst_data,
                         dst_data + src_size,
                         dst_base,
                         dst_base + dst_buf_sz);
        return false;
    }

    LOG_DBG("[%s] src->buffer: %p, dst->buffer: %p\n",
            __func__, (void*) src->buffer, (void*) dst->buffer);

    if (!ggml_are_same_layout(src, dst)) {
        GGML_LOG_ERROR("[%s] cross-device tensor copy requires identical layouts\n", __func__);
        return false;
    }

    // The Hexagon HTP buffer does not implement cpy_tensor. Returning false
    // here makes the PC client read the activation over TCP and send it back
    // to the other HTP session. For nonquantized activations, stage through
    // the Phone RPC process's host memory instead; no network transfer.
    if (ggml_backend_buffer_copy_tensor(src, dst)) {
        response.result = 1;
        return true;
    }
    if (ggml_is_quantized(src->type)) {
        // Quantized weights may use backend-specific tiled formats. Keep the
        // existing generic fallback instead of silently copying raw tiles.
        response.result = 0;
        return true;
    }
    const uint64_t t0 = ggml_time_us();
    constexpr size_t staging_limit = 1U << 20;
    const size_t staging_bytes = std::min(static_cast<size_t>(src_size), staging_limit);
    try {
        std::vector<uint8_t> staging(staging_bytes);
        for (size_t offset = 0; offset < src_size; offset += staging_bytes) {
            const size_t chunk = std::min(staging_bytes, static_cast<size_t>(src_size) - offset);
            ggml_backend_tensor_get(src, staging.data(), offset, chunk);
            ggml_backend_tensor_set(dst, staging.data(), offset, chunk);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("[JUPITER_HTP_SESSION_COPY] status=FAILED bytes=%" PRIu64 " why=%s\n",
                       src_size, exc.what());
        return false;
    }
    response.result = 1;
    const char * copy_trace = std::getenv("LLAMA_JUPITER_HTP_COPY_TRACE");
    if (copy_trace && std::atoi(copy_trace) != 0) {
        ggml_backend_dev_t src_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src->buffer));
        ggml_backend_dev_t dst_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst->buffer));
        GGML_LOG_INFO("[JUPITER_HTP_SESSION_COPY] status=PASS path=PHONE_HOST_STAGING "
                      "src=%s dst=%s type=%s bytes=%" PRIu64 " wall_ms=%.3f\n",
                      src_dev ? ggml_backend_dev_name(src_dev) : "unknown",
                      dst_dev ? ggml_backend_dev_name(dst_dev) : "unknown",
                      ggml_type_name(src->type), src_size,
                      (ggml_time_us() - t0)/1000.0);
    }
    return true;
}

ggml_tensor * rpc_server::create_node(uint64_t id,
                                      struct ggml_context * ctx,
                                      const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                                      std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map) {
    if (tensor_map.find(id) != tensor_map.end()) {
        return tensor_map[id];
    }   //如果找到对应的，则返回
    // Safely find the tensor pointer
    auto it_ptr = tensor_ptrs.find(id);
    if (it_ptr == tensor_ptrs.end()) {
        return nullptr;
    }
    const rpc_tensor * tensor = it_ptr->second;

    struct ggml_tensor * result = deserialize_tensor(ctx, tensor);  //反序列化rpc_tensor为ggml_tensor
    if (result == nullptr) {
        return nullptr;
    }
    if (result->buffer == nullptr && result->data != nullptr) {
        GGML_LOG_ERROR("[%s] invalid data ptr", __func__);
        return nullptr;
    }
    tensor_map[id] = result;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        // Check if the source ID is 0 before calling create_node recursively
        if (tensor->src[i] == 0) {  //指针值
            result->src[i] = nullptr;
        } else {    //递归调用create_node创建源节点
            result->src[i] = create_node(tensor->src[i], ctx, tensor_ptrs, tensor_map);
            // If the recursive call failed for a non-zero ID, propagate the error
            if (result->src[i] == nullptr) {
                GGML_LOG_ERROR("[%s] failed to create source node %d (src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                               __func__, i, tensor->src[i], id);
                // Must return nullptr to signal failure up the call stack
                return nullptr;
            }
        }
    }

    // Handle view_src similarly
    if (tensor->view_src == 0) {
        result->view_src = nullptr;
    } else {
        result->view_src = create_node(tensor->view_src, ctx, tensor_ptrs, tensor_map);
        // If the recursive call failed for a non-zero ID, propagate the error
        if (result->view_src == nullptr) {
            GGML_LOG_ERROR("[%s] failed to create view_src node (view_src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                           __func__, tensor->view_src, id);
            // Must return nullptr to signal failure up the call stack
            return nullptr;
        }
    }
    result->view_offs = tensor->view_offs;
    return result;
}


static bool jupiter_phone_owned_persistence_enabled() {
    // Enabled by default for native Phone-owned RPC. Opt out for cold A/B
    // measurements or to reproduce the old release-on-RESET behavior.
    const char * env = std::getenv("GGML_RPC_PHONE_OWNED_PERSIST");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

static uint64_t jupiter_phone_owned_cache_setting(
        const char * name, uint64_t fallback,
        uint64_t minimum, uint64_t maximum) {
    const char * value = std::getenv(name);
    if (!value || !*value) { return fallback; }
    char * end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0' ||
            parsed < minimum || parsed > maximum) {
        GGML_LOG_WARN("[JUPITER_PHONE_OWNED] CACHE_SETTING_INVALID"
                      " name=%s value=%s fallback=%" PRIu64 "\n",
                      name, value, fallback);
        return fallback;
    }
    return static_cast<uint64_t>(parsed);
}

static size_t jupiter_phone_owned_cache_entries() {
    return static_cast<size_t>(jupiter_phone_owned_cache_setting(
        "GGML_RPC_PHONE_OWNED_CACHE_ENTRIES", 2, 1, 4));
}

static uint64_t jupiter_phone_owned_cache_budget_bytes() {
    return jupiter_phone_owned_cache_setting(
        "GGML_RPC_PHONE_OWNED_CACHE_BUDGET_MIB",
        2048, 128, 8192) * UINT64_C(1024) * 1024;
}

bool rpc_server::phone_owned_prepare(
        const rpc_msg_phone_owned_prepare_req & request,
        rpc_msg_phone_owned_prepare_rsp & response) {
    // Recover an abandoned autonomous task stream before trying to admit
    // another Plan. A failed worker or a five-minute idle lease cannot keep
    // the Phone's sole active Graph/KV run permanently occupied.
    uint64_t abandoned_run = 0;
    {
        std::lock_guard<std::mutex> lock(phone_owned_auto_mutex);
        if (phone_owned_auto_active &&
                phone_owned_auto_active->queue->abandoned()) {
            abandoned_run = phone_owned_auto_active->run_id;
        }
    }
    if (abandoned_run) {
        GGML_LOG_WARN(
            "[PHONE_AUTO] RECOVER_ABANDONED run=%" PRIu64
            " action=JOIN_RESET\n", abandoned_run);
        const rpc_msg_phone_owned_reset_req old { abandoned_run };
        if (!phone_owned_reset(old)) {
            GGML_LOG_ERROR(
                "[PHONE_AUTO] RECOVER_ABANDONED run=%" PRIu64
                " status=FAIL\n", abandoned_run);
            return false;
        }
    }
    response = {};
    ggml_phone_owned::region_plan plan {};
    jupiter_phone_owned_copy_plan(plan, request.plan);
    const char * why = "NONE";
    const size_t count = ggml_phone_owned::layer_count(plan);
    if (!ggml_phone_owned::validate(plan, why) || count == 0 ||
            count > std::size(request.layer_devices) ||
            ggml_phone_owned::chunk_count(plan) > 16 ||
            local_tensor_source.get_info == nullptr ||
            local_tensor_source.read == nullptr) {
        GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] PREPARE_REJECT reason=%s\n",
            why ? why : "LOCAL_GGUF_SOURCE_UNAVAILABLE");
        return false;
    }
    std::vector<uint32_t> mapping(request.layer_devices,
                                  request.layer_devices + count);
    for (uint32_t device : mapping) {
        if (device >= backends.size()) {
            GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] PREPARE_REJECT reason=DEVICE_OUT_OF_RANGE\n");
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(phone_owned_mutex);
    const auto key = std::make_pair(plan.run_id, plan.region);
    const auto previous = phone_owned_chains.find(key);
    if (previous != phone_owned_chains.end()) {
        response.ok = ggml_phone_owned::equal(previous->second.plan, plan) &&
                      previous->second.devices == mapping ? 1 : 0;
        response.graphs = response.ok ?
            uint32_t(count * ggml_phone_owned::chunk_count(plan)) : 0;
        return response.ok;
    }
    // Fail closed instead of dropping another run's private KV unexpectedly.
    if (!phone_owned_chains.empty()) {
        GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] PREPARE_REJECT reason=ACTIVE_RUN_RESET_REQUIRED\n");
        return false;
    }
    if (phone_owned_executors.size() < backends.size()) {
        phone_owned_executors.resize(backends.size());
    }
    const int64_t begin_us = ggml_time_us();

    // One physical HTP Graph generation may contain several different
    // prompt/chunk shapes. Every graph has a unique fixed UID, persistent
    // tensor metadata and a private KV allocation. A new logical request
    // may reuse any matching standby template, independent of the order in
    // which the templates were first encountered.
    const auto flush_standby = [&](const char * reason) {
        if (phone_owned_standby.empty()) { return; }
        uint64_t bytes = 0;
        for (const auto & entry : phone_owned_standby) {
            bytes += entry.resident_bytes;
        }
        GGML_LOG_INFO(
            "[JUPITER_PHONE_OWNED] CACHE_EVICT reason=%s"
            " entries=%zu resident_mib=%.3f action=FULL_GENERATION\n",
            reason, phone_owned_standby.size(), bytes/1048576.0);
        // Hexagon exposes a Session-wide fixed Graph cache clear. All
        // compiled opnodes may retain tensor addresses; invalidate them
        // before releasing any resident Graph/KV/scratch allocation.
        for (auto & owner : phone_owned_executors) {
            if (owner) { owner->release_owned_htp_graphs(); }
        }
        phone_owned_standby.clear();
    };

    // Calibration and formal measurement use identical Layer math but must
    // not share cached Graph/KV templates. Keep immutable weights resident.
    if (!phone_owned_standby.empty() &&
            ggml_phone_owned::is_calibration_flags(phone_owned_standby.front().plan.flags) !=
            ggml_phone_owned::is_calibration_flags(plan.flags)) {
        flush_standby("CALIBRATION_NAMESPACE_CHANGE");
    }
    size_t hit_index = phone_owned_standby.size();
    if (jupiter_phone_owned_persistence_enabled()) {
        for (size_t i = 0; i < phone_owned_standby.size(); ++i) {
            const auto & candidate = phone_owned_standby[i];
            if (ggml_phone_owned::same_execution_template(
                    candidate.plan, plan) &&
                    candidate.devices == mapping) {
                hit_index = i;
                break;
            }
        }
    }
    if (hit_index < phone_owned_standby.size()) {
        const uint64_t physical_run_id =
            phone_owned_standby[hit_index].physical_run_id;
        const uint64_t resident_bytes =
            phone_owned_standby[hit_index].resident_bytes;
        bool rearmed = true;
        uint64_t kv_cleared_bytes = 0;
        std::string miss_reason = "NONE";
        for (uint32_t offset = 0; offset < count; ++offset) {
            const uint32_t device = mapping[offset];
            if (device >= phone_owned_executors.size() ||
                    !phone_owned_executors[device]) {
                rearmed = false;
                miss_reason = "RESIDENT_EXECUTOR_MISSING";
                break;
            }
            const auto child =
                ggml_phone_owned::single_layer_plan(plan, offset);
            std::string reason;
            size_t bytes = 0;
            if (!phone_owned_executors[device]->rearm_native_prefill_graphs(
                    physical_run_id, child.region, child, reason, bytes)) {
                rearmed = false;
                miss_reason = reason;
                break;
            }
            kv_cleared_bytes += bytes;
        }
        if (rearmed) {
            phone_owned_chain chain {};
            chain.plan = plan;
            chain.devices = std::move(mapping);
            chain.physical_run_id = physical_run_id;
            chain.resident_bytes = resident_bytes;
            phone_owned_chains.emplace(key, std::move(chain));
            phone_owned_standby.erase(
                phone_owned_standby.begin() + hit_index);
            response.ok = 1;
            response.graphs = uint32_t(
                count * ggml_phone_owned::chunk_count(plan));
            response.wall_ms = (ggml_time_us() - begin_us)/1000.0;
            GGML_LOG_INFO(
                "[JUPITER_PHONE_OWNED] PREPARE_CACHE status=HIT"
                " run=%" PRIu64 " physical_run=%" PRIu64
                " layers=%zu graphs=%u kv_cleared_bytes=%" PRIu64
                " retained_other_templates=%zu wall_ms=%.3f\n",
                plan.run_id, physical_run_id, count, response.graphs,
                kv_cleared_bytes, phone_owned_standby.size(),
                response.wall_ms);
            return true;
        }
        GGML_LOG_WARN(
            "[JUPITER_PHONE_OWNED] PREPARE_CACHE status=INVALID"
            " run=%" PRIu64 " reason=%s action=REBUILD\n",
            plan.run_id, miss_reason.c_str());
        flush_standby("REARM_FAILED");
    } else if (!phone_owned_standby.empty()) {
        // PC run IDs are process-local. A newly started client can reuse
        // an old physical ID, which would collide with a standby Graph's
        // (run_id, internal_region) key. Rebuild after flushing in this
        // rare case rather than accidentally binding another template.
        bool id_collision = false;
        for (const auto & candidate : phone_owned_standby) {
            id_collision |= candidate.physical_run_id == plan.run_id;
        }
        if (id_collision) {
            flush_standby("PHYSICAL_RUN_ID_COLLISION");
        }
    }
    if (hit_index == phone_owned_standby.size() &&
            !phone_owned_standby.empty()) {
        uint64_t used_bytes = 0;
        uint64_t estimated_new_bytes = 0;
        for (const auto & candidate : phone_owned_standby) {
            used_bytes += candidate.resident_bytes;
            estimated_new_bytes = std::max(
                estimated_new_bytes,
                ggml_phone_owned::estimate_resident_bytes(
                    candidate.plan, candidate.resident_bytes, plan));
        }
        const size_t max_entries =
            jupiter_phone_owned_cache_entries();
        const uint64_t budget_bytes =
            jupiter_phone_owned_cache_budget_bytes();
        if (ggml_phone_owned::must_evict_generation(
                phone_owned_standby.size(), max_entries, used_bytes,
                estimated_new_bytes, budget_bytes)) {
            const char * reason =
                phone_owned_standby.size() >= max_entries ?
                "CAPACITY" : "PROJECTED_MEMORY_BUDGET";
            flush_standby(reason);
        }
    }
    GGML_LOG_INFO(
        "[JUPITER_PHONE_OWNED] PREPARE_CACHE status=MISS"
        " run=%" PRIu64 " total_tokens=%u chunk_tokens=%u"
        " retained_other_templates=%zu action=NEW_TEMPLATE\n",
        plan.run_id, plan.total_tokens, plan.chunk_tokens,
        phone_owned_standby.size());

    const auto rollback = [&]() {
        // A partial HTP precompile may have invalidated the Session's
        // fixed-UID cache, so abandon the whole generation on failure.
        for (auto & owner : phone_owned_executors) {
            if (owner) { owner->release_owned_htp_graphs(); }
        }
        phone_owned_standby.clear();
        response = {};
    };
    uint64_t new_template_bytes = 0;
    for (uint32_t offset = 0; offset < count; ++offset) {
        const uint32_t device = mapping[offset];
        if (!phone_owned_executors[device]) {
            phone_owned_executors[device] =
                std::make_unique<ggml_phone_npu_serial::full_region_executor>(
                    backends[device]);
        }
        auto & owner = *phone_owned_executors[device];
        auto child = ggml_phone_owned::single_layer_plan(plan, offset);
        ggml_phone_npu_serial::full_region_executor::model_load_stats load {};
        std::string reason;
        const int64_t load_begin_us = ggml_time_us();
        if (!owner.load_model_layer(
                local_tensor_source, child.layer, reason, load,
                ggml_phone_owned::is_llama_dense(child),
                (child.flags & ggml_phone_owned::k_flag_shared_rope) != 0)) {
            GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] PREPARE_REJECT"
                           " layer=%u device=%u reason=%s\n",
                           child.layer, device, reason.c_str());
            rollback();
            return false;
        }
        response.model_load_ms += (ggml_time_us() - load_begin_us) / 1000.0;

        ggml_phone_npu_serial::full_region_executor::local_htp_prepare_stats st {};
        if (!owner.prepare_owned_htp_graphs(child, reason, st, nullptr, true)) {
            GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] PREPARE_REJECT"
                           " layer=%u device=%u reason=%s\n",
                           child.layer, device, reason.c_str());
            rollback();
            return false;
        }
        // Track actual new HTP allocations (weights are model-lifetime).
        if (st.graph_storage_bytes > UINT64_MAX - new_template_bytes ||
                st.kv_bytes >
                    UINT64_MAX - new_template_bytes - st.graph_storage_bytes) {
            GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] PREPARE_REJECT"
                           " reason=RESIDENT_BYTES_OVERFLOW\n");
            rollback();
            return false;
        }
        new_template_bytes += st.graph_storage_bytes + st.kv_bytes;
        response.graphs += st.chunks;
        response.build_ms += st.cpu_build_ms;
        response.buffer_alloc_ms += st.buffer_alloc_ms;
        response.precompile_ms += st.precompile_ms;
        GGML_LOG_INFO("[JUPITER_PHONE_OWNED] PREPARE_LAYER"
                      " layer=%u device=%u graphs=%u build_ms=%.3f"
                      " buffer_ms=%.3f precompile_ms=%.3f\n",
                      child.layer, device, st.chunks, st.cpu_build_ms,
                      st.buffer_alloc_ms, st.precompile_ms);
    }
    phone_owned_chain chain {};
    chain.plan = plan;
    chain.devices = std::move(mapping);
    chain.physical_run_id = plan.run_id;
    chain.resident_bytes = new_template_bytes;
    phone_owned_chains.emplace(key, std::move(chain));
    response.ok = 1;
    response.wall_ms = (ggml_time_us() - begin_us) / 1000.0;
    GGML_LOG_INFO("[JUPITER_PHONE_OWNED] PREPARE_READY run=%" PRIu64
                  " region=%u layers=%zu graphs=%u wall_ms=%.3f\n",
                  plan.run_id, plan.region, count, response.graphs,
                  response.wall_ms);
    return true;
}

// Debug-only F32 native HTP checkpoints for cross-device Qwen3 parity.
// Disabled unless GGML_RPC_PHONE_OWNED_STAGE_DUMP_DIR is set on the Phone.
// This reads already-materialized layer output from run_native_prefill_chunk;
// it does not rebuild the Graph, change KV or introduce an RPC opcode.
static bool jupiter_phone_owned_dump_stage(
        uint32_t layer, uint32_t chunk, uint32_t width,
        const std::vector<float> & values) {
    const char * directory =
        std::getenv("GGML_RPC_PHONE_OWNED_STAGE_DUMP_DIR");
    // The Phone suffix boundary is model/placement-dependent (e.g. L20
    // for 14B Phone20), not always L32. The caller owns a validated plan.
    if (!directory || !*directory) {
        return true;
    }
    if (values.empty() || !width || values.size() % width != 0) {
        GGML_LOG_ERROR(
            "[JUPITER_PHONE_STAGE_DUMP] layer=%u chunk=%u"
            " status=FAIL reason=BAD_ACTIVATION_SHAPE\n",
            layer, chunk);
        return false;
    }
    std::error_code ec;
    fs::path folder(directory);
    fs::create_directories(folder, ec);
    fs::path file = folder / (
        "l_out-" + std::to_string(layer) +
        "-chunk" + std::to_string(chunk) + ".f32");
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    if (ec || !stream) {
        GGML_LOG_ERROR(
            "[JUPITER_PHONE_STAGE_DUMP] layer=%u chunk=%u"
            " status=FAIL reason=OPEN path=%s\n",
            layer, chunk, file.string().c_str());
        return false;
    }
    stream.write(
        reinterpret_cast<const char *>(values.data()),
        std::streamsize(values.size()*sizeof(float)));
    stream.close();
    if (!stream) {
        GGML_LOG_ERROR(
            "[JUPITER_PHONE_STAGE_DUMP] layer=%u chunk=%u"
            " status=FAIL reason=WRITE path=%s\n",
            layer, chunk, file.string().c_str());
        return false;
    }
    size_t nonfinite = 0;
    long double square_sum = 0.0;
    for (float v : values) {
        if (!std::isfinite(v)) {
            ++nonfinite;
        } else {
            square_sum += double(v)*double(v);
        }
    }
    GGML_LOG_INFO(
        "[JUPITER_PHONE_STAGE_DUMP] layer=%u chunk=%u tokens=%zu"
        " nonfinite=%zu rms=%.7f path=%s status=PASS\n",
        layer, chunk, values.size()/width, nonfinite,
        std::sqrt(double(square_sum/values.size())),
        file.string().c_str());
    return true;
}

bool rpc_server::phone_owned_run(
        const std::vector<uint8_t> & request,
        std::vector<uint8_t> & response) {
    response.clear();
    if (request.size() < sizeof(rpc_msg_phone_owned_run_req)) { return false; }
    rpc_msg_phone_owned_run_req req {};
    std::memcpy(&req, request.data(), sizeof(req));
    if (req.input_floats == 0 ||
            req.input_floats > ggml_phone_owned::k_max_activation_bytes / sizeof(float) ||
            request.size() != sizeof(req) + size_t(req.input_floats) * sizeof(float)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(phone_owned_mutex);
    const auto it = phone_owned_chains.find({req.run_id, req.region});
    if (it == phone_owned_chains.end()) { return false; }
    auto & chain = it->second;
    const auto & plan = chain.plan;
    const uint32_t count = uint32_t(ggml_phone_owned::layer_count(plan));
    if (req.chunk != chain.next_chunk ||
            req.chunk >= ggml_phone_owned::chunk_count(plan)) {
        return false;
    }
    const uint32_t tokens = ggml_phone_owned::chunk_size(plan, req.chunk);
    if (uint64_t(tokens) * plan.n_embd != req.input_floats) {
        return false;
    }
    const int64_t begin_us = ggml_time_us();
    std::vector<float> activation(req.input_floats);
    std::memcpy(activation.data(),
                request.data() + sizeof(req),
                req.input_floats * sizeof(float));
    rpc_msg_phone_owned_run_rsp rsp {};
    rsp.layers = count;
    rsp.tokens = tokens;
    for (uint32_t offset = 0; offset < count; ++offset) {
        const uint32_t device = chain.devices[offset];
        auto & owner = *phone_owned_executors[device];
        const uint32_t internal_region =
            ggml_phone_owned::internal_layer_region(plan, offset);
        ggml_phone_npu_serial::full_region_executor::local_only_profile st {};
        std::vector<float> next;
        std::string reason;
        if (!owner.run_native_prefill_chunk(
                chain.physical_run_id, internal_region, req.chunk,
                activation.data(), activation.size(), next, reason, st)) {
            GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] RUN_REJECT"
                           " layer=%u chunk=%u device=%u reason=%s\n",
                           plan.layer + offset, req.chunk, device,
                           reason.c_str());
            return false;
        }
        rsp.upload_ms += st.input_upload_ms;
        rsp.compute_ms += st.htp_compute_ms;
        rsp.output_copy_ms += st.output_copy_ms;
        if (!jupiter_phone_owned_dump_stage(
                plan.layer + offset, req.chunk, plan.n_embd, next)) {
            return false;
        }
        activation.swap(next);
    }
    rsp.ok = 1;
    rsp.output_floats = uint32_t(activation.size());
    rsp.wall_ms = (ggml_time_us() - begin_us) / 1000.0;
    response.resize(sizeof(rsp) + activation.size() * sizeof(float));
    std::memcpy(response.data(), &rsp, sizeof(rsp));
    std::memcpy(response.data() + sizeof(rsp),
                activation.data(), activation.size() * sizeof(float));
    ++chain.next_chunk;
    GGML_LOG_INFO("[JUPITER_PHONE_OWNED] RUN_DONE run=%" PRIu64
                  " region=%u chunk=%u tokens=%u layers=%u compute_ms=%.3f"
                  " wall_ms=%.3f status=PASS\n",
                  req.run_id, req.region, req.chunk, tokens, count,
                  rsp.compute_ms, rsp.wall_ms);
    return true;
}

bool rpc_server::phone_owned_auto_start(
        const rpc_msg_phone_owned_auto_start_req & req, bool profile) {
    if (!req.run_id || !req.p2c_run_id ||
            req.max_in_flight < 1 || req.max_in_flight > 4) {
        return false;
    }
    // Same lock ordering as RESET: stream registry before Graph registry.
    // The autonomous worker takes only Graph registry while executing.
    std::lock_guard<std::mutex> stream_lock(phone_owned_auto_mutex);
    if (phone_owned_auto_active) {
        GGML_LOG_ERROR("[PHONE_AUTO] START_REJECT reason=ACTIVE_STREAM\n");
        return false;
    }
    auto state = std::make_shared<phone_owned_auto_state>();
    uint32_t active_sessions = 0;
    {
        std::lock_guard<std::mutex> graph_lock(phone_owned_mutex);
        const auto it = phone_owned_chains.find({req.run_id, req.region});
        if (it == phone_owned_chains.end() ||
                it->second.plan.p2c_run_id != req.p2c_run_id) {
            GGML_LOG_ERROR("[PHONE_AUTO] START_REJECT reason=PLAN_NOT_PREPARED\n");
            return false;
        }
        const auto & plan = it->second.plan;
        if (profile != ggml_phone_owned::is_calibration_flags(plan.flags)) {
            GGML_LOG_ERROR("[PHONE_AUTO] START_REJECT reason=CALIBRATION_NAMESPACE_MISMATCH\n");
            return false;
        }
        const std::unordered_set<uint32_t> sessions(
            it->second.devices.begin(), it->second.devices.end());
        active_sessions = uint32_t(sessions.size());
        state->profile = profile;
        state->run_id = req.run_id;
        state->p2c_run_id = req.p2c_run_id;
        state->region = req.region;
        state->n_embd = plan.n_embd;
        state->plan = plan;
        state->layer_count = uint32_t(ggml_phone_owned::layer_count(plan));
    }
    const uint32_t n_chunks = ggml_phone_owned::chunk_count(state->plan);
    try {
        // Input PUSH, not a PC worker calling RUN, triggers the Phone worker.
        // Reuse exactly the proven local HTP Graph, KV FIFO and error path.
        state->queue = std::make_shared<ggml_phone_autonomous::prefill_queue>(
            n_chunks, req.max_in_flight,
            [this, profile, n_chunks, active_sessions,
             profiles = std::vector<rpc_msg_phone_owned_chunk_profile>{}]
            (uint32_t chunk, const std::vector<uint8_t> & payload,
                   std::vector<uint8_t> & result) mutable -> bool {
                bool ok = phone_owned_run(payload, result);
                if (ok && profile) {
                    rpc_msg_phone_owned_run_rsp rsp {};
                    if (chunk != profiles.size() || result.size() < sizeof(rsp)) {
                        return false;
                    }
                    std::memcpy(&rsp, result.data(), sizeof(rsp));
                    if (!rsp.ok || !rsp.layers || !rsp.tokens) { return false; }
                    profiles.push_back({chunk, rsp.tokens, rsp.layers, active_sessions,
                        rsp.upload_ms, rsp.compute_ms, rsp.output_copy_ms, rsp.wall_ms});
                    if (chunk + 1 == n_chunks) {
                        // The worker, not the PC, collects every Chunk's
                        // local services. Piggyback only on final P2C.
                        const uint32_t count = uint32_t(profiles.size());
                        const size_t offset = result.size();
                        result.resize(offset + sizeof(count) +
                                      profiles.size()*sizeof(profiles[0]));
                        std::memcpy(result.data() + offset, &count, sizeof(count));
                        std::memcpy(result.data() + offset + sizeof(count),
                                    profiles.data(), profiles.size()*sizeof(profiles[0]));
                    }
                }
                GGML_LOG_INFO(
                    "[PHONE_AUTO] EXEC_DONE chunk=%u status=%s\n",
                    chunk, ok ? "PASS" : "FAIL");
                return ok;
            });
    } catch (...) {
        GGML_LOG_ERROR("[PHONE_AUTO] START_REJECT reason=WORKER_START\n");
        return false;
    }
    phone_owned_auto_active = std::move(state);
    GGML_LOG_INFO(
        "[PHONE_AUTO] START run=%" PRIu64 " p2c_run=%" PRIu64
        " region=%u chunks=%u queue_depth=%u status=READY\n",
        req.run_id, req.p2c_run_id, req.region, n_chunks, req.max_in_flight);
    return true;
}

bool rpc_server::phone_owned_auto_push(std::vector<uint8_t> payload) {
    if (payload.size() < sizeof(rpc_msg_phone_owned_auto_push_req)) {
        return false;
    }
    rpc_msg_phone_owned_auto_push_req req {};
    std::memcpy(&req, payload.data(), sizeof(req));
    std::shared_ptr<phone_owned_auto_state> active;
    {
        std::lock_guard<std::mutex> lock(phone_owned_auto_mutex);
        active = phone_owned_auto_active;
    }
    if (!active || req.run_id != active->run_id ||
            req.p2c_run_id != active->p2c_run_id ||
            req.region != active->region || !req.input_floats ||
            req.input_floats >
                ggml_phone_owned::k_max_activation_bytes / sizeof(float) ||
            payload.size() != sizeof(req) + size_t(req.input_floats)*sizeof(float) ||
            req.chunk >= ggml_phone_owned::chunk_count(active->plan)) {
        GGML_LOG_ERROR("[PHONE_AUTO] PUSH_REJECT reason=RUN_OR_SHAPE\n");
        return false;
    }
    const uint32_t tokens =
        ggml_phone_owned::chunk_size(active->plan, req.chunk);
    if (uint64_t(req.input_floats) !=
            uint64_t(tokens)*active->n_embd) {
        GGML_LOG_ERROR("[PHONE_AUTO] PUSH_REJECT reason=TOKEN_SIZE\n");
        return false;
    }
    // The existing Phone-owned RUN accepts its own wire header; serialize a
    // private, immutable request before queueing, so the RPC receive buffer
    // can be recycled immediately after admission.
    rpc_msg_phone_owned_run_req run {
        req.run_id, req.region, req.chunk, req.input_floats
    };
    std::vector<uint8_t> task(sizeof(run) +
                              size_t(req.input_floats)*sizeof(float));
    std::memcpy(task.data(), &run, sizeof(run));
    std::memcpy(task.data() + sizeof(run),
                payload.data() + sizeof(req),
                size_t(req.input_floats)*sizeof(float));
    const bool accepted = active->queue->push(req.chunk, std::move(task));
    GGML_LOG_INFO(
        "[PHONE_AUTO] INPUT_PUSH run=%" PRIu64
        " p2c_run=%" PRIu64 " chunk=%u tokens=%u accepted=%u status=%s\n",
        req.run_id, req.p2c_run_id, req.chunk, tokens,
        active->queue->accepted(), accepted ? "QUEUED" : "REJECT");
    return accepted;
}

bool rpc_server::phone_owned_auto_p2c_wait(
        const rpc_msg_phone_owned_auto_p2c_wait_req & req,
        std::vector<uint8_t> & response) {
    std::shared_ptr<phone_owned_auto_state> active;
    {
        std::lock_guard<std::mutex> lock(phone_owned_auto_mutex);
        active = phone_owned_auto_active;
    }
    rpc_msg_phone_owned_run_rsp error_rsp {};
    if (!active || req.run_id != active->run_id ||
            req.p2c_run_id != active->p2c_run_id ||
            req.region != active->region) {
        response.resize(sizeof(error_rsp));
        std::memcpy(response.data(), &error_rsp, sizeof(error_rsp));
        return true;
    }
    std::string reason;
    if (!active->queue->wait_final(response, reason)) {
        GGML_LOG_ERROR(
            "[PHONE_AUTO] P2C_RETURN run=%" PRIu64
            " p2c_run=%" PRIu64 " status=FAIL reason=%s\n",
            req.run_id, req.p2c_run_id, reason.c_str());
        response.resize(sizeof(error_rsp));
        std::memcpy(response.data(), &error_rsp, sizeof(error_rsp));
        return true;
    }
    if (response.size() < sizeof(rpc_msg_phone_owned_run_rsp)) {
        return false;
    }
    rpc_msg_phone_owned_run_rsp rsp {};
    std::memcpy(&rsp, response.data(), sizeof(rsp));
    const uint32_t final_tokens = ggml_phone_owned::chunk_size(
        active->plan, ggml_phone_owned::chunk_count(active->plan) - 1);
    const size_t payload_bytes = sizeof(rsp) +
        size_t(rsp.output_floats)*sizeof(float);
    const uint32_t chunks = ggml_phone_owned::chunk_count(active->plan);
    const size_t trailer_bytes = active->profile ?
        sizeof(uint32_t) + size_t(chunks)*sizeof(rpc_msg_phone_owned_chunk_profile) : 0;
    if (!rsp.ok || rsp.tokens != final_tokens ||
            rsp.layers != active->layer_count ||
            rsp.output_floats != uint64_t(final_tokens)*active->n_embd ||
            response.size() != payload_bytes + trailer_bytes) {
        GGML_LOG_ERROR("[PHONE_AUTO] P2C_RETURN status=FAIL reason=OUTPUT_SHAPE\n");
        return false;
    }
    if (active->profile) {
        uint32_t count = 0;
        std::memcpy(&count, response.data() + payload_bytes, sizeof(count));
        if (count != chunks) { return false; }
    }
    GGML_LOG_INFO(
        "[PHONE_AUTO] P2C_RETURN run=%" PRIu64 " p2c_run=%" PRIu64
        " tokens=%u bytes=%zu status=PASS\n",
        req.run_id, req.p2c_run_id, rsp.tokens,
        size_t(rsp.output_floats)*sizeof(float));
    return true;
}

void rpc_server::phone_owned_auto_stop(uint64_t run_id) {
    std::shared_ptr<phone_owned_auto_state> active;
    {
        std::lock_guard<std::mutex> lock(phone_owned_auto_mutex);
        if (!phone_owned_auto_active ||
                (run_id != 0 && phone_owned_auto_active->run_id != run_id)) {
            return;
        }
        active = std::move(phone_owned_auto_active);
    }
    // Join *before* RESET can release any compiled HTP Graph or private KV.
    // Do not hold phone_owned_mutex while waiting: worker may be in RUN.
    active->queue->stop();
    GGML_LOG_INFO(
        "[PHONE_AUTO] STOP run=%" PRIu64 " accepted=%u completed=%u\n",
        active->run_id, active->queue->accepted(),
        active->queue->completed());
}

bool rpc_server::phone_owned_reset(const rpc_msg_phone_owned_reset_req & req) {
    phone_owned_auto_stop(req.run_id);
    std::lock_guard<std::mutex> lock(phone_owned_mutex);
    if (phone_owned_chains.size() != 1 ||
            phone_owned_chains.begin()->first.first != req.run_id) {
        return false;
    }
    auto & chain = phone_owned_chains.begin()->second;
    const bool complete = chain.next_chunk ==
        ggml_phone_owned::chunk_count(chain.plan);
    const bool persist = jupiter_phone_owned_persistence_enabled();

    uint64_t standby_bytes = 0;
    for (const auto & candidate : phone_owned_standby) {
        standby_bytes += candidate.resident_bytes;
    }
    const uint64_t budget_bytes =
        jupiter_phone_owned_cache_budget_bytes();
    const size_t max_entries = jupiter_phone_owned_cache_entries();
    const bool admission_ok = persist && complete &&
        chain.resident_bytes != 0 &&
        chain.resident_bytes <= budget_bytes &&
        phone_owned_standby.size() < max_entries &&
        standby_bytes <= budget_bytes - chain.resident_bytes;
    if (admission_ok) {
        // Only completed executions enter the standby pool. Every cached
        // template has private Graph metadata/KV/scratch; the next logical
        // request MUST rearm it, zeroing every layer's KV first.
        phone_owned_standby.push_back(std::move(chain));
        GGML_LOG_INFO(
            "[JUPITER_PHONE_OWNED] RESET run=%" PRIu64
            " status=PASS graph_cache=RESIDENT physical_run=%" PRIu64
            " chunks=%u entries=%zu resident_mib=%.3f"
            " budget_mib=%.0f\n",
            req.run_id, phone_owned_standby.back().physical_run_id,
            phone_owned_standby.back().next_chunk,
            phone_owned_standby.size(),
            (standby_bytes + phone_owned_standby.back().resident_bytes)/1048576.0,
            budget_bytes/1048576.0);
    } else {
        // The HTP backend exposes no safe per-UID eviction. Releasing
        // active or partially built Graphs invalidates the entire fixed
        // graph cache; release all standby Graph allocations too.
        for (auto & owner : phone_owned_executors) {
            if (owner) { owner->release_owned_htp_graphs(); }
        }
        phone_owned_standby.clear();
        const char * reason = !complete ? "INCOMPLETE_RUN" :
            !persist ? "PERSIST_DISABLED" :
            "RESIDENT_MEMORY_OR_CAPACITY";
        GGML_LOG_INFO(
            "[JUPITER_PHONE_OWNED] RESET run=%" PRIu64
            " status=PASS graph_cache=RELEASED reason=%s\n",
            req.run_id, reason);
    }
    phone_owned_chains.clear();
    return true;
}

bool rpc_server::graph_compute(const std::vector<uint8_t> & input) {
    return graph_decode(input, true);
}

bool rpc_server::graph_register(const std::vector<uint8_t> & input) {
    return graph_decode(input, false);
}

bool rpc_server::graph_decode(const std::vector<uint8_t> & input, bool execute) {
    const char * jupiter_trace_env = getenv("LLAMA_JUPITER_TRACE");
    const bool jupiter_trace = jupiter_trace_env != nullptr && atoi(jupiter_trace_env) != 0;
    const int64_t jupiter_trace_begin_us = jupiter_trace ? ggml_time_us() : 0;
    const bool phone_timeline = jupiter_timeline_enabled();
    const int64_t phone_start_us = phone_timeline ? ggml_time_us() : 0;

    // serialization format:
    // | device (4 bytes) | graph_uid (8 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    if (input.size() < 2*sizeof(uint32_t) + sizeof(uint64_t)) {
        return false;
    }
    const uint8_t * src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        return false;
    }
    uint64_t graph_uid;
    memcpy(&graph_uid, src, sizeof(graph_uid));
    src += sizeof(graph_uid);
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (input.size() < 2*sizeof(uint32_t) + sizeof(uint64_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t)) {
        return false;
    }
    const uint64_t * nodes = (const uint64_t *)src;
    src += n_nodes*sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    if (input.size() < 2*sizeof(uint32_t) + sizeof(uint64_t) + n_nodes*sizeof(uint64_t) + sizeof(uint32_t) + n_tensors*sizeof(rpc_tensor)) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *)src;
    LOG_DBG("[%s] device: %u, graph_uid: %" PRIu64 ", n_nodes: %u, n_tensors: %u\n", __func__, device, graph_uid, n_nodes, n_tensors);

    size_t buf_size = ggml_tensor_overhead()*(n_nodes + n_tensors) + ggml_graph_overhead_custom(n_nodes, false); //计算缓冲区大小
    stored_graph & graph_entry = stored_graphs[device][graph_uid];  //存储计算图以用于复用
    if (graph_entry.buffer.size() < buf_size) {
        graph_entry.buffer.resize(buf_size);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ graph_entry.buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) }; //智能指针
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        tensor_ptrs.emplace(tensors[i].id, &tensors[i]);
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    tensor_map.reserve(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        int64_t id;
        memcpy(&id, &nodes[i], sizeof(id));
        graph->nodes[i] = create_node(id, ctx, tensor_ptrs, tensor_map);

        // Check if create_node failed for a *non-zero* ID.
        // If id was 0, create_node returning nullptr is expected.
        // If id was non-zero and create_node returned nullptr, it indicates a deserialization error.
        if (graph->nodes[i] == nullptr && id != 0) {
            GGML_LOG_ERROR("[%s] failed to create graph node %d (id=%" PRId64 ")\n", __func__, i, id);
            return false;
        }
    }   //恢复原来的计算图
    if (jupiter_trace) {
        GGML_LOG_INFO(
                "[JUPITER_RPC_STAGE] event=BEGIN uid=%" PRIu64 " device=%u nodes=%u\n",
                graph_uid, device, n_nodes);
    }

    if (!execute) {
        // Registration modifies only the stored Graph metadata. It MUST NOT
        // call the backend or write KV; a later GRAPH_RECOMPUTE executes it.
        graph_entry.graph = graph;
        if (phone_timeline || jupiter_trace) {
            GGML_LOG_INFO(
                "[JUPITER_GRAPH_PREBUILD] phase=PHONE_REGISTER uid=%" PRIu64
                " nodes=%u status=READY prepare_ms=%.3f\n",
                graph_uid, n_nodes, (ggml_time_us() - phone_start_us)/1000.0);
        }
        return true;
    }

    const int64_t phone_compute_start_us = phone_timeline ? ggml_time_us() : 0;
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    if (phone_timeline) {
        const int64_t phone_done_us = ggml_time_us();
        GGML_LOG_INFO(
            "[JUPITER_PHONE_TIMELINE] uid=%" PRIu64 " reused=0 device=%u "
            "nodes=%u graph_prepare_ms=%.3f phone_compute_ms=%.3f "
            "wall_ms=%.3f phone_t_us=%" PRId64 "\n",
            graph_uid, device, n_nodes,
            (phone_compute_start_us - phone_start_us)/1000.0,
            (phone_done_us - phone_compute_start_us)/1000.0,
            (phone_done_us - phone_start_us)/1000.0, phone_done_us);
    }

    if (jupiter_trace) {
        GGML_LOG_INFO(
                "[JUPITER_RPC_STAGE] event=END uid=%" PRIu64 " device=%u nodes=%u wall_ms=%.3f\n",
                graph_uid, device, n_nodes,
                (ggml_time_us() - jupiter_trace_begin_us) / 1000.0);
    }

    graph_entry.graph = graph;
    return true;
}

bool rpc_server::graph_recompute(const rpc_msg_graph_recompute_req & request) {
    const char * jupiter_trace_env = getenv("LLAMA_JUPITER_TRACE");
    const bool jupiter_trace = jupiter_trace_env != nullptr && atoi(jupiter_trace_env) != 0;
    const int64_t jupiter_trace_begin_us = jupiter_trace ? ggml_time_us() : 0;
    const bool phone_timeline = jupiter_timeline_enabled();
    const int64_t phone_start_us = phone_timeline ? ggml_time_us() : 0;

    uint32_t device = request.device;
    if (device >= backends.size()) {
        return false;
    }
    auto it = stored_graphs[device].find(request.graph_uid);
    if (it == stored_graphs[device].end() || it->second.graph == nullptr) {
        return false;
    }
    ggml_cgraph * graph = it->second.graph;
    LOG_DBG("[%s] device: %u, graph_uid: %" PRIu64 "\n", __func__, device, request.graph_uid);

    if (jupiter_trace) {
        GGML_LOG_INFO(
                "[JUPITER_RPC_STAGE] event=BEGIN uid=%" PRIu64 " device=%u nodes=%d reused=1\n",
                request.graph_uid, device, graph->n_nodes);
    }

    const int64_t phone_compute_start_us = phone_timeline ? ggml_time_us() : 0;
    ggml_status status = ggml_backend_graph_compute(backends[device], graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    if (phone_timeline) {
        const int64_t phone_done_us = ggml_time_us();
        GGML_LOG_INFO(
            "[JUPITER_PHONE_TIMELINE] uid=%" PRIu64 " reused=1 device=%u "
            "nodes=%d graph_prepare_ms=%.3f phone_compute_ms=%.3f "
            "wall_ms=%.3f phone_t_us=%" PRId64 "\n",
            request.graph_uid, device, graph->n_nodes,
            (phone_compute_start_us - phone_start_us)/1000.0,
            (phone_done_us - phone_compute_start_us)/1000.0,
            (phone_done_us - phone_start_us)/1000.0, phone_done_us);
    }

    if (jupiter_trace) {
        GGML_LOG_INFO(
                "[JUPITER_RPC_STAGE] event=END uid=%" PRIu64 " device=%u nodes=%d reused=1 wall_ms=%.3f\n",
                request.graph_uid, device, graph->n_nodes,
                (ggml_time_us() - jupiter_trace_begin_us) / 1000.0);
    }

    return true;
}

bool rpc_server::get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    size_t free, total;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);
    ggml_backend_dev_memory(dev, &free, &total);
    response.free_mem = free;
    response.total_mem = total;
    LOG_DBG("[%s] device: %u, free_mem: %" PRIu64 ", total_mem: %" PRIu64 "\n", __func__, dev_id, response.free_mem, response.total_mem);
    return true;
}

rpc_server::~rpc_server() {
    phone_owned_auto_stop(0);
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
}

//新加的函数
static bool range_2d_fits(
        uint64_t offset,
        uint64_t copy_size,
        uint64_t n_copies,
        uint64_t stride,
        uint64_t limit) {

    // 空复制不访问任何数据
    if (n_copies == 0 || copy_size == 0) {
        return offset <= limit;
    }

    if (offset > limit) {
        return false;
    }

    // 先检查第一次复制，避免减法下溢
    if (copy_size > limit - offset) {
        return false;
    }

    if (n_copies == 1) {
        return true;
    }

    // 最后一次复制的结束位置：
    // offset + (n_copies - 1) * stride + copy_size
    //
    // 使用除法形式避免乘法和加法溢出。
    const uint64_t remaining =
        limit - offset - copy_size;

    return stride <= remaining / (n_copies - 1);
}

bool rpc_server::set_tensor_from_local_file(
        const rpc_msg_set_tensor_from_local_file_req & request,
 rpc_msg_set_tensor_from_local_file_rsp & response) {

    struct ggml_init_params params {
        /* .mem_size   = */ ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };

    response.result = 2;

    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);

    ggml_tensor * tensor =
        deserialize_tensor(ctx_ptr.get(), &request.tensor);

    if (tensor == nullptr || tensor->buffer == nullptr) {
        GGML_LOG_ERROR(
            "[%s] error deserializing tensor\n",
            __func__);
        return false;
    }

    if (local_tensor_source.read == nullptr) {
        GGML_LOG_ERROR(
            "[%s] no local tensor source registered\n",
            __func__);
        response.result = 0;
        return true;
    }

    const size_t name_len =
        strnlen(request.tensor.name, GGML_MAX_NAME);

    if (name_len == GGML_MAX_NAME) {
        GGML_LOG_ERROR(
            "[%s] tensor name is not null-terminated\n",
            __func__);
        return false;
    }

    const std::string name(
        request.tensor.name,
        name_len);

    /*
     * 空操作。
     *
     * 与 set_tensor_2d 的语义保持一致：
     * 没有复制次数或单次大小为 0 时，不访问源和目标。
     */
    if (request.n_copies == 0 ||
        request.copy_size == 0) {
        return true;
    }

    /*
     * 后面需要把 copy_size 和目标偏移传给接受 size_t 的
     * ggml_backend_tensor_set，因此先检查是否可表示。
     */
    if (request.copy_size > SIZE_MAX ||
        request.dst_offset > SIZE_MAX ||
        request.dst_stride > SIZE_MAX) {

        GGML_LOG_ERROR(
            "[%s] request values exceed size_t: "
            "name='%s'\n",
            __func__,
            name.c_str());
        return false;
    }

    const uint64_t tensor_nbytes =
        static_cast<uint64_t>(ggml_nbytes(tensor));

    // HTP Q4_K/Q6_K weights are repacked into a padded, tiled layout.
    // The raw GGUF tensor size is NOT the physical write footprint.
    // Validate against the real backend allocation before repacking, so
    // a bad RPC allocation fails as a protocol error instead of SIGSEGV.
    const bool tiled_quant = tensor->type == GGML_TYPE_Q4_0 ||
                             tensor->type == GGML_TYPE_Q4_1 ||
                             tensor->type == GGML_TYPE_Q4_K ||
                             tensor->type == GGML_TYPE_Q6_K ||
                             tensor->type == GGML_TYPE_Q8_0 ||
                             tensor->type == GGML_TYPE_IQ4_NL ||
                             tensor->type == GGML_TYPE_MXFP4;
    const bool weight_diag = std::getenv("GGML_RPC_HTP_WEIGHT_DIAG") != nullptr;
    const uintptr_t buffer_base =
        reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(tensor->buffer));
    const uintptr_t tensor_data = reinterpret_cast<uintptr_t>(tensor->data);
    const uint64_t buffer_bytes =
        static_cast<uint64_t>(ggml_backend_buffer_get_size(tensor->buffer));
    const uint64_t required_bytes = ggml_is_quantized(tensor->type) ?
        static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(
            ggml_backend_buffer_get_type(tensor->buffer), tensor)) :
        tensor_nbytes;
    if (weight_diag) {
        GGML_LOG_INFO("[JUPITER_HTP_WEIGHT] phase=VALIDATE name='%s' type=%s "
                      "ne=%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64
                      " src_bytes=%" PRIu64 " physical_bytes=%" PRIu64
                      " buffer_bytes=%" PRIu64 " buffer_base=%p data=%p "
                      "source_offset=%" PRIu64 " destination_offset=%" PRIu64 "\n",
                      name.c_str(), ggml_type_name(tensor->type),
                      tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                      tensor_nbytes, required_bytes, buffer_bytes,
                      (void *) buffer_base, (void *) tensor_data,
                      request.src_offset, request.dst_offset);
    }
    if (tensor_data < buffer_base ||
        (uint64_t) (tensor_data - buffer_base) > buffer_bytes ||
        required_bytes > buffer_bytes - (uint64_t) (tensor_data - buffer_base)) {
        GGML_LOG_ERROR("[JUPITER_HTP_WEIGHT] phase=REJECT reason=PHYSICAL_BUFFER_OOB "
                       "name='%s' type=%s required=%" PRIu64
                       " remaining=%" PRIu64 "\n",
                       name.c_str(), ggml_type_name(tensor->type),
                       required_bytes, tensor_data >= buffer_base &&
                       (uint64_t) (tensor_data - buffer_base) <= buffer_bytes ?
                       buffer_bytes - (uint64_t) (tensor_data - buffer_base) : 0);
        return false;
    }
    if (tiled_quant && (request.dst_offset != 0 ||
                        request.n_copies != 1 ||
                        request.copy_size != tensor_nbytes)) {
        // The Hexagon quantized buffer set_tensor() repacker consumes a
        // complete original GGUF tensor at offset zero.
        GGML_LOG_ERROR("[JUPITER_HTP_WEIGHT] phase=REJECT reason=PARTIAL_QUANT_REPACK "
                       "name='%s' copy=%" PRIu64 " tensor=%" PRIu64
                       " count=%" PRIu64 " dst_offset=%" PRIu64 "\n",
                       name.c_str(), request.copy_size, tensor_nbytes,
                       request.n_copies, request.dst_offset);
        return false;
    }

    /*
     * 验证最后一次目标写入不会越过局部目标张量。
     *
     * 最后写入范围：
     * dst_offset
     * + (n_copies - 1) * dst_stride
     * + copy_size
     */
    if (!range_2d_fits(
            request.dst_offset,
            request.copy_size,
            request.n_copies,
            request.dst_stride,
            tensor_nbytes)) {

        GGML_LOG_ERROR(
            "[%s] destination 2D range is out of bounds: "
            "name='%s', dst_offset=%" PRIu64
            ", copy_size=%" PRIu64
            ", n_copies=%" PRIu64
            ", dst_stride=%" PRIu64
            ", tensor_size=%" PRIu64 "\n",
            __func__,
            name.c_str(),
            request.dst_offset,
            request.copy_size,
            request.n_copies,
            request.dst_stride,
            tensor_nbytes);
        return false;
    }

    /*
     * 查询服务端本地完整源张量的信息，
     * 检查最后一次源读取是否越界。
     */
    if (local_tensor_source.get_info != nullptr) {
        ggml_rpc_local_tensor_info info {};

        if (!local_tensor_source.get_info(
                local_tensor_source.user_data,
                name.c_str(),
                &info)) {

            GGML_LOG_ERROR(
                "[%s] local tensor '%s' not found\n",
                __func__,
                name.c_str());
            return false;
        }

        if (!range_2d_fits(
                request.src_offset,
                request.copy_size,
                request.n_copies,
                request.src_stride,
                info.nbytes)) {

            GGML_LOG_ERROR(
                "[%s] source 2D range is out of bounds: "
                "name='%s', src_offset=%" PRIu64
                ", copy_size=%" PRIu64
                ", n_copies=%" PRIu64
                ", src_stride=%" PRIu64
                ", tensor_size=%" PRIu64 "\n",
                __func__,
                name.c_str(),
                request.src_offset,
                request.copy_size,
                request.n_copies,
                request.src_stride,
                info.nbytes);
            return false;
        }
    }

    /*
     * 每次只申请一行/一个 chunk 的临时空间。
     *
     * 不需要申请 copy_size * n_copies，
     * 因为源张量中这些区域可能并不连续。
     */
    std::vector<uint8_t> staging;

    if (weight_diag) {
        GGML_LOG_INFO("[JUPITER_HTP_WEIGHT] phase=STAGING_BEGIN name='%s' "
                      "bytes=%" PRIu64 "\n", name.c_str(), request.copy_size);
    }
    try {
        staging.resize(
            static_cast<size_t>(request.copy_size));
    } catch (const std::bad_alloc &) {
        GGML_LOG_ERROR(
            "[%s] failed to allocate %" PRIu64
            " staging bytes\n",
            __func__,
            request.copy_size);
        return false;
    }

    for (uint64_t i = 0;
         i < request.n_copies;
         ++i) {

        /*
         * 这些乘加已经由前面的 range_2d_fits()
         * 验证不会越界或溢出。
         */
        const uint64_t src_i =
            request.src_offset +
            i * request.src_stride;

        const uint64_t dst_i =
            request.dst_offset +
            i * request.dst_stride;

        if (dst_i > SIZE_MAX) {
            GGML_LOG_ERROR(
                "[%s] destination offset exceeds size_t: "
                "name='%s', copy=%" PRIu64
                ", dst=%" PRIu64 "\n",
                __func__,
                name.c_str(),
                i,
                dst_i);
            return false;
        }

        /*
         * 从服务端本地完整源张量的第 src_i 字节读取。
         *
         * read() 中应当根据 name 找到完整源张量，
         * 再从它的相对偏移 src_i 开始读取。
         */
        if (weight_diag) {
            GGML_LOG_INFO("[JUPITER_HTP_WEIGHT] phase=READ_BEGIN name='%s' "
                          "offset=%" PRIu64 " bytes=%zu\n",
                          name.c_str(), src_i, staging.size());
        }
        if (!local_tensor_source.read(
                local_tensor_source.user_data,
                name.c_str(),
                src_i,
                staging.data(),
                staging.size())) {

            GGML_LOG_ERROR(
                "[%s] failed to read local tensor: "
                "name='%s', copy=%" PRIu64
                ", src=%" PRIu64
                ", size=%" PRIu64 "\n",
                __func__,
                name.c_str(),
                i,
                src_i,
                request.copy_size);
            return false;
        }

        /*
         * tensor->data 已经是远端目标张量基址。
         * dst_i 是相对于该基址的目标偏移。
         */
        if (weight_diag) {
            GGML_LOG_INFO("[JUPITER_HTP_WEIGHT] phase=READ_DONE name='%s' "
                          "bytes=%zu\n", name.c_str(), staging.size());
            GGML_LOG_INFO("[JUPITER_HTP_WEIGHT] phase=SET_BEGIN name='%s' "
                          "type=%s\n", name.c_str(), ggml_type_name(tensor->type));
        }
        ggml_backend_tensor_set(
            tensor,
            staging.data(),
            static_cast<size_t>(dst_i),
            staging.size());
        if (weight_diag) {
            GGML_LOG_INFO("[JUPITER_HTP_WEIGHT] phase=SET_DONE name='%s' "
                          "type=%s\n", name.c_str(), ggml_type_name(tensor->type));
        }
    }

    remember_tensor_extra(request.tensor, tensor);

    GGML_LOG_DEBUG(
        "[%s] loaded local tensor: "
        "name='%s', src_offset=%" PRIu64
        ", dst_offset=%" PRIu64
        ", copy_size=%" PRIu64
        ", n_copies=%" PRIu64
        ", src_stride=%" PRIu64
        ", dst_stride=%" PRIu64 "\n",
        __func__,
        name.c_str(),
        request.src_offset,
        request.dst_offset,
        request.copy_size,
        request.n_copies,
        request.src_stride,
        request.dst_stride);
    
    response.result = 1;
    
    return true;
}/*
static void rpc_serve_client(const std::vector<ggml_backend_t> & backends, const char * cache_dir,
                             socket_ptr sock) {
    rpc_server server(backends, cache_dir);
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    if (cmd != RPC_CMD_HELLO) {
        GGML_LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }

    // Read input_size and validate protocol version
    uint64_t hello_input_size;
    if (!sock->recv_data(&hello_input_size, sizeof(hello_input_size))) {
        return;
    }

    if (hello_input_size != sizeof(rpc_msg_hello_req)) {
        GGML_LOG_ERROR("HELLO request size mismatch (%zu vs %zu) — client needs upgrade to protocol v%d.x\n",
                       (size_t)hello_input_size, sizeof(rpc_msg_hello_req), RPC_PROTO_MAJOR_VERSION);
        return;
    }

    rpc_msg_hello_req req = {};
    if (!sock->recv_data(&req, sizeof(req))) {
        return;
    }

    rpc_msg_hello_rsp rsp = {};
    server.hello(rsp);
    // Advertise server transport capabilities based on client's caps
    sock->get_caps(rsp.conn_caps);
    if (!send_msg(sock, &rsp, sizeof(rsp))) {
        return;
    }

    // Activate transport upgrade using client's caps
    sock->update_caps(req.conn_caps);
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            GGML_LOG_ERROR("Unknown command: %d\n", cmd);
            break;
        }
        switch (cmd) {
            case RPC_CMD_HELLO: {
                // HELLO command is handled above
                return;
            }
            case RPC_CMD_DEVICE_COUNT: {
                if (!recv_msg(sock, nullptr, 0)) {
                    return;
                }
                rpc_msg_device_count_rsp response;
                response.device_count = backends.size();
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_ALLOC_BUFFER: {
                rpc_msg_alloc_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_alloc_buffer_rsp response;
                if (!server.alloc_buffer(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALLOC_SIZE: {
                rpc_msg_get_alloc_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alloc_size_rsp response;
                if (!server.get_alloc_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALIGNMENT: {
                rpc_msg_get_alignment_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alignment_rsp response;
                if (!server.get_alignment(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_MAX_SIZE: {
                rpc_msg_get_max_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_max_size_rsp response;
                if (!server.get_max_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_GET_BASE: {
                rpc_msg_buffer_get_base_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_buffer_get_base_rsp response;
                if (!server.buffer_get_base(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_FREE_BUFFER: {
                rpc_msg_free_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.free_buffer(request)) {
                    return;
                }
                if (!send_msg(sock, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_CLEAR: {
                rpc_msg_buffer_clear_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.buffer_clear(request)) {
                    return;
                }
                if (!send_msg(sock, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.set_tensor(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR_HASH: {
                rpc_msg_set_tensor_hash_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_set_tensor_hash_rsp response;
                if (!server.set_tensor_hash(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_INIT_TENSOR: {
                rpc_msg_init_tensor_req request;
                if (!recv_msg(sock, &request,sizeof(request))) {
                    return;
                }
                if (!server.init_tensor(request)) {
                    return;
                }
                if (!send_msg(sock, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR: {
                rpc_msg_get_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                std::vector<uint8_t> response;
                if (!server.get_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, response.data(), response.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_COPY_TENSOR: {
                rpc_msg_copy_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_copy_tensor_rsp response;
                if (!server.copy_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_COMPUTE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.graph_compute(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_RECOMPUTE: {
                rpc_msg_graph_recompute_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.graph_recompute(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_DEVICE_MEMORY: {
                rpc_msg_get_device_memory_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_device_memory_rsp response;
                if (!server.get_device_memory(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_JUPITER_EVENT_RECORD: {
                rpc_msg_jupiter_event_req request {};
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.jupiter_event_record(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_JUPITER_EVENT_WAIT: {
                rpc_msg_jupiter_event_req request {};
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_jupiter_rsp response {};
                if (!server.jupiter_event_wait(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_JUPITER_SYNC: {
                if (!recv_msg(sock, nullptr, 0)) {
                    return;
                }
                rpc_msg_jupiter_rsp response {};
                if (!server.jupiter_sync(response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            default: {
                GGML_LOG_ERROR("Unknown command: %d\n", cmd);
                return;
            }
        }
    }
}
*/

//重构
static void rpc_serve_client(rpc_server & server,
                             const std::vector<ggml_backend_t> & backends,
                             socket_ptr sock) {
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    if (cmd != RPC_CMD_HELLO) {
        GGML_LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }

    // Read input_size and validate protocol version
    uint64_t hello_input_size;
    if (!sock->recv_data(&hello_input_size, sizeof(hello_input_size))) {
        return;
    }

    if (hello_input_size != sizeof(rpc_msg_hello_req)) {
        GGML_LOG_ERROR("HELLO request size mismatch (%zu vs %zu) — client needs upgrade to protocol v%d.x\n",
                       (size_t)hello_input_size, sizeof(rpc_msg_hello_req), RPC_PROTO_MAJOR_VERSION);
        return;
    }

    rpc_msg_hello_req req = {};
    if (!sock->recv_data(&req, sizeof(req))) {
        return;
    }

    rpc_msg_hello_rsp rsp = {};
    server.hello(rsp);
    // Advertise server transport capabilities based on client's caps
    sock->get_caps(rsp.conn_caps);
    if (!send_msg(sock, &rsp, sizeof(rsp))) {
        return;
    }

    // Activate transport upgrade using client's caps
    sock->update_caps(req.conn_caps);
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            GGML_LOG_ERROR("Unknown command: %d\n", cmd);
            break;
        }
        switch (cmd) {
            case RPC_CMD_HELLO: {
                // HELLO command is handled above
                return;
            }
            case RPC_CMD_DEVICE_COUNT: {
                if (!recv_msg(sock, nullptr, 0)) {
                    return;
                }
                rpc_msg_device_count_rsp response;
                response.device_count = backends.size();
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_ALLOC_BUFFER: {
                rpc_msg_alloc_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_alloc_buffer_rsp response;
                if (!server.alloc_buffer(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALLOC_SIZE: {
                rpc_msg_get_alloc_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alloc_size_rsp response;
                if (!server.get_alloc_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALIGNMENT: {
                rpc_msg_get_alignment_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alignment_rsp response;
                if (!server.get_alignment(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_MAX_SIZE: {
                rpc_msg_get_max_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_max_size_rsp response;
                if (!server.get_max_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_GET_BASE: {
                rpc_msg_buffer_get_base_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_buffer_get_base_rsp response;
                if (!server.buffer_get_base(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_FREE_BUFFER: {
                rpc_msg_free_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.free_buffer(request)) {
                    return;
                }
                if (!send_msg(sock, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_CLEAR: {
                rpc_msg_buffer_clear_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.buffer_clear(request)) {
                    return;
                }
                if (!send_msg(sock, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.set_tensor(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR_HASH: {
                rpc_msg_set_tensor_hash_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_set_tensor_hash_rsp response;
                if (!server.set_tensor_hash(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_INIT_TENSOR: {
                rpc_msg_init_tensor_req request;
                if (!recv_msg(sock, &request,sizeof(request))) {
                    return;
                }
                if (!server.init_tensor(request)) {
                    return;
                }
                if (!send_msg(sock, nullptr, 0)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR: {
                rpc_msg_get_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                std::vector<uint8_t> response;
                if (!server.get_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, response.data(), response.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_COPY_TENSOR: {
                rpc_msg_copy_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_copy_tensor_rsp response;
                if (!server.copy_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_COMPUTE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.graph_compute(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_PHONE_OWNED_PREPARE: {
                rpc_msg_phone_owned_prepare_req req {};
                if (!recv_msg(sock, &req, sizeof(req))) { return; }
                rpc_msg_phone_owned_prepare_rsp rsp {};
                server.phone_owned_prepare(req, rsp);
                if (!send_msg(sock, &rsp, sizeof(rsp))) { return; }
                break;
            }
            case RPC_CMD_PHONE_OWNED_RUN: {
                std::vector<uint8_t> req, rsp;
                if (!recv_msg(sock, req)) { return; }
                if (!server.phone_owned_run(req, rsp)) { return; }
                if (!send_msg(sock, rsp.data(), rsp.size())) { return; }
                break;
            }
            case RPC_CMD_PHONE_OWNED_AUTO_START:
            case RPC_CMD_PHONE_OWNED_AUTO_START_PROFILE: {
                rpc_msg_phone_owned_auto_start_req req {};
                if (!recv_msg(sock, &req, sizeof(req))) { return; }
                rpc_msg_jupiter_rsp rsp {};
                rsp.ok = server.phone_owned_auto_start(req,
                    cmd == RPC_CMD_PHONE_OWNED_AUTO_START_PROFILE) ? 1 : 0;
                if (!send_msg(sock, &rsp, sizeof(rsp))) { return; }
                break;
            }
            case RPC_CMD_PHONE_OWNED_AUTO_PUSH: {
                std::vector<uint8_t> request;
                if (!recv_msg(sock, request)) { return; }
                rpc_msg_jupiter_rsp rsp {};
                rsp.ok = server.phone_owned_auto_push(std::move(request)) ? 1 : 0;
                if (!send_msg(sock, &rsp, sizeof(rsp))) { return; }
                break;
            }
            case RPC_CMD_PHONE_OWNED_AUTO_P2C_WAIT: {
                rpc_msg_phone_owned_auto_p2c_wait_req req {};
                if (!recv_msg(sock, &req, sizeof(req))) { return; }
                std::vector<uint8_t> rsp;
                if (!server.phone_owned_auto_p2c_wait(req, rsp) ||
                        !send_msg(sock, rsp.data(), rsp.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_PHONE_OWNED_RESET: {
                rpc_msg_phone_owned_reset_req req {};
                if (!recv_msg(sock, &req, sizeof(req))) { return; }
                rpc_msg_jupiter_rsp rsp {};
                rsp.ok = server.phone_owned_reset(req) ? 1 : 0;
                if (!send_msg(sock, &rsp, sizeof(rsp))) { return; }
                break;
            }
            case RPC_CMD_GRAPH_REGISTER: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                rpc_msg_jupiter_rsp response {};
                response.ok = server.graph_register(input) ? 1 : 0;
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                if (!response.ok) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_RECOMPUTE: {
                rpc_msg_graph_recompute_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.graph_recompute(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_DEVICE_MEMORY: {
                rpc_msg_get_device_memory_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_device_memory_rsp response;
                if (!server.get_device_memory(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR_FROM_LOCAL_FILE: {
                rpc_msg_set_tensor_from_local_file_req request {};

                if (!recv_msg(
                        sock,
                        &request,
                        sizeof(request))) {
                    return;
                }

                rpc_msg_set_tensor_from_local_file_rsp response {};

                if (!server.set_tensor_from_local_file(
                        request,
                        response)) {
                    return;
                }

                if (!send_msg(
                        sock,
                        &response,
                        sizeof(response))) {
                    return;
                }

                break;
            }
            case RPC_CMD_JUPITER_EVENT_RECORD: {
                rpc_msg_jupiter_event_req request {};
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.jupiter_event_record(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_JUPITER_EVENT_WAIT: {
                rpc_msg_jupiter_event_req request {};
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_jupiter_rsp response {};
                if (!server.jupiter_event_wait(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_JUPITER_SYNC: {
                if (!recv_msg(sock, nullptr, 0)) {
                    return;
                }
                rpc_msg_jupiter_rsp response {};
                if (!server.jupiter_sync(response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            default: {
                GGML_LOG_ERROR("Unknown command: %d\n", cmd);
                return;
            }
        }
    }
}
/*void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    if (n_devices == 0 || devices == nullptr) {
        fprintf(stderr, "Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    std::vector<ggml_backend_t> backends;
    printf("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    printf("  endpoint       : %s\n", endpoint);
    printf("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    printf("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
               total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }

#ifdef GGML_RPC_RDMA
    printf("  transport      : TCP (RDMA auto-negotiate enabled)\n");
#else
    printf("  transport      : TCP\n");
#endif // GGML_RPC_RDMA
    if (!rpc_transport_init()) {
        fprintf(stderr, "Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port);
    if (server_socket == nullptr) {
        fprintf(stderr, "Failed to create server socket\n");
        return;
    }
    while (true) {
        auto client_socket = server_socket->accept();
        if (client_socket == nullptr) {
            fprintf(stderr, "Failed to accept client connection\n");
            return;
        }
        printf("Accepted client connection\n");
        fflush(stdout);
        rpc_serve_client(backends, cache_dir, client_socket);
        printf("Client connection closed\n");
        fflush(stdout);
    }
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}
    */
// Internal extended server entry used for TP-specific experiments.
void ggml_backend_rpc_start_server_ex(const char * endpoint, const char * cache_dir,
                                      size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices,
                                      const ggml_rpc_local_tensor_source * tensor_source,
                                      const char * model_path, int tp_rank, int tp_world_size) {
    if (n_devices == 0 || devices == nullptr) {
        fprintf(stderr, "Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    if (model_path != nullptr && model_path[0] != '\0') {
    if (tp_world_size <= 0 || tp_rank < 0 || tp_rank >= tp_world_size) {
        fprintf(stderr, "Invalid TP arguments: rank=%d, world_size=%d\n", tp_rank, tp_world_size);
        return;
        }
    }
    std::vector<ggml_backend_t> backends;
    printf("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    printf("  model          : %s\n", model_path && model_path[0] ? model_path : "n/a");
    printf("  tp rank        : %d\n", tp_rank);
    printf("  tp world size  : %d\n", tp_world_size);
    printf("  endpoint       : %s\n", endpoint);
    printf("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    printf("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);  //读取设备总内存和可用内存
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
               total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            fprintf(stderr, "Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads); //只要有这个函数，才调用它
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }

#ifdef GGML_RPC_RDMA
    printf("  transport      : TCP (RDMA auto-negotiate enabled)\n");
#else
    printf("  transport      : TCP\n");
#endif // GGML_RPC_RDMA
    if (!rpc_transport_init()) {
        fprintf(stderr, "Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port); //这个是监听用的socket
    if (server_socket == nullptr) {
        fprintf(stderr, "Failed to create server socket\n");
        return;
    }
    rpc_server shared_server(backends, cache_dir, tensor_source);

    while (true) {
        auto client_socket = server_socket->accept();   //这个是接收客户端连接的socket
        if (client_socket == nullptr) {
            fprintf(stderr, "Failed to accept client connection\n");
            return;
        }
        printf("Accepted client connection\n");
        fflush(stdout);

        // Jupiter uses a control/data lane and a compute lane. They must share
        // the same buffer and graph registry, so one rpc_server instance is
        // shared across connection threads.
        std::thread([&shared_server, &backends, client_socket]() {
            rpc_serve_client(shared_server, backends, client_socket);
            printf("Client connection closed\n");
            fflush(stdout);
        }).detach();
    }
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    ggml_backend_rpc_start_server_ex(endpoint, cache_dir, n_threads, n_devices, devices,
                                     nullptr, nullptr, 0, 1);
}
static const char * ggml_backend_rpc_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_rpc_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_rpc_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    ggml_backend_rpc_get_device_memory(ctx->endpoint.c_str(), ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_rpc_device_get_type(ggml_backend_dev_t dev) {
    // TODO: obtain value from the server
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static ggml_backend_event_t ggml_backend_rpc_event_new(ggml_backend_dev_t dev) {
    if (!jupiter_prefill_enabled()) {
        return nullptr;
    }

    auto * dev_ctx = static_cast<ggml_backend_rpc_device_context *>(dev->context);
    auto * event = new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ new ggml_backend_rpc_event_context {
            dev_ctx->endpoint,
            g_jupiter_event_id.fetch_add(1),
        },
    };
    return event;
}

static void ggml_backend_rpc_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (event == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_rpc_event_context *>(event->context);
    delete event;
}

static void ggml_backend_rpc_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    if (event == nullptr) {
        return;
    }
    auto * event_ctx = static_cast<ggml_backend_rpc_event_context *>(event->context);
    ggml_backend_rpc_wait_event_context(event_ctx);
}

static void ggml_backend_rpc_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rpc_device_get_name(dev);
    props->description = ggml_backend_rpc_device_get_description(dev);
    props->type        = ggml_backend_rpc_device_get_type(dev);
    ggml_backend_rpc_device_get_memory(dev, &props->memory_free, &props->memory_total);
    const bool jupiter_async = jupiter_prefill_enabled();
    props->caps = {
        /* .async                 = */ jupiter_async,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ jupiter_async,
    };
}

static ggml_backend_t ggml_backend_rpc_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_init(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rpc_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(dev);
}

static bool ggml_backend_rpc_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    //TODO: call the remote backend and cache the results
    return true;
}

static bool ggml_backend_rpc_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_device_context * dev_ctx = (ggml_backend_rpc_device_context *)dev->context;
    return buft_ctx->endpoint == dev_ctx->endpoint && buft_ctx->device == dev_ctx->device;
}

static const struct ggml_backend_device_i ggml_backend_rpc_device_i = {
    /* .get_name             = */ ggml_backend_rpc_device_get_name,
    /* .get_description      = */ ggml_backend_rpc_device_get_description,
    /* .get_memory           = */ ggml_backend_rpc_device_get_memory,
    /* .get_type             = */ ggml_backend_rpc_device_get_type,
    /* .get_props            = */ ggml_backend_rpc_device_get_props,
    /* .init_backend         = */ ggml_backend_rpc_device_init,
    /* .get_buffer_type      = */ ggml_backend_rpc_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_rpc_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rpc_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ ggml_backend_rpc_event_new,
    /* .event_free           = */ ggml_backend_rpc_event_free,
    /* .event_synchronize    = */ ggml_backend_rpc_event_synchronize,
};

// backend reg interface

struct ggml_backend_rpc_reg_context {
    std::string                     name;
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_rpc_reg_get_name(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->name.c_str() : "RPC";
}

static size_t ggml_backend_rpc_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->devices.size() : 0;
}

static ggml_backend_dev_t ggml_backend_rpc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    if (ctx == nullptr) {
        GGML_ABORT("The RPC backend does not have enumerated devices - use ggml_backend_rpc_add_server instead");
    } else {
        GGML_ASSERT(index < ctx->devices.size());
        return ctx->devices[index];
    }
}

// Explicit C-compatible procedure entrypoints so llama.cpp can invoke
// the Phone-owned RPC module without linking to ggml-rpc's C++ STL ABI.
static bool ggml_backend_rpc_phone_owned_native_prepare(
        const char * endpoint,
        const ggml_rpc_phone_owned_plan * input,
        const uint32_t * layer_devices, uint32_t n_devices,
        ggml_rpc_phone_owned_prepare_stats * stats) {
    if (!endpoint || !input || !layer_devices || !stats) {
        GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] prepare rejected:"
                       " MISSING_C_ABI_ARGUMENT\n");
        return false;
    }
    *stats = {};
    ggml_phone_owned::region_plan plan {};
    jupiter_phone_owned_copy_plan(plan, *input);
    const char * reason = "NONE";
    const bool valid_plan = ggml_phone_owned::validate(plan, reason);
    if (!valid_plan ||
            !ggml_phone_owned::valid_layer_device_count(plan, n_devices)) {
        GGML_LOG_ERROR("[JUPITER_PHONE_OWNED] prepare rejected: %s"
                       " layers=%u mapped=%u capacity=%u\n",
                       valid_plan ? "LAYER_DEVICE_COUNT_MISMATCH" :
                           (reason ? reason : "INVALID_PLAN"),
                       ggml_phone_owned::layer_count(plan), n_devices,
                       ggml_phone_owned::k_max_phone_layers_per_region);
        return false;
    }
    ggml_jupiter_phone_owned::prepare_stats native {};
    const bool ok = ggml_jupiter_phone_owned::prepare(
        endpoint, plan,
        std::vector<uint32_t>(layer_devices, layer_devices + n_devices),
        native);
    if (ok) {
        stats->graphs = native.graphs;
        stats->model_load_ms = native.model_load_ms;
        stats->build_ms = native.build_ms;
        stats->buffer_alloc_ms = native.buffer_alloc_ms;
        stats->precompile_ms = native.precompile_ms;
        stats->wall_ms = native.wall_ms;
    }
    return ok;
}

static bool ggml_backend_rpc_phone_owned_native_run(
        const char * endpoint, uint64_t run_id,
        uint32_t region, uint32_t chunk,
        const float * input, size_t input_floats,
        float * output, size_t output_capacity_floats,
        ggml_rpc_phone_owned_run_stats * stats) {
    if (!endpoint || !input || !output || !stats ||
            input_floats == 0 || input_floats != output_capacity_floats) {
        return false;
    }
    *stats = {};
    std::vector<float> result;
    ggml_jupiter_phone_owned::run_stats native {};
    const bool ok = ggml_jupiter_phone_owned::run_chunk(
        endpoint, run_id, region, chunk,
        input, input_floats, result, native);
    if (!ok || result.size() != output_capacity_floats) {
        return false;
    }
    std::memcpy(output, result.data(), result.size()*sizeof(float));
    stats->layers = native.layers;
    stats->tokens = native.tokens;
    stats->upload_ms = native.upload_ms;
    stats->compute_ms = native.compute_ms;
    stats->output_copy_ms = native.output_copy_ms;
    stats->wall_ms = native.wall_ms;
    return true;
}

static bool ggml_backend_rpc_phone_owned_native_reset(
        const char * endpoint, uint64_t run_id) {
    return ggml_jupiter_phone_owned::reset(endpoint, run_id);
}

static bool ggml_backend_rpc_phone_owned_native_auto_start(
        const char * endpoint, uint64_t run_id, uint64_t p2c_run_id,
        uint32_t region, uint32_t max_in_flight) {
    return ggml_jupiter_phone_owned::auto_start(
        endpoint, run_id, p2c_run_id, region, max_in_flight);
}

static bool ggml_backend_rpc_phone_owned_native_auto_push(
        const char * endpoint, uint64_t run_id, uint64_t p2c_run_id,
        uint32_t region, uint32_t chunk, const float * input,
        size_t input_floats) {
    return ggml_jupiter_phone_owned::auto_push(
        endpoint, run_id, p2c_run_id, region, chunk, input, input_floats);
}

static bool ggml_backend_rpc_phone_owned_native_auto_p2c_wait(
        const char * endpoint, uint64_t run_id, uint64_t p2c_run_id,
        uint32_t region, float * output, size_t capacity_floats,
        ggml_rpc_phone_owned_run_stats * stats) {
    if (!endpoint || !output || !capacity_floats || !stats) { return false; }
    *stats = {};
    std::vector<float> data;
    ggml_jupiter_phone_owned::run_stats result {};
    if (!ggml_jupiter_phone_owned::auto_p2c_wait(
            endpoint, run_id, p2c_run_id, region, data, result) ||
            data.size() != capacity_floats) {
        return false;
    }
    std::memcpy(output, data.data(), data.size()*sizeof(float));
    stats->layers = result.layers;
    stats->tokens = result.tokens;
    stats->upload_ms = result.upload_ms;
    stats->compute_ms = result.compute_ms;
    stats->output_copy_ms = result.output_copy_ms;
    stats->wall_ms = result.wall_ms;
    return true;
}

static void * ggml_backend_rpc_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_rpc_add_server") == 0) {
        return (void *)ggml_backend_rpc_add_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server") == 0) {
        return (void *)ggml_backend_rpc_start_server;
    }
    if (std::strcmp(name, GGML_BACKEND_RPC_PHONE_OWNED_PREPARE_PROC) == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_phone_owned_native_prepare);
    }
    if (std::strcmp(name, GGML_BACKEND_RPC_PHONE_OWNED_RUN_PROC) == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_phone_owned_native_run);
    }
    if (std::strcmp(name, GGML_BACKEND_RPC_PHONE_OWNED_RESET_PROC) == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_phone_owned_native_reset);
    }
    if (std::strcmp(name, GGML_BACKEND_RPC_PHONE_OWNED_AUTO_START_PROC) == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_phone_owned_native_auto_start);
    }
    if (std::strcmp(name, GGML_BACKEND_RPC_PHONE_OWNED_AUTO_PUSH_PROC) == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_phone_owned_native_auto_push);
    }
    if (std::strcmp(name, GGML_BACKEND_RPC_PHONE_OWNED_AUTO_P2C_WAIT_PROC) == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_phone_owned_native_auto_p2c_wait);
    }
    if (std::strcmp(name, "ggml_backend_rpc_graph_prebuild") == 0) {
        return reinterpret_cast<void *>(ggml_backend_rpc_graph_prebuild);
    }
    if (std::strcmp(
            name,
            GGML_BACKEND_RPC_SET_LOCAL_2D_PROC) == 0) {
        return reinterpret_cast<void *>(
            ggml_backend_rpc_set_tensor_from_local_file_2d);
    }

    GGML_UNUSED(reg);

    return NULL;
}

static const struct ggml_backend_reg_i ggml_backend_rpc_reg_i = {
    /* .get_name         = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_reg(void) {
    static struct ggml_backend_reg ggml_backend_rpc_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rpc_reg;
}

static uint32_t ggml_backend_rpc_get_device_count(const char * endpoint) {
    auto sock = get_socket(endpoint);
    if (sock == nullptr) {
        GGML_LOG_ERROR("Failed to connect to %s\n", endpoint);
        return 0;
    }
    rpc_msg_device_count_rsp response;
    bool status = send_rpc_cmd(sock, RPC_CMD_DEVICE_COUNT, nullptr, 0, &response, sizeof(response));
    RPC_STATUS_ASSERT(status);
    return response.device_count;
}

static const ggml_backend_reg_i ggml_backend_rpc_reg_interface = {
    /* .get_name          = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count  = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device        = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {
    static std::unordered_map<std::string, ggml_backend_reg_t> reg_map;
    static std::mutex mutex;
    static uint32_t dev_id = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (reg_map.find(endpoint) != reg_map.end()) {
        return reg_map[endpoint];
    }
    uint32_t dev_count = ggml_backend_rpc_get_device_count(endpoint);
    if (dev_count == 0) {
        return nullptr;
    }
    ggml_backend_rpc_reg_context * ctx = new ggml_backend_rpc_reg_context;
    ctx->name = "RPC[" + std::string(endpoint) + "]";
    for (uint32_t ind = 0; ind < dev_count; ind++) {
        std::string dev_name = "RPC" + std::to_string(dev_id);
        std::string dev_desc = std::string(endpoint);
        ggml_backend_rpc_device_context * dev_ctx = new ggml_backend_rpc_device_context {
            /* .endpoint    = */    endpoint,
            /* .device      = */    ind,
            /* .name        = */    dev_name,
            /* .description = */    dev_desc,
        };

        ggml_backend_dev_t dev = new ggml_backend_device {
            /* .iface   = */ ggml_backend_rpc_device_i,
            /* .reg     = */ ggml_backend_rpc_reg(),
            /* .context = */ dev_ctx,
        };
        ctx->devices.push_back(dev);
        dev_id++;
    }
    ggml_backend_reg_t reg = new ggml_backend_reg {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_interface,
        /* .context     = */ ctx
    };
    reg_map[endpoint] = reg;
    return reg;
}


GGML_BACKEND_DL_IMPL(ggml_backend_rpc_reg)

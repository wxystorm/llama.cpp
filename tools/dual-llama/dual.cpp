// One trusted TCP peer, one sequence. Both peers use the same local GGUF.
#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using fd_t = SOCKET;
static constexpr fd_t invalid_fd = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using fd_t = int;
static constexpr fd_t invalid_fd = -1;
#endif

#include "llama.h"
#include "../../src/llama-region-ring-planner.h"
#include "../../src/llama-dual-placement.h"
#include "planner-ranking.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <future>
#include <random>
#include <fstream>
#include <sstream>
#include <mutex>
#include <thread>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int capacity = 2048;
static int chunk = 128;
constexpr uint32_t magic = 0x51445731;

void require(bool ok, const char * msg) {
    if (!ok) { throw std::runtime_error(msg); }
}

int number(const char * str, int lo, int hi) {
    size_t used;
    int v = std::stoi(str, &used);
    require(!str[used] && lo <= v && v <= hi, "invalid numeric argument");
    return v;
}

struct connection {
    fd_t fd = invalid_fd;
    connection() = default;
    connection(const connection &) = delete;
    connection & operator=(const connection &) = delete;
    ~connection() {
        if (fd == invalid_fd) { return; }
#ifdef _WIN32
        closesocket(fd);
#else
        close(fd);
#endif
    }

    void interrupt() noexcept {
        if (fd == invalid_fd) { return; }
#ifdef _WIN32
        shutdown(fd, SD_BOTH);
#else
        shutdown(fd, SHUT_RDWR);
#endif
    }

    void open(const char * ip, int port, bool phone, connection * ready_link = nullptr) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(port));
        require(inet_pton(AF_INET, ip, &addr.sin_addr) == 1, "expected IPv4 address");
        fd = socket(AF_INET, SOCK_STREAM, 0);
        require(fd != invalid_fd, "socket failed");
        if (phone) {
            connection listener;
            std::swap(fd, listener.fd);
#ifndef _WIN32
            int reuse = 1;
            setsockopt(listener.fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
            require(bind(listener.fd, (sockaddr *)&addr, sizeof(addr)) == 0, "bind failed");
            require(listen(listener.fd, 1) == 0, "listen failed");
            fprintf(stderr, "DUAL_READY %s:%d\n", ip, port);
            if (ready_link) {
                uint32_t ready = 1;
                ready_link->transfer(&ready, sizeof(ready), true);
            }
            fd = accept(listener.fd, nullptr, nullptr);
            require(fd != invalid_fd, "accept failed");
        } else {
            require(connect(fd, (sockaddr *)&addr, sizeof(addr)) == 0, "connect failed");
        }
#ifdef _WIN32
        DWORD timeout = 300000;
#else
        timeval timeout{300, 0};
#endif
        for (int opt : {SO_RCVTIMEO, SO_SNDTIMEO}) {
            require(setsockopt(fd, SOL_SOCKET, opt, (const char *)&timeout, sizeof(timeout)) == 0, "timeout setup failed");
        }
    }

    void transfer(void * data, size_t bytes, bool sending, int64_t * first_read = nullptr) {
        char * p = static_cast<char *>(data);
        while (bytes) {
            int n = int(std::min<size_t>(bytes, 1 << 20));
#ifdef MSG_NOSIGNAL
            constexpr int flags = MSG_NOSIGNAL;
#else
            constexpr int flags = 0;
#endif
            int done = sending ? int(send(fd, p, n, flags)) : int(recv(fd, p, n, 0));
            require(done > 0, "peer disconnected or timed out");
            if (first_read) {
                *first_read = ggml_time_us();
                first_read = nullptr;
            }
            bytes -= done;
            p += done;
        }
    }
};

struct runner {
    std::vector<ggml_backend_dev_t> devices;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    int dim, vocab;
    bool cycle_pc = false;
    bool native_pc = false;
    runner(const char * path, int split, int threads, int ngl, int sessions = 0,
           int begin = 0, int rotate = 0, ggml_backend_buffer_t * bank = nullptr, bool pc_region = false,
           const llama_model * weight_source = nullptr, bool defer_context = false, bool htp_round_robin = false, int session_pool = 0, bool pc_mmap = false, bool prepare_only = false,
           bool native_region = false, bool native_cuda = false) {
        native_pc = native_region;
        require(!native_pc || (pc_region && !bank && !weight_source && !prepare_only), "native PC must use ordinary model buffers");
        const int count = sessions ? sessions : int(ngl > 0 || native_cuda);
        for (int i = 0; i < count; ++i) {
            const std::string name = sessions ? "HTP" + std::to_string((i + rotate) % (session_pool ? session_pool : sessions)) : "CUDA0";
            auto * dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev) {
                throw std::runtime_error(name + (sessions ?
                    " unavailable: check Hexagon build, DSP libraries and GGML_HEXAGON_NDEV" :
                    " unavailable: check CUDA build and driver or set NGL=0"));
            }
            devices.push_back(dev);
        }
        devices.push_back(nullptr);
        auto mp = llama_model_default_params();
        mp.devices = devices.data();
        mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        if (!native_pc) { mp.no_host = true; }
        mp.n_gpu_layers = ngl;
        mp.dual_qwen3_split = split;
        mp.dual_region_begin = begin;
        cycle_pc = pc_region;
        mp.dual_pc_region = pc_region;
        mp.dual_htp_round_robin = sessions > 0 && htp_round_robin;
        mp.dual_weight_bank = bank;
        // Use the normal GGUF mmap path when requested; no canonical host cache.
        require(!pc_mmap || (pc_region && !weight_source && llama_supports_mmap()), "invalid or unsupported PC mmap");
        mp.use_mmap = !pc_region || pc_mmap;
        if (pc_mmap) { mp.use_direct_io = false; mp.use_mlock = false; }
        if (pc_region && !ngl && !native_pc) { mp.use_extra_bufts = false; }
        if (native_pc) {
            fprintf(stderr, "CYCLE_NATIVE_PC_MODEL begin=%d split=%d ngl=%d cuda=%d no_host=%d extra_bufts=%d\n",
                    begin, split, ngl, int(native_cuda), int(mp.no_host), int(mp.use_extra_bufts));
        }
        model.reset(prepare_only ? llama_dual_model_prepare_from_resident(path, mp, weight_source) :
                    weight_source ? llama_dual_model_load_from_resident(path, mp, weight_source) :
                     llama_model_load_from_file(path, mp));
        require(model != nullptr, "cannot load dense Qwen3/Llama");
        dim = llama_model_n_embd(model.get());
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        if (!pc_region && !defer_context) { initialize(threads, ngl, split); }
    }

    void initialize(int threads, int ngl, int split, int batch = 0) {
        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_batch = cp.n_ubatch = batch ? batch : chunk;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.embeddings = split > 0;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        if (native_pc) {
            fprintf(stderr, "CYCLE_NATIVE_PC_CONTEXT split=%d ngl=%d op_offload=%d offload_kqv=%d\n",
                    split, ngl, int(cp.op_offload), int(cp.offload_kqv));
        } else {
            cp.offload_kqv = ngl > 0;
            if (cycle_pc) { cp.op_offload = false; }
        }
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(ctx != nullptr, "cannot initialize context");
    }

    float * run(int pos, int n, llama_token * ids, float * hidden, bool prefix) {
        std::vector<llama_pos> positions(n);
        std::vector<int8_t> outputs(n, prefix ? 1 : 0);
        outputs.back() = 1;
        for (int i = 0; i < n; ++i) { positions[i] = pos + i; }
        llama_batch batch{n, ids, hidden, positions.data(), nullptr, nullptr, outputs.data()};
        require(llama_decode(ctx.get(), batch) == 0, "decode failed");
        float * out = prefix ? llama_get_embeddings(ctx.get()) : llama_get_logits_ith(ctx.get(), -1);
        require(out != nullptr, "missing graph output");
        return out;
    }
};

#include "cycle.inc"
#include "chunk-bench.inc"

int run(int argc, char ** argv) {
    if (argc >= 2 && (!strcmp(argv[1], "gpu-chunk-bench") || !strcmp(argv[1], "htp-chunk-bench"))) {
        return device_chunk_bench(argc, argv);
    }
    if (argc >= 2 && (!strcmp(argv[1], "cycle-pc") || !strcmp(argv[1], "cycle-phone") ||
                     !strcmp(argv[1], "cycle-pc-sweep") || !strcmp(argv[1], "cycle-phone-sweep"))) {
        return cycle_run(argc, argv);
    }
    const bool phone = argc >= 2 && !strcmp(argv[1], "phone");
    const bool pc = argc >= 2 && !strcmp(argv[1], "pc");
    const bool htp = phone && argc == 9 && !strcmp(argv[7], "--htp");
    require((phone && (argc == 7 || htp)) || (pc && (argc == 10 || (argc == 11 && !strcmp(argv[10], "--check")))),
            "phone MODEL K BIND_IP PORT THREADS [--htp SESSIONS] | pc MODEL K PHONE_IP PORT THREADS NGL PREDICT PROMPT [--check]");
    const int k = number(argv[3], 1, 1024);
    const int port = number(argv[5], 1, 65535);
    const int threads = number(argv[6], 1, 256);
    const int sessions = htp ? number(argv[8], 1, 16) : 0;
    require(sessions <= k, "more HTP sessions than phone layers");
    const int ngl = phone ? (htp ? k : 0) : number(argv[7], 0, 1024);
    const int predict = phone ? 0 : number(argv[8], 1, capacity);
    runner local(argv[2], phone ? k : -k, threads, ngl, sessions);
    const int layers = llama_model_n_layer(local.model.get());
    fprintf(stderr, "DUAL_PLAN role=%s layers=%d..%d backend=%s offloaded_blocks=%d sessions=%d\n",
            argv[1], phone ? 0 : k, phone ? k-1 : layers-1, htp ? "HTP" : ngl ? "CUDA0" : "CPU", ngl, sessions);
    std::unique_ptr<runner> reference;
    if (argc == 11) { reference.reset(new runner(argv[2], 0, threads, 0)); }

    connection link;
    link.open(argv[4], port, phone);
    // This protocol targets little-endian x86-64 and arm64.
    const uint64_t size = llama_model_size(local.model.get());
    uint32_t hello[] = {magic, uint32_t(k), uint32_t(layers), uint32_t(local.dim),
                        uint32_t(local.vocab), uint32_t(size), uint32_t(size >> 32), uint32_t(chunk), capacity};
    uint32_t peer[sizeof(hello)/sizeof(uint32_t)]{};
    link.transfer(hello, sizeof(hello), true);
    link.transfer(peer, sizeof(peer), false);
    require(!memcmp(hello, peer, sizeof(hello)), "incompatible model, split or protocol");
    const auto * vocab = llama_model_get_vocab(local.model.get());
    std::vector<llama_token> tokens(capacity);
    const char * mode = std::getenv("LLAMA_DUAL_TIMING");
    const bool timed = mode && (!strcmp(mode, "1") || !strcmp(mode, "2"));
    const auto now = [timed]() -> int64_t { return timed ? ggml_time_us() : 0; };
    int pos = 0;
    if (phone) {
        for (;;) {
            const auto start = now();
            uint32_t request[2];
            link.transfer(request, sizeof(request), false);
            require(request[0] == uint32_t(pos) && request[1] <= chunk && request[1] <= uint32_t(capacity-pos),
                    "invalid token range");
            const int n = int(request[1]);
            if (!n) { break; }
            const auto header = now();
            link.transfer(tokens.data(), n*sizeof(llama_token), false);
            for (int i = 0; i < n; ++i) {
                require(tokens[i] >= 0 && tokens[i] < local.vocab, "bad token id");
            }
            const auto ready = now();
            float * hidden = local.run(pos, n, tokens.data(), nullptr, true);
            const auto computed = now();
            const size_t bytes = size_t(n)*local.dim*sizeof(float);
            link.transfer(hidden, bytes, true);
            if (timed) {
                const auto end = now();
                fprintf(stderr, "DUAL_CHUNK role=phone pos=%d n=%d bytes=%zu wait_header_ms=%.3f "
                        "ids_ms=%.3f local_ms=%.3f send_hidden_ms=%.3f\n", pos, n, bytes,
                        (header-start)/1e3, (ready-header)/1e3, (computed-ready)/1e3, (end-computed)/1e3);
            }
            pos += n;
        }
        fprintf(stderr, "DUAL_DONE phone tokens=%d\n", pos);
        return 0;
    }

    int count = llama_tokenize(vocab, argv[9], int(strlen(argv[9])), tokens.data(), capacity, true, true);
    require(count > 0 && count + predict - 1 <= capacity, "empty or excessive token count");
    std::vector<float> hidden(size_t(chunk)*local.dim);
    int generated = 0;
    const int prompt_tokens = count;
    const auto begin = now();
    int64_t prefill_end = 0;
    int64_t last_result = 0;
    while (generated < predict) {
        const int n = std::min(chunk, count-pos);
        uint32_t request[] = {uint32_t(pos), uint32_t(n)};
        const auto start = now();
        link.transfer(request, sizeof(request), true);
        link.transfer(tokens.data()+pos, n*sizeof(llama_token), true);
        const auto sent = now();
        int64_t first = 0;
        const size_t bytes = size_t(n)*local.dim*sizeof(float);
        link.transfer(hidden.data(), bytes, false, timed ? &first : nullptr);
        const auto received = now();
        float * scores = local.run(pos, n, nullptr, hidden.data(), false);
        if (timed) {
            last_result = now();
            if (pos + n == prompt_tokens) { prefill_end = last_result; }
            fprintf(stderr, "DUAL_CHUNK role=pc pos=%d n=%d phase=%s bytes=%zu send_ids_ms=%.3f "
                    "first_read_ms=%.3f remaining_ms=%.3f roundtrip_ms=%.3f local_ms=%.3f wall_ms=%.3f\n",
                    pos, n, pos < prompt_tokens ? "prefill" : "decode", bytes, (sent-start)/1e3,
                    (first-sent)/1e3, (received-first)/1e3, (received-start)/1e3,
                    (last_result-received)/1e3, (last_result-start)/1e3);
        }
        double err = 0, norm = 0;
        float * expected = reference ? reference->run(pos, n, tokens.data()+pos, nullptr, false) : nullptr;
        for (int i = 0; i < local.vocab; ++i) {
            require(std::isfinite(scores[i]), "nonfinite logit");
            if (expected) {
                const double diff = double(scores[i]) - expected[i];
                err += diff*diff;
                norm += double(expected[i])*expected[i];
            }
        }
        if (expected) {
            const double rel = sqrt(err/std::max(norm, 1e-20));
            fprintf(stderr, "DUAL_CHECK pos=%d n=%d rel_l2=%.8g\n", pos, n, rel);
            require(rel <= 1e-4, "logits mismatch");
        }
        pos += n;
        if (pos < count) { continue; }
        const llama_token next = llama_token(std::max_element(scores, scores+local.vocab) - scores);
        ++generated;
        fprintf(stderr, "DUAL_TOKEN pos=%d id=%d\n", pos, next);
        if (llama_vocab_is_eog(vocab, next)) { break; }
        char piece[4096];
        int len = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
        require(len >= 0, "token piece too large");
        fwrite(piece, 1, len, stdout);
        fflush(stdout);
        if (generated < predict) { tokens[count++] = next; }
    }
    if (timed) {
        const auto prefill = prefill_end - begin;
        const auto decode = last_result - prefill_end;
        fprintf(stderr, "\nDUAL_SUMMARY prompt=%d prefill_ms=%.3f prefill_tps=%.3f "
                "decode_steps=%d decode_ms=%.3f decode_tps=%.3f reference=%d\n",
                prompt_tokens, prefill/1e3, prefill ? prompt_tokens*1e6/prefill : 0.0,
                pos-prompt_tokens, decode/1e3, decode ? (pos-prompt_tokens)*1e6/decode : 0.0, int(bool(reference)));
    }
    uint32_t stop[] = {uint32_t(pos), 0};
    link.transfer(stop, sizeof(stop), true);
    fprintf(stderr, "\nDUAL_DONE pc tokens=%d generated=%d\n", pos, generated);
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    WSADATA data;
    if (WSAStartup(MAKEWORD(2,2), &data)) { return 1; }
#endif
    llama_backend_init();
    int rc = 1;
    try {
        rc = run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "dual-llama: %s\n", e.what());
    }
    llama_backend_free();
#ifdef _WIN32
    WSACleanup();
#endif
    return rc;
}

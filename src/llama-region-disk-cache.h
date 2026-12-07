#pragma once

#include "llama-impl.h"
#include "llama-mmap.h"
#include "ggml-backend.h"

#include <algorithm>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// File offsets refer to the original GGUF (including split files).
struct llama_region_disk_tensor {
    std::string name;
    size_t file_index;
    size_t file_offset;
    size_t bytes;
    size_t slot_offset;
};
struct llama_region_disk_layer {
    int layer = -1;
    size_t bytes = 0;
    std::vector<llama_region_disk_tensor> tensors;
};

inline int llama_region_disk_layer_id(const char * name) {
    if (std::strncmp(name, "blk.", 4) != 0) {
        return -1;
    }
    char * end = nullptr;
    const long n = std::strtol(name + 4, &end, 10);
    return end != name + 4 && *end == '.' && n >= 0 && n <= INT_MAX ? (int) n : -1;
}

// ggml-cpu reports total == free on Unix; prefer Linux MemAvailable.
inline size_t llama_region_disk_available_ram() {
    size_t free = 0, total = 0;
    if (auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        ggml_backend_dev_memory(dev, &free, &total);
    }
#if defined(__linux__)
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        size_t kb = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %zu kB", &kb) == 1) {
            return kb * 1024;
        }
    }
#endif
    return free;
}

// One disk producer, one event reaper. Slots hold pageable RAM, not CUDA
// pinned staging. A CUDA event protects the complete layer's source lifetime.
// The canonical model tensors are never rebound to these recyclable addresses.
class llama_region_disk_cache {
    enum class state { free, reading, ready, copying, inflight };
    struct slot {
        std::unique_ptr<unsigned char[]> data;
        int layer_index = -1;
        state status = state::free;
    };
    struct tensor_location {
        int layer_index;
        size_t offset;
        size_t bytes;
    };
    struct completion {
        size_t slot_index;
        ggml_backend_event_t event;
    };

    llama_files files;
    std::vector<llama_region_disk_layer> layers;
    std::map<std::string, tensor_location, std::less<>> tensor_locations;
    std::map<int, int> layer_indices;
    std::vector<slot> slots;
    std::mutex mutex;
    // Source callbacks belonging to different uploads must not interleave.
    std::mutex upload_gate;
    std::condition_variable cv;
    std::thread reader;
    std::thread reaper;
    std::deque<completion> events;
    bool stopping = false;
    bool failed = false;
    bool warmed = false;
    int requested = -1;
    size_t next = 0;
    // Do not read already-consumed layers again in the same GPU traversal.
    std::vector<bool> consumed;

    int find_slot(int index) const {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].status != state::free && slots[i].layer_index == index) {
                return (int) i;
            }
        }
        return -1;
    }

    int free_slot() const {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].status == state::free) {
                return (int) i;
            }
        }
        return -1;
    }

    // Called with mutex held. Normal prefetch NEVER evicts READY data.
    // Out-of-order demand (warmup, restart, changed traversal) may replace
    // a READY slot, but never a reader or DMA-owned slot.
    bool select_job(int & index, int & s) {
        s = free_slot();
        if (requested >= 0 && find_slot(requested) < 0) {
            index = requested;
            if (s < 0) {
                size_t farthest = 0;
                for (size_t i = 0; i < slots.size(); ++i) {
                    if (slots[i].status != state::ready) {
                        continue;
                    }
                    const size_t distance = (size_t(slots[i].layer_index) + layers.size() -
                                             size_t(requested)) % layers.size();
                    if (s < 0 || distance > farthest) {
                        farthest = distance;
                        s = (int) i;
                    }
                }
            }
            return s >= 0;
        }
        if (s < 0) {
            return false;
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            const size_t candidate = (next + i) % layers.size();
            if (!consumed[candidate] && find_slot((int) candidate) < 0) {
                index = (int) candidate;
                return true;
            }
        }
        return false;
    }

    void reader_main() {
        std::unique_lock<std::mutex> lock(mutex);
        while (!stopping && !failed) {
            int index = -1, s = -1;
            cv.wait(lock, [&] { return stopping || failed || select_job(index, s); });
            if (stopping || failed) {
                break;
            }
            auto & dst = slots[(size_t) s];
            const auto & layer = layers[(size_t) index];
            if (dst.status == state::ready) {
                LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=EVICT layer=%d slot=%d reason=DEMAND\n",
                    layers[(size_t) dst.layer_index].layer, s);
            }
            dst.layer_index = index;
            dst.status = state::reading;
            next = (size_t(index) + 1) % layers.size();
            lock.unlock();
            const int64_t begin = ggml_time_us();
            LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=READ_START layer=%d slot=%d ts_us=%lld\n",
                layer.layer, s, (long long) begin);
            try {
                for (const auto & t : layer.tensors) {
                    auto & file = files.at(t.file_index);
                    file->seek(t.file_offset, SEEK_SET);
                    file->read_raw(dst.data.get() + t.slot_offset, t.bytes);
                }
            } catch (const std::exception & e) {
                lock.lock();
                dst.status = state::free;
                dst.layer_index = -1;
                failed = true;
                LLAMA_LOG_ERROR("[REGION_RING_DISK_CACHE] event=READ_FAIL layer=%d detail=%s\n",
                    layer.layer, e.what());
                cv.notify_all();
                return;
            } catch (...) {
                lock.lock();
                dst.status = state::free;
                dst.layer_index = -1;
                failed = true;
                cv.notify_all();
                return;
            }
            lock.lock();
            const int64_t end = ggml_time_us();
            LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=READ_DONE layer=%d slot=%d mib=%.3f read_ms=%.3f ts_us=%lld\n",
                layer.layer, s, layer.bytes / 1048576.0, (end - begin) / 1000.0, (long long) end);
            // A cache-hit Bank may become resident while an unnecessary
            // background read is already underway. Never publish that stale
            // prefetch over a real demand; discard it only after I/O returns.
            if (consumed[(size_t) index] && requested != index) {
                dst.status = state::free;
                dst.layer_index = -1;
            } else {
                dst.status = state::ready;
            }
            cv.notify_all();
        }
    }

    void free_after_event(size_t s) {
        auto & src = slots[s];
        LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=SOURCE_RELEASE layer=%d slot=%zu ts_us=%lld\n",
            layers[(size_t) src.layer_index].layer, s, (long long) ggml_time_us());
        src.status = state::free;
        src.layer_index = -1;
        cv.notify_all();
    }

    void reaper_main() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv.wait(lock, [&] { return stopping || !events.empty(); });
            if (events.empty()) {
                // All already-submitted transfers are drained before exit.
                if (stopping) {
                    return;
                }
                continue;
            }
            const auto item = events.front();
            events.pop_front();
            lock.unlock();
            ggml_backend_event_synchronize(item.event);
            ggml_backend_event_free(item.event);
            lock.lock();
            free_after_event(item.slot_index);
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            cv.notify_all();
        }
        if (reader.joinable()) {
            reader.join();
        }
        if (reaper.joinable()) {
            reaper.join();
        }
    }

    const void * source(const ggml_tensor * tensor) {
        const char * name = ggml_get_name(tensor);
        const auto it = tensor_locations.find(name);
        if (it == tensor_locations.end()) {
            // Non-streamed canonical weights (e.g. shared RoPE factors) have
            // the same immutable mmap lifetime as in the old direct path.
            const int layer = llama_region_disk_layer_id(name);
            if (layer_indices.count(layer)) {
                LLAMA_LOG_ERROR("[REGION_RING_DISK_CACHE] event=SOURCE_MISSING tensor=%s\n", name);
                return nullptr;
            }
            return tensor->data;
        }
        const auto & loc = it->second;
        if (loc.bytes != ggml_nbytes(tensor)) {
            LLAMA_LOG_ERROR("[REGION_RING_DISK_CACHE] event=SOURCE_SIZE_MISMATCH tensor=%s\n", name);
            return nullptr;
        }
        std::unique_lock<std::mutex> lock(mutex);
        int s = find_slot(loc.layer_index);
        if (s >= 0 && slots[(size_t) s].status == state::copying) {
            return slots[(size_t) s].data.get() + loc.offset;
        }
        requested = loc.layer_index;
        const int64_t begin = ggml_time_us();
        const bool hit = s >= 0 && slots[(size_t) s].status == state::ready;
        cv.notify_all();
        cv.wait(lock, [&] {
            s = find_slot(loc.layer_index);
            return failed || stopping || (s >= 0 && slots[(size_t) s].status == state::ready);
        });
        requested = -1;
        if (failed || stopping) {
            cv.notify_all();
            return nullptr;
        }
        slots[(size_t) s].status = state::copying;
        LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=ACQUIRE layer=%d slot=%d hit=%d wait_ms=%.3f\n",
            layers[(size_t) loc.layer_index].layer, s, hit ? 1 : 0,
            (ggml_time_us() - begin) / 1000.0);
        cv.notify_all();
        return slots[(size_t) s].data.get() + loc.offset;
    }

    void finish(int layer, ggml_backend_t backend) {
        const auto it = layer_indices.find(layer);
        if (it == layer_indices.end()) {
            return;
        }
        std::unique_lock<std::mutex> lock(mutex);
        const int s = find_slot(it->second);
        if (s < 0 || slots[(size_t) s].status != state::copying) {
            return;
        }
        // The layer has been submitted. Suppress future speculative reads,
        // but the slot is still COPYING/INFLIGHT until the event completes.
        consumed[(size_t) it->second] = true;
        auto event = ggml_backend_event_new(ggml_backend_get_device(backend));
        if (!event) {
            // Event-less backends use a safe synchronous fallback.
            lock.unlock();
            ggml_backend_synchronize(backend);
            lock.lock();
            free_after_event((size_t) s);
            return;
        }
        ggml_backend_event_record(event, backend);
        LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=H2D_SUBMITTED layer=%d slot=%d ts_us=%lld\n",
            layer, s, (long long) ggml_time_us());
        try {
            events.push_back({(size_t) s, event});
        } catch (...) {
            lock.unlock();
            ggml_backend_event_synchronize(event);
            ggml_backend_event_free(event);
            lock.lock();
            free_after_event((size_t) s);
            return;
        }
        slots[(size_t) s].status = state::inflight;
        cv.notify_all();
    }

public:
    llama_region_disk_cache(llama_files && file_handles, std::vector<llama_region_disk_layer> && specs, size_t budget)
        : files(std::move(file_handles)), layers(std::move(specs)) {
        if (layers.empty()) {
            throw std::runtime_error("disk cache has no streamed GPU layers");
        }
        size_t max_bytes = 0;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto & l = layers[i];
            max_bytes = std::max(max_bytes, l.bytes);
            layer_indices.emplace(l.layer, (int) i);
            for (const auto & t : l.tensors) {
                if (!tensor_locations.emplace(t.name, tensor_location{(int) i, t.slot_offset, t.bytes}).second) {
                    throw std::runtime_error("duplicate disk weight " + t.name);
                }
                if (t.file_index >= files.size() || !files[t.file_index] ||
                    t.file_offset > files[t.file_index]->size() ||
                    t.bytes > files[t.file_index]->size() - t.file_offset ||
                    t.slot_offset > l.bytes || t.bytes > l.bytes - t.slot_offset) {
                    throw std::runtime_error("invalid GGUF range for " + t.name);
                }
            }
        }
        const size_t n_slots = max_bytes ? std::min(layers.size(), budget / max_bytes) : 0;
        if (!n_slots) {
            throw std::runtime_error("RAM budget cannot hold even one streamed GPU layer");
        }
        consumed.assign(layers.size(), false);
        slots.resize(n_slots);
        for (auto & s : slots) {
            // No value-initialization: the producer fills each tensor range.
            s.data.reset(new unsigned char[max_bytes]);
        }
        LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=INIT layers=%zu slots=%zu slot_mib=%.3f cache_mib=%.3f pinned=0\n",
            layers.size(), slots.size(), max_bytes / 1048576.0, (slots.size() * max_bytes) / 1048576.0);
        try {
            reader = std::thread([this] { reader_main(); });
            reaper = std::thread([this] { reaper_main(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~llama_region_disk_cache() { shutdown(); }

    llama_region_disk_cache(const llama_region_disk_cache &) = delete;
    llama_region_disk_cache & operator=(const llama_region_disk_cache &) = delete;

    enum ggml_status upload(ggml_backend_sched_t sched, ggml_backend_t backend) {
        std::lock_guard<std::mutex> gate(upload_gate);
        const auto status = ggml_backend_sched_prepare_weights_layered_async(
            sched, backend,
            [](const ggml_tensor * tensor, void * ud) -> const void * {
                return static_cast<llama_region_disk_cache *>(ud)->source(tensor);
            },
            [](int layer, ggml_backend_t backend, void * ud) {
                static_cast<llama_region_disk_cache *>(ud)->finish(layer, backend);
            }, this);
        if (status != GGML_STATUS_SUCCESS) {
            // Do not leave partially submitted weight copies in flight on error.
            ggml_backend_synchronize(backend);
        }
        return status;
    }

    // Initial Bank prime or a later UBatch restore starts a new traversal.
    // Keep any unconsumed READY bytes; reset only the speculative order.
    void begin_pass() {
        std::lock_guard<std::mutex> lock(mutex);
        std::fill(consumed.begin(), consumed.end(), false);
        next = 0;
        cv.notify_all();
    }

    // Called after a whole GPU Bank is confirmed READY. The usual path marks
    // each layer consumed at H2D submission; this also covers already valid
    // CUDA cache hits, which did not call the source callback.
    void mark_resident(int begin, int end) {
        std::lock_guard<std::mutex> lock(mutex);
        for (int l = begin; l < end; ++l) {
            const auto it = layer_indices.find(l);
            if (it == layer_indices.end()) {
                continue;
            }
            consumed[(size_t) it->second] = true;
            const int s = find_slot(it->second);
            if (s >= 0 && slots[(size_t) s].status == state::ready &&
                    requested != it->second) {
                // No active H2D source. It is safe to reuse this slot.
                slots[(size_t) s].status = state::free;
                slots[(size_t) s].layer_index = -1;
            }
        }
        cv.notify_all();
    }

    // Called once after initial Bank A/B have been uploaded. Fill as many
    // slots as needed for the remaining layers, without fetching a second
    // copy of the two resident Banks or wrapping to a future request.
    bool warm() {
        std::unique_lock<std::mutex> lock(mutex);
        if (warmed) {
            return !failed;
        }
        size_t ready = 0;
        size_t goal = 0;
        cv.wait(lock, [&] {
            if (stopping || failed) {
                return true;
            }
            goal = std::min(slots.size(), size_t(std::count(consumed.begin(), consumed.end(), false)));
            ready = 0;
            for (const auto & s : slots) {
                if (s.status == state::ready && !consumed[(size_t) s.layer_index]) {
                    ++ready;
                }
            }
            return ready >= goal;
        });
        if (stopping || failed) {
            return false;
        }
        warmed = true;
        LLAMA_LOG_INFO("[REGION_RING_DISK_CACHE] event=INITIAL_READY slots=%zu ready=%zu goal=%zu status=READY\n",
            slots.size(), ready, goal);
        return true;
    }
};

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ggml_phone_htp_placement {

// The reserved early-weight reset request carries this mode in first_layer.
enum class mode : uint32_t { striped = 0, dual_legacy = 1 };

inline bool valid_reset_code(uint32_t code) {
    return code <= static_cast<uint32_t>(mode::dual_legacy);
}

inline bool parse(const char * value, mode & result) {
    if (!value || !*value || std::strcmp(value, "striped") == 0) {
        result = mode::striped;
        return true;
    }
    if (std::strcmp(value, "dual_legacy") == 0) {
        result = mode::dual_legacy;
        return true;
    }
    return false;
}

inline const char * name(mode placement) {
    return placement == mode::dual_legacy ? "dual_legacy" : "striped";
}

inline size_t first_session(mode placement, size_t region_rank,
        size_t previous_phone_layers, size_t sessions) {
    return (placement == mode::dual_legacy ? previous_phone_layers : region_rank) % sessions;
}

// Match llama-dual's contiguous device partition and rotated device order.
inline size_t layer_session(mode placement, size_t first, size_t offset,
        size_t layers, size_t sessions) {
    if (sessions == 0 || first >= sessions) { return SIZE_MAX; }
    if (placement == mode::dual_legacy) {
        if (offset >= layers) { return SIZE_MAX; }
        offset = offset * sessions / layers;
    }
    return (first + offset) % sessions;
}

inline size_t lock_scan_count(mode placement, size_t layers, size_t sessions) {
    return placement == mode::dual_legacy || layers < sessions ? layers : sessions;
}

} // namespace ggml_phone_htp_placement

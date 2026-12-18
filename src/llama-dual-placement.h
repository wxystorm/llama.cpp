#pragma once

#include <cstddef>

// RPC stripes each region's layers across sessions instead of assigning
// contiguous groups. Device ordering already incorporates the region rotation.
inline size_t llama_dual_layer_device_index(size_t offset, size_t layers, size_t devices, bool rpc_mapping) {
    return rpc_mapping ? offset % devices : offset * devices / layers;
}

inline int llama_dual_phone_region_rotation(int region, int legacy_offset, int sessions, bool rpc_mapping) {
    return rpc_mapping ? region % sessions : legacy_offset;
}

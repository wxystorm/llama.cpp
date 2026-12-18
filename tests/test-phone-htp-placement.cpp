// Deterministic RPC/dual-llama layer mapping and memory estimate tests.
#include "llama-region-ring-htp-memory.h"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <unordered_set>
#include <vector>
using namespace llama_ring_planner;
using device = llama_region_ring_device;
#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "HTP_MAPPING_TEST_FAIL line=%d expr=%s\n", \
                     __LINE__, #expr); \
        std::fflush(stderr); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

static void test_dual_legacy_htp_placement() {
    using namespace ggml_phone_htp_placement;
    mode selected;
    REQUIRE(parse(nullptr, selected) && selected == mode::striped);
    REQUIRE(parse("striped", selected) && selected == mode::striped);
    REQUIRE(parse("dual_legacy", selected) && selected == mode::dual_legacy);
    REQUIRE(!parse("invalid", selected));
    REQUIRE(valid_reset_code(0) && valid_reset_code(1) && !valid_reset_code(2));
    const std::vector<llama_region_ring_region> regions = {
        {device::GPU, 0, 7}, {device::PHONE, 7, 11},
        {device::GPU, 11, 18}, {device::PHONE, 18, 22},
        {device::GPU, 22, 30}, {device::PHONE, 30, 35},
        {device::GPU, 35, 42}, {device::PHONE, 42, 46},
        {device::GPU, 46, 53}, {device::PHONE, 53, 57},
        {device::GPU, 57, 64},
    };
    const std::vector<size_t> expected_striped = {
        0,1,2,3, 1,2,3,0, 2,3,0,1,2, 3,0,1,2, 0,1,2,3,
    };
    const std::vector<size_t> expected_legacy = {
        0,1,2,3, 0,1,2,3, 0,0,1,2,3, 1,2,3,0, 1,2,3,0,
    };
    for (auto placement : {mode::striped, mode::dual_legacy}) {
        const auto & expected = placement == mode::striped ? expected_striped : expected_legacy;
        std::vector<size_t> actual;
        std::array<long double, 4> weight_by_session {};
        size_t rank = 0;
        for (const auto & region : regions) {
            if (region.device != device::PHONE) { continue; }
            const size_t layers = region.layer_end - region.layer_begin;
            const size_t first = first_session(placement, rank++, actual.size(), 4);
            std::unordered_set<size_t> locks;
            for (size_t offset = 0; offset < lock_scan_count(placement, layers, 4); ++offset) {
                locks.insert(layer_session(placement, first, offset, layers, 4));
            }
            REQUIRE(locks.size() == 4);
            for (size_t offset = 0; offset < layers; ++offset) {
                const size_t session = layer_session(placement, first, offset, layers, 4);
                actual.push_back(session);
                weight_by_session[expected[actual.size() - 1]] += region.layer_begin + offset + 1;
            }
        }
        REQUIRE(actual == expected);
        htp_memory_limits limits;
        limits.placement = placement;
        limits.tokens = 1855;
        limits.xp = 265;
        limits.n_embd = 5120;
        limits.n_ff = 25600;
        limits.session_budget_bytes = 8000.0L * HTP_MEMORY_MIB;
        limits.shared_budget_bytes = 32000.0L * HTP_MEMORY_MIB;
        limits.weight_allocation_factor = 1.0L;
        htp_memory_usage usage;
        REQUIRE(htp_plan_memory_feasible(regions, limits,
            [](int layer) { return size_t(layer + 1); }, &usage));
        REQUIRE(usage.phone_layers == 21);
        REQUIRE(usage.session_weights_bytes == weight_by_session);
        REQUIRE(usage.session_layers == (placement == mode::striped ?
            std::array<int, 4>{{5,5,6,5}} : std::array<int, 4>{{6,5,5,5}}));
    }
    REQUIRE(layer_session(mode::dual_legacy, 0, 5, 5, 4) == SIZE_MAX);
}

int main() { test_dual_legacy_htp_placement(); puts("HTP_MAPPING_TEST_PASS"); }

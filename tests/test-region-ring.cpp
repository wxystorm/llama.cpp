#include "llama-region-ring.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// Never use assert() here: CTest runs this test in Release and NDEBUG
// removes all assertions, potentially hiding broken scheduler invariants.
static void check(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void check_rejected(const char * layout) {
    bool rejected = false;
    try {
        llama_region_ring_parse(layout, 48);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected, "invalid layout was accepted");
}

// The w/o Multi-Cycle experiment has one logical G->P->G path, but
// six physical GPU weight windows are essential: an unsplit G36 would
// silently remove double-bank streaming and exceed the intended budget.
static void test_gpg_wo_multi_cycle_ablation_layout() {
    constexpr const char * key = "LLAMA_REGION_RING_NO_MULTI_CYCLE_GPG";
#if defined(_WIN32)
    check(_putenv_s(key, "") == 0, "clear GPG ablation env");
#else
    check(unsetenv(key) == 0, "clear GPG ablation env");
#endif
    const auto ordinary =
        llama_region_ring_parse_apply_wide_layout("G36,P21,G7", 64);
    check(ordinary.size() == 3,
          "without ablation G-P-G should have three logical Regions");

    bool rejected_physical_without_flag = false;
    try {
        (void) llama_region_ring_parse_apply_wide_layout(
            "G7,G7,G8,G7,G7,P21,G7", 64);
    } catch (const std::runtime_error &) {
        rejected_physical_without_flag = true;
    }
    check(rejected_physical_without_flag,
          "consecutive physical GPU Regions need explicit ablation");

#if defined(_WIN32)
    check(_putenv_s(key, "1") == 0, "enable GPG ablation env");
#else
    check(setenv(key, "1", 1) == 0, "enable GPG ablation env");
#endif
    const auto physical =
        llama_region_ring_parse_apply_wide_layout("G36,P21,G7", 64);
    check(llama_region_ring_layout_string(physical) ==
              "G7,G7,G8,G7,G7,P21,G7",
          "G36 must expand to five original GPU physical windows");
    check(llama_region_ring_gpg_physical_compatible(physical, 64) &&
              llama_region_ring_apply_topology_compatible(physical, 64),
          "explicit GPG topology should be executable");
    check(llama_region_ring_layer_counts(physical) ==
              (std::array<int, 3>{0, 43, 21}),
          "G-P-G must keep exactly 43 GPU and 21 Phone layers");
    check(physical[5].layer_begin == 36 &&
              physical[5].layer_end == 57 &&
              physical.back().layer_begin == 57 &&
              physical.back().layer_end == 64,
          "G-P-G needs one Phone crossing and final G7");
    const auto reparsed = llama_region_ring_parse_apply_wide_layout(
        llama_region_ring_layout_string(physical), 64);
    check(llama_region_ring_gpg_physical_compatible(reparsed, 64),
          "model-owned physical layout must round-trip");
    for (size_t rank = 0; rank < 6; ++rank) {
        check(llama_region_ring_gpu_weight_bank_for_rank(rank) ==
                  (rank & 1u), "double-bank parity must remain unchanged");
        const auto successor =
            llama_region_ring_gpu_weight_next_rank(rank, 6);
        check(successor ==
                  (rank + 2 < 6 ?
                      std::optional<size_t>(rank + 2) : std::nullopt),
              "GPU bank rank+2 prefetch must cover original four refills");
    }
    bool invalid_layout_rejected = false;
    try {
        (void) llama_region_ring_parse_apply_wide_layout(
            "G36,P20,G8", 64);
    } catch (const std::runtime_error &) {
        invalid_layout_rejected = true;
    }
    check(invalid_layout_rejected,
          "GPG ablation must reject mismatched layer allocations");
#if defined(_WIN32)
    check(_putenv_s(key, "") == 0, "restore GPG env");
#else
    check(unsetenv(key) == 0, "restore GPG env");
#endif
}

static void test_monolithic_gpg_native_layout() {
    constexpr const char * key = "LLAMA_REGION_RING_MONOLITHIC_GPG";
    constexpr const char * old_key = "LLAMA_REGION_RING_NO_MULTI_CYCLE_GPG";
#if defined(_WIN32)
    check(_putenv_s(key, "1") == 0 && _putenv_s(old_key, "") == 0,
          "enable native GPG");
#else
    check(setenv(key, "1", 1) == 0 && unsetenv(old_key) == 0,
          "enable native GPG");
#endif
    const auto regions =
        llama_region_ring_parse_apply_wide_layout("G36,P21,G7", 64);
    check(llama_region_ring_monolithic_gpg_compatible(regions, 64),
          "native GPG must contain exactly G36 P21 G7");
    check(llama_region_ring_apply_topology_compatible(regions, 64),
          "native GPG must have an executable topology");
    check(llama_region_ring_layout_string(regions) == "G36,P21,G7",
          "native GPG must not expand GPU windows");
    check(llama_region_ring_layer_counts(regions) ==
              (std::array<int, 3>{0, 43, 21}), "preserve G43/P21");
    for (const auto * layout : {"G7,G7,G8,G7,G7,P21,G7", "G35,P21,G8"}) {
        bool rejected = false;
        try {
            (void) llama_region_ring_parse_apply_wide_layout(layout, 64);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        check(rejected, "native GPG rejects changed physical layout");
    }
#if defined(_WIN32)
    check(_putenv_s(old_key, "1") == 0, "enable conflicting Bank mode");
#else
    check(setenv(old_key, "1", 1) == 0, "enable conflicting Bank mode");
#endif
    bool conflict_rejected = false;
    try {
        (void) llama_region_ring_parse_apply_wide_layout("G36,P21,G7", 64);
    } catch (const std::runtime_error &) {
        conflict_rejected = true;
    }
    check(conflict_rejected, "two GPG modes cannot be combined");
#if defined(_WIN32)
    check(_putenv_s(key, "") == 0 && _putenv_s(old_key, "") == 0,
          "restore GPG env");
#else
    check(unsetenv(key) == 0 && unsetenv(old_key) == 0,
          "restore GPG env");
#endif
}

static void test_native_gpg_auto_layout() {
    constexpr const char * mode = "LLAMA_REGION_RING_MONOLITHIC_GPG";
    constexpr const char * key = "LLAMA_REGION_RING_NATIVE_GPG_GPU_LAYERS";
#if defined(_WIN32)
    check(_putenv_s(mode, "1") == 0, "enable native GPG");
#else
    check(setenv(mode, "1", 1) == 0, "enable native GPG");
#endif
    for (int ngl = 1; ngl <= 43; ++ngl) {
        const std::string raw = std::to_string(ngl);
#if defined(_WIN32)
        check(_putenv_s(key, raw.c_str()) == 0, "set fitted count");
#else
        check(setenv(key, raw.c_str(), 1) == 0, "set fitted count");
#endif
        const auto layout = llama_region_ring_native_gpg_layout(ngl);
        const auto regions = llama_region_ring_parse_apply_wide_layout(layout, 64);
        check(llama_region_ring_monolithic_gpg_compatible(regions, 64) &&
              llama_region_ring_apply_topology_compatible(regions, 64),
              "fitted GPG must have an executable topology");
        check(llama_region_ring_layer_counts(regions) ==
              (std::array<int, 3>{43-ngl, ngl, 21}), "fitted count changed");
        check(llama_region_ring_layout_string(regions) == layout,
              "fitted layout must round-trip");
        for (const auto & r : regions) {
            if (r.device == llama_region_ring_device::PHONE) {
                check(r.layer_begin == 36 && r.layer_end == 57,
                      "fitter changed Phone ownership");
            }
        }
    }
    check(llama_region_ring_native_gpg_layout(14) == "C29,G7,P21,G7",
          "native suffix mapping");
    check(llama_region_ring_native_gpg_layout(4) == "C36,P21,C3,G4",
          "small fitted count");
    check(llama_region_ring_native_gpg_layout(0).empty() &&
          llama_region_ring_native_gpg_layout(44).empty(),
          "reject invalid fitted counts");
#if defined(_WIN32)
    check(_putenv_s(mode, "") == 0 && _putenv_s(key, "") == 0,
          "restore native GPG env");
#else
    check(unsetenv(mode) == 0 && unsetenv(key) == 0,
          "restore native GPG env");
#endif
}

static void test_native_gpg_operator_offload_scope() {
    constexpr const char * mode = "LLAMA_REGION_RING_MONOLITHIC_GPG";
    constexpr const char * count = "LLAMA_REGION_RING_NATIVE_GPG_GPU_LAYERS";
    constexpr const char * flag = "LLAMA_REGION_RING_NATIVE_GPG_OP_OFFLOAD";
    const auto set = [](const char * key, const char * value) {
#if defined(_WIN32)
        check(_putenv_s(key, value ? value : "") == 0, "set offload test env");
#else
        check((value ? setenv(key, value, 1) : unsetenv(key)) == 0,
              "set offload test env");
#endif
    };
    set(mode, nullptr);
    set(count, "9");
    set(flag, "1");
    check(!llama_region_ring_native_gpg_op_offload_enabled(),
          "no leakage into ordinary Full Cycle");
    set(mode, "1");
    set(count, nullptr);
    check(!llama_region_ring_native_gpg_op_offload_enabled(),
          "no leakage into native all");
    set(count, "43");
    check(!llama_region_ring_native_gpg_op_offload_enabled(),
          "all-CUDA placement has no CPU operators to offload");
    set(count, "9");
    check(llama_region_ring_native_gpg_op_offload_enabled(),
          "explicit CPU-containing Auto mode enables operator offload");
    check(llama_region_ring_native_gpg_layout(9) == "C34,G2,P21,G7",
          "operator offload does not change fitted weight placement");
    set(flag, "0");
    check(!llama_region_ring_native_gpg_op_offload_enabled(),
          "explicit off switch preserves control");
    set(mode, nullptr);
    set(count, nullptr);
    set(flag, nullptr);
}

static void test_layout() {
    const auto regions = llama_region_ring_parse("", 48);
    check(regions.size() == 9, "default region count should be 9");

    const auto counts = llama_region_ring_layer_counts(regions);
    check(counts[0] == 22 && counts[1] == 11 && counts[2] == 15,
          "default device layer counts do not match C22/G11/P15");
    check(regions.front().layer_begin == 0 &&
          regions.front().layer_end == 4, "default first region is incorrect");
    check(regions.back().layer_begin == 43 &&
          regions.back().layer_end == 48, "default last region is incorrect");

    check_rejected("G4,C7,P5,G4,C7,P5,G3,C8,P6");
    check_rejected("G4,P7,C5,G4,C7,P5,G3,C8,P5");
    check_rejected("G4,C7,P5,G4,C7,P5,G3,C8");
    check_rejected("G4,C7,P5,G4,C7,P5,G3,C8,P5,");
    check_rejected("G4,C7,P5,G4,C7,P5,G3,C8,P5, ");
    const auto spaced =
        llama_region_ring_parse(" G4, C7, P5, G4, C7, P5, G3, C8, P5  ", 48);
    check(spaced.size() == 9, "valid layout with spaces was rejected");

    // Verify the proposed two-cycle A/B layout as well.
    const auto alternative =
        llama_region_ring_parse("G6,C11,P7,G5,C11,P8", 48);
    const auto other_counts = llama_region_ring_layer_counts(alternative);
    check(alternative.size() == 6, "two-cycle layout region count");
    check(other_counts[0] == 22 && other_counts[1] == 11 &&
          other_counts[2] == 15, "two-cycle layout device totals");

    // Force eight CPU-free cycles; legacy fixed-layout parsing stays strict.
    const std::string eight_spec =
        "G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1";
    const auto eight = llama_region_ring_parse_apply_wide_layout(
        eight_spec, 64);
    const auto eight_counts = llama_region_ring_layer_counts(eight);
    check(eight.size() == 16 && eight_counts[0] == 0 &&
              eight_counts[1] == 56 && eight_counts[2] == 8,
          "Qwen3-32B eight-cycle layer ownership");
    check(llama_region_ring_apply_topology_compatible(eight, 64) &&
              eight.back().layer_begin == 63 &&
              eight.back().layer_end == 64,
          "Qwen3-32B eight-cycle apply-wide topology");
    bool legacy_rejected = false;
    try {
        (void) llama_region_ring_parse(eight_spec, 64);
    } catch (const std::runtime_error &) {
        legacy_rejected = true;
    }
    check(legacy_rejected, "legacy parser unexpectedly accepts eight cycles");
    bool ninth_rejected = false;
    try {
        (void) llama_region_ring_parse_apply_wide_layout(
            eight_spec + ",G7,P1", 72);
    } catch (const std::runtime_error &) {
        ninth_rejected = true;
    }
    check(ninth_rejected, "forced layout accepted more than eight cycles");

    // Consecutive NPU layers are a single logical Phone Region, not
    // three PC->Phone round trips. The Qwen3-32B G7,P3 case is 64 layers:
    // 54 GPU layers and 10 Phone layers across eight cycles.
    const std::string multi_phone_spec =
        "G7,P3,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G5,P1";
    const auto multi_phone =
        llama_region_ring_parse_apply_wide_layout(multi_phone_spec, 64);
    const auto multi_counts = llama_region_ring_layer_counts(multi_phone);
    check(multi_phone.size() == 16 &&
              multi_counts[1] == 54 && multi_counts[2] == 10 &&
              multi_phone[1].layer_begin == 7 &&
              multi_phone[1].layer_end == 10 &&
              llama_region_ring_apply_topology_compatible(multi_phone, 64),
          "G7,P3 forced full-layer NPU Region rejected");

    // Forced CPU-final: 8 GPU+CPU cycles with no Phone Region.
    const std::string pc_spec =
        "G7,C1,G7,C1,G7,C1,G7,C1,G7,C1,G7,C1,G7,C1,G7,C1";
    const auto pc = llama_region_ring_parse_apply_wide_layout(pc_spec, 64);
    const auto pc_counts = llama_region_ring_layer_counts(pc);
    check(pc.size() == 16 && pc_counts[0] == 8 &&
              pc_counts[1] == 56 && pc_counts[2] == 0 &&
              pc.back().device == llama_region_ring_device::CPU &&
              llama_region_ring_apply_topology_compatible(pc, 64),
          "G7,C1 x8 CPU-final layer ownership is incorrect");
    check(llama_region_ring_layout_string(pc) == pc_spec,
          "CPU-final layout serialization changed");

    // A mixed NPU/Phone chain may terminate on PC CPU.
    const std::string mixed_spec =
        "G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,C1";
    const auto mixed = llama_region_ring_parse_apply_wide_layout(
        mixed_spec, 64);
    check(mixed.size() == 16 &&
              mixed.back().device == llama_region_ring_device::CPU &&
              llama_region_ring_apply_topology_compatible(mixed, 64),
          "mixed Phone-to-CPU final topology rejected");

    // An explicit trailing GPU-only Region is allowed after an earlier Cycle.
    const auto gpu_tail = llama_region_ring_parse_apply_wide_layout(
        "G7,P1,G56", 64);
    check(llama_region_ring_apply_topology_compatible(gpu_tail, 64) &&
              gpu_tail.back().device == llama_region_ring_device::GPU,
          "forced GPU-final tail rejected");
    const std::vector<llama_region_ring_region> only_gpu {
        {llama_region_ring_device::GPU, 0, 64}
    };
    check(!llama_region_ring_apply_topology_compatible(only_gpu, 64),
          "degenerate GPU-only layout was accepted");
}


static void test_model_aware_default_layout() {
    const auto dense = llama_region_ring_parse("", 40);
    check(llama_region_ring_layout_string(dense) ==
          "G4,C10,C2P1,P8,P2C1,G4,C7,P5",
          "40-layer Dense baseline changed");
    check(llama_region_ring_directional_topology_compatible(dense, 40),
          "40-layer Dense baseline is not an executable directional ring");

    // The implicit baseline must become a pure Full G/C/P ring with Arena
    // Stream enabled, without changing the legacy or explicit Tensor layout.
    const auto full = llama_region_ring_full_only_baseline(dense, 40);
    check(llama_region_ring_layout_string(full) ==
          "G4,C11,P9,G4,C7,P5",
          "40-layer Full-only Stream baseline is incorrect");
    check(!llama_region_ring_has_directional_stages(full) &&
          llama_region_ring_apply_topology_compatible(full, 40),
          "Full-only Stream baseline violates apply-wide topology");

    // Check from_env() itself, since the Planner reads the baseline BEFORE
    // applying forced XC/XG/XP. Preserve inherited environment for other tests.
    const char * stream_key =
        "LLAMA_HYBRID_REGION_RING_PHONE_RETURN_STREAM";
    const char * layout_key = "LLAMA_HYBRID_REGION_RING_LAYOUT";
    const char * old_stream = std::getenv(stream_key);
    const char * old_layout = std::getenv(layout_key);
    const std::string saved_stream =
        old_stream != nullptr ? old_stream : "";
    const std::string saved_layout =
        old_layout != nullptr ? old_layout : "";
    const bool had_stream = old_stream != nullptr;
    const bool had_layout = old_layout != nullptr;
    const auto set_env = [&](const char * name, const char * value) {
#ifdef _WIN32
        const int rc = _putenv_s(name, value != nullptr ? value : "");
#else
        const int rc = value != nullptr ?
            setenv(name, value, 1) : unsetenv(name);
#endif
        check(rc == 0, "unable to configure Stream baseline test env");
    };
    const auto restore = [&]() {
        set_env(stream_key, had_stream ? saved_stream.c_str() : nullptr);
        set_env(layout_key, had_layout ? saved_layout.c_str() : nullptr);
    };
    try {
        set_env(layout_key, nullptr);
        set_env(stream_key, "1");
        check(llama_region_ring_layout_string(
                  llama_region_ring_from_env(40)) ==
                  "G4,C11,P9,G4,C7,P5",
              "Stream from_env did not select compatible Full baseline");
        set_env(stream_key, "0");
        check(llama_region_ring_layout_string(
                  llama_region_ring_from_env(40)) ==
                  "G4,C10,C2P1,P8,P2C1,G4,C7,P5",
              "legacy from_env baseline was unexpectedly changed");
        set_env(stream_key, "1");
        set_env(layout_key, "G4,C10,C2P1,P8,P2C1,G4,C7,P5");
        check(llama_region_ring_has_directional_stages(
                  llama_region_ring_from_env(40)),
              "explicit directional override was silently converted");
    } catch (...) {
        restore();
        throw;
    }
    restore();

    // A generic baseline must cover the actual model depth, end on Phone,
    // and satisfy all full-stage runtime topology constraints.
    for (int layers : {8, 12, 28, 32, 64, 80, 96}) {
        const auto regions = llama_region_ring_parse("", layers);
        const auto counts = llama_region_ring_layer_counts(regions);
        check(counts[0] + counts[1] + counts[2] == layers,
              "automatic Ring baseline did not cover all model layers");
        check(!llama_region_ring_has_directional_stages(regions),
              "generic Ring fallback must contain only full regions");
        check(llama_region_ring_apply_topology_compatible(regions, layers),
              "automatic Ring baseline violates runtime stage constraints");
        check(regions.back().device == llama_region_ring_device::PHONE,
              "automatic Ring baseline must end on Phone");
    }

    // Explicit overrides must remain strict, even if they have stale counts.
    bool rejected = false;
    try {
        (void) llama_region_ring_parse(
            "G4,C7,P5,G4,C7,P5,G3,C8,P5", 40);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected, "stale explicit layout was silently accepted");
}

static void test_directional_layout() {
    const char * one_pair =
        "G4,C6,C2P1,P4,P2C1,G4,C7,P5,G3,C8,P5";
    const auto regions =
        llama_region_ring_parse(one_pair, 48);

    check(llama_region_ring_has_directional_stages(regions),
          "directional layout did not expose boundary stages");
    check(llama_region_ring_directional_topology_compatible(regions, 48),
          "valid directional topology rejected");
    check(regions.size() == 11,
          "one-pair directional layout stage count");
    check(regions[2].kind == llama_region_ring_stage_kind::C2P &&
          regions[2].layer_begin == 10 &&
          regions[2].layer_end == 11,
          "C2P boundary placement is wrong");
    check(regions[4].kind == llama_region_ring_stage_kind::P2C &&
          regions[4].layer_begin == 15 &&
          regions[4].layer_end == 16,
          "P2C boundary placement is wrong");
    check(regions[2].device == llama_region_ring_device::PHONE &&
          regions[4].device == llama_region_ring_device::PHONE,
          "directional stages must use the existing Meta/Phone executor");

    const auto counts = llama_region_ring_layer_counts(regions);
    check(counts == std::array<int, 3>{21, 11, 14},
          "directional full-layer counts are wrong");
    check(llama_region_ring_directional_layer_count(regions) == 2,
          "directional layer count is wrong");
    check(llama_region_ring_layout_string(regions) == one_pair,
          "directional layout serialization changed");

    // Multiple independent handoff pairs are legal; each boundary remains
    // exactly one layer while the surrounding full regions choose their size.
    const char * multi_pair =
        "G4,C6,C2P1,P4,P2C1,G4,C6,C2P1,P4,P2C1,G3,C7,C2P1,P5";
    const auto multi =
        llama_region_ring_parse(multi_pair, 48);
    check(multi.size() == 14,
          "multi-pair directional layout stage count");
    check(llama_region_ring_directional_layer_count(multi) == 5,
          "multi-pair boundary layer count");
    check(llama_region_ring_layout_string(multi) == multi_pair,
          "multi-pair layout serialization changed");

    bool wide_boundary_rejected = false;
    try {
        (void) llama_region_ring_parse(
            "G4,C5,C2P2,P4,P2C1,G4,C7,P5,G3,C8,P5", 48);
    } catch (const std::runtime_error &) {
        wide_boundary_rejected = true;
    }
    check(wide_boundary_rejected,
          "multi-layer C2P boundary was accepted");

    bool bad_direction_rejected = false;
    try {
        (void) llama_region_ring_parse(
            "G4,C6,P2C1,P4,C2P1,G4,C7,P5,G3,C8,P5", 48);
    } catch (const std::runtime_error &) {
        bad_direction_rejected = true;
    }
    check(bad_direction_rejected,
          "reversed directional boundary topology was accepted");

    // The scheduler still has only CPU/GPU/PHONE physical queues. C2P and P2C
    // must be claimable from the Phone/Meta queue, not from a new worker.
    llama_region_ring_ready ready(regions, 64, 64);
    const auto g = ready.try_take(llama_region_ring_device::GPU);
    check(g && g->region == 0, "directional scheduler missing initial GPU");
    ready.complete(*g);
    const auto cpu = ready.try_take(llama_region_ring_device::CPU);
    check(cpu && cpu->region == 1, "directional scheduler missing CPU stage");
    ready.complete(*cpu);
    const auto c2p = ready.try_take(llama_region_ring_device::PHONE);
    check(c2p && c2p->region == 2,
          "C2P did not route through the Meta/Phone executor");
    ready.complete(*c2p);
    const auto phone = ready.try_take(llama_region_ring_device::PHONE);
    check(phone && phone->region == 3,
          "Phone region did not follow C2P");
    ready.complete(*phone);
    const auto p2c = ready.try_take(llama_region_ring_device::PHONE);
    check(p2c && p2c->region == 4,
          "P2C did not route through the Meta/Phone executor");
}



static void test_general_topology() {
    const auto two_cycle_tail = llama_region_ring_parse(
        "G4,C6,P8,G4,C6,P8,G4,C8",48,true);
    check(two_cycle_tail.size() == 8,
          "two-cycle PC tail stage count");
    check(llama_region_ring_apply_topology_compatible(two_cycle_tail,48),
          "two-cycle PC tail must be supported");
    check(two_cycle_tail.back().device == llama_region_ring_device::CPU,
          "GPU/CPU tail must end on CPU");
    check(llama_region_ring_layer_counts(two_cycle_tail) ==
          std::array<int,3>{20,12,16},
          "two-cycle PC tail device totals");
    check(llama_region_ring_layout_string(two_cycle_tail) ==
          "G4,C6,P8,G4,C6,P8,G4,C8",
          "two-cycle tail Plan serialization");
    const auto gpu_tail = llama_region_ring_parse(
        "G4,C6,P8,G4,C6,P8,G12",48,true);
    check(gpu_tail.back().device == llama_region_ring_device::GPU,
          "GPU-only tail owner");
    check(llama_region_ring_apply_topology_compatible(gpu_tail,48),
          "GPU-only tail compatible");
    const auto phone_last = llama_region_ring_parse(
        "G4,C7,P5,G4,C7,P5,G3,C8,P5",48,true);
    check(llama_region_ring_apply_topology_compatible(phone_last,48),
          "original topology remains compatible");
    bool legacy_rejected = false;
    try {
        (void) llama_region_ring_parse(
            "G4,C6,P8,G4,C6,P8,G4,C8",48);
    } catch (const std::exception &) {
        legacy_rejected = true;
    }
    check(legacy_rejected,
          "legacy fixed Ring must still reject PC tail");
    bool invalid_rejected = false;
    try {
        (void) llama_region_ring_parse(
            "G4,C6,P8,G4,C6,P8,C12",48,true);
    } catch (const std::exception &) {
        invalid_rejected = true;
    }
    check(invalid_rejected,
          "general Ring must reject a CPU tail without a GPU stage");
}

static void test_apply_safe_compatibility() {
    const auto baseline = llama_region_ring_parse("", 48);
    check(llama_region_ring_apply_safe_phone_shape(baseline),
          "baseline must satisfy the apply-safe Phone shape");
    check(llama_region_ring_apply_safe_compatible(baseline,baseline),
          "baseline must be compatible with itself");
    check(llama_region_ring_layout_string(baseline) ==
          "G4,C7,P5,G4,C7,P5,G3,C8,P5",
          "canonical Ring encoding has changed");

    // Reassign exactly one CUDA layer between the first two PC windows;
    // Phone L11..15, L27..31, L43..47 and aggregate CUDA11 stay unchanged.
    const auto safe = llama_region_ring_parse(
        "G3,C8,P5,G5,C6,P5,G3,C8,P5",48);
    check(llama_region_ring_apply_safe_phone_shape(safe),
          "safe candidate changed the Phone regions");
    check(llama_region_ring_apply_safe_compatible(baseline,safe),
          "safe CPU/CUDA shift rejected");
    check(llama_region_ring_layout_string(safe) ==
          "G3,C8,P5,G5,C6,P5,G3,C8,P5",
          "safe candidate serialized incorrectly");

    const auto different_gpu_total = llama_region_ring_parse(
        "G3,C8,P5,G4,C7,P5,G3,C8,P5",48);
    check(!llama_region_ring_apply_safe_compatible(
            baseline,different_gpu_total),
          "candidate silently reduced CUDA weight count");
    const auto moved_phone = llama_region_ring_parse(
        "G4,C8,P5,G4,C6,P5,G3,C8,P5",48);
    check(!llama_region_ring_apply_safe_phone_shape(moved_phone),
          "moved Phone region passed fixed-graph check");
    check(!llama_region_ring_apply_safe_compatible(baseline,moved_phone),
          "moved Phone region passed compatibility check");
    const auto tail_or_different_cycles = llama_region_ring_parse(
        "G6,C11,P7,G5,C11,P8",48);
    check(!llama_region_ring_apply_safe_compatible(
            baseline,tail_or_different_cycles),
          "two-cycle alternative passed safe-apply constraints");
    check(!llama_region_ring_apply_safe_phone_shape(
            tail_or_different_cycles),
          "two-cycle alternative passed fixed Phone shape");
}

static void test_dependencies() {
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 358, 128);
    check(ready.n_chunks() == 3, "358 tokens must form 3 chunks");
    check(ready.n_regions() == 9, "expected 9 regions");

    std::vector<std::vector<int>> finished(9, std::vector<int>(3, 0));
    size_t completed = 0;
    while (ready.has_ready()) {
        const auto job = ready.take();
        check(job.has_value(), "has_ready but take returned no task");
        check(job->region < finished.size() &&
              job->chunk < finished[job->region].size(),
              "queued task has an out-of-bounds region or chunk");
        check(job->token_begin == (int) job->chunk * 128,
              "task token offset is wrong");
        check(job->n_tokens == (job->chunk == 2 ? 102 : 128),
              "task chunk size is wrong");
        if (job->region > 0) {
            check(finished[job->region - 1][job->chunk] == 1,
                  "downstream region ran before upstream completed");
        }
        if (job->chunk > 0) {
            check(finished[job->region][job->chunk - 1] == 1,
                  "KV chunk was scheduled out of order");
        }
        check(finished[job->region][job->chunk] == 0,
              "task was scheduled more than once");
        finished[job->region][job->chunk] = 1;
        ready.complete(*job);
        ++completed;
    }
    check(completed == 27, "9 regions x 3 chunks should execute 27 tasks");
    check(ready.all_done(), "scheduler drained before all tasks completed");
    check(!ready.take().has_value(), "scheduler returned a task after drain");
}

static void test_deferred_p2c_join_scheduler() {
    // A deferred producer has completed enough causal work to let the next
    // chunk of the same Region run, but its downstream activation does not
    // exist until the asynchronous P2C join publishes complete_deferred().
    const std::vector<llama_region_ring_region> regions = {
        {llama_region_ring_device::PHONE, 0, 1},
        {llama_region_ring_device::GPU,   1, 2},
    };
    llama_region_ring_ready ready(regions, 128, 64);

    const auto p0 =
        ready.try_take(llama_region_ring_device::PHONE);
    check(p0 && p0->region == 0 && p0->chunk == 0,
          "deferred test missing Phone chunk0");
    ready.defer(*p0);
    check(ready.finished() == 0,
          "deferred producer counted as fully completed");
    check(!ready.try_take(llama_region_ring_device::GPU).has_value(),
          "deferred producer released downstream before join");

    const auto p1 =
        ready.try_take(llama_region_ring_device::PHONE);
    check(p1 && p1->region == 0 && p1->chunk == 1,
          "deferred producer did not release same-region next chunk");
    ready.defer(*p1);
    check(!ready.try_take(llama_region_ring_device::GPU).has_value(),
          "second deferred producer released downstream before join");

    // Return lane 1 may finish before lane 0. This may satisfy GPU chunk1's
    // interval input, but strict per-Region order must still keep it queued.
    ready.complete_deferred(*p1);
    check(ready.finished() == 1,
          "deferred join did not count as a completion");
    check(!ready.try_take(llama_region_ring_device::GPU).has_value(),
          "out-of-order join bypassed downstream chunk order");

    ready.complete_deferred(*p0);
    check(ready.finished() == 2,
          "first deferred join did not publish completion");

    const auto g0 =
        ready.try_take(llama_region_ring_device::GPU);
    check(g0 && g0->region == 1 && g0->chunk == 0,
          "downstream chunk0 did not release after P2C join");
    ready.complete(*g0);

    const auto g1 =
        ready.try_take(llama_region_ring_device::GPU);
    check(g1 && g1->region == 1 && g1->chunk == 1,
          "downstream chunk1 did not release after ordered predecessor");
    ready.complete(*g1);

    check(ready.all_done() && ready.finished() == 4 &&
              !ready.failed(),
          "deferred P2C scheduler did not drain cleanly");

    // Legacy bounded-slot scheduling intentionally keeps the old lifetime
    // contract and must reject split/deferred completion.
    llama_region_ring_ready bounded(regions, 128, 64, 2);
    const auto bounded_p0 =
        bounded.try_take(llama_region_ring_device::PHONE);
    check(bounded_p0.has_value(),
          "bounded deferred test missing first task");
    bool rejected = false;
    try {
        bounded.defer(*bounded_p0);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected,
          "bounded slot scheduler accepted deferred completion");
}

static void test_task_event_observer() {
    // A fixed-size sink models the production opt-in trace callback: no
    // allocations, no logging and no lock acquisition while READY is held.
    using event = llama_region_ring_task_event;
    struct observed {
        event kind = event::READY;
        size_t region = 0;
        size_t chunk = 0;
    };
    std::array<observed, 32> events {};
    size_t n_events = 0;
    const auto observer = [&](event kind, const llama_region_ring_task & task) {
        if (n_events < events.size()) {
            events[n_events++] = {kind, task.region, task.chunk};
        }
    };
    const std::vector<llama_region_ring_region> regions = {
        {llama_region_ring_device::PHONE, 0, 1},
        {llama_region_ring_device::GPU, 1, 2},
    };
    llama_region_ring_ready ready(
        regions, 4, std::vector<int> {2, 2}, 0, false, observer);
    check(n_events == 1 && events[0].kind == event::READY &&
          events[0].region == 0 && events[0].chunk == 0,
          "observer must capture initial READY inside constructor");

    const auto p0 = ready.try_take(llama_region_ring_device::PHONE);
    check(p0 && events[n_events - 1].kind == event::CLAIM,
          "observer missed first CLAIM");
    ready.defer(*p0);
    check(n_events >= 4 &&
          events[n_events - 2].kind == event::DEFER &&
          events[n_events - 1].kind == event::READY &&
          events[n_events - 1].region == 0 &&
          events[n_events - 1].chunk == 1,
          "DEFER must precede next same-Region READY");
    check(!ready.try_take(llama_region_ring_device::GPU),
          "DEFER must not publish downstream READY");

    const auto p1 = ready.try_take(llama_region_ring_device::PHONE);
    check(p1 && p1->chunk == 1, "second Phone task missing");
    ready.complete(*p1);
    ready.complete_deferred(*p0);
    const auto g0 = ready.try_take(llama_region_ring_device::GPU);
    check(g0 && g0->chunk == 0,
          "deferred join must release first downstream task");
    ready.complete(*g0);
    const auto g1 = ready.try_take(llama_region_ring_device::GPU);
    check(g1 && g1->chunk == 1,
          "downstream second Chunk must respect KV order");
    ready.complete(*g1);
    check(ready.all_done(), "observer changed scheduler completion");

    std::array<std::array<int, 2>, 2> ready_seen {};
    std::array<std::array<int, 2>, 2> claim_seen {};
    std::array<std::array<int, 2>, 2> complete_seen {};
    int defer_seen = 0;
    for (size_t i = 0; i < n_events; ++i) {
        const auto & e = events[i];
        check(e.region < 2 && e.chunk < 2, "observer emitted invalid task");
        switch (e.kind) {
            case event::READY:    ++ready_seen[e.region][e.chunk]; break;
            case event::CLAIM:    ++claim_seen[e.region][e.chunk]; break;
            case event::DEFER:    ++defer_seen; break;
            case event::COMPLETE: ++complete_seen[e.region][e.chunk]; break;
            case event::FAIL:     check(false, "unexpected observer FAIL"); break;
        }
    }
    check(n_events == 13 && defer_seen == 1,
          "observer emitted unexpected event count");
    for (size_t r = 0; r < 2; ++r) {
        for (size_t c = 0; c < 2; ++c) {
            check(ready_seen[r][c] == 1 &&
                  claim_seen[r][c] == 1 &&
                  complete_seen[r][c] == 1,
                  "observer did not report exactly one lifecycle per task");
        }
    }

    std::array<observed, 3> fail_events {};
    size_t fail_count = 0;
    llama_region_ring_ready failure(
        {{llama_region_ring_device::PHONE, 0, 1}},
        2, 2, 0, false,
        [&](event kind, const llama_region_ring_task & task) {
            if (fail_count < fail_events.size()) {
                fail_events[fail_count++] = {kind, task.region, task.chunk};
            }
        });
    const auto first = failure.try_take(llama_region_ring_device::PHONE);
    check(first.has_value(), "failure observer missing initial task");
    failure.fail(*first);
    check(failure.failed() && fail_count == 3 &&
          fail_events[2].kind == event::FAIL,
          "observer failed to capture FAILED task");
}

static void test_duplicate_completion() {
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 256, 128);
    const auto first = ready.take();
    check(first.has_value(), "first task was not available");
    check(first->region == 0 && first->chunk == 0,
          "unexpected first task");
    check(!ready.has_ready(), "another task became ready too early");
    ready.complete(*first);
    check(ready.queue_size(llama_region_ring_device::GPU) == 1,
          "GPU chunk 1 was not queued");
    check(ready.queue_size(llama_region_ring_device::CPU) == 1,
          "CPU chunk 0 was not queued");
    bool rejected = false;
    try {
        ready.complete(*first);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected, "duplicate task completion was accepted");
}


static void test_device_fifo_simulation() {
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 358, 64);
    check(ready.n_chunks() == 6, "358 tokens must form 6 chunks at 64");
    check(!ready.try_take(llama_region_ring_device::CPU).has_value(),
          "CPU started before GPU produced an input");
    check(!ready.try_take(llama_region_ring_device::PHONE).has_value(),
          "Phone started before CPU produced an input");

    std::vector<std::vector<int>> done(9, std::vector<int>(6, 0));
    const std::array<llama_region_ring_device, 3> devices = {
        llama_region_ring_device::CPU,
        llama_region_ring_device::GPU,
        llama_region_ring_device::PHONE,
    };
    size_t executed = 0;
    while (!ready.all_done()) {
        bool progressed = false;
        for (auto device : devices) {
            const auto job = ready.try_take(device);
            if (!job) {
                continue;
            }
            check(regions[job->region].device == device,
                  "device FIFO returned another device's task");
            check(job->chunk < 6 && job->region < 9, "task index out of range");
            check(job->token_begin == (int) job->chunk * 64,
                  "device FIFO task token offset is wrong");
            check(job->n_tokens == (job->chunk == 5 ? 38 : 64),
                  "device FIFO task token size is wrong");
            check(done[job->region][job->chunk] == 0, "duplicate FIFO claim");
            check(job->region == 0 || done[job->region - 1][job->chunk] == 1,
                  "FIFO crossed unfinished upstream region");
            check(job->chunk == 0 || done[job->region][job->chunk - 1] == 1,
                  "FIFO violated per-region KV chunk order");
            done[job->region][job->chunk] = 1;
            ready.complete(*job);
            ++executed;
            progressed = true;
        }
        check(progressed, "device FIFO simulation deadlocked");
    }
    check(executed == 54, "expected exactly 54 Region x Chunk tasks");
    check(ready.finished() == 54 && !ready.failed(), "FIFO did not drain cleanly");
    for (auto device : devices) {
        check(!ready.try_take(device).has_value(), "task available after FIFO drain");
    }
}

static void test_parallel_scheduler_only() {
    // Mock workers exercise only the header-level dependency scheduler.
    // No GGML graph is executed concurrently in Step 1.
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 358, 64);
    std::array<std::atomic<int>, 54> seen{};
    std::atomic<int> completed{0};
    std::atomic<int> errors{0};
    const std::array<llama_region_ring_device, 3> devices = {
        llama_region_ring_device::CPU,
        llama_region_ring_device::GPU,
        llama_region_ring_device::PHONE,
    };
    std::array<std::thread, 3> workers;
    for (size_t i = 0; i < workers.size(); ++i) {
        const auto device = devices[i];
        workers[i] = std::thread([&, device] {
            try {
                while (const auto job = ready.wait_take(device)) {
                    const size_t index = job->region * 6 + job->chunk;
                    const bool in_range = job->region < regions.size() &&
                                          job->chunk < 6;
                    const bool correct_device =
                        in_range && regions[job->region].device == device;
                    const bool upstream_done = in_range &&
                        (job->region == 0 ||
                         seen[(job->region - 1) * 6 + job->chunk].load() == 1);
                    const bool kv_ordered = in_range &&
                        (job->chunk == 0 ||
                         seen[job->region * 6 + job->chunk - 1].load() == 1);
                    if (!in_range || !correct_device || !upstream_done ||
                        !kv_ordered || seen[index].exchange(1) != 0) {
                        ++errors;
                        ready.fail(*job);
                        return;
                    }
                    ready.complete(*job);
                    ++completed;
                }
            } catch (...) {
                ++errors;
                ready.cancel();
            }
        });
    }
    for (auto & worker : workers) {
        worker.join();
    }
    check(errors.load() == 0, "concurrent mock workers violated an invariant");
    check(completed.load() == 54, "concurrent mock workers lost tasks");
    check(ready.all_done() && !ready.failed(),
          "concurrent scheduler did not drain all tasks");
}

static void test_failure_and_wakeup() {
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 128, 64);
    const auto first = ready.try_take(llama_region_ring_device::GPU);
    check(first.has_value(), "failed to claim initial GPU task");
    ready.fail(*first);
    check(ready.failed() && !ready.has_ready(),
          "failed scheduler still exposes READY tasks");
    check(!ready.try_take(llama_region_ring_device::CPU).has_value(),
          "failed scheduler allowed another task to be claimed");
    check(!ready.wait_take(llama_region_ring_device::GPU).has_value(),
          "waiter did not exit after failure");
    bool rejected = false;
    try {
        ready.complete(*first);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected, "failed task was incorrectly accepted as completed");

    llama_region_ring_ready cancelled(regions, 128, 64);
    std::atomic<bool> woke{false};
    std::thread waiter([&] {
        woke.store(!cancelled.wait_take(llama_region_ring_device::PHONE));
    });
    cancelled.cancel();
    waiter.join();
    check(woke.load() && cancelled.failed(), "cancellation did not wake waiter");
}


static void test_nonuniform_interval_ready() {
    const auto regions = llama_region_ring_parse("", 48);
    std::vector<int> chunks;
    chunks.reserve(regions.size());
    for (const auto & r : regions) {
        chunks.push_back(
            r.device == llama_region_ring_device::GPU ? 16 :
            r.device == llama_region_ring_device::CPU ? 64 : 128);
    }

    llama_region_ring_ready ready(regions, 358, chunks, 0);
    check(ready.n_chunks(0) == 23, "GPU X16 chunk count is wrong");
    check(ready.n_chunks(1) == 6, "CPU X64 chunk count is wrong");
    check(ready.n_chunks(2) == 3, "Phone X128 chunk count is wrong");

    // C[0,64) gathers four G16 intervals.
    for (int i = 0; i < 3; ++i) {
        const auto g = ready.try_take(llama_region_ring_device::GPU);
        check(g && g->region == 0 && g->chunk == (size_t) i,
              "missing early GPU interval");
        ready.complete(*g);
        check(!ready.try_take(llama_region_ring_device::CPU).has_value(),
              "CPU gather released before four G16 intervals");
    }
    const auto g3 = ready.try_take(llama_region_ring_device::GPU);
    check(g3 && g3->region == 0 && g3->chunk == 3,
          "missing fourth GPU interval");
    ready.complete(*g3);
    const auto c0 = ready.try_take(llama_region_ring_device::CPU);
    check(c0 && c0->region == 1 && c0->chunk == 0 &&
              c0->token_begin == 0 && c0->n_tokens == 64,
          "CPU X64 gather did not become READY");
    ready.complete(*c0);

    // P[0,128) needs two C64 intervals.
    check(!ready.try_take(llama_region_ring_device::PHONE).has_value(),
          "Phone gather released after only one C64 interval");
    for (int i = 4; i < 8; ++i) {
        const auto g = ready.try_take(llama_region_ring_device::GPU);
        check(g && g->region == 0 && g->chunk == (size_t) i,
              "missing GPU interval for C[64,128)");
        ready.complete(*g);
    }
    const auto c1 = ready.try_take(llama_region_ring_device::CPU);
    check(c1 && c1->region == 1 && c1->chunk == 1,
          "second CPU X64 gather missing");
    ready.complete(*c1);
    const auto p0 = ready.try_take(llama_region_ring_device::PHONE);
    check(p0 && p0->region == 2 && p0->chunk == 0 &&
              p0->token_begin == 0 && p0->n_tokens == 128,
          "Phone X128 gather did not become READY");
    ready.complete(*p0);

    // One P128 interval covers eight G16 intervals in the next cycle. KV order
    // makes only region-3 chunk 0 eligible, but the per-device GPU FIFO still
    // contains region-0 chunk 8, which was queued earlier. Fan-out therefore
    // adds a second READY GPU task; it must not jump ahead of older FIFO work.
    check(ready.queue_size(llama_region_ring_device::GPU) == 2,
          "P128 fan-out did not enqueue next-cycle G16 behind existing GPU work");

    const auto older_g = ready.try_take(llama_region_ring_device::GPU);
    check(older_g && older_g->region == 0 && older_g->chunk == 8,
          "GPU FIFO did not preserve older same-cycle work");
    ready.complete(*older_g);

    const auto next_g = ready.try_take(llama_region_ring_device::GPU);
    check(next_g && next_g->region == 3 && next_g->chunk == 0 &&
              next_g->n_tokens == 16,
          "P128 fan-out task was not reachable after older GPU FIFO work");

    // Run a fresh READY_V2 instance all the way to drain and independently
    // verify every claimed consumer sees complete upstream interval coverage.
    llama_region_ring_ready drain(regions, 358, chunks, 0);
    std::vector<std::vector<uint8_t>> done(regions.size());
    size_t expected_tasks = 0;
    for (size_t r = 0; r < regions.size(); ++r) {
        done[r].assign(drain.n_chunks(r), 0);
        expected_tasks += drain.n_chunks(r);
    }
    check(expected_tasks == drain.total_tasks(),
          "READY_V2 total task count mismatch");

    const std::array<llama_region_ring_device, 3> devices = {
        llama_region_ring_device::CPU,
        llama_region_ring_device::GPU,
        llama_region_ring_device::PHONE,
    };
    size_t completed = 0;
    while (!drain.all_done()) {
        bool progressed = false;
        for (const auto dev : devices) {
            const auto task = drain.try_take(dev);
            if (!task) {
                continue;
            }
            check(regions[task->region].device == dev,
                  "READY_V2 returned task to wrong device");
            check(task->chunk < done[task->region].size(),
                  "READY_V2 task index out of range");
            check(task->chunk == 0 ||
                      done[task->region][task->chunk - 1] == 1,
                  "READY_V2 violated strict per-region KV order");

            if (task->region > 0) {
                const size_t up = task->region - 1;
                const int db = task->token_begin;
                const int de = db + task->n_tokens;
                for (size_t uc = 0; uc < done[up].size(); ++uc) {
                    const int ub = (int) uc * chunks[up];
                    const int ue = std::min(358, ub + chunks[up]);
                    if (std::min(ue, de) > std::max(ub, db)) {
                        check(done[up][uc] == 1,
                              "READY_V2 exposed incomplete upstream interval");
                    }
                }
            }

            check(done[task->region][task->chunk] == 0,
                  "READY_V2 duplicate task claim");
            done[task->region][task->chunk] = 1;
            drain.complete(*task);
            ++completed;
            progressed = true;
        }
        check(progressed, "READY_V2 nonuniform drain deadlocked");
    }
    check(completed == expected_tasks &&
              drain.finished() == expected_tasks &&
              !drain.failed(),
          "READY_V2 nonuniform scheduler did not drain cleanly");

    bool bounded_rejected = false;
    try {
        llama_region_ring_ready invalid(regions, 358, chunks, 2);
        (void) invalid;
    } catch (const std::runtime_error &) {
        bounded_rejected = true;
    }
    check(bounded_rejected,
          "legacy bounded slots accepted nonuniform chunks");
}

static void test_dynamic_slot_pool() {
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 358, 64, 2);
    check(ready.slot_pool_size() == 2, "dynamic slot pool not enabled");

    const auto first = ready.try_take(llama_region_ring_device::GPU);
    check(first && first->region == 0 && first->chunk == 0, "GPU R0C0 unavailable");
    check(first->input_slot == -1 && first->output_slot >= 0,
          "R0C0 did not receive a dynamic output lease");
    const int first_slot = first->output_slot;
    check(ready.live_output_slots() == 1, "R0C0 output lease not reserved");
    ready.complete(*first);
    const auto second = ready.try_take(llama_region_ring_device::GPU);
    check(second && second->region == 0 && second->chunk == 1, "GPU R0C1 unavailable");
    check(second->output_slot >= 0 && second->output_slot != first_slot,
          "R0C1 reused a live output slot");
    ready.complete(*second);
    check(ready.live_output_slots() == 2, "expected two R0 output slots in use");
    check(!ready.try_take(llama_region_ring_device::GPU).has_value(),
          "R0C2 overwrote R0C0 before R1 consumed it");

    const auto cpu = ready.try_take(llama_region_ring_device::CPU);
    check(cpu && cpu->region == 1 && cpu->chunk == 0, "CPU R1C0 unavailable");
    check(cpu->input_slot == first_slot && cpu->output_slot >= 0,
          "CPU did not inherit the producer's dynamic slot lease");
    check(ready.live_output_slots() == 3,
          "CPU must retain the reading upstream slot while producing its own output");
    ready.complete(*cpu);
    const auto resumed = ready.try_take(llama_region_ring_device::GPU);
    check(resumed && resumed->region == 0 && resumed->chunk == 2,
          "R0C2 did not resume after downstream released the credit");
    check(resumed->output_slot >= 0,
          "R0C2 did not acquire a freed slot dynamically");
    ready.complete(*resumed);

    // In single-thread execution a blocked queue head must not block
    // other ready regions on that device. All 54 tasks should drain.
    size_t completed = 4;
    const std::array<llama_region_ring_device, 3> devices = {
        llama_region_ring_device::CPU,
        llama_region_ring_device::GPU,
        llama_region_ring_device::PHONE,
    };
    while (!ready.all_done()) {
        bool progress = false;
        for (const auto device : devices) {
            if (auto task = ready.try_take(device)) {
                ready.complete(*task);
                ++completed;
                progress = true;
            }
        }
        check(progress, "credit blocked all devices without a running task");
    }
    check(completed == 54 && !ready.failed(), "dynamic slot pool lost tasks");
    check(ready.live_output_slots() == 0, "credits remained after full drain");
}

static void test_window_parallel_mock_workers() {
    // Tests dynamic slot leases plus READY/WRITING/READING/FREE wakeups.
    // NO concurrent llama.cpp or GGML graphs are executed here.
    const auto regions = llama_region_ring_parse("", 48);
    llama_region_ring_ready ready(regions, 358, 64, 2);
    const std::array<llama_region_ring_device, 3> devices = {
        llama_region_ring_device::CPU,
        llama_region_ring_device::GPU,
        llama_region_ring_device::PHONE,
    };
    std::array<std::atomic<int>, 54> done{};
    std::atomic<int> failures{0};
    std::array<std::thread, 3> workers;
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, dev = devices[i]] {
            try {
                while (auto task = ready.wait_take(dev)) {
                    if (task->region >= regions.size() || task->chunk >= 6) {
                        ++failures;
                        ready.fail(*task);
                        return;
                    }
                    const size_t index = task->region * 6 + task->chunk;
                    const bool valid =
                        regions[task->region].device == dev &&
                        (task->region == 0 ||
                         done[(task->region - 1) * 6 + task->chunk].load() == 1) &&
                        (task->chunk == 0 ||
                         done[task->region * 6 + task->chunk - 1].load() == 1);
                    if (!valid || done[index].exchange(1) != 0) {
                        ++failures;
                        ready.fail(*task);
                        return;
                    }
                    ready.complete(*task);
                }
            } catch (...) {
                ++failures;
                ready.cancel();
            }
        });
    }
    for (auto & worker : workers) {
        worker.join();
    }
    check(failures.load() == 0, "concurrent slot-pool credit mock failed");
    check(ready.all_done() && ready.finished() == 54, "window mock did not finish");
    check(ready.live_output_slots() == 0, "window mock leaked output credits");
}

static void test_window_failure_wakes_workers() {
    // A real threaded scheduler must wake blocked CPU/PHONE workers when a
    // different device fails. Keep the same 2-slot backpressure as prefill.
    const auto regions = llama_region_ring_parse("", 48);
    const std::array<llama_region_ring_device, 3> devices = {
        llama_region_ring_device::CPU,
        llama_region_ring_device::GPU,
        llama_region_ring_device::PHONE,
    };
    for (int iteration = 0; iteration < 12; ++iteration) {
        llama_region_ring_ready ready(regions, 358, 64, 2);
        std::atomic<int> injected{0};
        std::atomic<int> errors{0};
        std::array<std::thread, 3> workers;
        for (size_t i = 0; i < workers.size(); ++i) {
            const auto device = devices[i];
            workers[i] = std::thread([&, device] {
                try {
                    while (const auto task = ready.wait_take(device)) {
                        if (device == llama_region_ring_device::GPU &&
                            task->region == 0 && task->chunk == 0) {
                            ++injected;
                            ready.fail(*task);
                            return;
                        }
                        if (ready.failed()) {
                            // Simulates an already-claimed task that is
                            // cancelled before entering the backend gate.
                            ready.fail(*task);
                            return;
                        }
                        ready.complete(*task);
                        std::this_thread::yield();
                    }
                } catch (...) {
                    ++errors;
                    ready.cancel();
                }
            });
        }
        for (auto & worker : workers) {
            worker.join();
        }
        check(errors.load() == 0, "failure worker threw during cancellation");
        check(injected.load() == 1, "exactly one injected GPU failure expected");
        check(ready.failed() && !ready.all_done(),
              "injected GPU failure was not propagated");
        for (const auto device : devices) {
            check(!ready.wait_take(device).has_value(),
                  "failed scheduler did not release a blocked worker");
        }
    }
}

static void test_gpu_same_bank_lifetime_scheduler() {
    // Three GPU Regions isolate the rolling two-Bank lifetime rule:
    // rank0(A) and rank1(B) may interleave, while rank2(A) must wait for
    // rank0(A) to drain before Bank A can be reused.
    const std::vector<llama_region_ring_region> regions = {
        {llama_region_ring_device::GPU, 0, 1},
        {llama_region_ring_device::GPU, 1, 2},
        {llama_region_ring_device::GPU, 2, 3},
    };
    llama_region_ring_ready ready(regions, 32, 16, 0, true);

    const auto r0c0 =
        ready.try_take(llama_region_ring_device::GPU);
    check(r0c0 && r0c0->region == 0 && r0c0->chunk == 0,
          "rank0 chunk0 missing");
    ready.complete(*r0c0);
    check(!ready.region_done(0),
          "rank0 reported drained before all chunks completed");

    const auto r1c0 =
        ready.try_take(llama_region_ring_device::GPU);
    check(r1c0 && r1c0->region == 1 && r1c0->chunk == 0,
          "rank1/B was incorrectly blocked by rank0/A");
    ready.complete(*r1c0);

    // rank2/A is input-ready now, but Bank A still belongs to rank0 because
    // rank0 chunk1 remains unfinished. The scheduler must continue rank0.
    const auto r0c1 =
        ready.try_take(llama_region_ring_device::GPU);
    check(r0c1 && r0c1->region == 0 && r0c1->chunk == 1,
          "rank2/A reused Bank A before rank0 drained");
    ready.complete(*r0c1);
    check(ready.region_done(0),
          "rank0 did not report drained after all chunks completed");

    // Bank A is now free. rank2 may start even though rank1/B still has its
    // second chunk queued.
    const auto r2c0 =
        ready.try_take(llama_region_ring_device::GPU);
    check(r2c0 && r2c0->region == 2 && r2c0->chunk == 0,
          "rank2/A did not become claimable after rank0 drained");
}

static void test_gpu_weight_two_bank_policy() {
    const std::array<size_t, 4> gpu_regions = {0, 3, 6, 9};

    // A second, partially filled GPU Chunk is sufficient for the fixed
    // two-Bank refill. Only one-Chunk prefill remains demand-loaded by
    // default; the explicit A/B override may waive that size gate.
    const auto enabled = llama_region_ring_gpu_bank_mover_enabled;
    check(!enabled(true, 5, 96, 96, false) &&
          enabled(true, 5, 97, 96, false) &&
          enabled(true, 5, 167, 96, false) &&
          enabled(true, 5, 173, 96, false) &&
          enabled(true, 5, 192, 96, false),
          "XG96 should stream with 97+ tokens, including a partial tail");
    check(!enabled(true, 5, 128, 128, false) &&
          enabled(true, 5, 129, 128, false) &&
          enabled(true, 5, 167, 128, false),
          "XG128 should stream with 129+ tokens");
    check(enabled(true, 5, 96, 96, true) &&
          enabled(true, 5, 128, 128, true),
          "explicit override should still allow a one-Chunk prefill");
    check(!enabled(true, 5, 1, 96, true) &&
          !enabled(true, 5, 1, 96, false),
          "decode must never start the mover");
    check(!enabled(true, 1, 173, 96, true) &&
          !enabled(false, 5, 173, 96, true) &&
          !enabled(true, 5, 173, 0, true),
          "override must preserve device, streaming and Chunk guards");

    check(llama_region_ring_gpu_weight_bank_for_rank(0) == 0,
          "rank0 must use Bank A");
    check(llama_region_ring_gpu_weight_bank_for_rank(1) == 1,
          "rank1 must use Bank B");
    check(llama_region_ring_gpu_weight_bank_for_rank(2) == 0,
          "rank2 must reuse Bank A");
    check(llama_region_ring_gpu_weight_bank_for_rank(3) == 1,
          "rank3 must reuse Bank B");

    const auto next0 =
        llama_region_ring_gpu_weight_next_rank(0, gpu_regions.size());
    const auto next1 =
        llama_region_ring_gpu_weight_next_rank(1, gpu_regions.size());
    const auto next2 =
        llama_region_ring_gpu_weight_next_rank(2, gpu_regions.size());
    const auto next3 =
        llama_region_ring_gpu_weight_next_rank(3, gpu_regions.size());

    check(next0 && *next0 == 2,
          "rank0 drain must refill rank2");
    check(next1 && *next1 == 3,
          "rank1 drain must refill rank3");
    check(!next2 && !next3,
          "last two GPU ranks must not refill past the Region list");
}

static void test_phone_single_graph_ready_affinity() {
    // Both regions use the same Phone device. After region0/chunk0,
    // region1/chunk0 is offered BEFORE region0/chunk1 by normal FIFO.
    const std::vector<llama_region_ring_region> regions = {
        {llama_region_ring_device::PHONE, 0, 1},
        {llama_region_ring_device::PHONE, 1, 2},
    };
    llama_region_ring_ready fifo(regions, 150, 64);
    auto first_fifo = fifo.try_take(llama_region_ring_device::PHONE);
    check(first_fifo && first_fifo->region == 0 && first_fifo->chunk == 0,
          "phone affinity baseline missing initial task");
    fifo.complete(*first_fifo);
    auto fifo_next = fifo.try_take(llama_region_ring_device::PHONE);
    check(fifo_next && fifo_next->region == 1 && fifo_next->chunk == 0,
          "default FIFO order must remain unchanged");

    llama_region_ring_ready affinity(regions, 150, 64);
    auto first = affinity.try_take(llama_region_ring_device::PHONE);
    check(first && first->region == 0 && first->chunk == 0,
          "phone affinity missing first task");
    affinity.complete(*first);
    auto preferred = affinity.wait_take(
        llama_region_ring_device::PHONE, 0, 64);
    check(preferred && preferred->region == 0 &&
          preferred->chunk == 1 && preferred->n_tokens == 64,
          "ready same-graph Phone Chunk was not preferred");
    affinity.complete(*preferred);

    // Desired region/shape is NOT ready (the final Region0 Chunk has 22
    // tokens). The scheduler must immediately choose the normal FIFO
    // task; it must never wait for an unavailable cached graph shape.
    auto fallback = affinity.wait_take(
        llama_region_ring_device::PHONE, 0, 64);
    check(fallback && fallback->region == 1 &&
          fallback->chunk == 0 && fallback->n_tokens == 64,
          "unavailable Phone preference must fall back to FIFO");
    affinity.complete(*fallback);
    auto tail = affinity.wait_take(
        llama_region_ring_device::PHONE, 0, 22);
    check(tail && tail->region == 0 &&
          tail->chunk == 2 && tail->n_tokens == 22,
          "Phone affinity must compare actual token shape");
    affinity.complete(*tail);

    while (!affinity.all_done()) {
        auto task = affinity.try_take(llama_region_ring_device::PHONE);
        check(task.has_value(), "Phone affinity left a blocked task");
        affinity.complete(*task);
    }
    check(affinity.finished() == affinity.total_tasks(),
          "Phone affinity must preserve every causal task");
}

static void test_phone_static_template_shapes() {
    const auto regions = llama_region_ring_parse(
        "G10,C1,P3,G11,C1,P1,G11,C1,P1", 40);
    const std::vector<int> widths = {16, 16, 64, 16, 16, 64, 16, 16, 64};
    std::vector<int8_t> output(358, 0);
    output.back() = 1;

    const auto shapes = llama_region_ring_phone_static_shapes(
        regions, widths, (uint32_t) output.size(), output.data());
    check(shapes.size() == 6,
          "three Phone Regions must each have full+tail templates");
    size_t canonical_count = 0;
    for (const auto & s : shapes) {
        check(s.region == 2 || s.region == 5 || s.region == 8,
              "a non-Phone Region received a Phone template");
        check(s.tokens == 64 || s.tokens == 38,
              "full and tail token shapes are incorrect");
        if (s.region != 8) {
            check(s.output_count == 0 && !s.canonical,
                  "non-terminal Phone Region must not own final logits");
        }
        if (s.canonical) {
            ++canonical_count;
            check(s.region == 8 && s.tokens == 38 &&
                  s.output_count == 1 && s.sample_begin == 320,
                  "canonical Phone tail must own the final logits");
        }
    }
    check(canonical_count == 1 && shapes.back().canonical,
          "the canonical Phone result must be built last");

    output.assign(128, 0);
    output.back() = 1;
    const auto uniform = llama_region_ring_phone_static_shapes(
        regions, widths, 128, output.data());
    check(uniform.size() == 4,
          "uniform chunks need one normal template per Phone Region and "
          "one distinct final-output template");
    check(uniform.back().region == 8 &&
          uniform.back().tokens == 64 &&
          uniform.back().output_count == 1 && uniform.back().canonical,
          "uniform final Chunk output ownership differs from interior chunks");

    const auto invalid = llama_region_ring_phone_static_shapes(
        regions, {16, 16}, 128, output.data());
    check(invalid.empty(),
          "template catalog must reject a mismatched Chunk-width vector");
}

static void test_phone_input_push_ahead() {
    const auto regions = llama_region_ring_parse_single_cycle_force("G1,C1,P1", 3);
    // Producer chunks are X=16, while Phone consumes X=64. The push queue
    // must wait for all four upstream intervals but NOT for the previous
    // Phone chunk's KV commit.
    llama_region_ring_ready ready(regions, 192, std::vector<int>{16, 16, 64},
                                   0, false, {}, true);

    auto finish_upstream = [&](int chunk) {
        const auto g = ready.try_take(llama_region_ring_device::GPU);
        check(g && g->chunk == (size_t) chunk,
              "Phone PUSH missing GPU producer");
        ready.complete(*g);
        const auto c = ready.try_take(llama_region_ring_device::CPU);
        check(c && c->chunk == (size_t) chunk,
              "Phone PUSH missing CPU producer");
        ready.complete(*c);
    };
    for (int i = 0; i < 3; ++i) {
        finish_upstream(i);
    }
    check(!ready.try_take_input_push().has_value(),
          "Phone PUSH allowed partial upstream interval");
    finish_upstream(3);
    const auto phone0 = ready.try_take(llama_region_ring_device::PHONE);
    check(phone0 && phone0->chunk == 0,
          "first Phone chunk not claimable after upstream completion");
    // Keep chunk 0 computing while the PC completes chunks 1 and 2.
    for (int i = 4; i < 12; ++i) {
        finish_upstream(i);
    }
    const auto push0 = ready.try_take_input_push();
    const auto push1 = ready.try_take_input_push();
    check(push0 && push0->chunk == 0 && push1 && push1->chunk == 1,
          "PC did not stage two Phone inputs independently of KV commit");
    check(!ready.try_take_input_push().has_value(),
          "Phone PUSH overfilled the two host landing slots");
    check(!ready.try_take(llama_region_ring_device::PHONE).has_value(),
          "Phone compute skipped same-region KV FIFO");

    ready.release_input_push(*push0);
    const auto push2 = ready.try_take_input_push();
    check(push2 && push2->chunk == 2,
          "Phone PUSH did not release its producer credit");
    ready.complete(*phone0);
    const auto phone1 = ready.try_take(llama_region_ring_device::PHONE);
    check(phone1 && phone1->chunk == 1,
          "Phone chunk 1 not scheduled after chunk 0 KV commit");
    ready.release_input_push(*push1);
    ready.complete(*phone1);
    const auto phone2 = ready.try_take(llama_region_ring_device::PHONE);
    check(phone2 && phone2->chunk == 2,
          "Phone chunk 2 not scheduled after chunk 1 KV commit");
    ready.release_input_push(*push2);
    ready.complete(*phone2);
    check(ready.all_done() && !ready.failed(),
          "Phone PUSH mock did not drain");
}

static void test_phone_input_stream_no_host_credits() {
    const auto regions = llama_region_ring_parse_single_cycle_force("G1,C1,P1", 3);
    llama_region_ring_ready ready(
        regions, 192, std::vector<int>{16, 16, 64},
        0, false, {}, true, true);
    // Upstream token dependencies must be preserved even without credits.
    for (int i = 0; i < 3; ++i) {
        const auto g = ready.try_take(llama_region_ring_device::GPU);
        check(g.has_value(), "stream GPU producer missing");
        ready.complete(*g);
        const auto c = ready.try_take(llama_region_ring_device::CPU);
        check(c.has_value(), "stream CPU producer missing");
        ready.complete(*c);
    }
    check(!ready.try_take_input_push().has_value(),
          "stream PUSH bypassed an incomplete upstream token interval");
    for (int i = 3; i < 12; ++i) {
        const auto g = ready.try_take(llama_region_ring_device::GPU);
        check(g.has_value(), "stream GPU producer missing");
        ready.complete(*g);
        const auto c = ready.try_take(llama_region_ring_device::CPU);
        check(c.has_value(), "stream CPU producer missing");
        ready.complete(*c);
    }
    // All three Phone inputs can be sent before the first is consumed:
    // the remote 128 MiB byte budget, not a PC-side slot count, backpressures.
    const auto push0 = ready.try_take_input_push();
    const auto push1 = ready.try_take_input_push();
    const auto push2 = ready.try_take_input_push();
    check(push0 && push1 && push2 &&
          push0->chunk == 0 && push1->chunk == 1 && push2->chunk == 2,
          "stream transport still enforced two per-Region host credits");
    check(!ready.try_take_input_push().has_value(),
          "stream transport claimed a nonexistent chunk");
    for (int i = 0; i < 3; ++i) {
        const auto phone = ready.try_take(llama_region_ring_device::PHONE);
        check(phone && phone->chunk == (size_t) i,
              "Phone stream bypassed KV FIFO");
        ready.complete(*phone);
    }
    ready.release_input_push(*push0);
    ready.release_input_push(*push1);
    ready.release_input_push(*push2);
    check(ready.all_done() && !ready.failed(),
          "Phone stream scheduler failed to drain");
}

static void test_phone_auto_final_graph_node_budget() {
    // Isolated L11..13 and L39 do not need the entire 40-layer graph budget.
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              8192, 40, 3) == 1024,
          "three-layer Phone stage did not reduce scheduler memory");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              8192, 40, 1) == 640,
          "terminal L39 scheduler was not bounded");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              6424, 40, 2) == 643,
          "two-layer autonomous Scheduler should scale below 1024");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              6424, 40, 3) == 803,
          "three-layer autonomous Scheduler should preserve depth scaling");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              8192, 40, 8) == 2048,
          "larger Phone stage budget was not scaled");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              8192, 40, 40) == 8192,
          "full-depth graph budget was reduced incorrectly");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              800, 40, 1) == 640,
          "minimum should fit within the full-model budget");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              400, 40, 1) == 400,
          "budget must never exceed full-model capacity");
    check(llama_region_ring_phone_autonomous_graph_max_nodes(
              8192, 0, 3) == 8192,
          "missing model depth should preserve existing capacity");
}

static void test_phone_auto_final_p2c_prebind() {
    constexpr size_t n_regions = 9;
    constexpr size_t n_tokens = 358;
    constexpr size_t n_hidden = 5120;
    constexpr size_t xp = 64;
    constexpr size_t full_buffer = n_tokens * n_hidden;

    // Three Phone Regions each register six independent P2C jobs. The
    // final Region 8 was previously rejected by 'region + 1 >= n_regions'
    // even though its complete host buffer was already allocated.
    for (const size_t region : {size_t(2), size_t(5), size_t(8)}) {
        size_t registered = 0;
        for (size_t begin = 0; begin < n_tokens; begin += xp) {
            const size_t count = std::min(xp, n_tokens - begin);
            check(llama_region_ring_phone_auto_p2c_prebind_valid(
                      region, n_regions, n_regions, true, begin, count,
                      n_tokens, n_hidden, full_buffer),
                  "valid autonomous Phone P2C range was rejected");
            ++registered;
        }
        check(registered == 6, "Phone Chunk count differs from expected six");
    }
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              8, n_regions, n_regions - 1, true, 0, xp,
              n_tokens, n_hidden, full_buffer),
          "terminal Region without host output buffer was accepted");
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              8, n_regions, n_regions, false, 0, xp,
              n_tokens, n_hidden, full_buffer),
          "legacy final Meta Region was incorrectly prebound");
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              9, n_regions, n_regions, true, 0, xp,
              n_tokens, n_hidden, full_buffer),
          "nonexistent Phone Region was accepted");
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              8, n_regions, n_regions, true, 320, 39,
              n_tokens, n_hidden, full_buffer),
          "terminal chunk beyond token count was accepted");
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              8, n_regions, n_regions, true, 320, 38,
              n_tokens, n_hidden, full_buffer - 1),
          "partial terminal output buffer was accepted");
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              8, n_regions, n_regions, true, n_tokens + 1, xp,
              n_tokens, n_hidden, full_buffer),
          "out-of-range Chunk beginning was accepted");
    check(!llama_region_ring_phone_auto_p2c_prebind_valid(
              8, n_regions, n_regions, true, 0, 0,
              n_tokens, n_hidden, full_buffer),
          "zero-length Chunk was accepted");
}

static void test_phone_auto_final_output_offsets() {
    constexpr size_t total_tokens = 358;
    constexpr size_t chunk_tokens = 64;
    constexpr size_t hidden = 4;
    std::vector<float> outputs(total_tokens * hidden, -1.0f);
    size_t chunks = 0;

    // The P2C Receiver is bound before PUSH using global token positions.
    // The terminal Phone Worker must address those exact destinations,
    // including the last partial Chunk (begin=320, tokens=38).
    for (size_t begin = 0; begin < total_tokens; begin += chunk_tokens) {
        const size_t count = std::min(chunk_tokens, total_tokens - begin);
        const size_t worker_begin = llama_region_ring_output_host_token_begin(
            true, true, begin, -1, chunk_tokens, 0);
        check(worker_begin == begin, "autonomous final output offset was reset");
        float * producer = outputs.data() + worker_begin * hidden;
        float * receiver = outputs.data() + begin * hidden;
        check(producer == receiver, "terminal Phone P2C prebind mismatch");
        for (size_t t = 0; t < count; ++t) {
            producer[t * hidden] = (float) (begin + t);
        }
        ++chunks;
    }
    check(chunks == 6, "incorrect final Phone Chunk count");
    check(outputs[(total_tokens - 1) * hidden] == 357.0f,
          "last token hidden output was not retained for PC Head");

    check(llama_region_ring_output_host_token_begin(
              true, false, 320, -1, chunk_tokens, 0) == 0,
          "legacy final Meta output address changed");
    check(llama_region_ring_output_host_token_begin(
              false, false, 128, -1, chunk_tokens, 0) == 128,
          "full-ubatch intermediate output address changed");
    check(llama_region_ring_output_host_token_begin(
              false, false, 128, 1, chunk_tokens, 2) == 64,
          "bounded-slot intermediate output address changed");
}


static void test_resource_aware_gpu_bank_skip_and_wakeup() {
    // G0(A) -> P1 -> G2(B) -> P3 -> G4(A).
    // G4 becomes READY before G2 chunk 1, but A is reloading while B
    // remains resident. A blocked queue head must not hold up G2.
    const std::vector<llama_region_ring_region> regions {
        {llama_region_ring_device::GPU,   0, 1},
        {llama_region_ring_device::PHONE, 1, 2},
        {llama_region_ring_device::GPU,   2, 3},
        {llama_region_ring_device::PHONE, 3, 4},
        {llama_region_ring_device::GPU,   4, 5},
    };
    llama_region_ring_ready ready(regions, 2, 1, 0, true);
    const auto g0c0 = ready.try_take(llama_region_ring_device::GPU);
    check(g0c0 && g0c0->region == 0 && g0c0->chunk == 0,
          "resource-ready mock missing G0 chunk0");
    ready.complete(*g0c0);
    const auto p1c0 = ready.try_take(llama_region_ring_device::PHONE);
    check(p1c0 && p1c0->region == 1, "G0 did not produce P1");
    ready.complete(*p1c0);
    const auto g2c0 = ready.wait_take(
        llama_region_ring_device::GPU, 2, 1);
    check(g2c0 && g2c0->region == 2 && g2c0->chunk == 0,
          "GPU Bank B chunk0 not selected for mock");
    ready.complete(*g2c0);
    const auto p3c0 = ready.try_take(llama_region_ring_device::PHONE);
    check(p3c0 && p3c0->region == 3, "G2 did not produce P3");
    ready.complete(*p3c0);
    // Now G4 chunk0 is READY but cannot CLAIM until G0 completely drains.
    const auto g0c1 = ready.try_take(llama_region_ring_device::GPU);
    check(g0c1 && g0c1->region == 0 && g0c1->chunk == 1,
          "G4 violated previous same-Bank Region lifetime");
    ready.complete(*g0c1);
    const auto p1c1 = ready.try_take(llama_region_ring_device::PHONE);
    check(p1c1 && p1c1->region == 1 && p1c1->chunk == 1,
          "P1 chunk1 did not become READY");
    ready.complete(*p1c1);

    std::atomic<bool> bank_a_ready {false};
    const llama_region_ring_ready::resource_ready_predicate eligible =
        [&](const llama_region_ring_task & task) {
            return task.region != 4 ||
                   bank_a_ready.load(std::memory_order_acquire);
        };
    // Legacy queue order was G4c0, then G2c1. Filter must select G2c1.
    const auto g2c1 = ready.wait_take(
        llama_region_ring_device::GPU, regions.size(), -1, eligible);
    check(g2c1 && g2c1->region == 2 && g2c1->chunk == 1,
          "unready Bank A blocked already-ready Bank B Chunk");
    ready.complete(*g2c1);

    std::atomic<int> result {0};
    std::thread waiter([&] {
        try {
            auto task = ready.wait_take(
                llama_region_ring_device::GPU, regions.size(), -1, eligible);
            if (task && task->region == 4 && task->chunk == 0) {
                ready.complete(*task);
                result.store(1);
            } else {
                result.store(-1);
            }
        } catch (...) {
            result.store(-2);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const bool claimed_too_early = result.load() != 0;
    bank_a_ready.store(true, std::memory_order_release);
    ready.notify_external_ready();
    for (int i = 0; i < 400 && result.load() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (result.load() == 0) { ready.cancel(); }
    waiter.join();
    check(!claimed_too_early,
          "GPU worker claimed unready Bank before refill notification");
    check(result.load() == 1,
          "GPU worker did not wake when Bank A became resident");
}

static void test_resource_aware_phone_input_skip_and_wakeup() {
    // A preferred downstream Phone task has its upstream tokens but still
    // lacks its separately staged PUSH. Prefer the earlier Phone task.
    const std::vector<llama_region_ring_region> regions {
        {llama_region_ring_device::PHONE, 0, 1},
        {llama_region_ring_device::GPU,   1, 2},
        {llama_region_ring_device::PHONE, 2, 3},
    };
    llama_region_ring_ready ready(regions, 2, 1);
    auto p0c0 = ready.try_take(llama_region_ring_device::PHONE);
    check(p0c0 && p0c0->region == 0, "Phone startup mock not READY");
    ready.complete(*p0c0);
    auto g1c0 = ready.try_take(llama_region_ring_device::GPU);
    check(g1c0 && g1c0->region == 1, "Phone input mock missing GPU");
    ready.complete(*g1c0);

    std::atomic<bool> pushed {false};
    const llama_region_ring_ready::resource_ready_predicate eligible =
        [&](const llama_region_ring_task & task) {
            return task.region != 2 ||
                   pushed.load(std::memory_order_acquire);
        };
    // Preferred P2c0 is not PUSH-ready; fall back to resident P0c1.
    auto p0c1 = ready.wait_take(
        llama_region_ring_device::PHONE, 2, 1, eligible);
    check(p0c1 && p0c1->region == 0 && p0c1->chunk == 1,
          "Phone affinity selected task without staged PUSH");
    ready.complete(*p0c1);

    std::atomic<int> result {0};
    std::thread waiter([&] {
        try {
            auto task = ready.wait_take(
                llama_region_ring_device::PHONE, regions.size(), -1, eligible);
            if (task && task->region == 2 && task->chunk == 0) {
                ready.complete(*task);
                result.store(1);
            } else {
                result.store(-1);
            }
        } catch (...) {
            result.store(-2);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const bool claimed_too_early = result.load() != 0;
    pushed.store(true, std::memory_order_release);
    ready.notify_external_ready();
    for (int i = 0; i < 400 && result.load() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (result.load() == 0) { ready.cancel(); }
    waiter.join();
    check(!claimed_too_early,
          "Phone worker claimed Chunk before input PUSH");
    check(result.load() == 1,
          "Phone worker did not wake after input PUSH");
}

static void test_resource_aware_cancellation_wakes_filtered_worker() {
    llama_region_ring_ready ready(
        {{llama_region_ring_device::GPU, 0, 1}}, 2, 1);
    const llama_region_ring_ready::resource_ready_predicate never_ready =
        [](const llama_region_ring_task &) { return false; };
    std::atomic<int> result {0};
    std::thread waiter([&] {
        try {
            const auto task = ready.wait_take(
                llama_region_ring_device::GPU, 1, -1, never_ready);
            result.store(task ? -1 : 1);
        } catch (...) {
            result.store(-2);
        }
    });
    ready.cancel();
    waiter.join();
    check(result.load() == 1,
          "cancel failed to wake worker filtered on unavailable Bank");
}


static void test_drain_first_cycle_gpu_priority() {
    // A/G0 -> Phone -> B/G2 -> Phone -> C/G4. Simulate an older B Chunk
    // entering GPU READY before a later A Chunk. Strict FIFO would run B,
    // delaying A's Bank release; drain-first must complete A first.
    const std::vector<llama_region_ring_region> regions {
        {llama_region_ring_device::GPU,   0, 1},
        {llama_region_ring_device::PHONE, 1, 2},
        {llama_region_ring_device::GPU,   2, 3},
        {llama_region_ring_device::PHONE, 3, 4},
        {llama_region_ring_device::GPU,   4, 5},
    };
    auto select_next = [&](bool drain_first,
                           bool bank_a_available) -> size_t {
        llama_region_ring_ready ready(regions, 3, 1, 0, true);
        auto a0 = ready.try_take(llama_region_ring_device::GPU);
        check(a0 && a0->region == 0 && a0->chunk == 0,
              "drain-first GPU fixture missing A0");
        ready.complete(*a0);
        auto a1 = ready.try_take(llama_region_ring_device::GPU);
        check(a1 && a1->region == 0 && a1->chunk == 1,
              "drain-first GPU fixture missing A1");
        auto p0 = ready.try_take(llama_region_ring_device::PHONE);
        check(p0 && p0->region == 1 && p0->chunk == 0,
              "drain-first GPU fixture missing Phone0");
        ready.complete(*p0); // B0 READY while A1 is in flight
        ready.complete(*a1); // A2 READY later than B0
        check(ready.queue_size(llama_region_ring_device::GPU) == 2,
              "drain-first GPU fixture did not produce competing tasks");

        const llama_region_ring_ready::resource_ready_predicate available =
            [&](const llama_region_ring_task & task) {
                return task.region != 0 || bank_a_available;
            };
        const auto selected = ready.wait_take(
            llama_region_ring_device::GPU, regions.size(), -1,
            available, drain_first);
        check(selected && selected->chunk <= 2,
              "drain-first GPU fixture failed to CLAIM a Chunk");
        const size_t selected_region = selected->region;
        ready.complete(*selected);
        if (drain_first && bank_a_available) {
            check(ready.region_done(0),
                  "drain-first did not release Bank A before B finishes");
            check(!ready.region_done(2),
                  "drain-first completed B before the oldest GPU Region");
        }
        return selected_region;
    };

    check(select_next(false, true) == 2,
          "legacy FIFO did not select earlier-enqueued B Chunk");
    check(select_next(true, true) == 0,
          "drain-first did not prioritize oldest executable A Cycle");
    check(select_next(true, false) == 2,
          "drain-first stalled instead of using resident B Bank");
}

static void test_drain_first_cycle_phone_priority() {
    // P0 produces G1 -> P2. P2 Chunk0 reaches READY before a later P0
    // Chunk; drain-first must prioritize P0 unless its input is missing.
    const std::vector<llama_region_ring_region> regions {
        {llama_region_ring_device::PHONE, 0, 1},
        {llama_region_ring_device::GPU,   1, 2},
        {llama_region_ring_device::PHONE, 2, 3},
    };
    auto select_next = [&](bool drain_first,
                           bool first_phone_input_ready) -> size_t {
        llama_region_ring_ready ready(regions, 3, 1);
        auto p0 = ready.try_take(llama_region_ring_device::PHONE);
        check(p0 && p0->region == 0 && p0->chunk == 0,
              "drain-first Phone fixture missing P0 Chunk0");
        ready.complete(*p0);
        auto p1 = ready.try_take(llama_region_ring_device::PHONE);
        check(p1 && p1->region == 0 && p1->chunk == 1,
              "drain-first Phone fixture missing P0 Chunk1");
        auto gpu = ready.try_take(llama_region_ring_device::GPU);
        check(gpu && gpu->region == 1 && gpu->chunk == 0,
              "drain-first Phone fixture missing GPU Chunk0");
        ready.complete(*gpu); // downstream Phone P2c0 READY
        ready.complete(*p1); // upstream Phone P0c2 READY later

        const llama_region_ring_ready::resource_ready_predicate available =
            [&](const llama_region_ring_task & task) {
                return task.region != 0 || first_phone_input_ready;
            };
        const auto next = ready.wait_take(
            llama_region_ring_device::PHONE,
            2 /* Graph-affinity would prefer downstream P2 */,
            1, available, drain_first);
        check(next.has_value(), "drain-first Phone fixture did not find READY task");
        const size_t selected_region = next->region;
        ready.complete(*next);
        return selected_region;
    };

    check(select_next(false, true) == 2,
          "legacy Phone affinity unexpectedly ignored downstream P2");
    check(select_next(true, true) == 0,
          "drain-first Phone scheduling failed to prioritize upstream P0");
    check(select_next(true, false) == 2,
          "drain-first Phone scheduling stalled on unavailable input");
}

static void test_pc_phone_overlap_intervals() {
    const std::vector<std::pair<int64_t, int64_t>> pc {
        {0, 20}, {30, 60}, {70, 90}
    };
    const std::vector<std::pair<int64_t, int64_t>> phone {
        {10, 40}, {50, 75}
    };
    // [10,20]=10 + [30,40]=10 + [50,60]=10 + [70,75]=5.
    check(llama_region_ring_interval_overlap_us(pc, phone) == 35,
          "PC/Phone interval intersection is wrong");
    check(llama_region_ring_interval_overlap_us(pc, {{100, 120}}) == 0,
          "disjoint intervals counted as overlap");
}

int main() {
    std::fprintf(stderr, "[REGION_RING_TEST] begin\n");
    try {
        test_layout();
        std::fprintf(stderr, "[REGION_RING_TEST] layout=PASS\n");
        test_gpg_wo_multi_cycle_ablation_layout();
        std::fprintf(stderr, "[REGION_RING_TEST] gpg_wo_multi_cycle=PASS\n");
        test_monolithic_gpg_native_layout();
        std::fprintf(stderr, "[REGION_RING_TEST] monolithic_gpg=PASS\n");
        test_native_gpg_auto_layout();
        std::fprintf(stderr, "[REGION_RING_TEST] native_gpg_auto=PASS\n");
        test_native_gpg_operator_offload_scope();
        std::fprintf(stderr, "[REGION_RING_TEST] native_gpg_op_offload_scope=PASS\n");
        test_model_aware_default_layout();
        std::fprintf(stderr, "[REGION_RING_TEST] model_aware_layout=PASS\n");
        test_directional_layout();
        std::fprintf(stderr, "[REGION_RING_TEST] directional_layout=PASS\n");
        test_general_topology();
        std::fprintf(stderr, "[REGION_RING_TEST] general_topology=PASS\n");
        test_apply_safe_compatibility();
        std::fprintf(stderr, "[REGION_RING_TEST] apply_safe_compatibility=PASS\n");
        test_dependencies();
        std::fprintf(stderr, "[REGION_RING_TEST] dependencies=PASS\n");
        test_deferred_p2c_join_scheduler();
        std::fprintf(stderr, "[REGION_RING_TEST] deferred_p2c_join=PASS\n");
        test_task_event_observer();
        std::fprintf(stderr, "[REGION_RING_TEST] task_event_observer=PASS\n");
        test_duplicate_completion();
        std::fprintf(stderr, "[REGION_RING_TEST] duplicate=PASS\n");
        test_device_fifo_simulation();
        std::fprintf(stderr, "[REGION_RING_TEST] device_fifo=PASS\n");
        test_parallel_scheduler_only();
        std::fprintf(stderr, "[REGION_RING_TEST] parallel_scheduler=PASS\n");
        test_failure_and_wakeup();
        std::fprintf(stderr, "[REGION_RING_TEST] failure=PASS\n");
        test_nonuniform_interval_ready();
        std::fprintf(stderr, "[REGION_RING_TEST] nonuniform_interval_ready=PASS\n");
        test_dynamic_slot_pool();
        std::fprintf(stderr, "[REGION_RING_TEST] dynamic_slot_pool=PASS\n");
        test_window_parallel_mock_workers();
        std::fprintf(stderr, "[REGION_RING_TEST] window_parallel=PASS\n");
        test_window_failure_wakes_workers();
        std::fprintf(stderr, "[REGION_RING_TEST] window_failure_wakeup=PASS\n");
        test_gpu_same_bank_lifetime_scheduler();
        std::fprintf(stderr, "[REGION_RING_TEST] gpu_same_bank_lifetime_scheduler=PASS\n");
        test_resource_aware_gpu_bank_skip_and_wakeup();
        std::fprintf(stderr, "[REGION_RING_TEST] resource_gpu_bank=PASS\n");
        test_resource_aware_phone_input_skip_and_wakeup();
        std::fprintf(stderr, "[REGION_RING_TEST] resource_phone_input=PASS\n");
        test_resource_aware_cancellation_wakes_filtered_worker();
        std::fprintf(stderr, "[REGION_RING_TEST] resource_cancel=PASS\n");
        test_drain_first_cycle_gpu_priority();
        std::fprintf(stderr, "[REGION_RING_TEST] drain_first_gpu=PASS\n");
        test_drain_first_cycle_phone_priority();
        std::fprintf(stderr, "[REGION_RING_TEST] drain_first_phone=PASS\n");
        test_gpu_weight_two_bank_policy();
        std::fprintf(stderr, "[REGION_RING_TEST] gpu_weight_two_bank_policy=PASS\n");
        test_phone_single_graph_ready_affinity();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_single_graph_ready_affinity=PASS\n");
        test_phone_static_template_shapes();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_static_template_shapes=PASS\n");
        test_pc_phone_overlap_intervals();
        std::fprintf(stderr, "[REGION_RING_TEST] pc_phone_overlap_intervals=PASS\n");
        test_phone_auto_final_output_offsets();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_auto_final_output_offsets=PASS\n");
        test_phone_auto_final_p2c_prebind();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_auto_final_p2c_prebind=PASS\n");
        test_phone_auto_final_graph_node_budget();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_auto_final_graph_node_budget=PASS\n");
        test_phone_input_stream_no_host_credits();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_input_stream=PASS\n");
        test_phone_input_push_ahead();
        std::fprintf(stderr, "[REGION_RING_TEST] phone_input_push_ahead=PASS\n");
        std::fprintf(stderr, "[REGION_RING_TEST] status=PASS\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[REGION_RING_TEST] status=FAIL reason=%s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "[REGION_RING_TEST] status=FAIL reason=unknown exception\n");
        return 1;
    }
}

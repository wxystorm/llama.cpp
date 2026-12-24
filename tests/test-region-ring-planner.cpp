// Standalone, deterministic Planner DAG tests; no model, CUDA or Phone needed.
// Use orderly nonzero exit on REQUIRE failures: Windows std::abort() may map
// to 0xc0000409 and hide the failing assertion in CTest's output capture.
#include "llama-region-ring-planner.h"
#include "llama-region-ring-real-profile.h"
#include "llama-region-ring-htp-memory.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <cmath>
#include <cstdio>
#include <string>
#include <sstream>
#include <unordered_set>
#include <vector>
using namespace llama_ring_planner;
#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "REGION_RING_PLANNER_TEST_FAIL line=%d expr=%s\n", \
                     __LINE__, #expr); \
        std::fflush(stderr); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

static model mock_profile() {
    model m;
    m.layers = 48;
    m.pc_compute_gate = false;
    m.tokens = 358;
    m.hidden = 2048;
    m.slot_pool = (int) LLAMA_REGION_RING_SLOT_POOL_SIZE;
    m.compute_ms = [](device d, int layers, int tokens, int kv, double & ms) {
        const double per = d == device::CPU ? 0.07 :
                           d == device::GPU ? 0.025 : 0.055;
        ms = layers * (0.3 + per * tokens) + 0.00003 * layers * tokens * kv;
        return true;
    };
    m.directional_ms =
        [](llama_region_ring_stage_kind kind,
           int tokens, int kv, double & ms) {
            const double per =
                kind == llama_region_ring_stage_kind::C2P ?
                    0.050 : 0.060;
            ms = 0.5 + per * tokens +
                0.00002 * tokens * kv;
            return true;
        };
    m.directional_prepare_ms =
        [](llama_region_ring_stage_kind,
           int, int, double & ms) {
            ms = 0.1;
            return true;
        };
    m.transfer_ms = [](device a, device b, size_t bytes, double & ms) {
        ms = (a == device::PHONE || b == device::PHONE ? 0.4 : 0.05) +
             (double) bytes / (60 * 1024 * 1024) * 1000.0;
        return true;
    };
    m.memory_feasible = [](const candidate &) { return true; };
    return m;
}

static void test_gpg_phone_serial_profile_composition() {
    // Independent HTP Profile measures N2/N4/N6, not a single N21 graph.
    // The P21 execution is serial, so 6+6+6+3 must be assembled from
    // measured *same-Chunk, same-KV* costs rather than depth-extrapolated.
    const std::string csv = "test-gpg-phone-serial-profile.csv";
    {
        std::ofstream out(csv);
        REQUIRE(out.good());
        out << "device,layers,tokens,kv_tokens,setup_ms,upload_ms,"
               "prepare_ms,compute_ms,terminal,samples\n";
        for (const int d : {2, 4, 6}) {
            out << "PHONE," << d << ",64,256,"
                << (0.5 * d) << ",0,"
                << (1.0 * d) << "," << (10.0 * d)
                << ",0,5\n";
        }
    }
    real_stage_profile profile;
    std::string error;
    REQUIRE(profile.load(csv, error));
    REQUIRE(std::remove(csv.c_str()) == 0);
    double ms = -1.0;
    REQUIRE(!profile.estimate(
        device::PHONE, 21, 64, 256, false,
        real_stage_phase::COMPUTE, ms));
    REQUIRE(profile.estimate_phone_serial_blocks(
        21, 64, 256, false, real_stage_phase::COMPUTE, ms));
    REQUIRE(std::fabs(ms - 210.0) < 1e-6);
    REQUIRE(profile.estimate_phone_serial_blocks(
        21, 64, 256, false, real_stage_phase::PREPARE, ms));
    REQUIRE(std::fabs(ms - 21.0) < 1e-6);
    REQUIRE(profile.estimate_phone_serial_blocks(
        21, 64, 256, false, real_stage_phase::SETUP, ms));
    REQUIRE(std::fabs(ms - 10.5) < 1e-6);
    REQUIRE(!profile.estimate_phone_serial_blocks(
        21, 64, 1024, false, real_stage_phase::COMPUTE, ms));
    REQUIRE(!profile.estimate_phone_serial_blocks(
        21, 300, 512, false, real_stage_phase::COMPUTE, ms));
    REQUIRE(!profile.estimate_phone_serial_blocks(
        21, 64, 256, true, real_stage_phase::COMPUTE, ms));
}

static void test_gpg_sequential_gpu_banks_simulate() {
    // One logical GPU->Phone->GPU crossing, with 6 physical GPU regions.
    // A valid mock profile must yield a finite DAG schedule while the
    // original rank+2 streaming weight mover remains enabled.
    model m = mock_profile();
    m.layers = 64;
    m.tokens = 128;
    m.hidden = 5120;
    m.gpu_weight_streaming = true;
    m.gpu_region_weight_bytes = [](int a, int b, size_t & bytes) {
        bytes = (size_t)(b - a) * 274310144u;
        return a >= 0 && b > a;
    };
    m.gpu_weight_h2d_ms = [](size_t bytes, double & ms) {
        ms = (double) bytes / 1048576.0 * 0.2;
        return true;
    };
    m.prepare_ms = [](device, int, int, int, double & ms) {
        ms = 1.0;
        return true;
    };
    m.phone_full_return_stream = true;
    m.phone_autonomous_prebuild = true;
    m.phone_autonomous_prepare_overlap = true;
    m.phone_autonomous_final = false;
    std::vector<llama_region_ring_region> regions = {
        {device::GPU, 0, 7},
        {device::GPU, 7, 14},
        {device::GPU, 14, 22},
        {device::GPU, 22, 29},
        {device::GPU, 29, 36},
        {device::PHONE, 36, 57},
        {device::GPU, 57, 64},
    };
    candidate c;
    c.xc = 32;
    c.xg = 32;
    c.xp = 64;
    std::string reason;
    if (!simulate(m, regions, c, &reason)) {
        std::fprintf(stderr,
            "[REGION_RING_GPG_MOCK] result=FAIL reason=%s\n",
            reason.c_str());
        std::exit(EXIT_FAILURE);
    }
    REQUIRE(std::isfinite(c.wall_ms) && c.wall_ms > 0.0);
}

static void test_dual_fixed_cycle_counts() {
    // Dual-llama: physical GPU windows can outnumber Phone regions.
    // Keep 48G/16P (32B) or 30G/10P (24B) for every Cycle count.
    const char * layouts[] = {
        "G8,G8,P8,G8,G8,P8,G8,G8",
        "G8,G8,P5,G8,P6,G8,P5,G8,G8",
        "G8,P4,G8,P4,G8,G8,P4,G8,P4,G8",
        "G8,P4,G8,P3,G8,P3,G8,P3,G8,P3,G8",
        "G7,P3,G7,P2,G7,P3,G7,P3,G7,P2,G7,P3,G6",
        "G6,G6,P5,G6,P5,G6,G6",
        "G6,P3,G6,G6,P4,G6,P3,G6",
        "G6,P2,G6,P3,G6,P3,G6,P2,G6",
        "G5,P2,G5,P2,G5,P2,G5,P2,G5,P2,G5",
        "G5,P2,G4,P1,G4,P2,G4,P2,G4,P1,G4,P2,G5",
    };
    model m = mock_profile();
    m.layers = 64;
    m.tokens = 193;
    m.hidden = 5120;
    m.slot_pool = 0;
    m.shared_phone_link = false;
    m.phone_full_return_stream = true;
    m.gpu_weight_streaming = true;
    m.region_refill_ms = [](int lo, int hi, double & ms) {
        ms = (hi - lo) * 2.0;
        return true;
    };
    m.transfer_ms = [](device a, device b, size_t bytes, double & ms) {
        REQUIRE((a == device::PHONE) != (b == device::PHONE));
        ms = 0.1 + bytes / 100000.0;
        return true;
    };
    for (size_t i = 0; i < sizeof(layouts) / sizeof(layouts[0]); ++i) {
        const bool small = i >= 5;
        const int cycles = 2 + i % 5;
        m.layers = small ? 40 : 64;
        std::vector<llama_region_ring_region> regions;
        std::istringstream spec(layouts[i]);
        std::string part;
        int lo = 0;
        while (std::getline(spec, part, ',')) {
            const int hi = lo + std::stoi(part.substr(1));
            regions.emplace_back(part[0] == 'G' ? device::GPU : device::PHONE, lo, hi);
            lo = hi;
        }
        REQUIRE(lo == m.layers);
        int gpu = 0, phone = 0, windows = 0, phone_regions = 0;
        double refill = 0.0;
        for (const auto & r : regions) {
            const int n = r.layer_end - r.layer_begin;
            if (r.device == device::GPU) {
                gpu += n;
                if (windows++ >= 2) { refill += n * 2.0; }
            } else {
                REQUIRE(r.device == device::PHONE);
                phone += n;
                ++phone_regions;
            }
        }
        REQUIRE(gpu == (small ? 30 : 48) && phone == (small ? 10 : 16) && phone_regions == cycles);
        REQUIRE(windows == (cycles == 6 ? 7 : (small && cycles < 5 ? 5 : 6)));
        for (const auto & widths : {std::pair<int, int>{32, 32}, {32, 64}, {64, 32}, {48, 75}}) {
            candidate c;
            c.cycles = cycles;
            c.xg = widths.first;
            c.xp = widths.second;
            std::string reason;
            if (!simulate(m, regions, c, &reason)) {
                std::fprintf(stderr, "DUAL_FIXED_CYCLES_FAIL cycles=%d xg=%d xp=%d reason=%s\n",
                             cycles, c.xg, c.xp, reason.c_str());
                std::exit(EXIT_FAILURE);
            }
            const int ng = (m.tokens + c.xg - 1) / c.xg;
            const int np = (m.tokens + c.xp - 1) / c.xp;
            const uint64_t bytes = uint64_t(cycles) * m.tokens * m.hidden * sizeof(float);
            REQUIRE(std::isfinite(c.wall_ms) && c.wall_ms > 0.0);
            REQUIRE(c.tasks == windows * ng + cycles * np);
            REQUIRE(c.transfer_event_count[0] == 0);
            REQUIRE(c.transfer_event_count[1] == cycles * np);
            REQUIRE(c.transfer_event_count[2] == cycles * np);
            REQUIRE(c.transfer_payload_bytes[1] == bytes && c.transfer_payload_bytes[2] == bytes);
            REQUIRE(std::fabs(c.weight_h2d_busy_ms - refill) < 1e-6);
        }
    }
}

static void test_no_dag_serial_profile_scoring() {
    model m = mock_profile();
    m.layers = 12;
    m.tokens = 256;
    m.linear_no_dag_ablation = true;
    m.fixed_planner_chunk = 64;
    const auto regions = llama_region_ring_parse("G3,P3,G3,P3", 12);
    REQUIRE(regions.size() == 4);
    candidate c;
    c.xc = c.xg = c.xp = 64;
    std::string reason;
    REQUIRE(simulate(m, regions, c, &reason));
    REQUIRE(c.tasks == 0 && c.edges == 0);
    REQUIRE(std::fabs(c.weight_h2d_busy_ms) < 1e-9);

    double expected = 0.0;
    const int kv = m.kv_start + m.tokens / 2;
    for (const auto & r : regions) {
        double ms = 0.0;
        REQUIRE(m.compute_ms(r.device, r.layer_end - r.layer_begin,
                             64, kv, ms));
        expected += ms * 4.0;
    }
    for (size_t i = 0; i + 1 < regions.size(); ++i) {
        double ms = 0.0;
        REQUIRE(m.transfer_ms(
            regions[i].device, regions[i + 1].device,
            (size_t) 64 * m.hidden * sizeof(float), ms));
        expected += ms * 4.0;
    }
    REQUIRE(std::fabs(c.wall_ms - expected) < 1e-6);

    candidate wrong = c;
    wrong.xg = 128;
    REQUIRE(!simulate(m, regions, wrong, &reason));
    REQUIRE(reason == "FIXED_CHUNK_REQUIRED");
    REQUIRE(!estimate_region_ring_balance(m, regions, wrong));
    candidate fixed = c;
    REQUIRE(estimate_region_ring_balance(m, regions, fixed));

    // Once layer ownership is locked, keep the linear evaluator but
    // independently vary XG/XP as each Prompt's token count changes.
    m.fixed_planner_chunk = 0;
    candidate adaptive = c;
    adaptive.xc = 32;
    adaptive.xg = 128;
    adaptive.xp = 64;
    REQUIRE(simulate(m, regions, adaptive, &reason));
    REQUIRE(adaptive.tasks == 0 && adaptive.edges == 0);
    REQUIRE(std::isfinite(adaptive.wall_ms) && adaptive.wall_ms > 0.0);
    REQUIRE(std::fabs(adaptive.wall_ms - c.wall_ms) > 1e-6);
    REQUIRE(estimate_region_ring_balance(m, regions, adaptive));

    m.tokens = 128;
    candidate short_prompt = c;
    short_prompt.xc = 32;
    short_prompt.xg = 32;
    short_prompt.xp = 64;
    REQUIRE(simulate(m, regions, short_prompt, &reason));
    REQUIRE(short_prompt.tasks == 0 && short_prompt.edges == 0);
    REQUIRE(std::isfinite(short_prompt.wall_ms) &&
            short_prompt.wall_ms > 0.0);
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--dual-fixed-cycle-counts") {
        test_dual_fixed_cycle_counts();
        std::puts("DUAL_FIXED_CYCLE_COUNTS status=PASS");
        return 0;
    }
    test_dual_fixed_cycle_counts();
    test_no_dag_serial_profile_scoring();
    test_gpg_phone_serial_profile_composition();
    test_gpg_sequential_gpu_banks_simulate();
    // The crash's selected 32B layout had 26 Phone layers across
    // N9,N7,N9,N1. The RPC server assigns a starting HTP Session to each
    // Region and then stripes consecutive LAYERS, not whole Regions.
    // Reproduce [HTP0..3] = [6,6,7,7]; even the full observed 3200 MiB
    // HTP session VMEM must reject seven 32B layers after reserving scratch
    // and graph metadata, before Phone preload.
    {
        htp_memory_limits limits;
        REQUIRE(limits.session_budget_bytes == 3200.0L * HTP_MEMORY_MIB);
        limits.tokens = 167;
        limits.xp = 192;
        limits.n_embd = 5120;
        limits.n_ff = 25600;
        limits.kv_bytes_per_token_per_layer = 4096;
        limits.shared_budget_bytes = 14000.0L * HTP_MEMORY_MIB;
        const auto layer_bytes = [](int) {
            return (size_t) 295 * 1024 * 1024;
        };
        const std::vector<llama_region_ring_region> failing = {
            {device::GPU,   0,  7},
            {device::PHONE, 7, 16},
            {device::GPU,  16, 25},
            {device::PHONE,25, 32},
            {device::GPU,  32, 39},
            {device::PHONE,39, 48},
            {device::GPU,  48, 56},
            {device::PHONE,56, 57},
            {device::GPU,  57, 64},
        };
        htp_memory_usage failed_usage;
        REQUIRE(!htp_plan_memory_feasible(
            failing, limits, layer_bytes, &failed_usage));
        REQUIRE(failed_usage.reject ==
                htp_memory_reject::SESSION_MAPPING);
        REQUIRE(failed_usage.phone_layers == 26);
        REQUIRE(failed_usage.session_layers ==
                (std::array<int, 4>{{6, 6, 7, 7}}));
        // The old model assumed one Region owned one Session. A *single*
        // N9 is actually spread over 3+2+2+2 HTP layers, and must not be
        // excluded for the wrong per-Region weight concentration.
        const std::vector<llama_region_ring_region> one_region = {
            {device::GPU, 0, 7}, {device::PHONE, 7, 16},
            {device::GPU, 16, 64},
        };
        htp_memory_usage one_usage;
        REQUIRE(htp_plan_memory_feasible(
            one_region, limits, layer_bytes, &one_usage));
        REQUIRE(one_usage.session_layers ==
                (std::array<int, 4>{{3, 2, 2, 2}}));

        // Six 32B layers per HTP session are inside the actual 3200 MiB
        // mapping budget with accounted scratch, but fail the old arbitrary
        // 2880 MiB (90%) planner margin. Physical shared RAM is separate.
        const std::vector<llama_region_ring_region> near_full = {
            {device::GPU,   0,  8},
            {device::PHONE, 8, 32},
            {device::GPU,  32, 64},
        };
        htp_memory_usage near_full_usage;
        REQUIRE(htp_plan_memory_feasible(
            near_full, limits, layer_bytes, &near_full_usage));
        REQUIRE(near_full_usage.session_layers ==
                (std::array<int, 4>{{6, 6, 6, 6}}));
        REQUIRE(near_full_usage.session_total_bytes[0] >
                2880.0L * HTP_MEMORY_MIB);
        htp_memory_limits old_margin = limits;
        old_margin.session_budget_bytes = 2880.0L * HTP_MEMORY_MIB;
        REQUIRE(!htp_plan_memory_feasible(
            near_full, old_margin, layer_bytes));
        
        // A smaller four-Region plan should remain feasible, even though
        // the bigger 26-layer plan is excluded by session capacity.
        const std::vector<llama_region_ring_region> safe = {
            {device::GPU,   0,  8},
            {device::PHONE, 8, 12},
            {device::GPU,  12, 20},
            {device::PHONE,20, 24},
            {device::GPU,  24, 32},
            {device::PHONE,32, 36},
            {device::GPU,  36, 44},
            {device::PHONE,44, 48},
            {device::GPU,  48, 64},
        };
        htp_memory_usage safe_usage;
        REQUIRE(htp_plan_memory_feasible(
            safe, limits, layer_bytes, &safe_usage));
        REQUIRE(safe_usage.phone_layers == 16);
        REQUIRE(safe_usage.session_layers ==
                (std::array<int, 4>{{4, 4, 4, 4}}));
        // The actual observed Graphless scratch was 121.195 MiB at 167
        // tokens. Preserve a conservative per-layer scratch upper bound.
        REQUIRE(safe_usage.scratch_bytes_per_layer >
                121.195L * HTP_MEMORY_MIB);
        htp_memory_limits short_prompt = limits;
        short_prompt.tokens = 128;
        htp_memory_usage short_usage;
        REQUIRE(htp_plan_memory_feasible(
            safe, short_prompt, layer_bytes, &short_usage));
        REQUIRE(short_usage.scratch_bytes_per_layer <
                safe_usage.scratch_bytes_per_layer);

        // Four HTP mappings still draw from ONE Android MemAvailable budget.
        htp_memory_limits tight_phone = limits;
        tight_phone.shared_budget_bytes = 4000.0L * HTP_MEMORY_MIB;
        htp_memory_usage tight_usage;
        REQUIRE(!htp_plan_memory_feasible(
            safe, tight_phone, layer_bytes, &tight_usage));
        REQUIRE(tight_usage.reject == htp_memory_reject::SHARED_RAM);
        // A plan with zero Phone layers must not reserve phantom HTP RAM.
        const std::vector<llama_region_ring_region> gpu_only = {
            {device::GPU, 0, 64},
        };
        htp_memory_usage empty_usage;
        REQUIRE(htp_plan_memory_feasible(
            gpu_only, limits, layer_bytes, &empty_usage));
        REQUIRE(empty_usage.shared_total_bytes == 0.0L);
        REQUIRE(empty_usage.phone_layers == 0);
        // A missing weight size must fail closed, never enter with 0 cost.
        REQUIRE(!htp_plan_memory_feasible(
            safe, limits, [](int) { return size_t(0); }));
    }

    // Tiny-tail coalescence must remain a uniform Phone-compatible width,
    // even though logically it removes one very small final Chunk.
    REQUIRE(llama_region_ring_coalesced_chunk_width(512, 128) == 128);
    REQUIRE(llama_region_ring_coalesced_chunk_width(513, 128) == 129);
    REQUIRE(llama_region_ring_coalesced_chunk_width(257, 128) == 129);
    REQUIRE(llama_region_ring_coalesced_chunk_width(511, 128) == 128);
    REQUIRE(llama_region_ring_coalesced_chunk_width(160, 128) == 160);
    REQUIRE(llama_region_ring_coalesced_chunk_width(161, 128) == 128);
    REQUIRE(llama_region_ring_coalesced_chunk_width(10, 128) == 128);
    for (int tokens = 1; tokens <= 4096; ++tokens) {
        for (const int width : {32, 64, 96, 128}) {
            const int adjusted = llama_region_ring_coalesced_chunk_width(
                tokens, width);
            REQUIRE(adjusted >= width && adjusted <= width + width / 4);
            const int count = (tokens + adjusted - 1) / adjusted;
            REQUIRE(count >= 1);
            REQUIRE((count - 1) * adjusted < tokens);
        }
    }
    // Service costs are real Stage samples, distinct from DAG queue wait.
    {
        const char * file = "region-ring-real-stage-profile-test.csv";
        {
            std::ofstream out(file);
            out << "device,layers,tokens,kv_tokens,setup_ms,upload_ms,"
                   "prepare_ms,compute_ms,terminal,samples\n";
            out << "CPU,2,16,32,0,0,1,4,0,3\n";
            out << "CPU,2,32,64,0,0,2,8,0,3\n";
            out << "CPU,4,16,32,0,0,2,7,0,3\n";
            out << "CPU,4,32,64,0,0,3,14,0,3\n";
            out << "PHONE,1,64,64,24,6,4,44,1,1\n";
            out << "PHONE,1,64,128,25,6,4,45,1,1\n";
        }
        real_stage_profile measurements;
        std::string error;
        REQUIRE(measurements.load(file, error));
        REQUIRE(measurements.size() == 6);
        double ms = 0.0;
        REQUIRE(measurements.estimate(
            device::CPU, 3, 24, 48, false,
            real_stage_phase::COMPUTE, ms));
        REQUIRE(std::fabs(ms - 8.25) < 1e-6);
        // A small independent CPU block does NOT calibrate 2K KV.
        REQUIRE(!measurements.estimate(
            device::CPU, 2, 16, 2048, false,
            real_stage_phase::COMPUTE, ms));
        REQUIRE(measurements.estimate(
            device::PHONE, 1, 64, 96, true,
            real_stage_phase::COMPUTE, ms));
        REQUIRE(std::fabs(ms - 44.5) < 1e-6);
        // NPU long-context extrapolation must be bounded too.
        REQUIRE(!measurements.estimate(
            device::PHONE, 1, 64, 4096, true,
            real_stage_phase::COMPUTE, ms));
        REQUIRE(measurements.estimate(
            device::PHONE, 1, 64, 64, true,
            real_stage_phase::PREPARE, ms));
        REQUIRE(std::fabs(ms - 10.0) < 1e-6);
        REQUIRE(measurements.estimate(
            device::PHONE, 1, 64, 64, true,
            real_stage_phase::SETUP, ms));
        REQUIRE(std::fabs(ms - 24.0) < 1e-6);
        REQUIRE(!measurements.estimate(
            device::GPU, 6, 64, 64, false,
            real_stage_phase::COMPUTE, ms));
        std::remove(file);
    }

    // 255-token ShareGPT: E-stage logical KV=255/2=127. HTP Graphless
    // actually reads a minimum 256-token KV span; querying 127
    // discards every measured Phone anchor and the Planner incorrectly
    // declares all memory-feasible candidates unprofiled.
    REQUIRE(phone_graphless_profile_kv(128, 127) == 256);
    REQUIRE(phone_graphless_profile_kv(160, 127) == 256);
    REQUIRE(phone_graphless_profile_kv(32, 255) == 256);
    REQUIRE(phone_graphless_profile_kv(96, 256) == 256);
    REQUIRE(phone_graphless_profile_kv(96, 257) == 512);
    REQUIRE(phone_graphless_profile_kv(128, 1030) == 1280);
    REQUIRE(phone_graphless_profile_kv(128, 2048) == 2048);
    REQUIRE(phone_graphless_profile_kv(0, 0) == 0);
    {
        const char * file = "region-ring-independent-htp-kv-padded.csv";
        {
            std::ofstream out(file);
            out << "device,layers,tokens,kv_tokens,setup_ms,upload_ms,"
                   "prepare_ms,compute_ms,terminal,samples\n";
            out << "PHONE,4,128,256,2,1,3,24,0,2\n";
        }
        real_stage_profile measured;
        std::string reason;
        REQUIRE(measured.load(file, reason));
        double cost = 0.0;
        REQUIRE(!measured.estimate(
            device::PHONE, 4, 128, 127, false,
            real_stage_phase::COMPUTE, cost));
        REQUIRE(measured.estimate(
            device::PHONE, 4, 128,
            phone_graphless_profile_kv(128, 127), false,
            real_stage_phase::COMPUTE, cost));
        REQUIRE(std::fabs(cost - 24.0) < 1e-6);

        // Same physical KV should make coarse E scoring possible,
        // without weakening the memory filter or hiding cost as zero.
        model coarse = mock_profile();
        coarse.layers = 64;
        coarse.tokens = 255;
        const auto old_compute = coarse.compute_ms;
        coarse.compute_ms = [&measured, old_compute](
                device d, int layers, int tokens, int kv, double & ms) {
            return (d == device::PHONE ?
                measured.estimate(
                    d, layers, tokens,
                    phone_graphless_profile_kv(tokens, kv), false,
                    real_stage_phase::COMPUTE, ms) :
                old_compute(d, layers, tokens, kv, ms));
        };
        candidate plan {};
        plan.cycles = 4;
        plan.g = 4;
        plan.c = 8;
        plan.p = 4;
        plan.xg = 128;
        plan.xc = 128;
        plan.xp = 128;
        REQUIRE(estimate_balance(coarse, plan));
        REQUIRE(plan.ring_error_max >= 0.0);
        std::remove(file);
    }

    // GPU-tail refinement can leave P1. Extrapolating from HTP2/4/6
    // must neither clamp P1 cost to zero nor make P8 cheaper than P6.
    {
        const char * file = "region-ring-independent-htp-depth-floor.csv";
        {
            std::ofstream out(file);
            out << "device,layers,tokens,kv_tokens,setup_ms,upload_ms,"
                   "prepare_ms,compute_ms,terminal,samples\n";
            out << "PHONE,2,128,256,2,1,3,20,0,2\n";
            out << "PHONE,4,128,256,2,1,3,40,0,2\n";
            out << "PHONE,6,128,256,2,1,3,60,0,2\n";
        }
        real_stage_profile measured;
        std::string reason;
        REQUIRE(measured.load(file, reason));
        double cost = 0.0;
        REQUIRE(measured.estimate(
            device::PHONE, 1, 128, 256, false,
            real_stage_phase::COMPUTE, cost));
        REQUIRE(cost >= 10.0);
        REQUIRE(measured.estimate(
            device::PHONE, 8, 128, 256, false,
            real_stage_phase::COMPUTE, cost));
        REQUIRE(cost >= 60.0);
        std::remove(file);
    }

    // A missing Graph setup measurement is NOT a zero-cost HTP setup.
    // Preserve real service measurements but require Planner fallback for
    // registration (otherwise the search favors too many Phone islands).
    {
        const char * file = "region-ring-htp-profile-missing-setup.csv";
        {
            std::ofstream out(file);
            out << "device,layers,tokens,kv_tokens,setup_ms,upload_ms,"
                   "prepare_ms,compute_ms,terminal,samples\n";
            out << "PHONE,6,128,128,0,2,3,30,0,5\n";
        }
        real_stage_profile measured;
        std::string why;
        REQUIRE(measured.load(file, why));
        double ms = 0.0;
        REQUIRE(!measured.estimate(
            device::PHONE, 6, 128, 128, false,
            real_stage_phase::SETUP, ms));
        REQUIRE(measured.estimate(
            device::PHONE, 6, 128, 128, false,
            real_stage_phase::COMPUTE, ms));
        REQUIRE(std::fabs(ms - 30.0) < 1e-6);
        REQUIRE(measured.estimate(
            device::PHONE, 3, 64, 128, false,
            real_stage_phase::COMPUTE, ms));
        REQUIRE(ms > 0.0);
        REQUIRE(!measured.estimate(
            device::CPU, 3, 64, 128, false,
            real_stage_phase::COMPUTE, ms));
        std::remove(file);
    }

    model m = mock_profile();

    // First-cycle fine X candidates are available to deterministic A/B
    // runs. A subsequent Cycle must keep this selected X triple unchanged.
    REQUIRE(first_cycle_chunk_candidates.size() == 10);
    for (int x : {32, 48, 64, 80, 96, 112, 128, 160, 192, 256}) {
        REQUIRE(first_cycle_chunk_supported(x));
    }
    for (int x : {8, 12, 16, 20, 24, 40, 56}) {
        REQUIRE(!first_cycle_chunk_supported(x));
    }

    // Forced APPLY_WIDE A/B may test one logical G/C/P pass without
    // broadening the automatic Planner's 2..5-Cycle search contract.
    {
        bool strict_rejected = false;
        try {
            (void) llama_region_ring_parse("G33,C3,P4", 40);
        } catch (const std::exception &) {
            strict_rejected = true;
        }
        REQUIRE(strict_rejected);

        const auto single =
            llama_region_ring_parse_apply_wide_layout(
                "G33,C3,P4", 40);
        REQUIRE(single.size() == 3);
        REQUIRE(llama_region_ring_single_cycle_force_compatible(
            single, 40));

        const auto no_gpu =
            llama_region_ring_parse_apply_wide_layout(
                "G0,C3,P37", 40);
        REQUIRE(no_gpu.size() == 2);
        REQUIRE(no_gpu[0].device == device::CPU);
        REQUIRE(no_gpu[1].device == device::PHONE);
        REQUIRE(llama_region_ring_single_cycle_force_compatible(
            no_gpu, 40));

        const auto no_cpu =
            llama_region_ring_parse_apply_wide_layout(
                "G33,C0,P7", 40);
        REQUIRE(no_cpu.size() == 2);
        REQUIRE(no_cpu[0].device == device::GPU);
        REQUIRE(no_cpu[1].device == device::PHONE);
        REQUIRE(llama_region_ring_single_cycle_force_compatible(
            no_cpu, 40));

        // A forced G->C plan may end on PC, without any Phone Region.
        const auto no_phone =
            llama_region_ring_parse_apply_wide_layout(
                "G37,C3,P0", 40);
        REQUIRE(llama_region_ring_single_cycle_force_compatible(
            no_phone, 40));

        // A zero-count stage is allowed, but a forced collaborative
        // single-Cycle A/B must still involve at least two devices.
        const auto phone_only =
            llama_region_ring_parse_apply_wide_layout(
                "G0,C0,P40", 40);
        REQUIRE(!llama_region_ring_single_cycle_force_compatible(
            phone_only, 40));

        // Exact 64-layer CPU-free 8-cycle layout is valid for forced APPLY.
        // Automatic search remains limited to 2-4 cycles.
        const auto eight_cycle = llama_region_ring_parse_apply_wide_layout(
            "G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1,G7,P1", 64);
        REQUIRE(eight_cycle.size() == 16);
        REQUIRE(llama_region_ring_apply_topology_compatible(eight_cycle, 64));
        candidate forced_eight_cycle;
        forced_eight_cycle.cycles = 8;
        forced_eight_cycle.xc = forced_eight_cycle.xg =
            forced_eight_cycle.xp = 128;
        forced_eight_cycle.concrete_regions = eight_cycle;
        std::vector<llama_region_ring_region> eight_rebuilt;
        REQUIRE(make_regions(forced_eight_cycle, 64, eight_rebuilt));
        REQUIRE(eight_rebuilt.size() == 16);
        REQUIRE(eight_rebuilt.back().layer_begin == 63);
        const auto pc_eight_cycle = llama_region_ring_parse_apply_wide_layout(
            "G7,C1,G7,C1,G7,C1,G7,C1,G7,C1,G7,C1,G7,C1,G7,C1", 64);
        candidate forced_pc_eight_cycle;
        forced_pc_eight_cycle.cycles = 8;
        forced_pc_eight_cycle.xc = forced_pc_eight_cycle.xg =
            forced_pc_eight_cycle.xp = 128;
        forced_pc_eight_cycle.concrete_regions = pc_eight_cycle;
        REQUIRE(make_regions(forced_pc_eight_cycle, 64, eight_rebuilt));
        REQUIRE(eight_rebuilt.size() == 16);
        REQUIRE(eight_rebuilt.back().device == device::CPU);


        candidate forced_two_device;
        forced_two_device.cycles = 1;
        forced_two_device.c = 3;
        forced_two_device.g = 0;
        forced_two_device.p = 37;
        forced_two_device.xc = 64;
        forced_two_device.xg = 64;
        forced_two_device.xp = 64;
        forced_two_device.concrete_regions = no_gpu;
        std::vector<llama_region_ring_region> rebuilt;
        REQUIRE(make_regions(forced_two_device, 40, rebuilt));
        REQUIRE(rebuilt.size() == 2);
        REQUIRE(simulate(m, rebuilt, forced_two_device));
        REQUIRE(forced_two_device.wall_ms > 0.0);
        REQUIRE(forced_two_device.tasks == 12);

        // A one-pass three-device pipeline and a zero-CPU two-device
        // pipeline must both make progress with the real interval DAG.
        model single_model = mock_profile();
        single_model.layers = 40;
        candidate forced_three;
        forced_three.cycles = 1;
        forced_three.xc = forced_three.xg = forced_three.xp = 64;
        forced_three.concrete_regions = single;
        REQUIRE(make_regions(forced_three, 40, rebuilt));
        REQUIRE(rebuilt.size() == 3);
        REQUIRE(simulate(single_model, rebuilt, forced_three));
        REQUIRE(forced_three.tasks == 18);
        REQUIRE(forced_three.wall_ms > 0.0);

        candidate forced_no_cpu;
        forced_no_cpu.cycles = 1;
        forced_no_cpu.xc = forced_no_cpu.xg = 64;
        forced_no_cpu.xp = 128;
        forced_no_cpu.concrete_regions = no_cpu;
        REQUIRE(make_regions(forced_no_cpu, 40, rebuilt));
        REQUIRE(rebuilt.size() == 2);
        REQUIRE(simulate(single_model, rebuilt, forced_no_cpu));
        REQUIRE(forced_no_cpu.tasks == 9);

        // PC-only forced geometry is executable; one-device Phone-only
        // remains invalid for collaborative Region Ring.
        candidate forced_pc = forced_three;
        forced_pc.concrete_regions = no_phone;
        REQUIRE(make_regions(forced_pc, 40, rebuilt));
        REQUIRE(rebuilt.size() == 2);
        REQUIRE(rebuilt.back().device == device::CPU);
        REQUIRE(simulate(single_model, rebuilt, forced_pc));
        candidate invalid = forced_three;
        invalid.concrete_regions = phone_only;
        REQUIRE(!make_regions(invalid, 40, rebuilt));

        REQUIRE(llama_region_ring_gpu_initial_bank_count(0) == 0);
        REQUIRE(llama_region_ring_gpu_initial_bank_count(1) == 1);
        REQUIRE(llama_region_ring_gpu_initial_bank_count(2) == 2);
        REQUIRE(llama_region_ring_gpu_initial_bank_count(4) == 2);

        // Reproduce the two-token warmup -> 358-token prefill failure:
        // demand-loaded Bank A (region 0) and Bank B (region 3) are
        // truly resident even when the separate preload flag is stale.
        // Residency must be determined from the Bank state itself.
        {
            const std::vector<size_t> gpu_order {0, 3, 6};
            std::array<bool, 2> bank_ready {{false, false}};
            std::array<size_t, 2> bank_owner {{
                std::numeric_limits<size_t>::max(),
                std::numeric_limits<size_t>::max()
            }};
            REQUIRE(!llama_region_ring_gpu_initial_banks_match(
                gpu_order, bank_ready, bank_owner));
            bank_ready[0] = true;
            bank_owner[0] = 0;
            REQUIRE(!llama_region_ring_gpu_initial_banks_match(
                gpu_order, bank_ready, bank_owner));
            bank_ready[1] = true;
            bank_owner[1] = 3;
            REQUIRE(llama_region_ring_gpu_initial_banks_match(
                gpu_order, bank_ready, bank_owner));
            // A third GPU region overwrites A: the next formal prefill
            // MUST reject/reload rather than trusting a stale true flag.
            bank_owner[0] = 6;
            REQUIRE(!llama_region_ring_gpu_initial_banks_match(
                gpu_order, bank_ready, bank_owner));
            bank_owner[0] = 0;
            bank_ready[1] = false;
            REQUIRE(!llama_region_ring_gpu_initial_banks_match(
                gpu_order, bank_ready, bank_owner));
            const std::vector<size_t> one_gpu {0};
            REQUIRE(llama_region_ring_gpu_initial_banks_match(
                one_gpu, bank_ready, bank_owner));
            const std::vector<size_t> no_gpu_regions;
            REQUIRE(!llama_region_ring_gpu_initial_banks_match(
                no_gpu_regions, bank_ready, bank_owner));
        }

        // The first GPU Region of a single-Cycle plan is load-time
        // resident in Bank A. It must not contribute prompt H2D time.
        single_model.gpu_weight_streaming = true;
        single_model.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                bytes = (size_t) (end - begin) * 1024;
                return true;
            };
        single_model.gpu_weight_h2d_ms =
            [](size_t bytes, double & ms) {
                ms = bytes / 1024.0;
                return true;
            };
        std::array<size_t, 2> single_bank_peaks {};
        REQUIRE(gpu_weight_bank_peaks(
            single_model, single, single_bank_peaks));
        REQUIRE(single_bank_peaks[0] > 0);
        REQUIRE(single_bank_peaks[1] == 0);
        double prompt_h2d = -1.0;
        REQUIRE(gpu_weight_h2d_total(
            single_model, single, prompt_h2d));
        REQUIRE(prompt_h2d == 0.0);

        forced_three = {};
        forced_three.cycles = 1;
        forced_three.xc = forced_three.xg = forced_three.xp = 64;
        forced_three.concrete_regions = single;
        REQUIRE(simulate(single_model, single, forced_three));
        REQUIRE(forced_three.weight_h2d_busy_ms == 0.0);
        REQUIRE(forced_three.weight_h2d_startup_ms == 0.0);
        REQUIRE(forced_three.weight_h2d_exposed_ms == 0.0);

        // H2D curve is optional when there are at most two GPU Regions.
        // It remains mandatory for an actual rank2+ rolling replacement.
        single_model.gpu_weight_h2d_ms = {};
        REQUIRE(gpu_weight_h2d_total(
            single_model, single, prompt_h2d));
        REQUIRE(prompt_h2d == 0.0);
        REQUIRE(simulate(single_model, single, forced_three));
        REQUIRE(forced_three.weight_h2d_busy_ms == 0.0);

        const auto three_gpu_regions = llama_region_ring_parse(
            "G5,C2,P5,G5,C2,P5,G10,C2,P4", 40);
        REQUIRE(!gpu_weight_h2d_total(
            single_model, three_gpu_regions, prompt_h2d));
        candidate rolling_without_profile;
        rolling_without_profile.xc = 64;
        rolling_without_profile.xg = 64;
        rolling_without_profile.xp = 64;
        std::string missing_weight_profile;
        REQUIRE(!simulate(
            single_model, three_gpu_regions,
            rolling_without_profile, &missing_weight_profile));
        REQUIRE(missing_weight_profile == "WEIGHT_PROFILE_MISSING");

        std::array<size_t, 2> no_gpu_bank_peaks {};
        REQUIRE(gpu_weight_bank_peaks(
            single_model, no_gpu, no_gpu_bank_peaks));
        REQUIRE(no_gpu_bank_peaks[0] == 0);
        REQUIRE(no_gpu_bank_peaks[1] == 0);

        // With G0 there is no CUDA weight bank at all: no GPU weight-size
        // callback or H2D curve may be required by a forced CPU->Phone DAG.
        model zero_gpu_profile = single_model;
        zero_gpu_profile.gpu_region_weight_bytes = {};
        REQUIRE(gpu_weight_bank_peaks(
            zero_gpu_profile, no_gpu, no_gpu_bank_peaks));
        REQUIRE(no_gpu_bank_peaks[0] == 0);
        REQUIRE(no_gpu_bank_peaks[1] == 0);
        candidate zero_gpu_plan;
        zero_gpu_plan.cycles = 1;
        zero_gpu_plan.xc = zero_gpu_plan.xg = zero_gpu_plan.xp = 64;
        zero_gpu_plan.concrete_regions = no_gpu;
        REQUIRE(simulate(zero_gpu_profile, no_gpu, zero_gpu_plan));
        REQUIRE(zero_gpu_plan.tasks == 12);
        REQUIRE(zero_gpu_plan.weight_h2d_busy_ms == 0.0);
    }

    // Match the observed 358-token forced A/B: G32/C128/P128.
    // Both legacy GET and Arena Stream charge a single complete P128
    // frame per producing Chunk. They differ only in Phone worker ownership.
    {
        model transport = mock_profile();
        transport.layers = 40;
        transport.tokens = 358;
        const auto layout = llama_region_ring_parse(
            "G11,C1,P1,G11,C1,P2,G11,C1,P1", 40);
        candidate legacy;
        legacy.xg = 32;
        legacy.xc = 128;
        legacy.xp = 128;
        REQUIRE(simulate(transport, layout, legacy));
        REQUIRE(legacy.tasks == 54);
        REQUIRE(legacy.transfer_event_count[0] == 36);
        REQUIRE(legacy.stage_copy_call_proxy_count[0] == 36);
        REQUIRE(legacy.transfer_event_count[1] == 9);
        REQUIRE(legacy.stage_copy_call_proxy_count[1] == 9);
        REQUIRE(legacy.transfer_event_count[2] == 6);
        REQUIRE(legacy.stage_copy_call_proxy_count[2] == 6);
        REQUIRE(legacy.transfer_service_ms[2] > 0.0);

        transport.phone_full_return_stream = true;
        candidate arena = legacy;
        REQUIRE(simulate(transport, layout, arena));
        REQUIRE(arena.transfer_event_count[2] == 6);
        REQUIRE(arena.stage_copy_call_proxy_count[2] == 6);
        REQUIRE(arena.phone_full_stream_frames == 6);
        REQUIRE(arena.transfer_payload_bytes[2] ==
                legacy.transfer_payload_bytes[2]);
    }

    // A CPU64 producer is gathered into ONE Phone128 input SET, while
    // Phone128 output GET fans out to four GPU32 consumers. These are
    // physical RPC calls, not four interval-edge payments.
    {
        model wire = mock_profile();
        wire.tokens = 128;
        wire.hidden = 32;
        wire.slot_pool = 0;
        wire.compute_ms = [](device, int, int, int, double & ms) {
            ms = 0.0;
            return true;
        };
        wire.transfer_ms = [](device, device, size_t,
                              double & ms) {
            ms = 10.0;
            return true;
        };
        const std::vector<llama_region_ring_region> c2p {
            {device::CPU, 0, 1}, {device::PHONE, 1, 2}
        };
        candidate set;
        set.xc = 64; set.xp = 128; set.xg = 32;
        REQUIRE(simulate(wire, c2p, set));
        REQUIRE(set.transfer_event_count[1] == 1);
        REQUIRE(set.transfer_payload_bytes[1] ==
                uint64_t(128 * 32 * sizeof(float)));
        REQUIRE(set.wall_ms == 10.0);

        const std::vector<llama_region_ring_region> p2g {
            {device::PHONE, 0, 1}, {device::GPU, 1, 2}
        };
        candidate get = set;
        REQUIRE(simulate(wire, p2g, get));
        REQUIRE(get.transfer_event_count[2] == 1);
        REQUIRE(get.transfer_payload_bytes[2] ==
                uint64_t(128 * 32 * sizeof(float)));
        REQUIRE(get.wall_ms == 10.0);
    }

    // Dynamic link competition: P2C and C2P can overlap even though
    // each direction has its own FIFO. When one transfer finishes first,
    // the survivor resumes at solo rate, not the duplex rate until the
    // end of the original fixed duration. Use a full two-chunk pipeline.
    {
        model wire = mock_profile();
        wire.tokens = 128;
        wire.hidden = 32;
        wire.slot_pool = 0;
        wire.compute_ms = [](device, int, int, int, double & ms) {
            ms = 0.0;
            return true;
        };
        wire.transfer_ms = [](device, device, size_t,
                              double & ms) {
            ms = 10.0;
            return true;
        };
        const std::vector<llama_region_ring_region> pipeline {
            {device::PHONE, 0, 1}, {device::CPU, 1, 2},
            {device::PHONE, 2, 3}
        };
        candidate serial;
        serial.xp = serial.xc = serial.xg = 64;
        std::string reason;
        REQUIRE(simulate(wire, pipeline, serial, &reason));
        REQUIRE(serial.transfer_event_count[1] == 2);
        REQUIRE(serial.transfer_event_count[2] == 2);

        model independent = wire;
        independent.shared_phone_link = false;
        candidate ideal = serial;
        REQUIRE(simulate(independent, pipeline, ideal, &reason));

        model measured = independent;
        measured.duplex_phone_contention = true;
        measured.duplex_slowdown = [](
                size_t c2p_bytes, size_t p2c_bytes,
                double & c2p, double & p2c) {
            if (c2p_bytes == 0 || p2c_bytes == 0) {
                return false;
            }
            c2p = 1.5; p2c = 1.25;
            return true;
        };
        candidate contended = serial;
        REQUIRE(simulate(measured, pipeline, contended, &reason));
        REQUIRE(contended.duplex_overlap_ms > 0.0);
        REQUIRE(ideal.wall_ms < contended.wall_ms);
        REQUIRE(contended.wall_ms < serial.wall_ms);
        REQUIRE(std::fabs(ideal.wall_ms - 30.0) < 1e-6);
        REQUIRE(std::fabs(contended.wall_ms - 34.1666666667) < 1e-5);

        measured.shared_phone_link = true;
        candidate invalid = serial;
        reason.clear();
        REQUIRE(!simulate(measured, pipeline, invalid, &reason));
        REQUIRE(reason == "INVALID_DUPLEX_LINK_MODEL");

        // Asymmetric tail: a 64-token C2P input can overlap the final
        // 32-token P2C producer, and must query DIFFERENT payload sizes
        // for the two directional slowdown curves.
        model asymmetric = independent;
        asymmetric.tokens = 96;
        asymmetric.duplex_phone_contention = true;
        int asymmetric_queries = 0;
        asymmetric.duplex_slowdown = [&](
                size_t c2p_bytes, size_t p2c_bytes,
                double & c2p, double & p2c) {
            if (c2p_bytes != p2c_bytes) {
                ++asymmetric_queries;
            }
            c2p = 1.3;
            p2c = 1.2;
            return true;
        };
        candidate asym;
        asym.xp = 64;
        asym.xc = 32;
        asym.xg = 64;
        REQUIRE(simulate(asymmetric, pipeline, asym, &reason));
        REQUIRE(asym.duplex_overlap_ms > 0.0);
        REQUIRE(asymmetric_queries > 0);
    }

    // Opt-in Phone Full stream: each Phone Chunk is ONE wire frame,
    // regardless of the following GPU/CPU Chunk size. The PC Receiver
    // releases every intersecting downstream task only when that whole
    // frame is delivered. Legacy GET uses identical frames but blocks Phone.
    {
        model stream = mock_profile();
        stream.layers = 40;
        stream.tokens = 358;
        stream.hidden = 5120;
        stream.slot_pool = 0;
        stream.phone_full_return_stream = true;
        const auto layout = llama_region_ring_parse(
            "G11,C1,P1,G11,C1,P2,G11,C1,P1", 40);
        std::vector<size_t> phone_to_gpu_payloads;
        stream.transfer_ms =
            [&](device from, device to, size_t bytes, double & ms) {
                if (from == device::PHONE && to == device::GPU) {
                    phone_to_gpu_payloads.push_back(bytes);
                }
                ms = 0.4 + bytes / 65536.0;
                return true;
            };

        candidate frame_plan;
        frame_plan.xc = 128;
        frame_plan.xg = 32;
        frame_plan.xp = 128;
        std::string why;
        REQUIRE(simulate(stream, layout, frame_plan, &why));
        REQUIRE(frame_plan.phone_full_stream_frames == 6);
        REQUIRE(frame_plan.phone_full_stream_bytes ==
                uint64_t(2) * 358 * 5120 * sizeof(float));
        REQUIRE(phone_to_gpu_payloads.size() == 6);
        for (size_t k = 0; k < phone_to_gpu_payloads.size(); ++k) {
            const int chunk_tokens = k % 3 == 2 ? 102 : 128;
            REQUIRE(phone_to_gpu_payloads[k] ==
                    size_t(chunk_tokens) * 5120 * sizeof(float));
        }

        model legacy = stream;
        legacy.phone_full_return_stream = false;
        phone_to_gpu_payloads.clear();
        candidate get_plan = frame_plan;
        REQUIRE(simulate(legacy, layout, get_plan, &why));
        REQUIRE(get_plan.phone_full_stream_frames == 0);
        REQUIRE(get_plan.phone_full_stream_bytes == 0);
        // The wire frame count and payload must now agree with the
        // producer-owned Phone GET; only Phone worker timing differs.
        REQUIRE(phone_to_gpu_payloads.size() == 6);
        REQUIRE(get_plan.edges == frame_plan.edges);
        REQUIRE(get_plan.transfer_event_count[2] == 6);
        REQUIRE(get_plan.wall_ms + 1e-6 >= frame_plan.wall_ms);

        // The user's follow-up A/B shape: same 40-layer Full layout,
        // XC=XG=XP=64. The two middle Phone regions each produce 6 frames.
        phone_to_gpu_payloads.clear();
        candidate all64;
        all64.xc = all64.xg = all64.xp = 64;
        REQUIRE(simulate(stream, layout, all64, &why));
        REQUIRE(all64.phone_full_stream_frames == 12);
        REQUIRE(all64.phone_full_stream_bytes ==
                uint64_t(2) * 358 * 5120 * sizeof(float));
        REQUIRE(phone_to_gpu_payloads.size() == 12);

        // Phone-autonomous final L39 returns six additional frames to the
        // PC Head. Pre-registration happens before the DAG, so no Graph
        // registration time is charged to the Phone compute lane.
        model final = stream;
        final.phone_autonomous_prebuild = true;
        final.phone_autonomous_final = true;
        final.phone_auto_setup_per_graph_ms = 7.0;
        final.phone_auto_final_head_ms = 11.0;
        final.phone_registration_cost =
            [](llama_region_ring_stage_kind kind, int, int, bool,
               double & ms) {
                ms = kind == llama_region_ring_stage_kind::PHONE ? 5.0 : 0.0;
                return true;
            };
        candidate autonomous = all64;
        REQUIRE(simulate(final, layout, autonomous, &why));
        REQUIRE(autonomous.tasks == all64.tasks);
        REQUIRE(autonomous.phone_full_stream_frames == 18);
        REQUIRE(autonomous.phone_auto_terminal_frames == 6);
        REQUIRE(autonomous.phone_auto_terminal_bytes ==
                uint64_t(358) * 5120 * sizeof(float));
        REQUIRE(autonomous.phone_full_stream_bytes ==
                uint64_t(3) * 358 * 5120 * sizeof(float));
        REQUIRE(autonomous.transfer_event_count[2] ==
                all64.transfer_event_count[2] + 6);
        REQUIRE(std::fabs(autonomous.phone_auto_setup_ms - 126.0) < 1e-6);
        REQUIRE(std::fabs(autonomous.phone_auto_head_ms - 11.0) < 1e-6);

        model no_head = final;
        no_head.phone_auto_final_head_ms = 0.0;
        candidate no_head_plan = all64;
        REQUIRE(simulate(no_head, layout, no_head_plan, &why));
        REQUIRE(std::fabs(autonomous.wall_ms -
                no_head_plan.wall_ms - 11.0) < 1e-6);
        REQUIRE(std::fabs(autonomous.busy_ms[(size_t) device::PHONE] -
                no_head_plan.busy_ms[(size_t) device::PHONE]) < 1e-6);

        model more_setup = final;
        more_setup.phone_auto_setup_per_graph_ms = 9.0;
        candidate more_setup_plan = all64;
        REQUIRE(simulate(more_setup, layout, more_setup_plan, &why));
        REQUIRE(std::fabs(more_setup_plan.wall_ms -
                autonomous.wall_ms - 36.0) < 1e-6);

        model invalid_autonomous = final;
        invalid_autonomous.phone_full_return_stream = false;
        candidate invalid_plan = all64;
        REQUIRE(!simulate(invalid_autonomous, layout, invalid_plan, &why));
        REQUIRE(why == "PHONE_AUTONOMOUS_MODEL_INVALID");

        // A single final Phone Region also drains all its P2C frames.
        const std::vector<llama_region_ring_region> one_final {
            {device::CPU, 0, 1}, {device::PHONE, 1, 2}
        };
        final.layers = 2;
        candidate final_only;
        final_only.xc = final_only.xg = final_only.xp = 64;
        REQUIRE(simulate(final, one_final, final_only, &why));
        REQUIRE(final_only.phone_full_stream_frames == 6);
        REQUIRE(final_only.phone_auto_terminal_frames == 6);
        REQUIRE(final_only.phone_auto_terminal_bytes ==
                uint64_t(358) * 5120 * sizeof(float));
        REQUIRE(final_only.tasks == 12);

        // Real autonomy runs a separate Phone PREPARE worker and a separate
        // Compute worker. Two successive 64-token Chunks can overlap a
        // 10ms Upload/Prepare with the preceding 20ms compute. A fake
        // shared PREPARE lock would overestimate 60ms vs the true 50ms.
        model overlap = mock_profile();
        overlap.tokens = 128;
        overlap.hidden = 32;
        overlap.slot_pool = 0;
        overlap.phone_autonomous_prebuild = true;
        overlap.phone_autonomous_final = true;
        overlap.phone_full_return_stream = true;
        overlap.phone_autonomous_prepare_overlap = true;
        overlap.phone_registration_cost =
            [](llama_region_ring_stage_kind, int, int, bool,
               double & ms) { ms = 0.0; return true; };
        overlap.compute_ms =
            [](device d, int, int, int, double & ms) {
                ms = d == device::PHONE ? 20.0 : 0.0;
                return true;
            };
        overlap.prepare_ms =
            [](device d, int, int, int, double & ms) {
                ms = d == device::PHONE ? 10.0 : 0.0;
                return true;
            };
        overlap.transfer_ms =
            [](device, device, size_t, double & ms) {
                ms = 0.0;
                return true;
            };
        const std::vector<llama_region_ring_region> overlap_layout {
            {device::CPU, 0, 1}, {device::PHONE, 1, 2}
        };
        candidate prepared_overlap;
        prepared_overlap.xc = prepared_overlap.xg =
            prepared_overlap.xp = 64;
        REQUIRE(simulate(
            overlap, overlap_layout, prepared_overlap, &why));
        if (std::fabs(prepared_overlap.wall_ms - 50.0) >= 1e-6) {
            std::fprintf(stderr,
                "[PHONE_PREPARE_DAG_DIAG] actual_wall_ms=%.6f "
                "expected_wall_ms=50.000000 prepare_busy_ms=%.6f "
                "compute_busy_ms=%.6f tasks=%d events=%d reason=%s\n",
                prepared_overlap.wall_ms,
                prepared_overlap.phone_prepare_busy_ms,
                prepared_overlap.busy_ms[(size_t) device::PHONE],
                prepared_overlap.tasks, prepared_overlap.edges,
                why.c_str());
        }
        REQUIRE(std::fabs(prepared_overlap.wall_ms - 50.0) < 1e-6);
        REQUIRE(std::fabs(
            prepared_overlap.phone_prepare_busy_ms - 20.0) < 1e-6);
        REQUIRE(std::fabs(
            prepared_overlap.busy_ms[(size_t) device::PHONE] - 40.0) < 1e-6);

        overlap.phone_autonomous_prepare_overlap = false;
        candidate gated = prepared_overlap;
        REQUIRE(simulate(overlap, overlap_layout, gated, &why));
        REQUIRE(std::fabs(gated.wall_ms - 60.0) < 1e-6);
    }

    // A big Phone Chunk must NOT unblock an early small GPU Chunk at the
    // first subset of its payload. A single frame costs one wire startup
    // (10 ms), not four 10-ms transfers. The GPU gets all four pieces only
    // at t=11 ms, not progressively at 11,21,31,41 ms.
    {
        model synthetic = mock_profile();
        synthetic.layers = 2;
        synthetic.tokens = 128;
        synthetic.hidden = 16;
        synthetic.slot_pool = 0;
        synthetic.phone_full_return_stream = true;
        synthetic.compute_ms =
            [](device d, int, int, int, double & ms) {
                ms = d == device::PHONE ? 1.0 : 0.0;
                return true;
            };
        synthetic.transfer_ms =
            [](device, device, size_t, double & ms) {
                ms = 10.0;
                return true;
            };
        const std::vector<llama_region_ring_region> two_regions {
            {device::PHONE, 0, 1}, {device::GPU, 1, 2}
        };
        candidate frame;
        frame.xp = 128;
        frame.xg = 32;
        REQUIRE(simulate(synthetic, two_regions, frame));
        REQUIRE(frame.tasks == 5);
        REQUIRE(frame.edges == 1);
        REQUIRE(frame.phone_full_stream_frames == 1);
        REQUIRE(std::fabs(frame.wall_ms - 11.0) < 1e-6);

        // Two captured frames must traverse ONE P2C Sender/socket:
        // Phone computes at t=1,2 while the first frame is in flight,
        // but the two 10-ms wire sends complete at t=11 and t=21.
        candidate serialized;
        serialized.xp = 64;
        serialized.xg = 32;
        REQUIRE(simulate(synthetic, two_regions, serialized));
        REQUIRE(serialized.phone_full_stream_frames == 2);
        REQUIRE(serialized.edges == 2);
        REQUIRE(std::fabs(serialized.wall_ms - 21.0) < 1e-6);

        synthetic.phone_full_return_stream = false;
        candidate get = frame;
        REQUIRE(simulate(synthetic, two_regions, get));
        REQUIRE(get.edges == 1);
        REQUIRE(get.phone_full_stream_frames == 0);
        REQUIRE(std::fabs(get.wall_ms - 11.0) < 1e-6);

        synthetic.phone_full_return_stream = true;
        candidate gather;
        gather.xp = 32;
        gather.xg = 128;
        REQUIRE(simulate(synthetic, two_regions, gather));
        REQUIRE(gather.edges == 4);
        REQUIRE(gather.phone_full_stream_frames == 4);
        REQUIRE(std::fabs(gather.wall_ms - 41.0) < 1e-6);

        // The minimax E transfer helper uses exactly the same full-frame
        // cost model as the event simulation (one startup per Phone Chunk).
        double streamed = 0.0;
        double old_interval = 0.0;
        REQUIRE(region_ring_handoff_ms_per_token(
            synthetic, device::PHONE, device::GPU, 128, 32, streamed));
        synthetic.phone_full_return_stream = false;
        REQUIRE(region_ring_handoff_ms_per_token(
            synthetic, device::PHONE, device::GPU, 128, 32, old_interval));
        REQUIRE(std::fabs(streamed - 10.0 / 128.0) < 1e-10);
        REQUIRE(std::fabs(old_interval - 10.0 / 128.0) < 1e-10);
    }

    // The Stream switch must not silently reinterpret directional Tensor
    // P2C returns as Phone Full Arena frames.
    {
        model only_full = mock_profile();
        only_full.phone_full_return_stream = true;
        const auto directional = llama_region_ring_parse(
            "G4,C10,C2P1,P8,P2C1,G4,C7,P5", 40);
        candidate rejected;
        std::string why;
        REQUIRE(!simulate(only_full, directional, rejected, &why));
        REQUIRE(why == "PHONE_FULL_STREAM_DIRECTIONAL_UNSUPPORTED");
        // A full-only baseline is required even for forced experiments:
        // search_runtime_applicable() simulates its baseline before applying
        // LLAMA_HYBRID_REGION_RING_FORCE_LAYOUT.
        const auto compatible =
            llama_region_ring_full_only_baseline(directional, 40);
        only_full.layers = 40;
        only_full.slot_pool = 0;
        candidate baseline;
        baseline.xc = 64;
        baseline.xg = 64;
        baseline.xp = 64;
        why.clear();
        REQUIRE(estimate_region_ring_balance(
            only_full, compatible, baseline));
        REQUIRE(simulate(only_full, compatible, baseline, &why));
        REQUIRE(baseline.wall_ms > 0.0);
        REQUIRE(baseline.phone_full_stream_frames == 6);
    }

    // GPU peak memory is a hard constraint BEFORE first-Cycle E. The
    // streamed VRAM requirement is max(G0,G2) + max(G1,G3), not the
    // sum of every GPU Cycle. Future cycles reserve one mandatory GPU
    // layer at the known next start plus their minimum KV footprint.
    {
        model bank = mock_profile();
        bank.layers = 32;
        bank.slot_pool = 0;
        bank.gpu_weight_streaming = true;
        bank.gpu_memory_budget_bytes = 1600.0L;
        bank.gpu_kv_bytes_per_layer = 5.0L;
        bank.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                bytes = (size_t) (end - begin) * 100;
                return true;
            };
        const std::vector<llama_region_ring_region> first {
            {device::GPU, 0, 6}, {device::CPU, 6, 7},
            {device::PHONE, 7, 8}
        };
        const auto all = llama_region_ring_parse(
            "G6,C1,P1,G7,C1,P1,G5,C1,P1,G6,C1,P1", 32);
        gpu_prefix_memory_bound initial, completed;
        REQUIRE(gpu_prefix_memory_feasible(
            bank, first, 4, 16, &initial));
        REQUIRE(initial.bank0_bytes == 600.0L);
        REQUIRE(initial.bank1_bytes == 100.0L);
        REQUIRE(initial.gpu_kv_min_bytes == 45.0L);
        REQUIRE(initial.total_min_bytes == 745.0L);
        REQUIRE(initial.bank0_bytes < initial.single_bank_capacity_bytes);
        REQUIRE(gpu_prefix_memory_feasible(
            bank, all, 4, 16, &completed));
        REQUIRE(completed.bank0_bytes == 600.0L);
        REQUIRE(completed.bank1_bytes == 700.0L);
        REQUIRE(completed.gpu_kv_min_bytes == 120.0L);
        REQUIRE(completed.total_min_bytes == 1420.0L);
        REQUIRE(completed.bank0_bytes < completed.single_bank_capacity_bytes);
        REQUIRE(completed.bank1_bytes < completed.bank1_capacity_bytes);
        bank.gpu_memory_budget_bytes = 1350.0L;
        REQUIRE(gpu_prefix_memory_feasible(bank, first, 4, 16));
        REQUIRE(!gpu_prefix_memory_feasible(bank, all, 4, 16));
        bank.gpu_memory_budget_bytes = 700.0L;
        REQUIRE(!gpu_prefix_memory_feasible(bank, first, 4, 16));

        bank.gpu_weight_streaming = false;
        bank.gpu_memory_budget_bytes = 2520.0L;
        REQUIRE(gpu_prefix_memory_feasible(
            bank, all, 4, 16, &completed));
        REQUIRE(completed.total_min_bytes == 2520.0L);
        bank.gpu_memory_budget_bytes = 2519.0L;
        REQUIRE(!gpu_prefix_memory_feasible(bank, all, 4, 16));

        bank.gpu_weight_streaming = true;
        bank.slot_pool = 2;
        bank.hidden = 8;
        bank.gpu_memory_budget_bytes = 4400.0L;
        REQUIRE(gpu_prefix_memory_feasible(
            bank, first, 4, 16, &initial));
        REQUIRE(initial.scratch_bytes == 3072.0L);
        REQUIRE(initial.total_min_bytes == 3817.0L);

        // A one-Cycle lower bound may fit even though every legal
        // following Cycle MUST place a large layer into Bank 1.
        // Such a seed must be rejected BEFORE E ranking, not after Beam.
        model future = mock_profile();
        future.layers = 32;
        future.slot_pool = 0;
        future.gpu_weight_streaming = true;
        future.gpu_memory_budget_bytes = 1280.0L;
        future.gpu_kv_bytes_per_layer = 5.0L;
        future.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                bytes = 0;
                for (int layer = begin; layer < end; ++layer) {
                    bytes += layer < 14 ? 100 : 800;
                }
                return true;
            };
        REQUIRE(gpu_prefix_memory_feasible(
            future, first, 4, 16));
        gpu_prefix_memory_bound min_complete;
        REQUIRE(!gpu_minimum_complete_first_cycle_memory(
            future, 6, 1, 1, 4, 6, 10, 2, min_complete));
        future.gpu_memory_budget_bytes = 1700.0L;
        REQUIRE(gpu_minimum_complete_first_cycle_memory(
            future, 6, 1, 1, 4, 6, 10, 2, min_complete));
        REQUIRE(min_complete.total_min_bytes >= 1445.0L);
        REQUIRE(min_complete.total_min_bytes < 1700.0L);
    }

    // Two CUDA Bank schedulers reserve their actual unequal weight peaks,
    // NOT 50% of the available VRAM each. A 600+300+90 layout must PASS
    // with budget=1100 even though Bank A exceeds the fake half limit.
    // Reject only once the full peak sum plus GPU KV reaches the budget.
    {
        model strict = mock_profile();
        strict.layers = 16;
        strict.slot_pool = 0;
        strict.gpu_weight_streaming = true;
        strict.gpu_kv_bytes_per_layer = 10.0L;
        strict.gpu_memory_budget_bytes = 1100.0L;
        strict.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) { return false; }
                bytes = (size_t) (end - begin) * 100;
                return true;
            };
        const auto complete = llama_region_ring_parse(
            "G6,C1,P1,G3,C1,P4", 16);
        std::array<size_t, 2> peaks {};
        REQUIRE(gpu_weight_bank_peaks(strict, complete, peaks));
        REQUIRE(peaks[0] == 600 && peaks[1] == 300);
        // 600 + 300 + 9*10 = 990, below the total 1100 budget.
        REQUIRE((long double) peaks[0] + peaks[1] +
                9 * strict.gpu_kv_bytes_per_layer <
                strict.gpu_memory_budget_bytes);
        long double bank_capacity = 0.0L;
        std::array<long double, 2> capacities {};
        REQUIRE(gpu_streamed_banks_fit(
            strict, complete, 16, &bank_capacity, nullptr,
            &capacities));
        REQUIRE(bank_capacity == 710.0L);
        REQUIRE(capacities[0] == 710.0L);
        REQUIRE(capacities[1] == 410.0L);
        REQUIRE(peaks[0] > (strict.gpu_memory_budget_bytes -
                            9 * strict.gpu_kv_bytes_per_layer) / 2.0L);
        const std::vector<llama_region_ring_region> prefix {
            {device::GPU, 0, 6}, {device::CPU, 6, 7},
            {device::PHONE, 7, 8}
        };
        REQUIRE(gpu_prefix_memory_feasible(
            strict, prefix, 2, 16));
        // Exact total occupancy equals the budget: reject strictly.
        strict.gpu_memory_budget_bytes = 990.0L;
        REQUIRE(!gpu_streamed_banks_fit(
            strict, complete, 16, &bank_capacity));
        REQUIRE(bank_capacity == 600.0L);
        strict.gpu_memory_budget_bytes = 991.0L;
        REQUIRE(gpu_streamed_banks_fit(
            strict, complete, 16, &bank_capacity));
        REQUIRE(bank_capacity == 601.0L);
        strict.gpu_memory_budget_bytes = 0.0L;
        REQUIRE(!gpu_streamed_banks_fit(strict, complete, 16));
        REQUIRE(!gpu_prefix_memory_feasible(strict, prefix, 2, 16));
    }

    // Bank A can exceed half the nominal weight-VRAM headroom when
    // Bank B is smaller; dynamic caches need only fit in aggregate.
    {
        model asym = mock_profile();
        asym.layers = 16;
        asym.slot_pool = 0;
        asym.gpu_weight_streaming = true;
        asym.gpu_kv_bytes_per_layer = 16.0L;
        asym.gpu_memory_budget_bytes = 5000.0L;
        asym.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) { return false; }
                // 8-layer Region A=2400; 7-layer Region B=2100.
                bytes = (size_t) (end - begin) * 300;
                return true;
            };
        const auto shape = llama_region_ring_parse_apply_wide_layout(
            "G8,P1,G7", 16);
        std::array<size_t, 2> peaks {};
        std::array<long double, 2> caps {};
        REQUIRE(gpu_streamed_banks_fit(
            asym, shape, 128, nullptr, &peaks, &caps));
        REQUIRE(peaks[0] == 2400 && peaks[1] == 2100);
        REQUIRE(caps[0] == 5000.0L - 15 * 16 - 2100);
        REQUIRE(caps[1] == 5000.0L - 15 * 16 - 2400);
        REQUIRE(peaks[0] >
            (asym.gpu_memory_budget_bytes - 15 * 16) / 2.0L);
        REQUIRE(peaks[0] < caps[0] && peaks[1] < caps[1]);
        asym.gpu_memory_budget_bytes = 4740.0L;
        REQUIRE(!gpu_streamed_banks_fit(asym, shape, 128));
    }

    // Later Cycles are minor tweaks to the first allocation. CPU=0
    // remains legal, but large migrations of layers are not.
    {
        const auto balanced = llama_region_ring_parse(
            "G8,C2,P6,G9,C1,P6,G7,C3,P6", 48);
        REQUIRE(runtime_cycle_micro_adjusted(balanced));
        const auto cpu_free = llama_region_ring_parse(
            "G9,P5,G8,P6,G10,P4", 42);
        REQUIRE(runtime_cycle_micro_adjusted(cpu_free));
        const auto large_device_shift = llama_region_ring_parse(
            "G8,C2,P6,G5,C5,P6", 32);
        REQUIRE(!runtime_cycle_micro_adjusted(large_device_shift));
        const auto large_width_shift = llama_region_ring_parse(
            "G8,C2,P6,G10,C4,P6", 36);
        REQUIRE(!runtime_cycle_micro_adjusted(large_width_shift));
        const auto cpu_free_large_shift = llama_region_ring_parse(
            "G9,P5,G5,P9", 28);
        REQUIRE(!runtime_cycle_micro_adjusted(cpu_free_large_shift));
    }

    // Search must measure E_min only over GPU-viable seed geometries.
    // Uniform control is unchanged, and terminal Beam states that fail
    // CPU/Phone memory are removed before final top-24 truncation.
    {
        model limited = mock_profile();
        limited.layers = 24;
        limited.tokens = 64;
        limited.slot_pool = 0;
        limited.gpu_weight_streaming = true;
        limited.gpu_memory_budget_bytes = 5000.0L;
        limited.gpu_kv_bytes_per_layer = 10.0L;
        limited.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                bytes = (size_t) (end - begin) * 1000;
                return true;
            };
        limited.gpu_weight_h2d_ms =
            [](size_t bytes, double & ms) {
                ms = (double) bytes / 2000.0;
                return true;
            };
        const auto base = llama_region_ring_parse(
            "G2,C5,P5,G2,C5,P5", 24);
        const auto selected = search_runtime_applicable(
            limited, base, 64, 1, 0.08, 0);
        REQUIRE(selected.first_cycle_gpu_pairs_pruned > 0);
        REQUIRE(selected.first_cycle_gpu_shapes_pruned > 0);
        REQUIRE(selected.first_cycle_single_bank_pruned > 0);
        REQUIRE(selected.first_cycle_selected > 0);
        REQUIRE(selected.first_cycle_selected <= 256);
        REQUIRE(selected.first_cycle_e_pool <= 640);
        REQUIRE(selected.first_cycle_selected <= selected.first_cycle_e_pool);
        REQUIRE(selected.first_cycle_selected ==
                selected.first_cycle_seeds.size());
        for (const auto & seed : selected.first_cycle_seeds) {
            const std::vector<llama_region_ring_region> prefix {
                {device::GPU, 0, seed.g},
                {device::CPU, seed.g, seed.g + seed.c},
                {device::PHONE, seed.g + seed.c, seed.width}
            };
            REQUIRE(gpu_prefix_memory_feasible(
                limited, prefix, seed.cycles, seed.xg));
            REQUIRE(seed.gpu_peak_min_bytes <= seed.gpu_budget_bytes);
            REQUIRE(seed.gpu_bank0_min_bytes <
                    seed.gpu_single_bank_capacity_bytes);
            REQUIRE(seed.gpu_bank1_min_bytes <
                    seed.gpu_bank1_capacity_bytes);
            REQUIRE(seed.gpu_full_possible_min_bytes <=
                    seed.gpu_budget_bytes);
            REQUIRE(seed.gpu_full_possible_min_bytes >=
                    seed.gpu_peak_min_bytes);
            REQUIRE(seed.gpu_budget_bytes == 5000.0L);
        }
        limited.memory_feasible = [](const candidate & c) {
            // Uniform controls remain feasible; every completed
            // nonuniform candidate is intentionally impossible.
            return c.concrete_regions.empty();
        };
        const auto rejected = search_runtime_applicable(
            limited, base, 64, 1, 0.08, 0);
        REQUIRE(rejected.first_cycle_selected > 0);
        REQUIRE(rejected.prefix_full_memory_pruned > 0);
        REQUIRE(rejected.nonuniform_simulated == 0);
    }

    // Complete-layout local refinement must be allowed to improve a plan
    // that the first-Cycle E shortlist never generated. No physical model
    // run occurs: the same mock profile powers all DAG simulations.
    {
        model local = mock_profile();
        local.layers = 12;
        local.tokens = 64;
        local.slot_pool = 0;
        local.compute_ms =
            [](device d, int layers, int tokens, int, double & ms) {
                const double per =
                    d == device::GPU ? 0.003 :
                    d == device::CPU ? 0.02 : 0.18;
                ms = 0.02 + per * layers * tokens;
                return true;
            };
        local.transfer_ms =
            [](device, device, size_t, double & ms) {
                ms = 0.01;
                return true;
            };
        candidate incumbent;
        incumbent.cycles = 2;
        incumbent.g = 3;
        incumbent.c = 1;
        incumbent.p = 2;
        incumbent.xc = 32;
        incumbent.xg = 32;
        incumbent.xp = 48;
        incumbent.concrete_regions = llama_region_ring_parse(
            "G3,C1,P2,G3,C1,P2", 12);
        REQUIRE(estimate_region_ring_balance(
            local, incumbent.concrete_regions, incumbent));
        REQUIRE(simulate(
            local, incumbent.concrete_regions, incumbent));
        const double original_ms = incumbent.wall_ms;
        result nearby;
        nearby.top.push_back(incumbent);
        const auto start_key = llama_region_ring_layout_string(
            incumbent.concrete_regions) + "/32/32/48";
        std::unordered_set<std::string> seen {start_key};
        refine_runtime_local_candidates(local, nearby, seen);
        REQUIRE(nearby.local_anchors > 0);
        REQUIRE(nearby.local_generated > 0);
        REQUIRE(nearby.local_simulated > 0);
        REQUIRE(nearby.local_shortlisted <= 48);
        REQUIRE(nearby.local_improved > 0);
        bool improved = false;
        for (const auto & c : nearby.top) {
            if (c.local_refined && c.wall_ms < original_ms - 0.05) {
                improved = true;
                REQUIRE(c.prefix_cycles == 0);
                REQUIRE(!c.local_from_prefix);
            }
        }
        REQUIRE(improved);

        // The same neighborhood search must honor full per-region memory,
        // even when the unconstrained proxy favors more GPU layers.
        local.region_memory_feasible =
            [](const std::vector<llama_region_ring_region> & rs) {
                for (const auto & region : rs) {
                    if (region.device == device::GPU &&
                            region.layer_end - region.layer_begin > 3) {
                        return false;
                    }
                }
                return true;
            };
        result bounded;
        bounded.top.push_back(incumbent);
        seen.clear();
        seen.insert(start_key);
        refine_runtime_local_candidates(local, bounded, seen);
        REQUIRE(bounded.local_memory_rejected > 0);
        REQUIRE(bounded.local_shortlisted <= 48);
        for (const auto & c : bounded.top) {
            REQUIRE(local.region_memory_feasible(c.concrete_regions));
        }

        // Prefix-origin neighbors preserve origin metadata, not stale
        // prefix E measurements from an already modified full layout.
        candidate prefix_incumbent = incumbent;
        prefix_incumbent.prefix_cycles = 2;
        result from_prefix;
        from_prefix.top.push_back(prefix_incumbent);
        seen.clear();
        seen.insert(start_key);
        local.region_memory_feasible = nullptr;
        refine_runtime_local_candidates(local, from_prefix, seen);
        bool saw_prefix_origin = false;
        for (const auto & c : from_prefix.top) {
            if (c.local_refined) {
                REQUIRE(c.local_from_prefix);
                REQUIRE(c.prefix_cycles == 0);
                saw_prefix_origin = true;
            }
        }
        REQUIRE(saw_prefix_origin);

        // Throughput-origin neighbors retain a separate source label.
        candidate throughput_incumbent = incumbent;
        throughput_incumbent.throughput_seed = true;
        result from_throughput;
        from_throughput.top.push_back(throughput_incumbent);
        seen.clear();
        seen.insert(start_key);
        refine_runtime_local_candidates(local, from_throughput, seen);
        bool saw_throughput_origin = false;
        for (const auto & c : from_throughput.top) {
            if (c.local_refined) {
                REQUIRE(c.local_from_throughput);
                REQUIRE(!c.local_from_prefix);
                saw_throughput_origin = true;
            }
        }
        REQUIRE(saw_throughput_origin);
    }

    // An unsuccessful DAG attempt must still use a throughput-anchor slot.
    // PREPARE is invoked only by simulate(), so every coarse candidate is
    // profile-feasible while every actual DAG evaluation fails immediately.
    {
        model failed = mock_profile();
        failed.layers = 16;
        failed.tokens = 16;
        failed.slot_pool = 0;
        failed.prepare_ms =
            [](device, int, int, int, double & ms) {
                ms = 0.0;
                return false;
            };
        const auto baseline = llama_region_ring_parse(
            "G3,C3,P2,G3,C3,P2", 16);
        const result attempts = search_runtime_applicable(
            failed, baseline, 16, 1, 0.0, 0);
        REQUIRE(!attempts.valid);
        REQUIRE(attempts.throughput_shortlisted > 0);
        REQUIRE(attempts.throughput_shortlisted <= 6);
        REQUIRE(attempts.throughput_simulated == 0);
        REQUIRE(attempts.rejected_deadlock >=
                attempts.throughput_shortlisted);
    }

    // APPLY_WIDE may allocate Phone stages of any positive depth.
    // Runtime validation must not silently reject the Planner's candidates.
    {
        const auto deeper_phone = llama_region_ring_parse(
            "G1,C1,P10,G1,C1,P10", 24);
        REQUIRE(llama_region_ring_apply_topology_compatible(
            deeper_phone, 24));
        const auto single_phone = llama_region_ring_parse(
            "G1,C1,P1,G1,C1,P1", 6);
        REQUIRE(llama_region_ring_apply_topology_compatible(
            single_phone, 6));
    }

    // Handoff cost follows real producer-owned GPU GET frames rather than
    // token interval intersections. Non-dividing X=40 -> X=24
    // sends three producer frames over 96 tokens.
    {
        model handoff = mock_profile();
        handoff.tokens = 96;
        handoff.hidden = 1;
        handoff.transfer_ms =
            [](device, device, size_t bytes, double & ms) {
                ms = 1.0 + (double) bytes / sizeof(float);
                return true;
            };
        double misaligned = 0.0;
        double aligned = 0.0;
        REQUIRE(region_ring_handoff_ms_per_token(
            handoff, device::GPU, device::CPU,
            40, 24, misaligned));
        REQUIRE(region_ring_handoff_ms_per_token(
            handoff, device::GPU, device::CPU,
            24, 24, aligned));
        REQUIRE(std::fabs(misaligned - 99.0 / 96.0) < 1e-12);
        REQUIRE(std::fabs(aligned - 100.0 / 96.0) < 1e-12);
        REQUIRE(misaligned < aligned);

        candidate fine;
        fine.cycles = 4;
        fine.g = 4;
        fine.c = 4;
        fine.p = 4;
        fine.xg = 40;
        fine.xc = 24;
        fine.xp = 56;
        std::vector<llama_region_ring_region> fine_regions;
        REQUIRE(make_regions(fine, handoff.layers, fine_regions));
        REQUIRE(estimate_region_ring_balance(
            handoff, fine_regions, fine));
        REQUIRE(std::fabs(fine.ring_error[1] -
            relative_ring_mismatch(
                fine.ring_stage_ms_per_token[0],
                fine.ring_stage_ms_per_token[1] + misaligned)) < 1e-12);
        REQUIRE(simulate(handoff, fine_regions, fine));
        REQUIRE(fine.wall_ms > 0.0 && fine.tasks > 0);
    }
    // The E1/E3 bitmask join must preserve the exact minimum of the full
    // fine Chunk grid. Compare it against a small brute-force reference
    // (which is intentionally used ONLY by this deterministic test).
    {
        model small = mock_profile();
        small.layers = 12;
        small.tokens = 64;
        const auto baseline = llama_region_ring_parse(
            "G2,C2,P2,G2,C2,P2", 12);
        const result found =
            search_runtime_applicable(small, baseline, 64, 1, 0.08, 0);
        REQUIRE(found.valid);
        REQUIRE(std::isfinite(found.first_cycle_e_min));

        double brute_min = std::numeric_limits<double>::infinity();
        const int kv = small.kv_start + small.tokens / 2;
        for (int n_cycles = k_runtime_min_cycles;
                n_cycles <= k_runtime_max_cycles; ++n_cycles) {
            const int avg_low = small.layers / n_cycles;
            const int avg_high =
                (small.layers + n_cycles - 1) / n_cycles;
            if (avg_low < 4) { continue; }
            const int spread = std::max(2, (avg_high + 3) / 4);
            const int width_low = std::max(4, avg_low - spread);
            const int width_high = std::min(
                avg_high + spread,
                small.layers - (n_cycles - 1) * 4);
            for (int width = width_low; width <= width_high; ++width) {
                const int remain = small.layers - width;
                const int lo = std::max(width_low, width - spread);
                const int hi = std::min(width_high, width + spread);
                if (remain < (n_cycles - 1) * lo ||
                    remain > (n_cycles - 1) * hi) {
                    continue;
                }
                for (int p = 1; p <= width - 2; ++p) {
                    for (int g = 1; g < width - p; ++g) {
                        const int layers_c = width - p - g;
                        for (int xc : first_cycle_chunk_candidates) {
                            if (xc > small.tokens) { continue; }
                            double tc = 0.0;
                            REQUIRE(small.compute_ms(
                                device::CPU, layers_c, xc, kv, tc));
                            for (int xg : first_cycle_chunk_candidates) {
                                if (xg > small.tokens) { continue; }
                                double tg = 0.0, gc = 0.0;
                                REQUIRE(small.compute_ms(
                                    device::GPU, g, xg, kv, tg));
                                REQUIRE(region_ring_handoff_ms_per_token(
                                    small, device::GPU, device::CPU,
                                    xg, xc, gc));
                                for (int xp : first_cycle_chunk_candidates) {
                                    if (xp > small.tokens) { continue; }
                                    double tp = 0.0, pg = 0.0, cp = 0.0;
                                    REQUIRE(small.compute_ms(
                                        device::PHONE, p, xp, kv, tp));
                                    REQUIRE(region_ring_handoff_ms_per_token(
                                        small, device::PHONE, device::GPU,
                                        xp, xg, pg));
                                    REQUIRE(region_ring_handoff_ms_per_token(
                                        small, device::CPU, device::PHONE,
                                        xc, xp, cp));
                                    const std::array<double, 3> load {
                                        tc / xc, tg / xg, tp / xp
                                    };
                                    const std::array<double, 3> links {
                                        pg, gc, cp
                                    };
                                    brute_min = std::min(
                                        brute_min,
                                        prefix_cycle_max_error(
                                            load, links, 1));
                                }
                            }
                        }
                    }
                }
            }
        }
        REQUIRE(std::isfinite(brute_min));
        REQUIRE(std::fabs(brute_min - found.first_cycle_e_min) < 1e-10);
    }

    // The absolute-service proxy charges every required boundary. Two
    // independent phone directions must NOT be summed as a serial lane.
    {
        model proxy = mock_profile();
        proxy.tokens = 100;
        const std::array<double, 3> load {{2.0, 3.0, 1.0}};
        const std::array<double, 3> links {{0.5, 0.25, 0.75}};
        proxy.shared_phone_link = true;
        REQUIRE(std::fabs(region_ring_absolute_service_proxy_ms(
            proxy, 3, load, links) - 325.0) < 1e-9);
        proxy.shared_phone_link = false;
        REQUIRE(std::fabs(region_ring_absolute_service_proxy_ms(
            proxy, 3, load, links) - 300.0) < 1e-9);
        proxy.pc_compute_gate = true;
        REQUIRE(std::fabs(region_ring_absolute_service_proxy_ms(
            proxy, 3, load, links) - 500.0) < 1e-9);
        REQUIRE(!std::isfinite(region_ring_absolute_service_proxy_ms(
            proxy, 0, load, links)));

        const double better = region_ring_e_absolute_score(
            0.25, 150.0, 0.1, 0.6, 100.0, 600.0);
        const double slower = region_ring_e_absolute_score(
            0.1, 450.0, 0.1, 0.6, 100.0, 600.0);
        REQUIRE(better < slower);
        REQUIRE(better >= 0.0 && better <= 1.0);
    }

    // Per-Cycle E is only a soft term. A deliberately imbalanced second
    // Cycle must win when it compensates the first Cycle's CPU overload.
    {
        const std::array<double, 3> links {{0.0, 0.0, 0.0}};
        const std::array<double, 3> compensating {{1.0, 4.0, 4.0}};
        const std::array<double, 3> balanced {{3.0, 3.0, 3.0}};
        const std::array<double, 3> corrected {{7.0, 6.0, 6.0}};
        const std::array<double, 3> uncorrected {{9.0, 5.0, 5.0}};
        REQUIRE(prefix_cycle_max_error(compensating, links, 1) >
                prefix_cycle_max_error(balanced, links, 1));
        REQUIRE(prefix_balanced_rank(
                    compensating, corrected, links, 2, 4, 0.0) <
                prefix_balanced_rank(
                    balanced, uncorrected, links, 2, 4, 0.0));
        REQUIRE(std::fabs(prefix_balanced_rank(
                    compensating, corrected, links, 4, 4, 0.0) -
                prefix_cycle_max_error(corrected, links, 4)) < 1e-12);
        REQUIRE(!std::isfinite(prefix_balanced_rank(
            compensating, corrected, links, 0, 4, 0.0)));
    }

    candidate uniform;
    uniform.cycles = 3;
    uniform.c = 7;
    uniform.g = 4;
    uniform.p = 5;
    std::vector<llama_region_ring_region> regions;
    std::string reason;
    REQUIRE(make_regions(uniform, m.layers, regions));
    REQUIRE(regions.size() == 9);
    REQUIRE(simulate(m, regions, uniform, &reason));
    REQUIRE(uniform.tasks == 54 && uniform.max_live_slots <= m.slot_pool);
    REQUIRE(uniform.wall_ms > 0.0);
    // Current runtime: CPU and CUDA are independent compute lanes.
    REQUIRE(uniform.pc_gate_busy_ms == 0.0);
    REQUIRE(std::fabs(uniform.pc_compute_bound_ms -
                     std::max(uniform.busy_ms[0], uniform.busy_ms[1])) < 1e-6);
    REQUIRE(uniform.service_ms_per_token[0] > 0.0);
    REQUIRE(uniform.service_ms_per_token[1] > 0.0);
    REQUIRE(uniform.service_ms_per_token[2] > 0.0);

    // The prefix score must compensate accumulated service imbalance,
    // rather than forcing every individual Cycle to have the same shape.
    {
        const std::array<double, 3> links {{0.1, 0.1, 0.1}};
        const std::array<double, 3> first {{1.4, 1.2, 1.6}};
        const std::array<double, 3> compensated {{2.8, 2.6, 2.8}};
        const double e1 = prefix_cycle_max_error(first, links, 1);
        const double e2 = prefix_cycle_max_error(
            compensated, links, 2);
        REQUIRE(std::isfinite(e1) && std::isfinite(e2));
        REQUIRE(e2 < e1);
        REQUIRE(e2 < 0.15);
    }

    // Unequal Cycle boundaries reuse the exact Region list instead of
    // reconstructing the first Cycle's widths. This is the MoE APPLY_SAFE
    // concrete-region capability, now part of APPLY_WIDE candidate scoring.
    candidate uneven = uniform;
    uneven.concrete_regions = llama_region_ring_parse(
        "G4,C8,P4,G5,C7,P4,G3,C8,P5", 48);
    std::vector<llama_region_ring_region> uneven_regions;
    REQUIRE(make_regions(uneven, m.layers, uneven_regions));
    REQUIRE(llama_region_ring_layout_string(uneven_regions) ==
            "G4,C8,P4,G5,C7,P4,G3,C8,P5");
    REQUIRE(estimate_region_ring_balance(
        m, uneven_regions, uneven));
    REQUIRE(simulate(m, uneven_regions, uneven, &reason));
    REQUIRE(uneven.wall_ms > 0.0);
    REQUIRE(uneven.concrete_regions.size() == 9);
    // A deliberately malformed explicit plan must not silently fall back
    // to its unrelated legacy uniform C/G/P fields.
    candidate invalid_uneven = uneven;
    invalid_uneven.concrete_regions[1].layer_end++;
    REQUIRE(!make_regions(
        invalid_uneven, m.layers, uneven_regions));

    // Dense RPC graph costs are based on actual Stage kind and whether
    // Phone Full is inside a C2P->P2C Meta island. A non-directional Phone
    // Region is already one direct RPC graph; an unfused embedded one needs
    // multiple subgraph submissions. This callback must participate in both
    // the full event simulation and the coarse balance equations.
    model dense_registration = mock_profile();
    bool saw_embedded = false;
    bool saw_direct = false;
    bool saw_c2p = false;
    bool saw_p2c = false;
    dense_registration.phone_registration_cost =
        [&](llama_region_ring_stage_kind kind, int layers,
            int tokens, bool embedded, double & ms) {
            REQUIRE(layers > 0 && tokens > 0);
            saw_embedded |=
                kind == llama_region_ring_stage_kind::PHONE && embedded;
            saw_direct |=
                kind == llama_region_ring_stage_kind::PHONE && !embedded;
            saw_c2p |= kind == llama_region_ring_stage_kind::C2P;
            saw_p2c |= kind == llama_region_ring_stage_kind::P2C;
            ms = kind == llama_region_ring_stage_kind::PHONE ?
                 (embedded ? 1.0 : 2.0) : 0.5;
            return true;
        };
    const auto dense_island = llama_region_ring_parse(
        "G4,C6,C2P1,P4,P2C1,G4,C7,P5,G3,C8,P5", 48);
    candidate dense_island_est = uniform;
    REQUIRE(simulate(
        dense_registration, dense_island,
        dense_island_est, &reason));
    REQUIRE(saw_embedded && saw_direct && saw_c2p && saw_p2c);
    REQUIRE(dense_island_est.wall_ms > 0.0);

    model invalid_dense_registration = mock_profile();
    invalid_dense_registration.phone_registration_cost =
        [](llama_region_ring_stage_kind, int, int, bool, double &) {
            return false;
        };
    candidate invalid_dense_est = uniform;
    REQUIRE(!simulate(
        invalid_dense_registration, regions,
        invalid_dense_est, &reason));
    REQUIRE(reason == "PHONE_REGISTRATION_PROFILE_MISSING");

    // Simplified full-prompt prepare model: every claimed task queues on one
    // shared PREPARE lane before entering its independent device compute lane.
    model prepared = mock_profile();
    prepared.prepare_ms =
        [](device, int, int, int, double & ms) {
            ms = 1.0;
            return true;
        };
    candidate prepared_uniform = uniform;
    REQUIRE(simulate(
        prepared, regions, prepared_uniform, &reason));
    REQUIRE(std::fabs(
        prepared_uniform.prepare_busy_ms -
        (double) prepared_uniform.tasks) < 1e-9);
    REQUIRE(prepared_uniform.wall_ms + 1e-9 >= uniform.wall_ms);

    // Handwritten G->C->P minimax equations. Construct A=4, B=4, D=3,
    // TP2G=1, TC2P=1 and TG2C=0.1 ms/token. Then e1=0,
    // e2=0.1/4.1, e3=2/5 and E=0.4.
    model equation_profile = mock_profile();
    equation_profile.phone_register_ms = 0.0;
    equation_profile.compute_ms = [](device d, int layers, int tokens,
                                     int, double & ms) {
        const double per_layer_mspt =
            d == device::CPU ? 1.0 :
            d == device::GPU ? 0.5 : 0.75;
        ms = per_layer_mspt * layers * tokens;
        return true;
    };
    equation_profile.transfer_ms = [](device a, device b, size_t bytes,
                                      double & ms) {
        const double tokens =
            (double) bytes / (2048.0 * sizeof(float));
        const double per_token =
            (a == device::PHONE || b == device::PHONE) ? 1.0 : 0.1;
        ms = tokens * per_token;
        return true;
    };
    candidate equation;
    equation.cycles = 3;
    equation.c = 4;
    equation.g = 8;
    equation.p = 4;
    equation.xc = equation.xg = equation.xp = 64;
    REQUIRE(estimate_balance(equation_profile, equation));
    REQUIRE(std::fabs(equation.ring_stage_ms_per_token[0] - 4.0) < 1e-9);
    REQUIRE(std::fabs(equation.ring_stage_ms_per_token[1] - 4.0) < 1e-9);
    REQUIRE(std::fabs(equation.ring_stage_ms_per_token[2] - 3.0) < 1e-9);
    REQUIRE(std::fabs(equation.ring_p2c_ms_per_token - 1.0) < 1e-9);
    REQUIRE(std::fabs(equation.ring_c2p_ms_per_token - 1.0) < 1e-9);
    REQUIRE(std::fabs(equation.ring_error[0]) < 1e-9);
    REQUIRE(std::fabs(equation.ring_error[1] - (0.1 / 4.1)) < 1e-9);
    REQUIRE(std::fabs(equation.ring_error[2] - 0.4) < 1e-9);
    REQUIRE(std::fabs(equation.ring_error_max - 0.4) < 1e-9);
    REQUIRE(std::fabs(equation.balance - equation.ring_error_max) < 1e-12);

    candidate nonuniform;
    nonuniform.xc = nonuniform.xg = nonuniform.xp = 64;
    const auto fixed_regions = llama_region_ring_parse("", 48);
    REQUIRE(estimate_region_ring_balance(
        equation_profile, fixed_regions, nonuniform));
    // Baseline C widths 7,7,8 average to 22/3; G widths 4,4,3 to 11/3.
    REQUIRE(std::fabs(nonuniform.ring_stage_ms_per_token[0] -
                     22.0 / 3.0) < 1e-9);
    REQUIRE(std::fabs(nonuniform.ring_stage_ms_per_token[1] -
                     11.0 / 6.0) < 1e-9);
    REQUIRE(std::fabs(nonuniform.ring_stage_ms_per_token[2] -
                     3.75) < 1e-9);
    REQUIRE(std::isfinite(nonuniform.ring_error_max));

    // Keep the historical gated model only as a regression comparison.
    model gated_pc = mock_profile();
    gated_pc.pc_compute_gate = true;
    candidate gated_uniform = uniform;
    REQUIRE(simulate(gated_pc, regions, gated_uniform, &reason));
    REQUIRE(gated_uniform.pc_gate_busy_ms <= gated_uniform.wall_ms + 1e-6);
    REQUIRE(std::fabs(gated_uniform.pc_gate_busy_ms -
                     gated_uniform.busy_ms[0] - gated_uniform.busy_ms[1]) < 1e-6);
    REQUIRE(gated_uniform.wall_ms + 1e-6 >= uniform.wall_ms);

    // One PC Chunk splits into two or four Phone Chunks. The producer Slot
    // remains live until all downstream consumers have finished reading it.
    candidate smaller_phone = uniform;
    smaller_phone.xc = 64;
    smaller_phone.xg = 32;
    smaller_phone.xp = 16;
    REQUIRE(simulate(m, regions, smaller_phone, &reason));
    REQUIRE(smaller_phone.tasks > uniform.tasks);
    REQUIRE(smaller_phone.max_live_slots <= m.slot_pool);
    REQUIRE(smaller_phone.pc_gate_busy_ms <= smaller_phone.wall_ms + 1e-6);

    // Many Phone producers feed a larger PC Chunk: test interval gather and
    // exact-coverage prerequisites without assuming identical Chunk IDs.
    candidate larger_pc = uniform;
    larger_pc.xc = 128;
    larger_pc.xg = 64;
    larger_pc.xp = 32;
    REQUIRE(simulate(m, regions, larger_pc, &reason));
    REQUIRE(larger_pc.max_live_slots <= m.slot_pool);

    // Production Ring uses slot_pool=0: a large downstream chunk may gather
    // any number of smaller upstream intervals because every boundary owns a
    // full-ubatch activation buffer. The old bounded mode is kept only as a
    // regression check and must still expose the historical credit deadlock.
    candidate unbounded_gather = uniform;
    unbounded_gather.xc = 128;
    unbounded_gather.xg = 16;
    unbounded_gather.xp = 128;
    REQUIRE(m.slot_pool == 0);
    REQUIRE(simulate(m, regions, unbounded_gather, &reason));

    model bounded_slots = m;
    bounded_slots.slot_pool = 4;
    candidate bounded_gather = unbounded_gather;
    reason.clear();
    REQUIRE(!simulate(bounded_slots, regions, bounded_gather, &reason));
    REQUIRE(reason == "SLOT_OR_KV_DEADLOCK");

    // A non-dividing three-cycle width may end with a GPU-only tail.
    candidate tail = uniform;
    tail.p = 4;
    tail.tail_g = 3;
    REQUIRE(make_regions(tail, m.layers, regions));
    REQUIRE(regions.size() == 10 && regions.back().device == device::GPU);
    REQUIRE(simulate(m, regions, tail, &reason));

    // Or continue the partial tail GPU -> CPU.
    tail.tail_g = 1;
    tail.tail_c = 2;
    REQUIRE(make_regions(tail, m.layers, regions));
    REQUIRE(regions.back().device == device::CPU);
    REQUIRE(simulate(m, regions, tail, &reason));

    candidate invalid_cpu_only_tail = tail;
    invalid_cpu_only_tail.tail_g = 0;
    invalid_cpu_only_tail.tail_c = 3;
    REQUIRE(!make_regions(invalid_cpu_only_tail, m.layers, regions));

    // make_regions() clears its output before validating a candidate, so
    // rebuild the last valid G->C->P topology before the profile-missing test.
    REQUIRE(make_regions(tail, m.layers, regions));

    // If required Profile data is absent, reject the estimate, never invent
    // a speed. This is DRY_RUN: no real Ring runtime state is changed.
    model incomplete = mock_profile();
    incomplete.compute_ms = [](device d, int, int, int, double & ms) {
        if (d == device::PHONE) return false;
        ms = 1.0;
        return true;
    };
    REQUIRE(!simulate(incomplete, regions, tail, &reason));
    REQUIRE(reason == "COMPUTE_PROFILE_MISSING");

    model limited = mock_profile();
    limited.memory_feasible = [](const candidate & p) {
        return p.cycles * p.p <= 15 && p.cycles * p.g <= 12;
    };
    const result selected = search(limited, 80, 0.08, 16);
    REQUIRE(selected.valid && selected.simulated > 0);
    REQUIRE(selected.shortlisted == selected.simulated);
    REQUIRE(selected.shortlisted <= 80);
    REQUIRE(std::isfinite(selected.coarse_e_min));
    REQUIRE(selected.coarse_e_limit + 1e-12 >= selected.coarse_e_min);
    REQUIRE(selected.selected.wall_ms > 0.0);
    REQUIRE(selected.selected.cycles * selected.selected.p <= 15);
    REQUIRE(selected.selected.cycles * selected.selected.g <= 12);
    REQUIRE(selected.selected.cycles *
               (selected.selected.c + selected.selected.g + selected.selected.p) +
           selected.selected.tail_c + selected.selected.tail_g == m.layers);
    REQUIRE(selected.top.size() <= 10);

    // General topology may change Phone P5 to P8, the number of cycles,
    // and the final logits owner; Chunk64 and the full-batch boundary buffer remain fixed.
    model general_profile = mock_profile();
    const result general = search_supported_topology(general_profile,64,96);
    REQUIRE(general.valid && general.simulated > 0);
    REQUIRE(general.selected.xc == 64 &&
            general.selected.xg == 64 &&
            general.selected.xp == 64);
    std::vector<llama_region_ring_region> general_regions;
    REQUIRE(make_regions(general.selected,48,general_regions));
    REQUIRE(llama_region_ring_apply_topology_compatible(
        general_regions,48));
    REQUIRE(general.selected.max_live_slots <= m.slot_pool);
    REQUIRE(!search_supported_topology(general_profile,128).valid);

    // Two-Bank GPU weight streaming: logical GPU ownership is not a
    // residency limit. Four GPU Regions may own far more total weight than
    // either Bank while only the largest even/odd GPU Region must coexist.
    {
        model streamed = mock_profile();
        streamed.gpu_weight_streaming = true;
        streamed.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                // Deliberately make later Regions larger so parity matters.
                bytes = (size_t) (end - begin) * 1000 +
                        (size_t) begin * 10;
                return true;
            };
        streamed.gpu_weight_h2d_ms =
            [](size_t bytes, double & ms) {
                ms = (double) bytes / 1000.0;
                return true;
            };
        streamed.prepare_ms =
            [](device d, int, int, int, double & ms) {
                ms = d == device::GPU ? 2.0 : 0.5;
                return true;
            };

        candidate streamed_plan;
        streamed_plan.cycles = 4;
        streamed_plan.c = 4;
        streamed_plan.g = 4;
        streamed_plan.p = 4;
        streamed_plan.xc = 64;
        streamed_plan.xg = 16;
        streamed_plan.xp = 128;

        std::vector<llama_region_ring_region> streamed_regions;
        REQUIRE(make_regions(
            streamed_plan, streamed.layers, streamed_regions));
        std::array<size_t, 2> bank_peaks {};
        size_t total_gpu_weight = 0;
        REQUIRE(gpu_weight_bank_peaks(
            streamed, streamed_regions, bank_peaks,
            &total_gpu_weight));
        REQUIRE(bank_peaks[0] > 0 && bank_peaks[1] > 0);
        REQUIRE(total_gpu_weight >
                bank_peaks[0] + bank_peaks[1]);

        double expected_h2d = 0.0;
        REQUIRE(gpu_weight_h2d_total(
            streamed, streamed_regions, expected_h2d));
        REQUIRE(expected_h2d > 0.0);

        std::string streamed_reason;
        REQUIRE(simulate(
            streamed, streamed_regions, streamed_plan,
            &streamed_reason));
        REQUIRE(std::fabs(
            streamed_plan.weight_h2d_busy_ms -
            expected_h2d) < 1e-9);
        // rank0/rank1 are load-time resident; prompt simulation begins
        // with Bank A/B ready and pays only rank2/rank3 rolling costs.
        REQUIRE(std::fabs(
            streamed_plan.weight_h2d_startup_ms) < 1e-9);
        REQUIRE(std::fabs(
            streamed_plan.weight_prepare_busy_ms - 4.0) < 1e-9);
        REQUIRE(streamed_plan.prepare_busy_ms + 1e-9 >=
                streamed_plan.weight_prepare_busy_ms);
        REQUIRE(streamed_plan.weight_h2d_exposed_ms >= 0.0);
        REQUIRE(streamed_plan.weight_h2d_hidden_ms >= 0.0);
        REQUIRE(streamed_plan.weight_h2d_hidden_ms <=
                streamed_plan.weight_h2d_busy_ms + 1e-9);

        // APPLY_WIDE now uses E as the first-stage physical filter. Every
        // profile-feasible candidate in E_min + margin is simulated; there is
        // no topology-family quota and no max_simulations truncation.
        model value_profile = mock_profile();
        value_profile.gpu_weight_streaming = true;
        // Streaming candidates now require a KNOWN per-Bank VRAM budget;
        // unspecified memory no longer silently passes the first seed.
        value_profile.gpu_memory_budget_bytes = 100000000.0L;
        value_profile.compute_ms =
            [](device d, int layers, int tokens, int, double & ms) {
                const double per =
                    d == device::CPU ? 1.0 :
                    d == device::GPU ? 0.01 : 0.05;
                ms = per * layers * tokens;
                return true;
            };
        value_profile.transfer_ms =
            [](device, device, size_t, double & ms) {
                ms = 0.001;
                return true;
            };
        value_profile.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                bytes = (size_t) (end - begin) * 1024;
                return true;
            };
        value_profile.gpu_weight_h2d_ms =
            [](size_t bytes, double & ms) {
                ms = (double) bytes / (1024.0 * 1024.0);
                return true;
            };
        value_profile.memory_feasible =
            [](const candidate &) { return true; };

        const auto value_baseline = llama_region_ring_parse("", 48);
        const result value_result = search_runtime_applicable(
            value_profile, value_baseline, 64, 16, 0.50, 0);
        REQUIRE(value_result.valid);
        REQUIRE(value_result.shortlisted == value_result.simulated);
        REQUIRE(value_result.top.size() <= 24);
        for (const auto & c : value_result.top) {
            std::vector<llama_region_ring_region> rs;
            REQUIRE(make_regions(c, value_profile.layers, rs));
            REQUIRE(runtime_cycle_micro_adjusted(rs));
        }
        REQUIRE(value_result.throughput_shortlisted <= 6);
        REQUIRE(value_result.throughput_shortlisted ==
                value_result.throughput_simulated);
        REQUIRE(value_result.local_shortlisted <= 48);
        REQUIRE(value_result.first_cycle_profiled > 0);
        REQUIRE(value_result.first_cycle_selected > 0);
        REQUIRE(value_result.first_cycle_selected <= 256);
        REQUIRE(value_result.first_cycle_e_pool <= 640);
        REQUIRE(value_result.first_cycle_selected <= value_result.first_cycle_e_pool);
        REQUIRE(value_result.first_cycle_selected ==
                value_result.first_cycle_seeds.size());
        size_t recorded_completed = 0;
        size_t recorded_simulated = 0;
        for (size_t i = 0; i < value_result.first_cycle_seeds.size(); ++i) {
            const auto & seed = value_result.first_cycle_seeds[i];
            REQUIRE(seed.selection_rank == i + 1);
            REQUIRE(!seed.selection_reason.empty());
            REQUIRE(seed.g > 0 && seed.c > 0 && seed.p > 0);
            REQUIRE(seed.width == seed.g + seed.c + seed.p);
            REQUIRE(first_cycle_chunk_supported(seed.xc));
            REQUIRE(first_cycle_chunk_supported(seed.xg));
            REQUIRE(first_cycle_chunk_supported(seed.xp));
            REQUIRE(std::isfinite(seed.first_e));
            REQUIRE(std::isfinite(seed.first_absolute_proxy_ms));
            REQUIRE(seed.first_absolute_proxy_ms >= 0.0);
            REQUIRE(std::isfinite(seed.first_joint_score));
            REQUIRE(seed.first_joint_score >= 0.0);
            REQUIRE(seed.first_joint_score <= 1.0 + 1e-9);
            REQUIRE(seed.completed <= 32);
            REQUIRE(seed.completed ==
                    seed.duplicates + seed.rejected_memory +
                    seed.rejected_profile + seed.rejected_dag +
                    seed.simulated);
            recorded_completed += seed.completed;
            recorded_simulated += seed.simulated;
            if (seed.simulated > 0) {
                REQUIRE(!seed.best_layout.empty());
                REQUIRE(std::isfinite(seed.best_predicted_ms));
                REQUIRE(std::isfinite(seed.best_final_e));
                REQUIRE(std::isfinite(seed.best_prefix_e));
                if (seed.gpu_budget_bytes > 0.0L) {
                    REQUIRE(seed.best_gpu_total_bytes > 0.0L);
                    REQUIRE(seed.best_gpu_total_bytes <=
                            seed.gpu_budget_bytes);
                    REQUIRE(seed.best_bank0_peak_bytes >= 0.0L);
                    REQUIRE(seed.best_bank1_peak_bytes >= 0.0L);
                }
            } else {
                REQUIRE(seed.best_layout.empty());
            }
        }
        REQUIRE(recorded_completed == value_result.prefix_completed);
        REQUIRE(recorded_simulated ==
                value_result.nonuniform_simulated);
        REQUIRE(value_result.prefix_expanded > 0);
        REQUIRE(value_result.prefix_completed > 0);
        REQUIRE(std::isfinite(value_result.first_cycle_e_min));
        REQUIRE(value_result.nonuniform_profiled > 0);
        REQUIRE(value_result.nonuniform_simulated > 0);
        REQUIRE(value_result.simulated > 16);
        // Only the uniform control is subject to the original E floor.
        // Prefix-generated layouts are selected by full DAG wall time.
        REQUIRE(std::isfinite(value_result.selected.ring_error_max));
        if (value_result.selected.concrete_regions.empty() &&
                !value_result.selected.throughput_seed) {
            REQUIRE(value_result.selected.ring_error_max <=
                    value_result.shortlist_e_limit + 1e-12);
        }
        REQUIRE(std::fabs(
            value_result.coarse_e_limit -
            std::min(1.0, value_result.coarse_e_min + 0.50)) < 1e-12);

        // A narrow E window must not starve the full-prompt simulator.
        // Keep all natural E-window candidates, then extend the E-sorted
        // prefix to the requested floor without reintroducing a hard cap.
        const result floor_result = search_runtime_applicable(
            value_profile, value_baseline, 64, 1, 0.0, 64);
        REQUIRE(floor_result.valid);
        REQUIRE(floor_result.shortlisted == floor_result.simulated);
        const size_t expected_floor =
            std::min<size_t>(floor_result.profiled, 64);
        REQUIRE(floor_result.shortlisted >= expected_floor);
        REQUIRE(floor_result.shortlisted >=
                floor_result.e_window_shortlisted);
        if (floor_result.e_window_shortlisted < expected_floor) {
            REQUIRE(floor_result.shortlisted >= expected_floor);
            REQUIRE(floor_result.shortlist_e_limit + 1e-12 >=
                    floor_result.coarse_e_limit);
        } else {
            REQUIRE(floor_result.shortlisted >=
                    floor_result.e_window_shortlisted);
        }
        REQUIRE(floor_result.first_cycle_selected > 0);
        REQUIRE(floor_result.prefix_completed > 0);
        REQUIRE(floor_result.nonuniform_profiled > 0);
        REQUIRE(std::isfinite(floor_result.selected.ring_error_max));
        if (floor_result.selected.concrete_regions.empty() &&
                !floor_result.selected.throughput_seed) {
            REQUIRE(floor_result.selected.ring_error_max <=
                    floor_result.shortlist_e_limit + 1e-12);
        }
    }

    // CPU=0 must remain a real search option even when ALL three-device
    // G/C/P candidates fail the memory callback. Previously the
    // CPU-optional pass returned immediately when out.top was empty and
    // never evaluated the independent G/P candidates at all.
    {
        model gpu_htp_only = mock_profile();
        gpu_htp_only.layers = 24;
        gpu_htp_only.tokens = 64;
        gpu_htp_only.memory_feasible = [](const candidate & plan) {
            std::vector<llama_region_ring_region> rs;
            if (!make_regions(plan, 24, rs)) { return false; }
            return std::none_of(rs.begin(), rs.end(),
                [](const llama_region_ring_region & region) {
                    return region.device == device::CPU;
                });
        };
        const auto baseline = llama_region_ring_parse(
            "G8,C2,P2,G8,C2,P2", 24);
        const result cpu_free = search_runtime_applicable(
            gpu_htp_only, baseline, 64, 8, 0.08, 0);
        REQUIRE(cpu_free.valid);
        REQUIRE(cpu_free.cpu_optional_enumerated > 0);
        REQUIRE(cpu_free.cpu_optional_profiled > 0);
        REQUIRE(cpu_free.cpu_optional_simulated > 0);
        REQUIRE(cpu_free.top.size() <= 24);
        REQUIRE(cpu_free.selected.cpu_optional_seed);
        std::vector<llama_region_ring_region> selected_rs;
        REQUIRE(make_regions(cpu_free.selected, 24, selected_rs));
        REQUIRE(std::none_of(selected_rs.begin(), selected_rs.end(),
            [](const llama_region_ring_region & region) {
                return region.device == device::CPU;
            }));
        REQUIRE(selected_rs.front().device == device::GPU);
        REQUIRE(selected_rs.back().device == device::PHONE);
    }
    // A 40-layer three-Cycle layout has unequal Cycle widths. Its
    // throughput proxy must count total CPU/GPU/Phone work, plus every
    // link, rather than only the average cost of one Cycle.
    {
        model uneven = mock_profile();
        uneven.layers = 40;
        uneven.tokens = 64;
        uneven.slot_pool = 0;
        candidate plan;
        plan.cycles = 3;
        plan.xc = 16;
        plan.xg = 32;
        plan.xp = 64;
        plan.concrete_regions = llama_region_ring_parse(
            "G5,C4,P4,G5,C4,P4,G6,C4,P4", 40);
        REQUIRE(estimate_region_ring_balance(
            uneven, plan.concrete_regions, plan));
        REQUIRE(estimate_complete_cycle_coarse_ms(uneven, plan));
        const auto & per = plan.ring_stage_ms_per_token;
        for (size_t d = 0; d < 3; ++d) {
            REQUIRE(std::fabs(
                plan.service_ms_per_token[d] - 3.0 * per[d]) < 1e-9);
        }
        REQUIRE(std::fabs(
            plan.phone_link_ms_per_token -
            (3.0 * plan.ring_c2p_ms_per_token +
             2.0 * plan.ring_p2c_ms_per_token)) < 1e-9);
        REQUIRE(plan.coarse_ms + 1e-9 >=
            uneven.tokens * std::max({
                plan.service_ms_per_token[0],
                plan.service_ms_per_token[1],
                plan.service_ms_per_token[2],
                plan.phone_link_ms_per_token,
                plan.pc_local_link_ms_per_token
            }));
    }

    // Fifth Cycle must be a REAL executable APPLY_WIDE candidate.
    // Reject all 2/3/4-Cycle layouts to prove the fifth Cycle survives
    // uniform search, per-Cycle arrays, CPU-optional expansion, final
    // full-Prompt DAG ranking and the final Top24 truncation.
    {
        model five = mock_profile();
        five.layers = 64;
        five.tokens = 64;
        five.memory_feasible = [](const candidate & c) {
            return c.cycles == k_runtime_max_cycles;
        };
        const auto base = llama_region_ring_parse(
            "G8,C4,P4,G8,C4,P4,G8,C4,P4,G8,C4,P4", 64);
        const result found = search_runtime_applicable(
            five, base, 64, 12, 0.20, 0);
        REQUIRE(found.valid);
        REQUIRE(found.selected.cycles == k_runtime_max_cycles);
        REQUIRE(found.first_cycle_selected > 0);
        REQUIRE(found.top.size() <= 24);
        REQUIRE(std::any_of(found.first_cycle_seeds.begin(),
                found.first_cycle_seeds.end(),
                [](const first_cycle_seed_record & seed) {
                    return seed.cycles == k_runtime_max_cycles;
                }));
        std::vector<llama_region_ring_region> regions;
        REQUIRE(make_regions(found.selected, five.layers, regions));
        REQUIRE(llama_region_ring_apply_topology_compatible(
            regions, five.layers));
        REQUIRE(runtime_cycle_micro_adjusted(regions));
        REQUIRE(std::count_if(regions.begin(), regions.end(),
            [](const llama_region_ring_region & r) {
                return r.device == device::GPU;
            }) == k_runtime_max_cycles);
        REQUIRE(std::count_if(regions.begin(), regions.end(),
            [](const llama_region_ring_region & r) {
                return r.device == device::PHONE;
            }) == k_runtime_max_cycles);
        REQUIRE(regions.back().layer_end == five.layers);
        REQUIRE(found.selected.wall_ms > 0.0);
        if (found.selected.prefix_cycles > 0) {
            REQUIRE(found.selected.prefix_cycles == k_runtime_max_cycles);
            REQUIRE(std::isfinite(found.selected.prefix_error[4]));
        }
    }

    // Unlike the old repeated-width APPLY_WIDE, 40 layers may form three
    // unequal Cycles. The seed search must not discard 40 % 3 != 0.
    {
        model forty = mock_profile();
        forty.layers = 40;
        forty.tokens = 64;
        forty.memory_feasible = [](const candidate & c) {
            return c.cycles == 3;
        };
        const auto forty_base = llama_region_ring_parse(
            "G6,C6,P8,G6,C6,P8", 40);
        const auto forty_result =
            search_runtime_applicable(
                forty, forty_base, 64, 16, 0.20, 16);
        REQUIRE(forty_result.valid);
        REQUIRE(forty_result.first_cycle_selected > 0);
        REQUIRE(forty_result.prefix_completed > 0);
        REQUIRE(forty_result.selected.cycles == 3);
        std::vector<llama_region_ring_region> forty_regions;
        REQUIRE(make_regions(
            forty_result.selected, 40, forty_regions));
        REQUIRE(!forty_regions.empty());
        REQUIRE(forty_regions.front().device == device::GPU);
        REQUIRE(forty_regions.back().device == device::PHONE);
        REQUIRE(forty_regions.back().layer_end == 40);
        REQUIRE(llama_region_ring_apply_topology_compatible(
            forty_regions, 40));

        // The final fastest DAG can come from the later CPU-optional
        // search. G/P still form three Cycles; some C stages may be
        // absent, so the winner need not contain exactly nine Regions.
        const auto region_count = [&](device d) {
            return std::count_if(
                forty_regions.begin(), forty_regions.end(),
                [d](const llama_region_ring_region & region) {
                    return region.device == d;
                });
        };
        REQUIRE(region_count(device::GPU) == 3);
        REQUIRE(region_count(device::PHONE) == 3);
        REQUIRE(region_count(device::CPU) <= 3);
        REQUIRE(forty_regions.size() ==
            (size_t) (6 + region_count(device::CPU)));

        // Still explicitly verify that 40 % 3 != 0 does NOT suppress
        // the full nine-Region nonuniform Prefix search. Inspect its
        // own simulated winners rather than requiring the global winner
        // to retain CPU stages.
        bool completed_three_stage_prefix = false;
        for (const auto & seed : forty_result.first_cycle_seeds) {
            if (seed.cycles != 3 || seed.completed == 0) {
                continue;
            }
            completed_three_stage_prefix = true;
            // Some complete prefixes are filtered by memory/profile/DAG
            // before simulation. A recorded simulated winner, when one
            // exists, must still preserve all nine G/C/P Regions.
            if (seed.simulated == 0) {
                continue;
            }
            REQUIRE(!seed.best_layout.empty());
            const auto regions =
                llama_region_ring_parse(seed.best_layout, 40);
            REQUIRE(regions.size() == 9);
            REQUIRE(regions.back().layer_end == 40);
            REQUIRE(llama_region_ring_apply_topology_compatible(
                regions, 40));
        }
        REQUIRE(completed_three_stage_prefix);
    }

    // The original uniform control can be entirely memory-infeasible.
    // Prefix E search must still find a complete executable nonuniform
    // layout rather than returning before its independent first-Cycle pass.
    {
        model prefix_only = mock_profile();
        prefix_only.memory_feasible =
            [](const candidate & c) {
                return !c.concrete_regions.empty();
            };
        const auto baseline = llama_region_ring_parse("", 48);
        const auto result = search_runtime_applicable(
            prefix_only, baseline, 64, 1, 0.08, 0);
        REQUIRE(result.valid);
        REQUIRE(result.first_cycle_selected > 0);
        REQUIRE(result.prefix_completed > 0);
        REQUIRE(result.nonuniform_simulated > 0);
        REQUIRE(!result.selected.concrete_regions.empty());
        // A locally refined Prefix winner is valid too; its original
        // per-Cycle E trajectory is intentionally not copied unchanged.
        if (result.selected.local_refined) {
            REQUIRE(result.selected.local_from_prefix);
            REQUIRE(result.selected.prefix_cycles == 0);
        } else {
            REQUIRE(result.selected.prefix_cycles >= 2);
            REQUIRE(result.selected.prefix_cycles <= k_runtime_max_cycles);
            const int final_prefix =
                result.selected.prefix_cycles - 1;
            REQUIRE(std::fabs(
                result.selected.prefix_error[(size_t) final_prefix] -
                result.selected.ring_error_max) < 1e-8);
            for (int i = 0; i <= final_prefix; ++i) {
                REQUIRE(std::isfinite(
                    result.selected.prefix_error[(size_t) i]));
                for (double w :
                        result.selected.prefix_service[(size_t) i]) {
                    REQUIRE(std::isfinite(w) && w >= 0.0);
                }
            }
        }
        std::vector<llama_region_ring_region> regions;
        REQUIRE(make_regions(result.selected, 48, regions));
        REQUIRE(llama_region_ring_apply_topology_compatible(regions, 48));
        int min_width = 48;
        int max_width = 0;
        for (size_t i = 0; i < regions.size(); i += 3) {
            const int width =
                regions[i + 2].layer_end - regions[i].layer_begin;
            min_width = std::min(min_width, width);
            max_width = std::max(max_width, width);
        }
        const int cycles = (int) regions.size() / 3;
        const int average_high = (48 + cycles - 1) / cycles;
        if (!result.selected.local_refined) {
            // The prefix generator retains its original width bound;
            // subsequent local boundary adjustment can move beyond it.
            REQUIRE(max_width - min_width <=
                    std::max(2, (average_high + 3) / 4));
        }
    }

    // The manual A/B override uses the same candidate contract as
    // APPLY_WIDE. Keep the concrete G5/C3/P4 x4 experiment scoreable with
    // independent XC/XG/XP so runtime forcing cannot drift from the planner.
    {
        model forced_profile = mock_profile();
        forced_profile.gpu_weight_streaming = true;
        forced_profile.gpu_region_weight_bytes =
            [](int begin, int end, size_t & bytes) {
                if (begin < 0 || end <= begin) {
                    return false;
                }
                bytes = (size_t) (end - begin) * 1024;
                return true;
            };
        forced_profile.gpu_weight_h2d_ms =
            [](size_t bytes, double & ms) {
                ms = (double) bytes / (1024.0 * 1024.0);
                return true;
            };
        forced_profile.memory_feasible =
            [](const candidate &) { return true; };

        const auto forced_regions = llama_region_ring_parse(
            "G5,C3,P4,G5,C3,P4,G5,C3,P4,G5,C3,P4", 48);
        candidate forced;
        forced.cycles = 4;
        forced.c = 3;
        forced.g = 5;
        forced.p = 4;
        forced.xc = 64;
        forced.xg = 16;
        forced.xp = 128;

        REQUIRE(llama_region_ring_apply_topology_compatible(
            forced_regions, forced_profile.layers));
        REQUIRE(estimate_region_ring_balance(
            forced_profile, forced_regions, forced));
        std::string forced_reason;
        REQUIRE(simulate(
            forced_profile, forced_regions, forced, &forced_reason));
        REQUIRE(forced.tasks > 0);
        REQUIRE(forced.edges > 0);
        REQUIRE(std::isfinite(forced.wall_ms));
        REQUIRE(forced.wall_ms > 0.0);
    }

    // APPLY_WIDE may change cycle count and independent chunks, but every
    // selected candidate must end on Phone with no tail so the current final
    // output owner remains canonical.
    {
        const auto baseline = llama_region_ring_parse("", 48);
        const result applicable =
            search_runtime_applicable(m, baseline, 64, 64, 0.20, 16);
        REQUIRE(applicable.valid);
        REQUIRE(applicable.simulated > 0);
        REQUIRE(applicable.selected.tail_c == 0);
        REQUIRE(applicable.selected.tail_g == 0);
        REQUIRE(applicable.selected.xc > 0);
        REQUIRE(applicable.selected.xg > 0);
        REQUIRE(applicable.selected.xp > 0);
        std::vector<llama_region_ring_region> applied_regions;
        REQUIRE(make_regions(
            applicable.selected, m.layers, applied_regions));
        REQUIRE(!applied_regions.empty());
        REQUIRE(applied_regions.back().device == device::PHONE);
        REQUIRE(llama_region_ring_apply_topology_compatible(
            applied_regions, m.layers));
    }

    // APPLY_CGP frees exactly the three repeated region lengths while
    // keeping three G->C->P cycles, Chunk64, the full-batch boundary buffer and
    // final Phone ownership. CPU/CUDA/Phone are independent service lanes.
    // For 48 layers: C+G+P=16, P2..P8 => 70 layouts.
    const auto baseline_regions = llama_region_ring_parse("", 48);
    model free_cgp_profile = mock_profile();
    const result free_cgp =
        search_three_cycle_cgp(free_cgp_profile, baseline_regions, 64);
    REQUIRE(free_cgp.baseline_valid && free_cgp.valid);
    REQUIRE(free_cgp.enumerated == 70);
    // Small safe space: the minimax equation score ranks/explains candidates,
    // but no C/G/P geometry is discarded before exact simulation.
    REQUIRE(free_cgp.profiled == 70);
    REQUIRE(free_cgp.simulated == 70);
    REQUIRE(std::isfinite(free_cgp.selected.ring_error_max));
    REQUIRE(free_cgp.selected.ring_error_max >= 0.0 &&
            free_cgp.selected.ring_error_max <= 1.0);
    REQUIRE(free_cgp.top.size() <= 5);
    REQUIRE(free_cgp.selected.cycles == 3);
    REQUIRE(free_cgp.selected.tail_c == 0 &&
            free_cgp.selected.tail_g == 0);
    REQUIRE(free_cgp.selected.c + free_cgp.selected.g +
            free_cgp.selected.p == 16);
    REQUIRE(free_cgp.selected.c >= 1 &&
            free_cgp.selected.g >= 1 &&
            free_cgp.selected.p >= 2 &&
            free_cgp.selected.p <= 8);
    std::vector<llama_region_ring_region> free_cgp_regions;
    REQUIRE(make_regions(free_cgp.selected,48,free_cgp_regions));
    REQUIRE(free_cgp_regions.size() == 9);
    REQUIRE(free_cgp_regions.back().device == device::PHONE);
    REQUIRE(llama_region_ring_apply_topology_compatible(
        free_cgp_regions,48));
    REQUIRE(!search_three_cycle_cgp(
        free_cgp_profile, baseline_regions, 128).valid);
    model cgp_no_memory = mock_profile();
    cgp_no_memory.memory_feasible = {};
    REQUIRE(!search_three_cycle_cgp(
        cgp_no_memory, baseline_regions, 64).valid);

    // Runtime APPLY-safe uses a separate constrained search. It may ONLY
    // move the C/G boundaries within the three existing 11-layer PC windows;
    // it must preserve all three Phone P5 regions, CUDA11 total and Chunk64.
    model apply_profile = mock_profile();
    const supported_result supported =
        search_supported_fixed_phone(apply_profile,baseline_regions,64);
    REQUIRE(supported.baseline_valid && supported.valid);
    // Three 11-layer PC windows, GPU total fixed at 11, with at least one
    // CPU and one CUDA layer in each window:
    // g0 + g1 + g2 = 11, gi >= 1 => C(10,2) = 45 safe layouts.
    REQUIRE(supported.enumerated == 45);
    REQUIRE(supported.simulated == 45);
    REQUIRE(supported.selected.estimate.wall_ms > 0.0);
    REQUIRE(supported.selected.estimate.wall_ms <=
            supported.baseline.estimate.wall_ms + 1e-6);
    REQUIRE(supported.selected.estimate.xc == 64 &&
            supported.selected.estimate.xg == 64 &&
            supported.selected.estimate.xp == 64);
    REQUIRE(llama_region_ring_apply_safe_phone_shape(
            supported.selected.regions));
    REQUIRE(llama_region_ring_apply_safe_compatible(
            baseline_regions,supported.selected.regions));
    const auto supported_counts =
        llama_region_ring_layer_counts(supported.selected.regions);
    REQUIRE(supported_counts[0] == 22);
    REQUIRE(supported_counts[1] == 11);
    REQUIRE(supported_counts[2] == 15);
    REQUIRE(supported_counts ==
            llama_region_ring_layer_counts(baseline_regions));
    REQUIRE(supported.top.size() <= 5);
    for (const auto & choice : supported.top) {
        REQUIRE(llama_region_ring_apply_safe_compatible(
                baseline_regions,choice.regions));
        REQUIRE(llama_region_ring_apply_safe_phone_shape(choice.regions));
        REQUIRE(choice.estimate.tasks == 54);
        REQUIRE(choice.estimate.max_live_slots <= m.slot_pool);
    }

    model only_baseline = mock_profile();
    only_baseline.region_memory_feasible = [&](
            const std::vector<llama_region_ring_region> & r) {
        return llama_region_ring_layout_string(r) ==
               llama_region_ring_layout_string(baseline_regions);
    };
    const auto single_supported =
        search_supported_fixed_phone(only_baseline,baseline_regions,64);
    REQUIRE(single_supported.valid && single_supported.simulated == 1);
    REQUIRE(llama_region_ring_layout_string(
            single_supported.selected.regions) ==
            llama_region_ring_layout_string(baseline_regions));

    model no_memory = mock_profile();
    no_memory.region_memory_feasible = [](
            const std::vector<llama_region_ring_region> &) {
        return false;
    };
    const auto none_supported =
        search_supported_fixed_phone(no_memory,baseline_regions,64);
    REQUIRE(none_supported.baseline_valid && !none_supported.valid);
    REQUIRE(none_supported.rejected_memory == none_supported.enumerated);

    model unsupported_slot_pool = mock_profile();
    unsupported_slot_pool.slot_pool =
        (int) LLAMA_REGION_RING_SLOT_POOL_SIZE - 1;
    REQUIRE(!search_supported_fixed_phone(
            unsupported_slot_pool,baseline_regions,64).valid);
    REQUIRE(!search_supported_fixed_phone(
            apply_profile,baseline_regions,128).valid);
    REQUIRE(!search_supported_fixed_phone(
            apply_profile,llama_region_ring_parse(
                "G6,C11,P7,G5,C11,P8",48),64).valid);


    // Boundary Refiner V1: the first-stage Cycle result remains a candidate.
    // Tensor refinement is odd-width only and alternates ownership direction.
    {
        candidate cycle;
        cycle.cycles = 3;
        cycle.g = 4;
        cycle.c = 7;
        cycle.p = 5;
        cycle.xc = cycle.xg = cycle.xp = 64;

        std::vector<llama_region_ring_region> cycle_regions;
        REQUIRE(make_regions(cycle, 48, cycle_regions));
        const auto anchors = boundary_anchors(cycle_regions);
        // Three PC->Phone entries and two Phone->PC/GPU exits.
        REQUIRE(anchors.size() == 5);

        const auto legal = boundary_legal_widths(anchors[0]);
        REQUIRE(!legal.empty() && legal.front() == 0);
        for (size_t i = 1; i < legal.size(); ++i) {
            REQUIRE((legal[i] & 1) != 0);
        }

        std::vector<int> widths(anchors.size(), 0);
        widths[0] = 3;
        std::vector<llama_region_ring_region> t3_regions;
        REQUIRE(build_boundary_regions(
            cycle_regions, anchors, widths, 48, t3_regions));
        REQUIRE(llama_region_ring_has_directional_stages(t3_regions));
        REQUIRE(llama_region_ring_directional_topology_compatible(
            t3_regions, 48));
        REQUIRE(llama_region_ring_layout_string(t3_regions).find(
            "C2P1,P2C1,C2P1") != std::string::npos);

        // Even width can never complete one net ownership handoff.
        widths[0] = 2;
        REQUIRE(!build_boundary_regions(
            cycle_regions, anchors, widths, 48, t3_regions));

        model no_tensor_profile = mock_profile();
        no_tensor_profile.region_memory_feasible =
            [](const std::vector<llama_region_ring_region> &) {
                return true;
            };
        no_tensor_profile.directional_ms =
            [](llama_region_ring_stage_kind,
               int, int, double & ms) {
                ms = 10000.0;
                return true;
            };
        candidate cycle_score = cycle;
        REQUIRE(simulate(
            no_tensor_profile, cycle_regions,
            cycle_score, &reason));
        const auto no_tensor = refine_optional_boundaries(
            no_tensor_profile, cycle_regions, cycle_score);
        REQUIRE(no_tensor.valid && no_tensor.baseline_valid);
        REQUIRE(no_tensor.selected.tensor_layers == 0);
        REQUIRE(llama_region_ring_layout_string(
            no_tensor.selected.regions) ==
            llama_region_ring_layout_string(cycle_regions));

        model tensor_profile = mock_profile();
        tensor_profile.region_memory_feasible =
            [](const std::vector<llama_region_ring_region> &) {
                return true;
            };
        tensor_profile.directional_ms =
            [](llama_region_ring_stage_kind,
               int, int, double & ms) {
                ms = 0.001;
                return true;
            };
        tensor_profile.directional_prepare_ms =
            [](llama_region_ring_stage_kind,
               int, int, double & ms) {
                ms = 0.0;
                return true;
            };
        candidate tensor_cycle_score = cycle;
        REQUIRE(simulate(
            tensor_profile, cycle_regions,
            tensor_cycle_score, &reason));
        const auto tensor_selected = refine_optional_boundaries(
            tensor_profile, cycle_regions, tensor_cycle_score);
        REQUIRE(tensor_selected.valid);
        REQUIRE(tensor_selected.selected.estimate.wall_ms <=
                tensor_selected.baseline.estimate.wall_ms + 1e-9);
        REQUIRE(tensor_selected.selected.tensor_layers > 0);
        REQUIRE(llama_region_ring_directional_topology_compatible(
            tensor_selected.selected.regions, 48));
        for (int width : tensor_selected.selected.widths) {
            REQUIRE(width == 0 || (width & 1) != 0);
        }
    }

    std::printf("REGION_RING_PLANNER_TEST status=PASS baseline_ms=%.3f "
                "hetero_ms=%.3f selected_ms=%.3f "
                "simulated=%zu coarse=%zu\n",
                uniform.wall_ms, smaller_phone.wall_ms,
                selected.selected.wall_ms, selected.simulated, selected.profiled);
    return 0;
}

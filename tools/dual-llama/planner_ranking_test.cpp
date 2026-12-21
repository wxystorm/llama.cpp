#include "planner-ranking.h"

#include <cassert>
#include <cstdio>

int main() {
    using namespace llama_ring_planner;
    const auto make = [](double wall, int xg, int xp, int frames, double phone_ms, double link_ms) {
        candidate c;
        c.wall_ms = wall;
        c.xg = xg;
        c.xp = xp;
        c.transfer_event_count[1] = c.transfer_event_count[2] = frames;
        c.busy_ms[(size_t) device::PHONE] = phone_ms;
        c.transfer_service_ms[1] = c.transfer_service_ms[2] = link_ms;
        return c;
    };
    const auto small = make(1000.0, 64, 16, 11, 120, 100);
    const auto equal = make(1000.0, 64, 64, 3, 60, 80);
    const auto fewer_frames = make(1000.0, 64, 96, 2, 55, 75);
    const auto cheaper = make(1000.0, 64, 128, 2, 50, 70);
    const auto faster = make(999.999999, 64, 16, 11, 120, 100);
    assert(llama_dual_plan_rank(faster) < llama_dual_plan_rank(equal));
    assert(llama_dual_plan_rank(equal) < llama_dual_plan_rank(small));
    assert(llama_dual_plan_rank(equal) < llama_dual_plan_rank(fewer_frames));
    assert(llama_dual_plan_rank(fewer_frames) < llama_dual_plan_rank(small));
    assert(llama_dual_plan_rank(cheaper) < llama_dual_plan_rank(fewer_frames));
    assert(!(llama_dual_plan_rank(small) < llama_dual_plan_rank(small)));
    std::puts("PASS dual planner ranking");
}

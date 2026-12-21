#pragma once

#include "../../src/llama-region-ring-planner.h"

inline auto llama_dual_plan_rank(const llama_ring_planner::candidate & c) {
    using llama_ring_planner::device;
    // Keep the DAG makespan primary, even when the difference is small.
    // Equal widths avoid interval assembly and copies in cycle_execute.
    return std::make_tuple(c.wall_ms, c.xg != c.xp,
                           c.transfer_event_count[1] + c.transfer_event_count[2],
                           c.busy_ms[(size_t) device::PHONE] + c.transfer_service_ms[1] + c.transfer_service_ms[2]);
}

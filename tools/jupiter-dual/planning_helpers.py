"""Unchanged planning helpers from Jupiter 70B baseline; runtime adapter elsewhere."""
from __future__ import annotations
import math, statistics
from typing import List, Sequence
from jupiter_planner import QProfile, solve_sequence_table, sequence_points
from min_chunk_profile import select_min_chunk, partition_feasible

CONTEXT = 2048
DEVICES = 2
MAX_K = 4 * DEVICES
WIRE_K = 16
MIN_PROFILE_CHUNK = 8
BASE_X = (8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256)
BASE_Y = (0, 128, 256, 512, 768, 1024, 1280, 1536, 1792)
THRESHOLD = 0.90
VALIDATION_WARNING = 0.20
WORDS = ("The model reads a short text and predicts the next word. "
         "A local system can process data with several devices. "
         "This simple example tests memory and time for a common task. "
         "Each step uses the same basic rules in a different order.").split()

def feasible(total, minimum, maximum, cap=MAX_K):
    return total >= minimum and math.ceil(total / maximum) <= min(cap, total // minimum)

def balanced_fill(total, minimum, maximum):
    if total == 0:
        return []
    count = (total + maximum - 1) // maximum
    if count < 1 or total // count < minimum:
        raise ValueError(f"cannot fill {total} tokens in [{minimum},{maximum}]")
    base, rem = divmod(total, count)
    return [base + (i < rem) for i in range(count)]

def calibration_plan(total, points, maximum, minimum=MIN_PROFILE_CHUNK, cap=WIRE_K):
    """One explicit real-KV run may measure several nonoverlapping (x,y)."""
    cuts, pos = [], 0
    for x, y in sorted(points, key=lambda p: p[1]):
        if not minimum <= x <= maximum or y < pos or y + x > total:
            raise ValueError(f"invalid/overlapping calibration point ({x},{y})")
        cuts.extend(balanced_fill(y - pos, minimum, maximum))
        cuts.append(x)
        pos = y + x
    cuts.extend(balanced_fill(total - pos, minimum, maximum))
    if not cuts or len(cuts) > cap or sum(cuts) != total:
        raise ValueError("calibration Plan exceeds native wire capacity")
    return cuts

def pack_points(points, total, maximum):
    """Share real-KV runs, ending each one at its last target (no filler tail)."""
    def make(group):
        length = max(x+y for x,y in group)
        if length > total:
            raise ValueError("offline calibration exceeds context")
        return calibration_plan(length, group, maximum)

    group, jobs = [], []
    for point in sorted(set(points), key=lambda p: p[1]):
        try:
            make(group + [point])
        except ValueError:
            if not group:
                raise
            jobs.append((make(group), group))
            group = [point]
            make(group)
        else:
            group.append(point)
    if group:
        jobs.append((make(group), group))
    return jobs

def x_grid(maximum):
    return sorted(set([x for x in BASE_X if x <= maximum] + [maximum]))

def training_jobs(b, maximum):
    jobs = []
    for x in sorted(set([b] + [v for v in x_grid(maximum) if v >= b])):
        # A paper-feasible target has at most seven earlier Chunks.
        # Do not profile prefixes that no formal plan could ever reach.
        limit = min(CONTEXT-x, (MAX_K-1)*maximum)
        ys = sorted(set([y for y in BASE_Y if y <= limit] + [limit]))
        jobs.extend(pack_points([(x, y) for y in ys], CONTEXT, maximum))
    return jobs

def holdout_points(b, maximum):
    xs = sorted(set([b] + [v for v in x_grid(maximum) if v >= b]))
    midpoints = [(a + z) // 2 for a, z in zip(xs, xs[1:]) if z - a > 1]
    ys = (64, 384, 640, 896, 1152, 1408, 1664)
    # Independent, off-grid points; none is used to build the training table.
    return [(x, ys[i % len(ys)]) for i, x in enumerate(midpoints)
            if ys[i % len(ys)] + x <= CONTEXT and ys[i % len(ys)] <= (MAX_K-1)*maximum]

def choose_b(samples, maximum, repeats):
    rows = [{"status": "OK", "chunk_tokens": r["x"],
             "pc_compute_ms": r["cuda_compute_ms"], "phone_compute_ms": r["phone_htp_ms"]}
            for r in samples]
    raw, curve, status = select_min_chunk(rows, threshold=THRESHOLD, min_samples=repeats)
    legal = [item for item in curve if all(feasible(n, item.tokens, maximum)
                                          for n in range(item.tokens, CONTEXT+1))]
    if not legal:
        raise ValueError("no uniform measured b is compatible with the paper's k cap")
    if raw not in legal:
        saturated = [v for v in legal if v.minimum_relative >= THRESHOLD]
        chosen = saturated[0] if saturated else max(
            legal, key=lambda v: (v.minimum_relative, -v.tokens))
        status = "FEASIBILITY_CONSTRAINED_" + (
            "BOTH_STAGES_SATURATED" if saturated else "NO_COMMON_PLATEAU")
    else:
        chosen = raw
    return {
        "b": chosen.tokens, "min_chunk": chosen.tokens, "raw_b": raw.tokens,
        "status": status, "method": "accelerator_throughput_proxy_not_occupancy",
        "threshold": THRESHOLD, "max_chunk": maximum, "max_dp_chunks": MAX_K,
        "candidates": [dict(chunk_tokens=v.tokens, samples=v.samples,
                            cuda_compute_ms=v.pc_ms, phone_htp_ms=v.phone_ms,
                            cuda_tokens_per_s=v.pc_tokens_per_s,
                            phone_tokens_per_s=v.phone_tokens_per_s,
                            cuda_relative=v.pc_relative, phone_relative=v.phone_relative,
                            feasible_for_all_lengths=v in legal) for v in curve],
    }

def aggregate_rows(samples):
    grouped = {}
    for row in samples:
        grouped.setdefault((row["x"], row["y"]), []).append(row)
    result = []
    for (x, y), items in sorted(grouped.items()):
        med = lambda key: statistics.median(r[key] for r in items)
        for name, inp, comp, wall in (
                ("PC", med("pc_local_input_ms"), med("pc_compute_ms"), med("pc_service_ms")),
                (PHONE, med("phone_upload_ms") + med("phone_copy_ms"),
                 med("phone_htp_ms"), med("phone_service_ms"))):
            result.append(dict(x=x, y=y, device=name, samples=len(items),
                               input_ms=inp, compute_ms=comp, wall_ms=wall, latency_ms=wall))
    return result

def make_all_plans(profile, b, maximum):
    solved = solve_sequence_table(profile, CONTEXT, DEVICES, b, maximum, MAX_K)
    plans, summary = {}, []
    for total in range(2, CONTEXT+1):
        if total < b:
            # Explicit practical exception for inputs shorter than the
            # efficiency floor, NOT a relaxed DP candidate for long inputs.
            cuts = [total]
            bottleneck = profile.q(total, 0)
            predicted = DEVICES * bottleneck
            status = "SHORT_SINGLE_CHUNK"
        else:
            if total not in solved:
                raise ValueError(f"no paper-constrained partition for N={total}, b={b}")
            sol = solved[total]
            cuts, bottleneck, predicted = sol.chunks, sol.bottleneck_ms, sol.predicted_ms
            status = "OFFLINE_INTERPOLATED_DP"
        if (sum(cuts) != total or not 1 <= len(cuts) <= MAX_K or
                any(not 1 <= c <= maximum for c in cuts) or
                (total >= b and min(cuts) < b)):
            raise ValueError(f"invalid offline plan N={total}")
        plans[total] = cuts
        summary.append(dict(tokens=total, chunks=",".join(map(str, cuts)),
                            k=len(cuts), b=b, bottleneck_ms=bottleneck,
                            predicted_ms=predicted,
                            measured_coordinates=sum(profile.is_measured(x, y)
                                                     for x, y in sequence_points(cuts)),
                            status=status))
    return plans, summary

def split_feasible_tail(total: int, minimum: int, maximum: int) -> List[int]:
    if total < minimum:
        raise ValueError(f"tail {total} is smaller than min chunk {minimum}")

    count = (total + maximum - 1) // maximum
    while count > 1 and total // count < minimum:
        count -= 1

    if count <= 0:
        raise ValueError(f"cannot split tail {total} into [{minimum},{maximum}]")

    base, extra = divmod(total, count)
    peak = base + (1 if extra else 0)
    if base < minimum or peak > maximum:
        raise ValueError(f"cannot split tail {total} into [{minimum},{maximum}]")

    return [base + (1 if i < extra else 0) for i in range(count)]

def make_sweep_plan(
    total: int,
    x: int,
    minimum: int,
    maximum: int,
) -> List[int]:
    if not minimum <= x <= maximum:
        raise ValueError(f"x={x} is outside [{minimum},{maximum}]")
    if total < minimum:
        raise ValueError(f"target token count {total} is too small")

    n, remainder = divmod(total, x)
    if n == 0:
        return split_feasible_tail(total, minimum, maximum)

    if remainder == 0:
        return [x] * n

    if remainder >= minimum:
        return [x] * n + [remainder]

    # Keep as many exact-x samples as possible. Fold the tiny remainder into
    # the last x-sized chunk, then rebalance only that tail.
    return [x] * (n - 1) + split_feasible_tail(
        x + remainder, minimum, maximum
    )

def print_sweep_plans(
    total: int,
    xs: Sequence[int],
    minimum: int,
    maximum: int,
    max_subsequences: int | None = None,
) -> List[tuple[int, List[int]]]:
    plans: List[tuple[int, List[int]]] = []
    for x in xs:
        try:
            chunks = make_sweep_plan(total, x, minimum, maximum)
        except ValueError:
            # A repeated-x sweep can leave an impossible tail at high b,
            # even when a first x-token chunk can be sampled legally.
            # Keep x exact; balance the following tokens instead.
            try:
                if not minimum <= x <= maximum:
                    raise ValueError("outside configured chunk bounds")
                chunks = [x] + split_feasible_tail(
                    total - x, minimum, maximum
                )
                print(
                    f"[JUPITER_SWEEP_PLAN_FALLBACK] x={x} "
                    "strategy=FIRST_CHUNK_BALANCED_TAIL"
                )
            except ValueError:
                print(
                    f"[JUPITER_SWEEP_SKIP] x={x} reason=NO_LEGAL_PARTITION"
                )
                continue
        if max_subsequences is not None and len(chunks) > max_subsequences:
            # Preserve as many measured exact-x positions as fit the real
            # 16-slot native wire Plan. Never change the target x itself.
            compact = None
            for count in range(min(total // x, max_subsequences), 0, -1):
                rest = total - count*x
                try:
                    tail = split_feasible_tail(rest, minimum, maximum) if rest else []
                except ValueError:
                    continue
                if count + len(tail) <= max_subsequences:
                    compact = [x]*count + tail
                    break
            if compact is None:
                print(f"[JUPITER_SWEEP_SKIP] x={x} reason=NATIVE_PLAN_CAPACITY")
                continue
            chunks = compact
        if sum(chunks) != total:
            raise RuntimeError(
                f"internal plan error for x={x}: sum={sum(chunks)} target={total}"
            )
        if any(c < minimum or c > maximum for c in chunks):
            raise RuntimeError(
                f"internal plan error for x={x}: chunks={chunks} "
                f"outside [{minimum},{maximum}]"
            )
        plans.append((x, chunks))
        print(
            f"[JUPITER_SWEEP_PLAN] x={x} total={total} "
            f"chunks={','.join(map(str, chunks))}"
        )
    if not plans:
        raise ValueError(
            f"no legal q sweep partitions for total={total}, "
            f"bounds=[{minimum},{maximum}]"
        )
    return plans

def first_chunk_candidates(total: int, minimum: int, maximum: int,
                           step: int = 16) -> list[int]:
    """Cover the actual legal first-chunk interval, not impossible x values.

    The end of a full-prompt partition must also satisfy the same b and
    ubatch bound. For total=357, b=96, max=128, returns 101,112,128.
    """
    if step <= 0 or not partition_feasible(total, minimum, maximum):
        raise ValueError("invalid search step or no legal full-prompt partition")
    feasible = [
        x for x in range(minimum, min(total, maximum) + 1)
        if x == total or partition_feasible(total - x, minimum, maximum)
    ]
    if not feasible:
        raise ValueError("no feasible first chunk for this prompt")
    aligned = range(((minimum + step - 1) // step) * step, maximum + 1, step)
    return sorted(set([feasible[0], feasible[-1]] +
                      [x for x in aligned if x in feasible]))

def target_partition(
    total: int,
    x: int,
    y: int,
    minimum: int,
    maximum: int,
) -> list[int]:
    """Create a legal full-prompt plan containing an EXACT (x,prefix=y).

    Prefix/suffix may be rebalanced to stay in [minimum,maximum]; the
    targeted chunk is never resized or moved. This is important because
    q(x,y) includes attention over exactly y previous prompt tokens.
    """
    if total <= 0 or minimum <= 0 or maximum < minimum:
        raise ValueError("invalid total or chunk bounds")
    if x < minimum or x > maximum or y < 0 or y + x > total:
        raise ValueError(f"unreachable q({x},{y}) for total={total}")

    def fill(span: int) -> list[int]:
        if span == 0:
            return []
        if span < minimum:
            raise ValueError(
                f"cannot position target q({x},{y}): adjacent span "
                f"{span} is smaller than minimum chunk {minimum}"
            )
        return split_feasible_tail(span, minimum, maximum)

    chunks = fill(y) + [x] + fill(total - y - x)
    points = sequence_points(chunks)
    if sum(chunks) != total or (x, y) not in points:
        raise RuntimeError("internal targeted plan reconstruction failed")
    return chunks

def make_first_chunk_plan(
    total: int, first: int, minimum: int = 8, maximum: int = 128
) -> list[int]:
    """Create a complete partition with an exact first chunk x and no tiny tail."""
    if total <= 0 or first < minimum or first > maximum or first > total:
        raise ValueError("candidate is outside the valid sequence range")
    remainder = total - first
    if remainder == 0:
        return [first]
    if remainder < minimum:
        raise ValueError("insufficient tokens for a valid remainder")
    chunks = [first] + make_sweep_plan(remainder, maximum, minimum, maximum)
    if sum(chunks) != total or max(chunks) > maximum or min(chunks) < minimum:
        raise AssertionError("invalid calibration partition")
    return chunks


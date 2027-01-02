"""Shared Python profile-width and candidate policy for dual-llama."""

WIDTHS = (16, 24, 32, 64, 96, 128, 192, 256)
ADAPTIVE_WIDTHS = (1, 8, 16, 24, 32, 33, 48, 64, 65, 80, 96, 97, 112, 128,
                   129, 160, 192, 193, 224, 256, 257, 320)
CHUNK_GRID = (32, 48, 64, 80, 96, 112, 128, 160, 192, 256)


def profile_widths(coalesce=False, adaptive=False):
    if adaptive and coalesce:
        raise ValueError("Adaptive chunks and legacy coalescing are mutually exclusive")
    return ADAPTIVE_WIDTHS if adaptive else WIDTHS + ((320,) if coalesce else ())


def merged_width(total, width):
    full, tail = divmod(total, width)
    if full and 0 < tail <= width // 4:
        effective = (total + full - 1) // full
        if effective <= width + width // 4:
            return effective
    return width


def adaptive_widths(total, samples, gpu):
    """Match cycle_profile::adaptive_widths, using summed per-device service."""
    cap = min(samples[-1][0], total // 2 if gpu else total)
    feasible = [(w, ms/w) for w, ms in samples if 16 <= w <= cap]
    widths = {w for w, _ in feasible} | {w for w in CHUNK_GRID if w <= cap}
    if feasible:
        best = min(v for _, v in feasible)
        seed = next(w for w, v in feasible if v <= 1.15*best)
        for w in range(seed, cap+1, seed):
            widths.add(w)
            count = (total+w-1)//w
            x = (total+count-1)//count
            if 16 <= x <= cap:
                widths.add(x)
    return sorted(widths | {merged_width(total, w) for w in widths
                            if merged_width(total, w) <= samples[-1][0]})

"""Join one pair of llama-dual stderr logs by token position."""
import argparse
import csv
from pathlib import Path
import re


def read(path, role):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig", errors="replace")
    # PowerShell can wrap even inside a field name or number.
    compact = re.sub(r"\s+", "", text)
    done = "DUAL_DONE" + role in compact
    records = {}
    layouts = {
        "GRAPH": "pos n mode reused splits prepare_ms check_ms reset_ms build_ms alloc_ms input_ms dispatch_ms sync_ms compute_ms",
        "CHUNK": ("pos n phase bytes send_ids_ms first_read_ms remaining_ms roundtrip_ms local_ms wall_ms"
                  if role == "pc" else "pos n bytes wait_header_ms ids_ms local_ms send_hidden_ms"),
        "SPLIT": "pos id backend prepare_ms submit_ms wait_ms execute_ms",
    }
    starts = list(re.finditer(r"DUAL_(GRAPH|CHUNK|SPLIT)role=" + role, compact))
    for i, match in enumerate(starts):
        end = starts[i+1].start() if i+1 < len(starts) else len(compact)
        part = compact[match.end():end]
        values = {}
        for key in layouts[match[1]].split():
            pattern = r"\d+\.\d{3}" if key.endswith("_ms") else r"\d+"
            if key == "backend":
                pattern = r".+?(?=prepare_ms=)"
            if key == "phase":
                pattern = r"prefill|decode"
            field = re.match(key + "=(" + pattern + ")", part)
            if not field:
                if key == "wall_ms" and not part.startswith("wall_ms="):
                    values[key] = format(float(values["roundtrip_ms"]) + float(values["local_ms"]), ".3f")
                    print(f"Warning: {path} pos={values['pos']} estimated wall_ms from roundtrip_ms + local_ms")
                    break
                raise ValueError(f"{path} {match[1]} pos={values.get('pos','?')} missing or invalid {key}: {part[:50]!r}")
            values[key] = field[1]
            part = part[field.end():]
        pos = int(values.pop("pos"))
        row = records.setdefault(pos, {})
        if match[1] == "SPLIT":
            key = values["backend"] + "_execute_ms"
            row[key] = round(row.get(key, 0) + float(values["execute_ms"]), 3)
            continue
        if "n" in row and row["n"] != values["n"]:
            raise ValueError(f"{role} inconsistent size at {pos}")
        if (row.keys() & values.keys()) - {"n"}:
            raise ValueError(f"{role} duplicate record at {pos}, use one run per file")
        row.update(values)
    if not done or not records:
        raise ValueError(f"{path} needs one completed timed {role} run")
    for pos, row in records.items():
        if "mode" not in row or "bytes" not in row:
            raise ValueError(f"{path} pos={pos} incomplete GRAPH/CHUNK pair")
    return records


def join(pc, phone):
    if pc.keys() != phone.keys():
        raise ValueError("different chunk positions")
    expected = 0
    for pos in sorted(pc):
        a, b = pc[pos], phone[pos]
        if pos != expected or any(a[k] != b[k] for k in ("n", "bytes", "mode")):
            raise ValueError(f"inconsistent logs at {pos}")
        expected += int(a["n"])
        row = dict(pos=pos, phase=a["phase"], n=a["n"], bytes=a["bytes"], mode=a["mode"])
        row["exchange_residual_ms"] = round(float(a["roundtrip_ms"]) - float(b["local_ms"]), 3)
        for role, data in (("pc", a), ("phone", b)):
            row.update({role + "_" + k: v for k, v in data.items() if k not in row})
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pc", type=Path)
    parser.add_argument("phone", type=Path)
    parser.add_argument("-o", type=Path, default=Path("dual-timing.csv"))
    args = parser.parse_args()
    rows = list(join(read(args.pc, "pc"), read(args.phone, "phone")))
    with args.o.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    for phase in ("prefill", "decode"):
        group = [r for r in rows if r["phase"] == phase]
        if not group:
            continue
        def total(key):
            return sum(float(r[key]) for r in group)
        wall = total("pc_wall_ms")
        print(f"{phase} chunks={len(group)} wall_sum_ms={wall:.3f} exchange_residual_ms={total('exchange_residual_ms'):.3f}")
        for role in ("pc_", "phone_"):
            build = total(role + "build_ms")
            alloc = total(role + "alloc_ms")
            share = 100 * (build + alloc) / wall if wall else 0
            print(f"  {role[:-1]} reused={int(total(role+'reused'))}/{len(group)} build_ms={build:.3f} "
                  f"alloc_ms={alloc:.3f} input_ms={total(role+'input_ms'):.3f} "
                  f"compute_ms={total(role+'compute_ms'):.3f} build_alloc_pct_of_wall={share:.2f}")

"""Join one pair of llama-dual stderr logs by token position."""
import argparse
import csv
from pathlib import Path
import re


def read(path, role):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig", errors="replace")
    records = {}
    done = False
    for line in text.splitlines():
        if "DUAL_DONE " + role in line:
            done = True
        match = re.search(r"DUAL_(GRAPH|CHUNK|SPLIT) role=(phone|pc) (.*)", line)
        if not match or match[2] != role:
            continue
        values = dict(re.findall(r"(\w+)=(\S+)", match[3]))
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

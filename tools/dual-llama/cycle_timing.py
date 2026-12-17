"""Analyze CYC2 logs without combining clocks or summing concurrent RPCs."""
import argparse
import csv
from pathlib import Path
import re


def read(path):
    data = Path(path).read_bytes()
    return data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig",
                       errors="replace")


def records(text, marker, fields):
    pattern = marker + "".join(r"\s+" + field + r"=([\d.]+)" for field in fields)
    result = {}
    for match in re.finditer(pattern, text):
        row = dict(zip(fields, (float(v) if "." in v else int(v) for v in match.groups())))
        key = tuple(row[k] for k in (fields[0], "pos"))
        if key in result:
            raise ValueError(f"duplicate {marker} {key}; supply one run per log")
        result[key] = row
    if not result:
        raise ValueError(f"missing {marker}; use the CYC2 binaries and complete logs")
    return result


def union(spans):
    out = []
    for a, b in sorted(spans):
        if b < a:
            raise ValueError("negative interval")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def length(spans):
    return sum(b - a for a, b in union(spans)) / 1000


def overlap(a, b):
    a, b = union(a), union(b)
    return length((max(x, u), min(y, v)) for x, y in a for u, v in b if max(x, u) < min(y, v))


def spans(rows, first="begin_us"):
    return [(r[first], r["end_us"]) for r in rows.values()]


def duration(row, first="begin_us"):
    return (row["end_us"] - row[first]) / 1000


def analyze(pc, phone, output):
    tx = records(pc, "CYCLE_PC_SEND", ("region", "pos", "n", "begin_us", "end_us", "queue_ms"))
    rx = records(pc, "CYCLE_PC_RECV", ("region", "pos", "n", "begin_us", "payload_us", "end_us"))
    rtt = records(pc, "CYCLE_RPC", ("region", "pos", "roundtrip_ms"))
    prx = records(phone, "CYCLE_PHONE_RX", ("p", "pos", "n", "begin_us", "payload_us", "end_us"))
    ptx = records(phone, "CYCLE_PHONE_TX", ("p", "pos", "n", "begin_us", "end_us", "queue_ms"))
    comp = records(phone, "CYCLE_PHONE", ("p", "pos", "n", "compute_ms", "begin_us", "end_us",
                                         "queue_ms", "copy_ms"))
    gpu = records(pc, "CYCLE_PC", ("g", "bank", "pos", "n", "begin_us", "end_us"))
    if any(rows.keys() != tx.keys() for rows in (rx, rtt, prx, ptx, comp)):
        raise ValueError("incomplete or mismatched PC/phone chunk keys")
    if len(re.findall(r"CYCLE_DONE pc\s+tokens=", pc)) != 1 or len(re.findall(r"CYCLE_DONE phone\s+tokens=", phone)) != 1:
        raise ValueError("expected exactly one completed run on each peer")
    done = re.search(r"CYCLE_DONE pc\s+tokens=(\d+)\s+first_id=-?\d+\s+banks=\d+\s+prefill_ms=([\d.]+)\s+tps=([\d.]+)", pc)
    if not done:
        raise ValueError("missing PC summary")
    tokens, wall, tps = int(done[1]), float(done[2]), float(done[3])
    if int(re.search(r"CYCLE_DONE phone\s+tokens=(\d+)", phone)[1]) != tokens:
        raise ValueError("different prompt lengths")
    for region in sorted({k[0] for k in tx}):
        keys = sorted(k for k in tx if k[0] == region)
        pos = 0
        for key in keys:
            n = tx[key]["n"]
            if key[1] != pos or any(rows[key]["n"] != n for rows in (rx, prx, ptx, comp)):
                raise ValueError(f"mismatched token range {key}")
            pos += n
        if pos != tokens:
            raise ValueError(f"incomplete region {region}")
    result = []
    for key in sorted(tx):
        result.append(dict(region=key[0], pos=key[1], n=tx[key]["n"],
                           pc_send_queue_ms=tx[key]["queue_ms"], pc_send_ms=duration(tx[key]),
                           pc_recv_payload_ms=duration(rx[key], "payload_us"),
                           phone_recv_payload_ms=duration(prx[key], "payload_us"),
                           phone_compute_queue_ms=comp[key]["queue_ms"],
                           phone_compute_ms=comp[key]["compute_ms"],
                           phone_copy_ms=comp[key]["copy_ms"], phone_send_queue_ms=ptx[key]["queue_ms"],
                           phone_send_ms=duration(ptx[key]), rpc_latency_ms=rtt[key]["roundtrip_ms"]))
    with Path(output).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    phone_compute = spans(comp)
    phone_recv = spans(prx, "payload_us")
    phone_send = spans(ptx)
    pc_compute = spans(gpu)
    pc_send = spans(tx)
    pc_recv = spans(rx, "payload_us")
    print(f"tokens={tokens} transactions={len(result)} prefill_ms={wall:.3f} tps={tps:.3f}")
    for name, cpu, recv, send in (("phone", phone_compute, phone_recv, phone_send),
                                  ("pc", pc_compute, pc_recv, pc_send)):
        network = recv + send
        busy = length(cpu)
        both = overlap(cpu, network)
        print(f"{name}: compute_ms={busy:.3f} recv_payload_ms={length(recv):.3f} "
              f"send_ms={length(send):.3f} io_union_ms={length(network):.3f} "
              f"compute_io_overlap_ms={both:.3f} overlap_pct_of_compute={100*both/max(busy,1e-9):.2f}")
    for log in (pc, phone):
        for line in log.splitlines():
            if "CYCLE_PIPELINE role=" in line:
                print(line[line.index("CYCLE_PIPELINE"):])
    print(f"CSV: {output} (RPC latencies overlap; socket intervals are host observations)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pc")
    parser.add_argument("phone")
    parser.add_argument("-o", default="cycle-timing.csv")
    args = parser.parse_args()
    analyze(read(args.pc), read(args.phone), args.o)

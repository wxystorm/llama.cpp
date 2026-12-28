"""Synthetic log regression tests for the resident-cycle experiment driver."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import run_resident_cycle as r


def fixture(root, phone_layers, cycles, layout=None, ngl=None):
    m = r.config(phone_layers, cycles, layout, ngl)
    m.update(htp_mapping="balanced", jobs=[dict(index=1, chunk=128, prompt="test.txt", warmup=False)])
    (root/"experiment.json").write_text(json.dumps(m))
    pc = [f"CYCLE_PLAN role=cycle-pc-sweep layout={m['layout']}",
          f"CYCLE_RESIDENT_PLAN cpu_layers={m['cpu_layers']} gpu_layers=16 phone_layers={phone_layers} head_only=1 banks=0"]
    phone = [f"CYCLE_PLAN role=cycle-phone-sweep layout={m['layout']}",
             "CYCLE_HTP_MAPPING mode=balanced sessions=4"]
    pos = offset = 0
    for (n_pc, n_phone), n_gpu in zip(r.region_pairs(m["layout"], cycles), m["ngl"]):
        for il in range(pos+n_pc-n_gpu,pos+n_pc):
            pc.append(f"DUAL_LAYER layer={il} device=CUDA0 resident_wo_ffn=4/4")
        pos += n_pc
        for il in range(pos,pos+n_phone):
            phone.append(f"DUAL_LAYER layer={il} device=HTP{offset%4} resident_wo_ffn=4/4")
            offset += 1
        pos += n_phone
    total = 273
    pc.append("CYCLE_REQUEST role=pc index=1 xg=128 xp=128")
    phone.append(f"CYCLE_REQUEST role=phone index=1 tokens={total} xg=128 xp=128")
    clock = 1000000
    shift = 200000000
    start = clock
    for pos in range(0,total,128):
        n = min(128,total-pos)
        for stage in range(cycles):
            pc.append(f"CYCLE_PC g={stage} bank=-1 pos={pos} n={n} begin_us={clock} end_us={clock+10000}")
            clock += 10000
            pc.append(f"CYCLE_PC_SEND region={stage} pos={pos} n={n} begin_us={clock} end_us={clock+1000}")
            phone.append(f"CYCLE_PHONE_RX p={stage} pos={pos} n={n} begin_us={clock+shift-1000} payload_us={clock+shift+100} end_us={clock+shift+1100}")
            clock += 1200
            phone.append(f"CYCLE_PHONE p={stage} pos={pos} n={n} compute_ms=20 begin_us={clock+shift} end_us={clock+shift+20000}")
            clock += 20000
            phone.append(f"CYCLE_PHONE_TX p={stage} pos={pos} n={n} begin_us={clock+shift} end_us={clock+shift+1000}")
            pc.append(f"CYCLE_PC_RECV region={stage} pos={pos} n={n} begin_us={clock-1000} payload_us={clock+100} end_us={clock+1100}")
            clock += 1200
        pc.append(f"CYCLE_PC g={cycles} bank=-1 pos={pos} n={n} begin_us={clock} end_us={clock+1000}")
        clock += 1000
    pc.append(f"CYCLE_RESIDENT_SPAN begin_us={start} end_us={clock}")
    pc.append(f"CYCLE_DONE pc tokens={total} first_id=17 banks=0 prefill_ms={(clock-start)/1000:.3f} bank_wait_ms=0 planner_ms=0")
    phone.append(f"CYCLE_DONE phone tokens={total}")
    pc.append("CYCLE_SWEEP_DONE role=pc requests=1")
    phone.append("CYCLE_SWEEP_DONE role=phone requests=1")
    (root/"pc.log").write_text("\n".join(pc)+"\n")
    (root/"phone.log").write_text("\n".join(phone)+"\n")
    return m


class TestResidentCycle(unittest.TestCase):
    def test_configs(self):
        for phone_layers in r.PHONE_LAYERS:
            for cycles in (1,2,4):
                with self.subTest(phone=phone_layers,cycles=cycles):
                    with tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp)
                        m = fixture(root,phone_layers,cycles)
                        self.assertTrue(m["layout"].endswith(f"P{phone_layers//cycles}"))
                        self.assertEqual(sum(m["ngl"]),16)
                        pc = r.read_log(root/"pc.log","pc",m)
                        phone = r.read_log(root/"phone.log","phone",m)
                        row,timeline = r.analyze_request(m["jobs"][0],pc[1],phone[1],cycles)
                        self.assertEqual(row["pc_chunk_ms"],10*cycles)
                        self.assertEqual(row["phone_chunk_ms"],20*cycles)
                        self.assertEqual(row["head_chunk_ms"],1)
                        self.assertAlmostEqual(row["pc_phone_compute_ratio"],0.5)
                        self.assertAlmostEqual(row["clock_uncertainty_ms"],0.1)
                        self.assertAlmostEqual(row["pc_phone_overlap_ratio"],0)
                        self.assertEqual(row["full_chunks"],1)
                        self.assertEqual(len(timeline),(cycles*6+1)*3)
    def test_uneven_configs(self):
        for layout, ngl, cycles in (
            ("G16,P8,G24,P16", [6, 10], 2),
            ("G8,P4,G10,P6,G10,P6,G12,P8", [3, 4, 4, 5], 4),
        ):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                m = fixture(root, 24, cycles, layout, ngl)
                self.assertEqual(m["ngl"], ngl + [0])
                pc = r.read_log(root/"pc.log", "pc", m)
                phone = r.read_log(root/"phone.log", "phone", m)
                row, timeline = r.analyze_request(m["jobs"][0], pc[1], phone[1], cycles)
                self.assertEqual(row["pc_chunk_ms"], 10*cycles)
                self.assertEqual(row["phone_chunk_ms"], 20*cycles)
                wrong = dict(m, ngl=[ngl[0]+1, ngl[1]-1] + ngl[2:] + [0])
                with self.assertRaises(ValueError):
                    r.read_log(root/"pc.log", "pc", wrong)

    def test_invalid_custom_configs(self):
        for layout, ngl in (
            (None, [6, 10]),
            ("G16,P8,G24,P16", None),
            ("G16,P8,G24,P16", [6, 9]),
            ("G16,P8,G24,P16", [17, -1]),
            ("G16,P8,G24,P16", [6, 10, 0]),
            ("G16,P8,G24,P15", [6, 10]),
            ("G16,P8,G24,P16,G1", [6, 10]),
            ("G16,P8,P16,G24", [6, 10]),
        ):
            with self.subTest(layout=layout, ngl=ngl), self.assertRaises(ValueError):
                r.config(24, 2, layout, ngl)

    def test_reject_missing_compute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=fixture(root,24,4)
            pc=r.read_log(root/"pc.log","pc",m)
            phone=r.read_log(root/"phone.log","phone",m)
            del pc[1]["compute"][4,128]
            with self.assertRaises(ValueError):
                r.analyze_request(m["jobs"][0],pc[1],phone[1],4)
    def test_reject_wrong_placement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=fixture(root,24,4)
            p=root/"phone.log"
            p.write_text(p.read_text().replace("device=HTP0","device=HTP1"))
            with self.assertRaises(ValueError):
                r.read_log(p,"phone",m)
    def test_invalid_clock_not_fabricated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            m=fixture(root,24,1)
            pc=r.read_log(root/"pc.log","pc",m)
            phone=r.read_log(root/"phone.log","phone",m)
            phone[1]["tx"][0,0]["begin_us"]=str(int(phone[1]["tx"][0,0]["begin_us"])+1000000)
            # Fix the interval itself, creating inconsistent cross-clock bounds.
            phone[1]["tx"][0,0]["end_us"]=str(int(phone[1]["tx"][0,0]["end_us"])+1000000)
            row,_=r.analyze_request(m["jobs"][0],pc[1],phone[1],1)
            self.assertEqual(row["clock_offset_us"],"")
            self.assertEqual(row["pc_phone_overlap_ratio"],"")


if __name__=="__main__":
    unittest.main()

"""CPU integration test: final Phone transformer + PC-only head, 1/2/4 Cycles."""
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


def test(exe, root, arch, cycles):
    model = root / f"{arch}.gguf"
    layout = ",".join([f"G{4//cycles},P{4//cycles}"] * cycles)
    prompts = ["abcd" * 20, "12345678" * 17, "abcd" * 20]
    manifest = root / f"{arch}-{cycles}.tsv"
    jobs = []
    for i, prompt in enumerate(prompts):
        f = root / f"{arch}-{cycles}-{i}.txt"
        f.write_text(prompt, encoding="utf-8")
        x = 16 if i != 1 else 32
        jobs.append(f"{x}\t{x}\t{f}\n")
    manifest.write_text("".join(jobs), encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = str(listener.getsockname()[1])
    env = dict(os.environ, LLAMA_DUAL_RUNTIME_ABLATION="resident-cycle",
               LLAMA_DUAL_RESIDENT_NGL=",".join(["0"]*(cycles+1)),
               LLAMA_DUAL_WINDOW="16", LLAMA_DUAL_SWEEP_DELAY="0",
               LLAMA_DUAL_PLANNER="0", LLAMA_DUAL_PLANNER_ABLATION="full",
               LLAMA_DUAL_COALESCE_TAIL="0", LLAMA_DUAL_RESIDENT_WEIGHTS="0",
               LLAMA_DUAL_MMAP="0", LLAMA_DUAL_TIMING="0", LLAMA_DUAL_BANK_REUSE="0")
    for key in ("LLAMA_DUAL_PROFILE_REPLAY","LLAMA_DUAL_HTP_MAPPING"):
        env.pop(key, None)
    args = [str(model), layout, "127.0.0.1", port, "2"]
    phone_log = root / f"phone-{arch}-{cycles}.log"
    with phone_log.open("wb") as f:
        phone = subprocess.Popen([exe,"cycle-phone-sweep",*args,"0"], stderr=f, env=env)
        try:
            deadline = time.monotonic()+60
            while b"DUAL_READY" not in phone_log.read_bytes():
                if phone.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError(phone_log.read_text(errors="replace"))
                time.sleep(.05)
            pc = subprocess.run([exe,"cycle-pc-sweep",*args,"cpu","0",str(manifest),"--check"],
                                capture_output=True, env=env, timeout=180)
            log = pc.stderr
            (root / f"pc-{arch}-{cycles}.log").write_bytes(log)
            if pc.returncode:
                raise RuntimeError(log.decode(errors="replace")[-5000:])
            assert phone.wait(timeout=15)==0
            assert log.count(b"CYCLE_NATIVE_LOAD ")==cycles+1
            assert b"CYCLE_RESIDENT_PLAN cpu_layers=4 gpu_layers=0 phone_layers=4 head_only=1 banks=0" in log
            assert b"CYCLE_BANK_CAPACITY " not in log and b"DUAL_WEIGHT_COPY " not in log
            assert log.count(b"CYCLE_RESIDENT_SPAN ")==len(prompts)
            assert log.count(b"CYCLE_DONE pc ")==len(prompts)
            assert b"CYCLE_SWEEP_DONE role=phone requests=3" in phone_log.read_bytes()
            ids = re.findall(rb"CYCLE_DONE pc tokens=\d+ first_id=(\d+)",log)
            assert len(ids)==3 and ids[0]==ids[2]
            assert re.search(rb"CYCLE_CHECK .*rel_l2=",log), "missing logits verification"
            print(f"PASS {arch} cycles={cycles}")
        finally:
            if phone.poll() is None:
                phone.kill()
                phone.wait()


def main():
    if len(sys.argv)!=2:
        raise SystemExit("usage: resident_cycle_smoke.py PATH_TO_LLAMA_DUAL")
    exe = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for arch in ("qwen3","llama"):
            subprocess.run([sys.executable,str(Path(__file__).with_name("tiny.py")),
                            str(root/f"{arch}.gguf"),"8",arch],check=True)
            for cycles in (1,2,4):
                test(exe,root,arch,cycles)


if __name__=="__main__":
    main()

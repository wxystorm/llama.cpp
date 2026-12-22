"""Synthetic CPU integration: actual variable cuts, P suffix, PC head and reset."""
import os
from pathlib import Path
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from jupiter_planner import QProfile, solve_sequence, sequence_missing_points
import planning_helpers as h


def wait_ready(proc, log):
    until = time.monotonic()+30
    while b"DUAL_READY" not in log.read_bytes():
        if proc.poll() is not None or time.monotonic()>until:
            raise RuntimeError(log.read_text(errors="replace")[-4000:])
        time.sleep(.05)


def test_executor(exe, root, arch, layers, layout, mmap):
    model=root/f"{arch}-{layers}.gguf"
    tiny=Path(__file__).parents[1]/"dual-llama"/"tiny.py"
    subprocess.run([sys.executable,str(tiny),str(model),str(layers),arch],check=True)
    prompt=root/"prompt_0_01.txt"
    prompt.write_text("a"*40,encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0));port=str(s.getsockname()[1])
    common=[str(model),*map(str,layout),"127.0.0.1",port,"2"]
    log=root/f"{arch}-phone.log"
    with log.open("wb") as f:
        phone=subprocess.Popen([exe,"jupiter-phone",*common,"0","64"],stdout=f,stderr=f)
        try:
            wait_ready(phone,log)
            requests=(f"COUNT\t{prompt}\n"
                      f"RUN\tprofile\t0\t13,16,13\t{prompt}\n"
                      f"RUN\tformal3\t0\t13,16,13\t{prompt}\n"
                      f"RUN\tformal\t0\t20,22\t{prompt}\n"
                      "STOP\n")
            pc=subprocess.run([exe,"jupiter-pc",*common,"cpu","64",str(int(mmap)),"0","--check"],
                              input=requests,text=True,capture_output=True,timeout=120)
            if pc.returncode:
                raise RuntimeError(pc.stderr[-5000:]+"\n"+log.read_text(errors="replace")[-3000:])
            assert phone.wait(timeout=10)==0
            assert pc.stdout.count("JUPITER_DUAL_DONE ")==3,pc.stdout
            assert "JUPITER_DUAL_COUNT tokens=42" in pc.stdout,pc.stdout
            assert pc.stdout.count("cuts=13,16,13")==2,pc.stdout
            assert pc.stdout.count("cuts=20,22")==1,pc.stdout
            assert pc.stderr.count("CYCLE_CHECK ")==3,pc.stderr[-3000:]
            assert pc.stdout.count("JUPITER_DUAL_SAMPLE ")==3,pc.stdout
            assert (f"JUPITER_DUAL_PC_MODEL begin=0 end={layout[0]} ngl=0 "
                    "cuda_backend=0 no_host=0 extra_bufts=1") in pc.stderr
            assert (f"JUPITER_DUAL_PC_CONTEXT end={layout[0]} ngl=0 "
                    "op_offload=1 offload_kqv=1") in pc.stderr
            assert "JUPITER_DUAL_PC_CONTEXT" not in log.read_text(errors="replace")
            if mmap:
                assert "mmap = false" not in pc.stderr
            print(f"{arch} layers={layers} mmap={mmap}: PASS",flush=True)
        finally:
            if phone.poll() is None: phone.kill();phone.wait()


def test_planning():
    # Deterministic synthetic service table. Does not claim measured hardware TPS.
    rows=[]
    for x in [32,64,128,192,256]:
        for y in [0,256,512,1024,1792]:
            for stage,factor in [("PC",1.0),("PHONE_NATIVE",.8)]:
                t=factor*(1+x*.1+y*.0002)
                rows.append(dict(x=x,y=y,device=stage,input_ms=0,compute_ms=t,wall_ms=t,latency_ms=t))
    prof=QProfile(rows,metric="wall_ms")
    plans,summary=h.make_all_plans(prof,64,256)
    assert len(plans)==2047 and all(sum(cuts)==n and len(cuts)<=8 for n,cuts in plans.items())
    assert all(n<64 or min(cuts)>=64 for n,cuts in plans.items())
    x,y=128,256
    assert (x,y) in h.sequence_points(h.target_partition(500,x,y,32,256))
    print("Original Jupiter offline DP table: PASS",flush=True)


if __name__=="__main__":
    exe=str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        test_executor(exe,root,"qwen3",7,(2,3,2),False)
        test_executor(exe,root,"llama",80,(64,8,8),True)
    test_planning()

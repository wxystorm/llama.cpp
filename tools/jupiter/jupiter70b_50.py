"""Run from the Jupiter worktree root with Python 3.9+. Standard library only."""
import argparse, csv, hashlib, json, math, os, re, secrets, socket
import subprocess as sp
import time, urllib.request as web, urllib.error as errors
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rpc', required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--bin', type=Path, default=Path('build-jupiter/bin/Release'))
    p.add_argument('--out', type=Path, default=Path('jupiter-70b-c64-g8-n8-chat256-50'))
    p.add_argument('--port', type=int, default=18087)
    p.add_argument('--mode', choices=['CHAT','RAW'], default='CHAT')
    a = p.parse_args()
    server, tok = [a.bin / ('llama-'+x+'.exe') for x in ('server','tokenize')]
    for f in (server,tok,a.model):
        if not f.is_file(): p.error('Missing '+str(f))
    files = sorted(a.prompts.glob('prompt_*.txt'), key=lambda f: [int(x) for x in re.findall(r'\d+', f.name)])
    if len(files)!=50: p.error(f'Expected 50 prompt_*.txt, found {len(files)} in {a.prompts}')
    a.out.mkdir(parents=True,exist_ok=True)
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith('LLAMA_JUPITER_')}
    settings = dict(PREFILL=1, RESIDENT_SERVER=1, RESIDENT_RAW_PROMPT=int(a.mode=='RAW'),
        PC_LAYERS=72, CPU_LAYERS=64, HTP_SESSIONS=4, HTP_CONTEXT_TOKENS=2048,
        PHONE_OWNED_NATIVE=1, PHONE_OWNED_ENDPOINT=a.rpc, PHONE_OWNED_AUTONOMOUS=1,
        PHONE_OWNED_ASYNC=0)
    prompts = [f.read_text(encoding='utf-8-sig').rstrip('\n') for f in files]
    manifest = dict(mode=a.mode,settings=settings,chunk=256,
        inputs={f.name:hashlib.sha256(s.encode()).hexdigest() for f,s in zip(files,prompts)},
        binaries=[[str(f.resolve()),f.stat().st_size,f.stat().st_mtime_ns] for f in (server,tok,a.model)])
    config = a.out/'manifest.json'
    if config.exists() and json.loads(config.read_text('utf8'))!=manifest:
        p.error('Inputs or binaries changed. Use --out with a new directory.')
    config.write_text(json.dumps(manifest,indent=2),'utf8')
    history = a.out/'results.csv'
    rows = {}
    if history.exists():
        with history.open(encoding='utf-8-sig',newline='') as h:
            rows = {r['file']:r for r in csv.DictReader(h) if r.get('status')=='PASS'}
    todo = []
    print('Counting tokens before startup...',flush=True)
    for i,(f,s) in enumerate(zip(files,prompts),1):
        if f.name in rows: continue
        args = [str(tok),'-m',str(a.model),'--stdin','--ids','--no-escape','--log-disable','--show-count']
        if a.mode=='CHAT': args.append('--chat-user')
        r = sp.run(args,input=s.encode(),capture_output=True,env=env,timeout=180)
        match = re.search(rb'Total number of tokens:\s*(\d+)',r.stdout)
        if r.returncode or not match: raise RuntimeError(f'{f.name}: tokenizer failed '+r.stderr.decode(errors='replace')[-600:])
        n = int(match[1])
        if not s or not 2<=n<=2048: p.error(f'{f.name}: {n} tokens outside 2..2048. No truncation.')
        cuts = [256]*(n//256)+([n%256] if n%256 else [])
        todo.append((i,f,s,n,cuts))
    def summary():
        if not rows: return
        total = sum(int(r['tokens']) for r in rows.values())
        ms = sum(float(r['prefill_ms']) for r in rows.values())
        avg = sum(float(r['tps']) for r in rows.values())/len(rows)
        print(f'{len(rows)}/50 PASS | mean {avg:.3f} tok/s | total tokens / total prefill time {1000*total/ms:.3f} tok/s')
    if not todo: return summary()
    env.update({'LLAMA_JUPITER_'+k:str(v) for k,v in settings.items()})
    key = secrets.token_hex(24)
    with socket.socket() as sock: sock.bind(('127.0.0.1',a.port))
    client = web.build_opener(web.ProxyHandler({}))
    def call(path,body=None,timeout=3600):
        req = web.Request(f'http://127.0.0.1:{a.port}/'+path,
            data=None if body is None else json.dumps(body,ensure_ascii=False).encode(),
            headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with client.open(req,timeout=timeout) as resp: return json.load(resp)
        except errors.HTTPError as ex:
            raise RuntimeError(f'HTTP {ex.code}: '+ex.read().decode(errors='replace')) from None
    cmd = [str(server),'-m',str(a.model),'--rpc',a.rpc,'--host','127.0.0.1','--port',str(a.port),
        '--api-key',key,'--timeout','3600','--parallel','1','--split-mode','layer','-ngl','all',
        '--fit','off','--mmap','-c','2048','-b','2048','-ub','256','-t','8','--flash-attn','on',
        '-ctk','f16','-ctv','f16','--no-warmup','--no-escape']
    log = a.out/time.strftime('server-%Y%m%d-%H%M%S.log')
    print(f'Starting C64 G8 N8 | {a.mode} | {len(todo)} remaining | {log}',flush=True)
    with log.open('ab') as stream:
        proc = sp.Popen(cmd,env=env,stdout=stream,stderr=sp.STDOUT,stdin=sp.DEVNULL)
        ready = False
        try:
            deadline = time.monotonic()+600
            while True:
                if proc.poll() is not None: raise RuntimeError(f'Server exited. Check {log}')
                if time.monotonic()>deadline: raise TimeoutError(f'Startup timeout. Check {log}')
                try: h = call('health',timeout=3)
                except (OSError,ValueError,RuntimeError):
                    time.sleep(1)
                    continue
                if h.get('status')=='ok': break
                time.sleep(1)
            if not (h.get('resident') and h.get('native') and not h.get('native_calibration')
                    and h.get('prompt_mode')==a.mode and h.get('ubatch')==256):
                raise RuntimeError(f'Unexpected server: {h}')
            ready=True
            for i,f,s,n,cuts in todo:
                uid = secrets.token_hex(16)
                print(f'[{i:02}/50] {f.name} tokens={n} chunks={cuts} id={uid}',flush=True)
                start = time.monotonic()
                r = call('jupiter/prefill',dict(id=uid,prompt=s,prompt_mode=a.mode,expected_tokens=n,
                    chunks=cuts,autonomous=True,window=2,return_logits=False))
                wall = time.monotonic()-start
                ms = float(r['prefill_ms'])
                if not (r.get('id')==uid and r.get('status')=='PASS' and r.get('tokens')==n and
                        r.get('logits_finite') and ms>0 and math.isfinite(ms) and r['reset_ms']>=0):
                    raise RuntimeError(str(r))
                row = dict(file=f.name,id=uid,tokens=n,chunks='+'.join(map(str,cuts)),prefill_ms=ms,
                    tps=round(n*1000/ms,6),reset_ms=r['reset_ms'],wall_s=round(wall,4),top1=r['top1'],status='PASS')
                with history.open('a',newline='',encoding='utf-8') as h:
                    w = csv.DictWriter(h,fieldnames=list(row))
                    if h.tell()==0: w.writeheader()
                    w.writerow(row)
                rows[f.name]=row
                print(f"  PASS {ms:.2f} ms | {row['tps']:.3f} tok/s | reset {r['reset_ms']} ms",flush=True)
        finally:
            if proc.poll() is None:
                if ready:
                    try: call('jupiter/shutdown',{},5)
                    except Exception: pass
                try: proc.wait(timeout=12)
                except sp.TimeoutExpired:
                    proc.terminate()
                    proc.wait()
            summary()

if __name__=='__main__': main()

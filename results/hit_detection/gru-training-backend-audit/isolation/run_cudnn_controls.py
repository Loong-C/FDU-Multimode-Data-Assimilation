"""Bounded GRU training/dropout/backend controls after the first reproductions."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
WORK=Path(__file__).resolve().parent
CASES=[
    ('cuda-gru-minimal-train-forward','gru','minimal','forward',[]),
    ('cuda-gru-minimal-eval-forward','gru','minimal','forward',['--eval']),
    ('cuda-gru-minimal-dropout0-forward','gru','minimal','forward',['--dropout-zero']),
    ('cuda-gru-minimal-no-cudnn-forward','gru','minimal','forward',['--disable-cudnn']),
    ('cuda-rally-training-no-cudnn-step','rally','training','step',['--disable-cudnn']),
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    rows=[]
    for name,network,imports,action,extra in CASES:
        folder=WORK/'cudnn-controls'/name
        folder.mkdir(parents=True,exist_ok=True)
        trace=folder/'trace.jsonl'
        command=[sys.executable,str(WORK/'trace_synthetic_exit.py'),str(trace),'--device','cuda',
            '--network',network,'--imports',imports,'--action',action,'--steps','1',*extra]
        start=time.perf_counter()
        p=subprocess.run(command,cwd=ROOT,capture_output=True,timeout=90,check=False,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for stream,data in [('stdout',p.stdout),('stderr',p.stderr)]:
            (folder/f'{stream}.bin').write_bytes(data)
            (folder/f'{stream}.txt').write_text(data.decode('utf-8',errors='replace'),encoding='utf-8')
        try:
            kinds=[json.loads(line)['kind'] for line in trace.read_text(encoding='utf-8').splitlines()]
        except (json.JSONDecodeError,KeyError):
            kinds=None
        rows.append(dict(case=name,command=command,returncode=p.returncode,returncode_hex=hex(p.returncode & 0xffffffff),
            elapsed_s=time.perf_counter()-start,stdout_bytes=len(p.stdout),stderr_bytes=len(p.stderr),trace_kinds=kinds,
            files_sha256={f.name:digest(f) for f in folder.iterdir() if f.is_file()}))
        (WORK/'cudnn-controls.json').write_text(json.dumps(dict(updated_at_utc=datetime.now(timezone.utc).isoformat(),
            results=rows,scripts_sha256={name:digest(WORK/name) for name in ('run_cudnn_controls.py','trace_synthetic_exit.py','synthetic_exit_workload.py')}),indent=2)+'\n',encoding='utf-8')
        print(name,hex(p.returncode & 0xffffffff),'stderr',len(p.stderr),kinds,flush=True)


if __name__=='__main__':
    main()

"""Second, evidence-directed import/GRU/backend isolation with native exit codes."""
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
    ('cuda-rally-minimal-forward','rally','minimal',[]),
    ('cuda-gru-minimal-forward','gru','minimal',[]),
    ('cuda-conv-training-forward','conv','training',[]),
    ('cuda-rally-training-forward-flatten','rally','training',['--flatten-gru']),
    ('cuda-rally-training-forward-no-cudnn','rally','training',['--disable-cudnn']),
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    rows=[]
    for name,network,imports,extra in CASES:
        folder=WORK/'isolation-cases'/name
        folder.mkdir(parents=True,exist_ok=True)
        trace=folder/'trace.jsonl'
        command=[sys.executable,str(WORK/'trace_synthetic_exit.py'),str(trace),
            '--device','cuda','--network',network,'--imports',imports,'--action','forward','--steps','1',*extra]
        started=time.perf_counter()
        process=subprocess.run(command,cwd=ROOT,capture_output=True,timeout=90,check=False,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for stream,data in [('stdout',process.stdout),('stderr',process.stderr)]:
            (folder/f'{stream}.bin').write_bytes(data)
            (folder/f'{stream}.txt').write_text(data.decode('utf-8',errors='replace'),encoding='utf-8')
        try:
            kinds=[json.loads(line)['kind'] for line in trace.read_text(encoding='utf-8').splitlines()]
        except (json.JSONDecodeError,KeyError):
            kinds=None
        rows.append(dict(case=name,command=command,returncode=process.returncode,
            returncode_hex=hex(process.returncode & 0xffffffff),elapsed_s=time.perf_counter()-started,
            stdout_bytes=len(process.stdout),stderr_bytes=len(process.stderr),trace_kinds=kinds,
            files_sha256={p.name:digest(p) for p in folder.iterdir() if p.is_file()}))
        report=dict(updated_at_utc=datetime.now(timezone.utc).isoformat(),results=rows,
            scripts_sha256={name:digest(WORK/name) for name in ('run_isolation_cases.py','trace_synthetic_exit.py','synthetic_exit_workload.py')},
            scope='Synthetic evidence-directed backend/import controls, no production changes or real data.')
        (WORK/'isolation-cases.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(name,hex(process.returncode & 0xffffffff),'stderr bytes',len(process.stderr),kinds,flush=True)


if __name__=='__main__':
    main()

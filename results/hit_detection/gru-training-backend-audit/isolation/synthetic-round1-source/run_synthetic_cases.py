"""Record independent native child exit codes and unmodified output streams."""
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
    ('cpu-rally-training-step','cpu','rally','training','step'),
    ('cuda-conv-minimal-forward','cuda','conv','minimal','forward'),
    ('cuda-conv-minimal-backward','cuda','conv','minimal','backward'),
    ('cuda-conv-minimal-step','cuda','conv','minimal','step'),
    ('cuda-rally-training-forward','cuda','rally','training','forward'),
    ('cuda-rally-training-backward','cuda','rally','training','backward'),
    ('cuda-rally-training-step','cuda','rally','training','step'),
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    started=datetime.now(timezone.utc).isoformat()
    rows=[]
    for name,device,network,imports,action in CASES:
        folder=WORK/'synthetic-cases'/name
        folder.mkdir(parents=True,exist_ok=True)
        trace=folder/'trace.jsonl'
        command=[sys.executable,str(WORK/'trace_synthetic_exit.py'),str(trace),'--device',device,
                 '--network',network,'--imports',imports,'--action',action,'--steps','1']
        begin=time.perf_counter()
        process=subprocess.run(command,cwd=ROOT,capture_output=True,timeout=90,check=False,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        (folder/'stdout.bin').write_bytes(process.stdout)
        (folder/'stderr.bin').write_bytes(process.stderr)
        # UTF-8 views are supplementary; .bin preserves original stream bytes.
        (folder/'stdout.txt').write_text(process.stdout.decode('utf-8',errors='replace'),encoding='utf-8')
        (folder/'stderr.txt').write_text(process.stderr.decode('utf-8',errors='replace'),encoding='utf-8')
        text=trace.read_text(encoding='utf-8') if trace.exists() else ''
        try:
            kinds=[json.loads(line)['kind'] for line in text.splitlines()]
        except (json.JSONDecodeError,KeyError):
            kinds=None # Preserve potential native faulthandler text verbatim.
        row=dict(case=name,command=command,returncode=process.returncode,elapsed_s=time.perf_counter()-begin,
            stdout_bytes=len(process.stdout),stderr_bytes=len(process.stderr),trace_kinds=kinds,
            runpy_returned_normally=bool(kinds and 'runpy_returned_normally' in kinds),
            atexit_callback_observed=bool(kinds and 'atexit_callback' in kinds),
            files_sha256={p.name:digest(p) for p in folder.iterdir() if p.is_file()})
        rows.append(row)
        (WORK/'synthetic-cases.json').write_text(json.dumps(dict(started_at_utc=started,
            scope='Synthetic subprocess diagnostics only; no model/data caches loaded, no production changes.',
            python=sys.executable,results=rows),indent=2)+'\n',encoding='utf-8')
        print(name,'native returncode',process.returncode,'stderr bytes',len(process.stderr),'trace',kinds,flush=True)
    summary=dict(started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Synthetic native subprocess diagnostics. Parent runner success does not override individual child exit codes.',
        python=sys.executable,results=rows,all_child_returncodes_zero=all(r['returncode']==0 for r in rows),
        reproduced_exit1_after_normal_runpy=any(r['returncode']==1 and r['runpy_returned_normally'] for r in rows),
        scripts_sha256={name:digest(WORK/name) for name in ('run_synthetic_cases.py','trace_synthetic_exit.py','synthetic_exit_workload.py')})
    (WORK/'synthetic-cases.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

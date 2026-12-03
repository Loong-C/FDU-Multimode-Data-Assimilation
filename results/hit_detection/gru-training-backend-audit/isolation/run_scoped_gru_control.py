"""One synthetic three-step control with only the GRU using native CUDA kernels."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
WORK=Path(__file__).resolve().parent
folder=WORK/'scoped-gru-control'
folder.mkdir(exist_ok=True)
trace=folder/'trace.jsonl'
command=[sys.executable,str(WORK/'trace_synthetic_exit.py'),str(trace),'--device','cuda','--network','rally',
         '--imports','training','--action','step','--steps','3','--disable-gru-cudnn']
started=time.perf_counter()
result=subprocess.run(command,cwd=ROOT,capture_output=True,timeout=90,check=False,
    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
for name,data in [('stdout',result.stdout),('stderr',result.stderr)]:
    (folder/f'{name}.bin').write_bytes(data)
    (folder/f'{name}.txt').write_text(data.decode('utf-8',errors='replace'),encoding='utf-8')
kinds=[json.loads(line)['kind'] for line in trace.read_text(encoding='utf-8').splitlines()]
report=dict(command=command,returncode=result.returncode,returncode_hex=hex(result.returncode & 0xffffffff),
    elapsed_s=time.perf_counter()-started,stdout_bytes=len(result.stdout),stderr_bytes=len(result.stderr),trace_kinds=kinds,
    files_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()},
    script_sha256={name:sha256((WORK/name).read_bytes()).hexdigest() for name in ('run_scoped_gru_control.py','trace_synthetic_exit.py','synthetic_exit_workload.py')})
(WORK/'scoped-gru-control.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2))

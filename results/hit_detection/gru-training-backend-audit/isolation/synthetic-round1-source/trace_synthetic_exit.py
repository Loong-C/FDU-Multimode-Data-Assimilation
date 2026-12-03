"""Observe normal runpy/atexit and uncaught failures without changing exit codes."""
import atexit
from datetime import datetime,timezone
import faulthandler
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
destination=Path(sys.argv[1])
destination.parent.mkdir(parents=True,exist_ok=True)
log=destination.open('w',encoding='utf-8',buffering=1)
faulthandler.enable(file=log,all_threads=True)


def record(kind,**data):
    log.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),kind=kind,pid=os.getpid(),**data))+'\n')
    log.flush()
    os.fsync(log.fileno())


original_unraisable=sys.unraisablehook
def unraisable(event):
    record('unraisable',exception=repr(event.exc_value),object=repr(event.object))
    original_unraisable(event)
sys.unraisablehook=unraisable


@atexit.register
def final_callback():
    record('atexit_callback',finalizing=sys.is_finalizing(),
        threads=[dict(name=t.name,daemon=t.daemon,alive=t.is_alive()) for t in threading.enumerate()])


module='data.work.hit_exit_diagnostic.synthetic_exit_workload'
sys.argv=[module]+sys.argv[2:]
record('begin',argv=sys.argv)
try:
    runpy.run_module(module,run_name='__main__')
except BaseException as exc:
    record('runpy_exception',exception=repr(exc),traceback=traceback.format_exc())
    raise
else:
    record('runpy_returned_normally')
    print('Synthetic module returned normally; interpreter shutdown remains pending.',flush=True)

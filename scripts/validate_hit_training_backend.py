"""Verify the Windows CUDA GRU training fallback in native subprocesses.

Uses small synthetic batches plus read-only archived weights for eval equality.
The explicit historical cuDNN child is expected to fail-fast on the affected
runtime; its actual exit code and all streams remain recorded, never overridden.
"""
import argparse
import atexit
from datetime import datetime, timezone
import faulthandler
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
CASES=('legacy-cuda','auto-cuda','eval-equivalence')
DEFAULT_OUTPUT=ROOT/'data/work/hit_exit_diagnostic/backend-reproduction'


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _worker(case,folder):
    import copy
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import numpy as np
    import torch
    from badminton import hit_rally_model as rally
    from scripts.train_hit_rally import compute_loss
    torch.set_num_threads(2)
    torch.manual_seed(7613)
    assert sys.platform=='win32' and torch.cuda.is_available(), 'These subprocess controls require the affected Windows CUDA runtime'
    def statehash(net):
        payload=b''.join(k.encode()+v.detach().cpu().numpy().tobytes() for k,v in net.state_dict().items())
        return sha256(payload).hexdigest()
    result=dict(case=case,torch_version=torch.__version__,torch_path=torch.__file__,
        cuda_runtime=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),python=sys.executable,
        model_source_lf_sha256=sha256(Path(rally.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    if case in ('legacy-cuda','auto-cuda'):
        backend='cudnn' if case=='legacy-cuda' else 'auto'
        net=rally.RallyHitNet(norm_scope='frame',gru_training_backend=backend).cuda().train()
        before_keys=list(net.state_dict())
        result.update(initial_parameter_sha256=statehash(net),backend=net.gru_backend_info(training=True))
        assert net.gru.dropout==.2 and torch.backends.cudnn.enabled
        x=torch.randn(2,31,2*rally.kin.FEATURE_COUNT+2,device='cuda')
        lengths=torch.tensor([17,31])
        target=torch.zeros(2,31,6,device='cuda')
        target[:,:,3]=1; target[:,10,0]=1; target[:,9:12,5]=1
        mask=(torch.arange(31,device='cuda')[None,:]<lengths.cuda()[:,None]).float()
        optimizer=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.015)
        gru_flags,conv_flags=[],[]
        hooks=[net.gru.register_forward_pre_hook(lambda *_:gru_flags.append(torch.backends.cudnn.enabled))]
        hooks += [m.register_forward_pre_hook(lambda *_:conv_flags.append(torch.backends.cudnn.enabled))
                  for m in net.modules() if isinstance(m,torch.nn.Conv1d)]
        losses=[]
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            y=net(x,lengths)
            assert torch.isfinite(y).all() and not y[0,17:].count_nonzero()
            loss=compute_loss(y,target,mask)
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
            assert any(p.grad is not None and p.grad.count_nonzero() for p in net.parameters())
            torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            optimizer.step()
            torch.cuda.synchronize()
            assert torch.backends.cudnn.enabled
            losses.append(float(loss.detach()))
        for hook in hooks:
            hook.remove()
        assert gru_flags==[backend=='cudnn']*3
        assert conv_flags and all(conv_flags)
        assert list(net.state_dict())==before_keys
        result.update(losses=losses,steps=3,finite_nonzero_gradients=True,padding_zero=True,
            observed_gru_cudnn_flags=gru_flags,all_convolutions_keep_cudnn=True,
            state_dict_keys_unchanged=True,cudnn_enabled_after_forward=True)
        if backend=='auto':
            # Isolate GRU dropout from all other Dropout layers: identical packed
            # inputs twice, no reseeding, native CUDA GRU with dropout still .2.
            packed=torch.nn.utils.rnn.pack_padded_sequence(
                torch.randn(2,31,net.gru.input_size,device='cuda'),lengths,batch_first=True,enforce_sorted=False)
            with torch.backends.cudnn.flags(enabled=False):
                first,_=net.gru(packed)
                second,_=net.gru(packed)
            assert not torch.equal(first.data,second.data)
            assert torch.isfinite(first.data).all() and torch.isfinite(second.data).all()
            result['gru_dropout_retained_and_active']=True
            net.eval()
            assert net.gru_backend_info(training=True)['effective']=='native_cuda'
            assert net.gru_backend_info(training=None)['effective']=='default'
            result['training_metadata_remains_correct_after_eval']=True
    else:
        archives=[('rally_hit_raw.npz','6c77beb994cc273145c2cbc872846a7e3fa5b29b6afa8c5c2cc2650181c4fed4'),
                  ('rally_hit_promoted_frame.npz','e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038')]
        rows=[]
        for name,expected in archives:
            path=ROOT/'results/hit_detection'/name
            assert digest(path)==expected
            for device in ('cpu','cuda'):
                model=rally.load_model(path,device=device)
                for index,auto in enumerate(model['networks']):
                    legacy=copy.deepcopy(auto)
                    legacy.set_gru_training_backend('cudnn')
                    assert statehash(auto)==statehash(legacy)
                    x=torch.linspace(-.3,.3,2*31*(2*rally.kin.FEATURE_COUNT+2),device=device).reshape(2,31,-1)
                    lengths=torch.tensor([17,31])
                    with torch.inference_mode():
                        a=auto(x,lengths); b=legacy(x,lengths)
                    assert torch.equal(a,b),f'Eval changed: {name} {device} member{index}'
                    assert auto.gru_backend_info(training=None)['effective']=='default'
                    row=dict(archive=name,sha256=expected,model_version=model['version'],norm_scope=model['norm_scope'],
                        device=device,member=index,eval_bitwise_equal=True,max_absolute_difference=float((a-b).abs().max()),
                        parameter_keys_and_values_equal=True)
                    if device=='cpu':
                        auto.train(); legacy.train()
                        torch.manual_seed(11223); a=auto(x,lengths)
                        torch.manual_seed(11223); b=legacy(x,lengths)
                        assert torch.equal(a,b),'CPU train path changed with the same RNG'
                        row['cpu_training_same_rng_bitwise_equal']=True
                    rows.append(row)
            assert digest(path)==expected
        result['comparisons']=rows
        result['all_archives_unchanged']=True
    (folder/'worker-result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


def _trace_child(case,folder):
    folder.mkdir(parents=True,exist_ok=True)
    log=(folder/'trace.jsonl').open('w',encoding='utf-8',buffering=1)
    faulthandler.enable(file=log,all_threads=True)
    def record(kind,**data):
        log.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),kind=kind,pid=os.getpid(),**data))+'\n')
        log.flush(); os.fsync(log.fileno())
    original_unraisable=sys.unraisablehook
    def unraisable(event):
        record('unraisable',exception=repr(event.exc_value))
        original_unraisable(event)
    sys.unraisablehook=unraisable
    @atexit.register
    def final_callback():
        record('atexit_callback',threads=[dict(name=t.name,alive=t.is_alive(),daemon=t.daemon) for t in threading.enumerate()])
    sys.argv=['scripts.validate_hit_training_backend','--worker',case,'--output',str(folder)]
    record('begin',argv=sys.argv)
    try:
        runpy.run_module('scripts.validate_hit_training_backend',run_name='__main__')
    except BaseException as exc:
        record('runpy_exception',exception=repr(exc),traceback=traceback.format_exc())
        raise
    else:
        record('runpy_returned_normally')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--trace-child',choices=CASES)
    parser.add_argument('--worker',choices=CASES)
    args=parser.parse_args()
    archive=ROOT/'results/hit_detection/gru-training-backend-audit'
    if args.output.resolve().is_relative_to(archive.resolve()):
        parser.error('Write reproduction output under data/work; preserve the archived evidence.')
    if args.worker:
        _worker(args.worker,args.output)
        return
    if args.trace_child:
        _trace_child(args.trace_child,args.output)
        return
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for case in CASES:
        folder=args.output/case
        folder.mkdir(exist_ok=True)
        command=[sys.executable,'-m','scripts.validate_hit_training_backend','--trace-child',case,'--output',str(folder)]
        started=time.perf_counter()
        child=subprocess.run(command,cwd=ROOT,capture_output=True,check=False,timeout=90,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for stream,contents in (('stdout',child.stdout),('stderr',child.stderr)):
            (folder/f'{stream}.bin').write_bytes(contents)
            (folder/f'{stream}.txt').write_text(contents.decode('utf-8',errors='replace'),encoding='utf-8')
        trace=[json.loads(line) for line in (folder/'trace.jsonl').read_text(encoding='utf-8').splitlines()]
        result=json.loads((folder/'worker-result.json').read_bytes()) if (folder/'worker-result.json').exists() else None
        row=dict(case=case,command=command,returncode=child.returncode,returncode_hex=hex(child.returncode & 0xffffffff),
            elapsed_s=time.perf_counter()-started,trace_kinds=[t['kind'] for t in trace],stderr_bytes=len(child.stderr),result=result,
            files_sha256={p.name:digest(p) for p in folder.iterdir() if p.is_file()})
        rows.append(row)
        (args.output/'verification-progress.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
        print(case,row['returncode_hex'],row['trace_kinds'],flush=True)
    assert rows[0]['returncode']==3221226505,'Historical cuDNN case did not reproduce the affected-runtime failure'
    assert rows[1]['returncode']==0 and rows[2]['returncode']==0
    assert all(r['trace_kinds']==['begin','runpy_returned_normally','atexit_callback'] for r in rows)
    assert rows[0]['result']['initial_parameter_sha256']==rows[1]['result']['initial_parameter_sha256']
    assert rows[1]['result']['gru_dropout_retained_and_active']
    report=dict(scope='Synthetic native-subprocess backend regression and read-only existing-weight equivalence; no training data used.',
        all_required_checks_passed=True,legacy_native_fail_fast_preserved=True,new_auto_training_native_exit0=True,
        default_auto_three_adamw_steps=True,dropout_retained_and_active=True,
        cpu_and_cuda_eval_bitwise_equal=True,cpu_train_same_rng_bitwise_equal=True,
        existing_archive_bytes_unchanged=True,no_training_numerical_equivalence_claim=True,
        script_sha256=digest(Path(__file__)),model_source_sha256=digest(ROOT/'badminton/hit_rally_model.py'),
        results=rows)
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('All backend checks passed; original child return codes preserved.',flush=True)


if __name__=='__main__':
    main()

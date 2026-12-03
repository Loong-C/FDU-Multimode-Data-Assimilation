"""Tiny synthetic import/forward/backward/optimizer workload; no real data."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=('cpu','cuda'),required=True)
    parser.add_argument('--network',choices=('conv','rally','gru'),required=True)
    parser.add_argument('--imports',choices=('minimal','training'),required=True)
    parser.add_argument('--action',choices=('forward','backward','step'),required=True)
    parser.add_argument('--steps',type=int,default=1)
    parser.add_argument('--flatten-gru',action='store_true')
    parser.add_argument('--disable-cudnn',action='store_true')
    parser.add_argument('--eval',action='store_true')
    parser.add_argument('--dropout-zero',action='store_true')
    parser.add_argument('--disable-gru-cudnn',action='store_true')
    args=parser.parse_args()
    # Matches production; does not set KMP_DUPLICATE_LIB_OK or alter OpenMP.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    environment_before_imports={key:os.environ.get(key) for key in ('KMP_DUPLICATE_LIB_OK','OMP_NUM_THREADS','MKL_NUM_THREADS')}
    import torch
    if args.imports=='training':
        from scripts import train_hit_raw_adaptation as training
    else:
        training=None
    torch.set_num_threads(2)
    torch.manual_seed(7613)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; this case cannot be substituted by CPU')
    if args.network=='rally':
        from badminton.hit_rally_model import RallyHitNet,kin
        net=RallyHitNet(norm_scope='frame',dropout=0. if args.dropout_zero else .2).to(args.device).train()
        inputs=torch.randn(2,31,2*kin.FEATURE_COUNT+2,device=args.device)
        lengths=torch.tensor([17,31])
    elif args.network=='gru':
        net=torch.nn.GRU(8,16,num_layers=2,bidirectional=True,batch_first=True,dropout=0. if args.dropout_zero else .2).to(args.device).train()
        inputs=torch.randn(2,31,8,device=args.device)
        lengths=torch.tensor([17,31])
    else:
        net=torch.nn.Sequential(torch.nn.Conv1d(8,16,3,padding=1),torch.nn.ReLU(),torch.nn.Conv1d(16,5,1)).to(args.device).train()
        inputs=torch.randn(2,8,31,device=args.device)
        lengths=None
    if args.eval:
        net.eval()
    if args.flatten_gru:
        (net.gru if args.network=='rally' else net).flatten_parameters()
    if args.disable_gru_cudnn:
        if args.network!='rally':
            raise ValueError('Scoped GRU test requires RallyHitNet')
        original_gru_forward=net.gru.forward
        def scoped_gru(*values,**options):
            with torch.backends.cudnn.flags(enabled=False):
                return original_gru_forward(*values,**options)
        net.gru.forward=scoped_gru
    optimizer=torch.optim.AdamW(net.parameters(),lr=1e-4,weight_decay=.015) if args.action=='step' else None
    details=dict(executable=sys.executable,torch_path=torch.__file__,torch_version=torch.__version__,
        cuda_runtime=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=args.device,
        imports=args.imports,network=args.network,action=args.action,steps=args.steps,
        torch_threads=torch.get_num_threads(),train_module_loaded=training is not None,
        environment_before_imports=environment_before_imports,
        flatten_gru=args.flatten_gru,disable_cudnn=args.disable_cudnn,
        eval=args.eval,dropout_zero=args.dropout_zero,
        disable_gru_cudnn=args.disable_gru_cudnn,
        environment={key:os.environ.get(key) for key in ('KMP_DUPLICATE_LIB_OK','OMP_NUM_THREADS','MKL_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')})
    if training is not None:
        import sklearn
        import threadpoolctl
        details.update(sklearn_version=sklearn.__version__,threadpoolctl_version=threadpoolctl.__version__,
            threadpools=threadpoolctl.threadpool_info())
    print(json.dumps(dict(kind='workload_started',**details)),flush=True)
    with ExitStack() as stack:
      if args.disable_cudnn:
        stack.enter_context(torch.backends.cudnn.flags(enabled=False))
      for step in range(args.steps):
        net.zero_grad(set_to_none=True)
        if args.network=='gru':
            packed=torch.nn.utils.rnn.pack_padded_sequence(inputs,lengths,batch_first=True,enforce_sorted=False)
            packed_out,_=net(packed)
            output,_=torch.nn.utils.rnn.pad_packed_sequence(packed_out,batch_first=True,total_length=31)
        else:
            output=net(inputs,lengths) if lengths is not None else net(inputs)
        assert torch.isfinite(output).all()
        if args.network=='rally' and training is not None:
            target=torch.zeros((2,31,6),device=args.device)
            target[:,:,3]=1
            target[:,10,0]=1
            target[:,9:12,5]=1
            mask=(torch.arange(31,device=args.device)[None,:]<lengths.to(args.device)[:,None]).float()
            loss=training.training.compute_loss(output,target,mask)
        else:
            loss=output.square().mean()
        if args.action in ('backward','step'):
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        if optimizer is not None:
            torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            optimizer.step()
        if args.device=='cuda':
            torch.cuda.synchronize()
        print(json.dumps(dict(kind='step_completed',step=step,loss=float(loss.detach()),
            allocated=torch.cuda.memory_allocated() if args.device=='cuda' else None,
            reserved=torch.cuda.memory_reserved() if args.device=='cuda' else None)),flush=True)
    if args.disable_gru_cudnn:
        del net.gru.forward
        assert torch.backends.cudnn.enabled
    print(json.dumps(dict(kind='workload_returning_normally',cudnn_enabled_after_context=torch.backends.cudnn.enabled)),flush=True)


if __name__=='__main__':
    main()

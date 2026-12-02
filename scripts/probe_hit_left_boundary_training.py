"""Audit training-only BFMD camera-cut negatives; never reads validation/test/legacy.

Replays the current adaptation RNG protocol on the original five training matches.
Optional CPU diagnostics use only the already-trained frame-normalized six-epoch
model. Label-directed crops below are proposals only and are never trained here.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from badminton import hit_kinematics as kin, hit_rally_model as rhm
from scripts import train_hit_raw_adaptation as adaptation, train_hit_rally as training
from scripts.train_hit_detector import SEED, perturb_track
from scripts.hit_training_data import _entries

ROOT=Path(__file__).resolve().parents[1]
NAMES=['native','stress','raw_domain_1','raw_domain_2']
FRAME6_SHA='e47cc193db24db4fe33c5e75f96bd01ba600ad3236e46dac8eead45e69ca8038'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def arrhash(value):
    a=np.asarray(value)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def dist(t,events):return float(np.min(np.abs(events-t))) if len(events) else None
def stats(values):
    x=np.asarray([v for v in values if v is not None],float)
    return {str(q):float(np.quantile(x,q)) for q in (0,.25,.5,.75,.9,.95,1)} if len(x) else {}

def first_properties(record, index, clean_seen):
    t=np.asarray(record['times_s']);xy=np.asarray(record['xy_px']);hits=np.asarray(record['hits_s']);bounces=np.asarray(record['bounces_s'])
    clock=float(t[index]);hd=dist(clock,hits);bd=dist(clock,bounces)
    seen=bool(np.isfinite(xy[index]).all())
    between=bool(len(hits)>1 and hits[0]<clock<hits[-1])
    prefix=(t>=clock-1e-9)&(t<=clock+.12+1e-9)
    prefix_clear=bool(len(hits) and np.min(np.abs(t[prefix,None]-hits))>.1+1e-9)
    # BFMD training hits use departure convention. A visual contact may be up
    # to one 25fps frame earlier; retain a conservative 40ms interval envelope.
    visual_distance=float(np.min(np.maximum(np.maximum(hits-.04-clock,clock-hits),0))) if len(hits) else None
    prefix_visual_clear=bool(len(hits) and np.min(np.maximum(np.maximum(hits[None,:]-.04-t[prefix,None],t[prefix,None]-hits[None,:]),0))>.1+1e-9)
    return {'time_s':clock,'raw_seen':seen,'clean_seen':bool(clean_seen),'nearest_hit_s':hd,'nearest_bounce_s':bd,
            'between_first_last_contact':between,'label_flight_negative_100ms':bool(seen and clean_seen and between and hd is not None and hd>.1+1e-9),
            'whole_first_120ms_far_from_contact_100ms':prefix_clear,
            'conservative_visual_distance_s':visual_distance,
            'conservative_visual_negative_100ms':bool(seen and clean_seen and between and visual_distance is not None and visual_distance>.1+1e-9),
            'whole_first_120ms_visual_envelope_clear':prefix_visual_clear}

@torch.inference_mode()
def predict(x,model):
    inp=torch.from_numpy(x).unsqueeze(0)
    length=torch.tensor([len(x)],dtype=torch.long)
    z=np.mean([net(inp,length)[0].numpy() for net in model['networks']],axis=0)
    p=1/(1+np.exp(-np.clip(z[:,:4],-30,30)))
    pred={k:p[:,i] for i,k in enumerate(('p_hit','p_serve','p_bounce','p_live'))}
    return pred,rhm.composite_scores(dict(pred,eligible=np.ones(len(x),dtype=bool)),bounce_weight=float(model['bounce_weight']),live_weight=float(model['live_weight']),serve_boost=float(model['serve_boost']))

def audit_view(view,parent,parent_runs,meta,kind,variant,index,model,score_modulus):
    start=int(np.searchsorted(parent['times_s'],view['times_s'][0]));stop=start+len(view['times_s'])
    runs=list(rhm.macro_runs(view['times_s'],view['xy_px'],view['image_size'],pre_serve_window_s=meta['pre_serve_window_s']))
    _,_,clean=kin.kinematic_features(view['times_s'],view['xy_px'],view['image_size'],pre_serve_window_s=meta['pre_serve_window_s'])
    row={'id':view['id'],'match':parent['match'],'variant':variant,'kind':kind,'view_index':index,'source_variant_start_index':start,'source_variant_stop_exclusive':stop,
         'parent_frames':len(parent['times_s']),'view_frames':len(view['times_s']),'view_duration_s':float(view['times_s'][-1]-view['times_s'][0]),'clock_sha256':arrhash(view['times_s']),'xy_sha256':arrhash(view['xy_px']),
         'left_cut':start>0,'right_cut':stop<len(parent['times_s']),'source_first':first_properties(view,0,np.isfinite(clean[0]).all()),'macro_runs':len(runs),'macro_first':None}
    if not runs:return row
    indices,clock,features,cxy=runs[0]
    i=int(indices[0]);row['macro_first']={'view_index':i,**first_properties(view,i,np.isfinite(cxy[0]).all())}
    targets=adaptation.camera_sequence_targets(clock,view['hits_s'],view['bounces_s'],'visible-events-v2')
    row['macro_first'].update(hit_target=float(targets[0,0]),serve_target=float(targets[0,1]),live_target=float(targets[0,3]),loss_valid=1)
    x=rhm.encode_inputs(clock,features,meta)
    fi=features[0]
    row['boundary_features']={'finite_count':int(np.isfinite(fi).sum()),'zero_finite_count':int(((fi==0)&np.isfinite(fi)).sum()),
        'seen':float(fi[0]),'pre_visibility':float(fi[6]),'time_since_first_visible':float(fi[7]),'past_density_450ms':float(fi[14]),
        'left_inclusive_speed_at_five_scales':[float(fi[18+13*k+4]) if np.isfinite(fi[18+13*k+4]) else None for k in range(5)],
        'left_displacements_100_220ms':[float(fi[-12]),float(fi[-10])],
        'right_displacements_100_220ms':[float(fi[-11]),float(fi[-9])], 'launch_ratio':float(fi[-8]),
        'strict_jump_finite':bool(np.isfinite(fi[-7])),
        'past_std_finite':bool(np.isfinite(fi[-6])),'encoded_dt_prev':float(x[0,-2]),'encoded_zero_values':int(np.count_nonzero(x[0,:kin.FEATURE_COUNT]==0))}
    pi=start+i
    source_run=next(((r,t,f,c) for r,t,f,c in parent_runs if pi in r),None)
    parent_info=None
    if source_run:
        pr,pt,pf,pc=source_run;pos=int(np.flatnonzero(pr==pi)[0]);parent_info=(pr,pt,pf,pc,pos)
        raw_old=pf[pos]
        common=np.isfinite(raw_old)&np.isfinite(fi)
        row['parent_context']={'same_frame_parent_macro_position':pos,'same_frame_is_parent_macro_start':pos==0,
            'finite_features_lost':int((np.isfinite(raw_old)&~np.isfinite(fi)).sum()),'common_feature_abs_change_max':float(np.max(np.abs(raw_old[common]-fi[common]))) if common.any() else None,
            'parent_left_displacements_100_220ms':[float(raw_old[-12]),float(raw_old[-10])],
            'parent_time_since_first_visible':float(raw_old[7]),'parent_past_density_450ms':float(raw_old[14])}
    negative=row['macro_first']['label_flight_negative_100ms']
    selected=(int(hashlib.sha256((kind+'/'+view['id']+'/'+variant).encode()).hexdigest()[:8],16)%score_modulus)==0
    if model is not None and negative and i==0 and selected:
        pred,composite=predict(x,model)
        prefix=(clock<=clock[0]+.10+1e-9)
        row['cpu_frame6']={k:float(v[0]) for k,v in pred.items()}
        row['cpu_frame6'].update(composite_first=float(composite[0]),p_hit_max_first_100ms=float(pred['p_hit'][prefix].max()),
                               composite_max_first_100ms=float(composite[prefix].max()),selection='stable id-hash modulus, before observing scores',decoded_event_scoring=False)
        row['cpu_frame6']['model_score_cutoff']=float(model['score_cutoff'])
        if parent_info:
            pr,pt,pf,pc,pos=parent_info
            pp,cs=predict(rhm.encode_inputs(pt,pf,meta),model)
            row['cpu_frame6'].update(parent_context_p_hit_same_frame=float(pp['p_hit'][pos]),parent_context_composite_same_frame=float(cs[pos]),
                                    crop_minus_parent_p_hit=float(pred['p_hit'][0]-pp['p_hit'][pos]))
            control_selected=int(hashlib.sha256((kind+'/'+view['id']+'/'+variant).encode()).hexdigest()[:8],16)%(score_modulus*4)==0
            if control_selected:
                # Preserve the parent's right edge to isolate left truncation.
                left_runs=list(rhm.macro_runs(parent['times_s'][start:],parent['xy_px'][start:],parent['image_size'],pre_serve_window_s=meta['pre_serve_window_s']))
                if left_runs and left_runs[0][0][0]==0:
                    lr,lt,lf,lc=left_runs[0]
                    lp,lcs=predict(rhm.encode_inputs(lt,lf,meta),model)
                    row['cpu_frame6'].update(left_only_control_p_hit=float(lp['p_hit'][0]),left_only_minus_parent_p_hit=float(lp['p_hit'][0]-pp['p_hit'][pos]),
                        both_edges_minus_left_only_p_hit=float(pred['p_hit'][0]-lp['p_hit'][0]),left_only_control='Original right endpoint retained; only left boundary is cropped; subset selected by stable hash modulus32.')
    return row

def hard_view(record,rng):
    """Label-directed training proposal; no model output participates in selection."""
    t=np.asarray(record['times_s']);xy=np.asarray(record['xy_px']);hits=np.asarray(record['hits_s']);bounces=np.asarray(record['bounces_s'])
    if len(hits)<2:return None,0
    seen=np.isfinite(xy).all(axis=1)
    hd=np.min(np.abs(t[:,None]-hits),axis=1)
    next_i=np.searchsorted(hits,t,side='right').clip(0,len(hits)-1)
    next_dist=hits[next_i]-t
    bd=np.min(np.abs(t[:,None]-bounces),axis=1) if len(bounces) else np.full(len(t),np.inf)
    # 120ms negative prefix +100ms margin +40ms departure-to-visual uncertainty.
    candidate=seen&(t>hits[0])&(t<hits[-1])&(hd>.10+1e-9)&(next_dist>.26+1e-9)&(bd>.22+1e-9)&(t<=t[-1]-.8)
    forward=np.minimum(np.searchsorted(t,t+.10,side='right')-1,len(t)-1)
    movement=np.linalg.norm((xy[forward]-xy)/np.asarray(record['image_size']),axis=1)
    candidate &= np.isfinite(movement)&(movement>.01)
    # Three immediately visible native samples establish a visible opening.
    candidate[:-2] &= seen[1:-1]&seen[2:]
    candidate[-2:]=False
    choices=np.flatnonzero(candidate)
    if not len(choices):return None,0
    start=int(rng.choice(choices));duration=float(rng.uniform(.8,2.0))
    stop=int(np.searchsorted(t,t[start]+duration,side='right'))
    view=dict(record,id=record['id']+'/hard-boundary-proposal',times_s=t[start:stop].copy(),xy_px=xy[start:stop].copy(),camera_target_policy='visible-events-v2')
    return view,len(choices)

def proposal_rejection_reasons(row):
    """Fixed post-encoding quality gate; no prediction value is consulted."""
    first=row['macro_first']
    if first is None:return ['no_encoded_macro']
    reasons=[]
    if first['view_index']!=0:reasons.append('encoded_first_not_crop_zero')
    if not row['source_first']['clean_seen']:reasons.append('source_first_removed_by_cleaning')
    if not first['conservative_visual_negative_100ms']:reasons.append('not_a_conservative_visual_negative')
    if not first['whole_first_120ms_visual_envelope_clear']:reasons.append('unsafe_first_120ms')
    if row['boundary_features']['right_displacements_100_220ms'][0]<=.01:reasons.append('insufficient_cleaned_movement_100ms')
    return reasons

def summarize(rows):
    first=[r for r in rows if r['macro_first'] is not None]
    negative=[r for r in first if r['macro_first']['label_flight_negative_100ms']]
    exact=[r for r in negative if r['macro_first']['view_index']==0]
    scored=[r['cpu_frame6'] for r in rows if 'cpu_frame6'in r]
    safe_scored=[r['cpu_frame6'] for r in rows if 'cpu_frame6'in r and r['macro_first']['whole_first_120ms_visual_envelope_clear']]
    controlled=[r for r in scored if 'left_only_control_p_hit'in r]
    return {'views':len(rows),'left_cut':sum(r['left_cut'] for r in rows),'right_cut':sum(r['right_cut'] for r in rows),
        'source_first_raw_seen':sum(r['source_first']['raw_seen'] for r in rows),'source_first_clean_seen':sum(r['source_first']['clean_seen'] for r in rows),
        'source_first_label_flight_negative_100ms':sum(r['source_first']['label_flight_negative_100ms'] for r in rows),
        'no_macro':len(rows)-len(first),'macro_sequences':sum(r['macro_runs'] for r in rows),
        'first_macro_begins_at_crop_zero':sum(r['macro_first']['view_index']==0 for r in first),
        'first_macro_begins_later':sum(r['macro_first']['view_index']>0 for r in first),
        'macro_first_label_flight_negative_100ms':len(negative),'crop_zero_encoded_label_flight_negative_100ms':len(exact),
        'crop_zero_and_120ms_prefix_clear':sum(r['macro_first']['whole_first_120ms_far_from_contact_100ms'] for r in exact),
        'crop_zero_conservative_visual_negative_100ms':sum(r['macro_first']['conservative_visual_negative_100ms'] for r in exact),
        'crop_zero_and_120ms_visual_envelope_clear':sum(r['macro_first']['whole_first_120ms_visual_envelope_clear'] for r in exact),
        'crop_zero_negative_moves_1pct_in_next100ms':sum(r['boundary_features']['right_displacements_100_220ms'][0]>.01 for r in exact),
        'macro_first_hit_target_at_least_half':sum(r['macro_first']['hit_target']>=.5 for r in first),
        'macro_first_serve_target_at_least_half':sum(r['macro_first']['serve_target']>=.5 for r in first),
        'view_duration_s_quantiles':stats(r['view_duration_s'] for r in rows),
        'crop_start_index_quantiles':stats(r['source_variant_start_index'] for r in rows),
        'negative_hit_target_quantiles':stats(r['macro_first']['hit_target'] for r in negative),
        'negative_all_left_inclusive_speeds_zero':sum(all(v==0 for v in r['boundary_features']['left_inclusive_speed_at_five_scales']) for r in exact),
        'negative_past_std_missing':sum(not r['boundary_features']['past_std_finite'] for r in exact),
        'negative_strict_jump_missing':sum(not r['boundary_features']['strict_jump_finite'] for r in exact),
        'negative_context_was_interior_in_parent':sum(r.get('parent_context',{}).get('same_frame_parent_macro_position',0)>0 for r in exact),
        'cpu_frame6_diagnostic':{'samples':len(scored),'first_p_hit_at_least_half':sum(r['p_hit']>=.5 for r in scored),
           'first_composite_at_least_model_cutoff':sum(r['composite_first']>=r['model_score_cutoff'] for r in scored),
           'first_p_hit_quantiles':stats(r['p_hit'] for r in scored),
           'crop_minus_parent_p_hit_quantiles':stats(r.get('crop_minus_parent_p_hit') for r in scored),
           'safe_first_120ms_samples':len(safe_scored),
           'safe_first_100ms_max_p_hit_at_least_half':sum(r['p_hit_max_first_100ms']>=.5 for r in safe_scored),
           'safe_first_100ms_max_composite_above_cutoff':sum(r['composite_max_first_100ms']>=r['model_score_cutoff'] for r in safe_scored),
           'left_only_control_samples':len(controlled),
           'left_only_minus_parent_p_hit_quantiles':stats(r['left_only_minus_parent_p_hit'] for r in controlled),
           'both_edges_minus_left_only_p_hit_quantiles':stats(r['both_edges_minus_left_only_p_hit'] for r in controlled),
           'limitation':'Training samples; fixed id-hash subsample. Head/score threshold exceedance, not decoded FP or independent accuracy.'}}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'data/work/hit_left_boundary_training')
    ap.add_argument('--cpu-model',type=Path,default=ROOT/'data/work/hit_promoted_frame_adaptation/rally_hit_promoted_frame.npz')
    ap.add_argument('--score-modulus',type=int,default=8)
    ap.add_argument('--no-scores',action='store_true')
    args=ap.parse_args();assert args.score_modulus>0
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with np.load(ROOT/'results/hit_detection/rally_hit_raw.npz',allow_pickle=False) as f:
        meta={k:f[k] for k in ('center','scale')};meta['pre_serve_window_s']=float(f['pre_serve_window_s']) if 'pre_serve_window_s'in f else .5
    if not args.no_scores and digest(args.cpu_model)!=FRAME6_SHA:raise ValueError('Only the pinned existing frame6 weights are authorized by this research protocol')
    model=None if args.no_scores else rhm.load_model(args.cpu_model,device='cpu')
    if model is not None:
        assert model['norm_scope']=='frame' and model['pre_serve_window_s']==meta['pre_serve_window_s']
        np.testing.assert_array_equal(model['center'],meta['center']);np.testing.assert_array_equal(model['scale'],meta['scale'])
    catalog=_entries('train');assert len(catalog)==5
    raw=list(training.iter_rich_rallies('train'))
    assert {r['match'] for r in raw}=={tag for tag,_ in catalog}
    bfmd=[training.pad_missing_context(r,before_s=meta['pre_serve_window_s']+.25) for r in raw]
    stress=np.random.default_rng(SEED);raw1=np.random.default_rng(SEED+101);raw2=np.random.default_rng(SEED+202);camera=np.random.default_rng(SEED+303);hard=np.random.default_rng(SEED+404)
    random_rows=[];hard_rows=[];eligible_hard=0;started=time.monotonic()
    function_hashes={f.__name__:hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in (adaptation.random_camera_views,training.augment_raw_domain,training.pad_missing_context,rhm.macro_runs,rhm.encode_inputs)}
    with threadpool_limits(limits=1):
      for ri,record in enumerate(bfmd):
        variants=[record,dict(record,xy_px=perturb_track(record,stress)),training.augment_raw_domain(record,raw1),training.augment_raw_domain(record,raw2)]
        for variant,vr in zip(NAMES,variants):
            parent_runs=list(rhm.macro_runs(vr['times_s'],vr['xy_px'],vr['image_size'],pre_serve_window_s=meta['pre_serve_window_s']))
            for vi,view in enumerate(adaptation.random_camera_views(vr,camera,1,target_policy='visible-events-v2')):
                random_rows.append(audit_view(view,vr,parent_runs,meta,'random_camera',variant,vi,model,args.score_modulus))
            if variant=='native':
                view,n=hard_view(vr,hard);eligible_hard+=n
                if view is not None:
                    row=audit_view(view,vr,parent_runs,meta,'hard_boundary_proposal',variant,0,model,args.score_modulus)
                    row['label_eligible_start_count']=n
                    row['proposal_rejection_reasons']=proposal_rejection_reasons(row)
                    row['training_proposal_accepted']=not row['proposal_rejection_reasons']
                    hard_rows.append(row)
        if (ri+1)%25==0:print(f'{ri+1}/{len(bfmd)} rallies; {len(random_rows)} camera views; {time.monotonic()-started:.1f}s',flush=True)
    write(args.output/'random-camera-rows.json',random_rows);write(args.output/'hard-boundary-proposal-rows.json',hard_rows)
    grouped={}
    for field in ('match','variant'):
        grouped[field]={key:summarize([r for r in random_rows if r[field]==key]) for key in sorted({r[field] for r in random_rows})}
    report={'scope':'Original five BFMD train matches only. No validation/test/legacy/v3 data or new raw-video prediction; training-only diagnostic.',
        'seed':SEED,'camera_rng_seed':SEED+303,'hard_crop_rng_seed':SEED+404,'camera_views_per_variant':1,'camera_policy':'visible-events-v2',
        'bfmd_train_matches':[tag for tag,_ in catalog],'rallies':len(raw),'source_files':{f'data/raw/bfmd/{tag}/{kind}.json':entry['files'][kind]['sha256'] for tag,entry in catalog for kind in ('shot_type','shuttle')},
        'source_function_sha256':function_hashes,'script_sha256':digest(__file__),'frame6_model':None if model is None else {'path':str(args.cpu_model),'sha256':digest(args.cpu_model),'device':'cpu','threads':1,'score_modulus':args.score_modulus},
        'random_camera':summarize(random_rows),'random_camera_by':grouped,'hard_boundary_proposal':summarize(hard_rows),'hard_accepted_proposals':summarize([r for r in hard_rows if r['training_proposal_accepted']]),'hard_rejected_after_actual_macro_encoding':[r['id'] for r in hard_rows if not r['training_proposal_accepted']],'hard_eligible_start_positions':eligible_hard,
        'hard_selection':'Only native padded training records, one uniform candidate per rally when available. Source-first ball and next two samples visible; ongoing rally, nearest publisher contact >100ms, next departure contact >260ms (120ms prefix +100ms margin +40ms visual/departure uncertainty), bounce distance >220ms, >1% image-normalized movement in next100ms; at least800ms remaining; independent duration uniform800-2000ms. Accept only when actual cropped macro encoding retains visible f0 and the complete120ms prefix clears the visual-contact uncertainty envelope. Labels select training crops only, never runtime features or inference rules.',
        'limits':['BFMD source tracks themselves are restricted by upstream human rally windows; statistics are conditional on those released observations.','These are annotation-defined negatives, not a new per-pixel exhaustive review.','Camera crops are sampled once in build_dataset, so extra epochs re-use this same finite exposure.','Only the first macro sequence per crop is diagnosed; macro sequence counts include every run.','At a visible crop start, inclusive past fits have one sample and return zero velocity; strict past fits/past_std are missing, then encoded as value0 with observation mask0. This creates a real context-loss signature; it is not an artificial padded prehistory.','No production/training code or labels were changed. Hard crops were not trained.']}
    write(args.output/'report.json',report)
    print(json.dumps({'random_camera':report['random_camera'],'hard_boundary_proposal':report['hard_boundary_proposal'],'out':str(args.output)},indent=2),flush=True)

if __name__=='__main__':main()

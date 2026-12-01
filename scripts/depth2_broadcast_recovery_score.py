"""Verify recovered support, physical prefixes and matched mathematical comparisons."""
from collections import Counter

import numpy as np
from scipy.integrate import solve_ivp

from badminton.camera import Camera
from badminton.flight import GRAVITY
from scripts.depth2_broadcast_features import OUT,read_json,write_json
from scripts.depth2_broadcast_recovery_data import DEST,PROTOCOL,metadata
from scripts.stage7a_real_net import summary


def labels(tag,n):
    if tag in ("petronas","kapal","victor","yonex"):
        from scripts.stage7c_reference import load_reference
        ref=load_reference(tag)
        uv=ref["uv"]
        if tag in ("kapal","victor","yonex"):
            from scripts.stage7c_study import manual_centres
            sparse=manual_centres(tag,n)[0]
        else:
            sparse=np.full_like(uv,np.nan)
    else:
        from scripts.stage75_real_review import native_track
        uv=native_track(metadata(tag)[0],n)
        sparse=np.full_like(uv,np.nan)
    return uv,sparse


def inspect_fit(fit,time):
    xyz=np.array(fit["position_m"],float)
    present=np.isfinite(xyz).all(axis=1)
    assert np.array_equal(present,np.array(fit["frame_status"])=="ok")
    pixel=np.full((len(time),2),np.nan)
    if present.any():
        pixel[present]=Camera.from_dict(fit["camera"]).project(xyz[present])
    if not fit["launches"]:
        return pixel,dict(reintegrated=0,below_floor=0)
    tau=np.array(fit["contact_times_s"])
    launches=np.array(fit["launches"])
    owner=np.searchsorted(tau,time,"right")-1
    worst=seam=0.
    for j,state in enumerate(launches):
        ids=(owner==j)&present
        t=time[ids]-tau[j]
        stop=tau[j+1]-tau[j] if j+1<len(tau) else max(np.max(t,initial=0),.001)
        k=fit["k_m_inv"][j]
        def ode(s,w):
            v=w[3:]
            return np.r_[v,-k*np.linalg.norm(v)*v-[0.,0.,GRAVITY]]
        ref=solve_ivp(ode,(0.,stop),state,dense_output=True,method="DOP853",rtol=1e-10,atol=1e-12)
        if len(t):
            worst=max(worst,np.max(np.linalg.norm(ref.sol(t)[:3].T-xyz[ids],axis=1)))
        if j+1<len(tau):
            seam=max(seam,np.linalg.norm(ref.sol(stop)[:3]-launches[j+1,:3]))
    assert worst<1e-4 and seam<1e-4
    after=0 if fit.get("terminal_time_s") is None else int(np.sum(present&(time>fit["terminal_time_s"]+1e-8)))
    assert after==0
    return pixel,dict(reintegrated=int(present.sum()),max_integration_error_m=float(worst),max_seam_m=float(seam),
                      below_floor=int((xyz[present,2]<-.005).sum()),lowest_z_m=float(np.min(xyz[present,2])) if present.any() else None,
                      past_model_end=after)


def score(tag,key):
    data=read_json(DEST/"inputs"/(tag+".json"))
    clock=np.array(data["times_s"])
    uv,sparse=labels(tag,len(clock))
    entry=data["variants"][key]
    active=(clock>=entry["contacts"][0]["time_s"]-1e-7)&(clock<=data["terminal"]["time_s"]+1e-7)
    panel=active & np.isfinite(uv).all(1)&(np.arange(len(clock))%4==2)
    sparse_panel=active & np.isfinite(sparse).all(1)
    fits={m:read_json(DEST/"fits"/f"{tag}-{key}-{m}.json") for m in ("body","known_returns")}
    older=OUT/"fits"/f"{tag}-forearm_tip.json"
    if key=="original" and older.exists():
        fits["frozen_v1"]=read_json(older)
    pix={}
    audit={}
    for m,f in fits.items():
        if m!="frozen_v1":
            assert not any(i%4==2 for i in f.get("training_frame_ids",[]))
        pix[m],audit[m]=inspect_fit(f,clock)
        assert audit[m]["below_floor"]==0
    rows={}
    for m,f in fits.items():
        predicted=np.isfinite(pix[m]).all(1)
        eligible=panel&predicted
        e=((pix[m]-uv)**2).sum(axis=1)
        se=((pix[m]-sparse)**2).sum(axis=1)
        row=dict(panel_n=int(panel.sum()),predicted=int(eligible.sum()),panel_sse=float(e[eligible].sum()),
                 sparse_n=int(sparse_panel.sum()),sparse_predicted=int((sparse_panel&predicted).sum()),
                 sparse_sse=float(se[sparse_panel&predicted].sum()),active_n=int(active.sum()),
                 active_predicted=int((active&predicted).sum()),segments=dict(Counter(f["segment_status"])),
                 net=summary(f["net"]),numeric_audit=audit[m],attempts=f.get("attempts",[]))
        if "frozen_v1" in fits:
            old=np.isfinite(pix["frozen_v1"]).all(1)
            common=eligible & old
            new=eligible & ~old
            olderr=((pix["frozen_v1"]-uv)**2).sum(axis=1)
            row["against_v1"]=dict(common_n=int(common.sum()),common_sse=float(e[common].sum()),
                                    v1_common_sse=float(olderr[common].sum()),new_n=int(new.sum()),
                                    new_sse=float(e[new].sum()),lost_n=int((old&panel&~predicted).sum()))
            common_sparse=sparse_panel&predicted&old
            new_sparse=sparse_panel&predicted&~old
            reference_sparse=((pix["frozen_v1"]-sparse)**2).sum(axis=1)
            row["against_v1_sparse"]=dict(common_n=int(common_sparse.sum()),common_sse=float(se[common_sparse].sum()),
                v1_common_sse=float(reference_sparse[common_sparse].sum()),new_n=int(new_sparse.sum()),
                new_sse=float(se[new_sparse].sum()),lost_n=int((sparse_panel&old&~predicted).sum()))
        row["rmse_px"]=np.sqrt(row["panel_sse"]/row["predicted"]) if row["predicted"] else None
        rows[m]=row
    return rows


def totals(cases):
    result={}
    for m in ("body","known_returns"):
        rows=[r[m] for r in cases]
        keys=("panel_n","predicted","panel_sse","sparse_n","sparse_predicted","sparse_sse","active_n","active_predicted")
        pooled={k:sum(a[k] for a in rows) for k in keys}
        pooled["rmse_px"]=(pooled["panel_sse"]/pooled["predicted"])**.5 if pooled["predicted"] else None
        pooled["sparse_rmse_px"]=(pooled["sparse_sse"]/pooled["sparse_predicted"])**.5 if pooled["sparse_predicted"] else None
        pooled["segments"]=dict(sum((Counter(a["segments"]) for a in rows),Counter()))
        pooled["net"]=dict(sum((Counter(a["net"]["counts"]) for a in rows),Counter()))
        for comparison in ("against_v1","against_v1_sparse"):
            pairs=[a[comparison] for a in rows if comparison in a]
            if not pairs:
                continue
            p={k:sum(a[k] for a in pairs) for k in pairs[0]}
            for key,n,err in (("new_rmse_px","new_n","new_sse"),("common_rmse_px","common_n","common_sse"),
                               ("v1_common_rmse_px","common_n","v1_common_sse")):
                p[key]=(p[err]/p[n])**.5 if p[n] else None
            pooled[comparison]=p
        result[m]=pooled
    return result


if __name__=="__main__":
    experiments={}
    for tag in PROTOCOL["development"]+PROTOCOL["new_confirmation"]:
        for key in read_json(DEST/"inputs"/(tag+".json"))["variants"]:
            experiments[tag+"-"+key]=score(tag,key)
    groups={"bfmd_recovery":["kapal-original","victor-original","yonex-original"],
            "publisher_new":["petronas-original"],"reviewed_new":["test_match1_1_05_02-original","test_match1_1_05_03-original"],
            "match1_nine":["match1_1_01_00-original"],"match1_ten":["match1_1_01_00-revised"]}
    write_json(DEST/"scores.json",dict(experiments=experiments,groups={g:totals([experiments[i] for i in keys]) for g,keys in groups.items()}))

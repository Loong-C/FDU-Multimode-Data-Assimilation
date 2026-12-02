"""Known hit identities: value of three direct acoustic arrivals with a shared unknown delay."""
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from badminton.reconstruct import write_json


ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"results/depth6/audio"
CONFIG=ROOT/"configs/depth6/audio.json"


def center(x):
    return x - np.mean(x,axis=0)


def arrivals(m,positions,times_ms,ms_per_m):
    return times_ms + ms_per_m*np.linalg.norm(positions-m,axis=1)


def simple_gaussian(signal,noise):
    length=np.linalg.norm(signal)
    return [dict(sigma_ms=s,whitened_separation=length/s,
                 equal_prior_binary_error=float(ndtr(-length/(2*s)))) for s in noise]


def known_geometry(positions,clocks,m,ms_per_m,noise):
    stamps=np.array([arrivals(m,p,t,ms_per_m) for p,t in zip(positions,clocks)])
    difference=stamps[0]-stamps[1]
    delta=center(difference)
    clock=center(clocks[0]-clocks[1])
    # Optical/video time is fixed. For a known path: [arrival] has three rows and
    # four unknown microphone/offset columns. Centering removes the offset column.
    single=[]
    for p in positions:
        d=(m-p)/np.linalg.norm(m-p,axis=1)[:,None]
        sing=np.linalg.svd(center(ms_per_m*d),compute_uv=False)
        single.append(dict(centered_mic_singular_values_ms_per_m=sing.tolist(),
                           rank=int(np.sum(sing>1e-8))))
    # Two L-infinity boxes of onset radius epsilon intersect after an arbitrary
    # offset iff ptp(delta)/2 <= 2*epsilon.
    bounded_threshold=float(np.ptp(difference)/4.)
    return dict(microphone_m=np.asarray(m).tolist(),predicted_arrivals_excluding_offset_ms=stamps.tolist(),
        offset_aligned_difference_ms=delta.tolist(),centered_signal_l2_ms=np.linalg.norm(delta),
        centered_signal_rms_ms=np.sqrt(np.mean(delta**2)),lag_range_ms=float(np.ptp(difference)),
        per_onset_bounded_error_for_disjoint_hypotheses_strictly_below_ms=bounded_threshold,
        bounded_noise_tests=[dict(radius_ms=s,disjoint=s<bounded_threshold) for s in noise],
        clock_only_centered_ms=clock.tolist(),propagation_only_centered_ms=(delta-clock).tolist(),
        propagation_only_l2_ms=np.linalg.norm(delta-clock),gaussian_discrimination=simple_gaussian(delta,noise),
        single_trajectory_mic_jacobian=single)


def geometry_bound(positions,clocks,ms_per_m,noise):
    result=[]
    for i,j in combinations(range(3),2):
        lags=clocks[:,j]-clocks[:,i]
        length=ms_per_m*np.linalg.norm(positions[:,j]-positions[:,i],axis=1)
        gap=max(0.,abs(lags[0]-lags[1])-length.sum())
        result.append(dict(events=[i+1,j+1],emission_lags_ms=lags.tolist(),
            max_absolute_propagation_lags_ms=length.tolist(),
            possible_lag_outer_intervals_excluding_noise_ms=np.column_stack([lags-length,lags+length]).tolist(),
            guaranteed_arrival_lag_gap_ms=gap,
            guaranteed_centered_vector_l2_ms=gap/np.sqrt(2),
            per_onset_bounded_error_for_disjoint_hypotheses_strictly_below_ms=gap/4,
            worst_binary_error_upper_using_lag_only=[dict(sigma_ms=s,
                upper=float(ndtr(-gap/(2*np.sqrt(2)*s)))) for s in noise] if gap>0 else None))
    return result


def profile_mics(positions,clocks,boxes,ms_per_m):
    def residual(v):
        first=arrivals(v[:3],positions[0],clocks[0],ms_per_m)
        second=arrivals(v[-3:],positions[1],clocks[1],ms_per_m)
        return center(first-second)
    out={}
    for common in (True,False):
        starts=[(name,) for name in boxes] if common else product(boxes,repeat=2)
        records=[]
        for part in starts:
            lower,upper=(np.concatenate([boxes[k][i] for k in part]) for i in (0,1))
            fitted=least_squares(residual,(lower+upper)/2,bounds=(lower,upper),max_nfev=350,
                                 xtol=1e-11,ftol=1e-11,gtol=1e-11)
            vals=fitted.x
            records.append(dict(boxes=list(part),mic_A_m=vals[:3].tolist(),mic_B_m=vals[-3:].tolist(),
                centered_difference_ms=residual(vals).tolist(),centered_signal_l2_ms=np.linalg.norm(residual(vals)),
                usable_numerical_witness=bool(np.isfinite(residual(vals)).all()),optimizer_success=bool(fitted.success)))
        out["shared_physical_location" if common else "independently_profiled_locations"]=min(
            records,key=lambda r:r["centered_signal_l2_ms"])
    return out


def plot(data,noise):
    fig=Figure(figsize=(10.3,3.7),layout="constrained")
    first,second=fig.subplots(1,2)
    for ax,name,title in ((first,"manual_clock","Three manual hit windows"),
                          (second,"exact_clock_grid","Three exact hit times")):
        signals=data[name]["3"]["known_mic"]
        for label,row in signals.items():
            curve=[p["equal_prior_binary_error"] for p in row["gaussian_discrimination"]]
            ax.plot(noise,curve,"o-",alpha=.75,linewidth=1,ms=4,label=label.replace("_"," "))
        ax.set(xlabel="Independent onset SD (ms)",ylabel="Optimal two-hypothesis error",
               title=title,xscale="log",xticks=noise,xticklabels=[str(x) for x in noise],ylim=(-.02,.52))
    first.legend(fontsize=6,loc="upper left",framealpha=.85)
    fig.savefig(DEST/"hypothetical-known-mic.png",dpi=160)


def main():
    cfg=json.loads(CONFIG.read_text())
    noise=cfg["arrival_independent_gaussian_sigma_ms"]
    mics=cfg["hypothetical_microphones_m"].copy()
    cam=ROOT/"results/stage3/camera.json"
    mics["optical_center_control"]=json.loads(cam.read_text())["center_world_m"]
    meter=1000./cfg["speed_of_sound_m_per_s"]
    paths=[CONFIG,cam]
    data={}
    for scenario,filename in cfg["input_pairs"].items():
        path=ROOT/filename
        paths.append(path)
        archive=json.loads(path.read_text())
        data[scenario]={}
        for budget in cfg["budgets_px"]:
            record=archive[str(budget)]
            models=list(record["clocks_and_launches"].values())
            positions=np.array([m["launches"] for m in models])[:,:,:3]
            clocks=1000.*np.array([m["clock"] for m in models])
            if scenario=="exact_clock_grid":
                np.testing.assert_array_equal(clocks[0],clocks[1])
            known={label:known_geometry(positions,clocks,np.asarray(point),meter,noise) for label,point in mics.items()}
            guaranteed=geometry_bound(positions,clocks,meter,noise)
            profiled=profile_mics(positions,clocks,cfg["unknown_mic_boxes_m"],meter)
            lower=max(r["guaranteed_centered_vector_l2_ms"] for r in guaranteed)
            assert all(row["centered_signal_l2_ms"]+1e-8>=lower for row in [*profiled.values(),*known.values()])
            data[scenario][str(budget)]=dict(path_separation_rms_m=record["separation_rms_m"],
                candidate_names=list(record["clocks_and_launches"]),positions_m=positions.tolist(),emission_times_ms=clocks.tolist(),
                clock_only_signal_l2_ms=np.linalg.norm(center(clocks[0]-clocks[1])),
                mic_independent_bounds=guaranteed,known_mic=known,unknown_mic_search=profiled)
    DEST.mkdir(parents=True,exist_ok=True)
    write_json(DEST/"theory.json",dict(assumptions=cfg["physical_assumptions"],
        digests_lf_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                           for p in paths},sets=data))
    plot(data,noise)


if __name__=="__main__":
    main()

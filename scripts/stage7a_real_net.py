"""Measure net crossings independently of the fit on every nonterminal 7A singles flight."""
from collections import Counter

import numpy as np
from scipy.integrate import solve_ivp

from badminton.court import net_height
from badminton.flight import GRAVITY
from badminton.reconstruct import write_json
from scripts.stage65_broadcast import selected_events
from scripts.stage7a_real import CONFIG, OUT, ROOT, read_json_preserving_bom


def crossing(launch, drag, duration):
    def dynamics(t, state):
        velocity=state[3:]
        return np.r_[velocity, [0,0,-GRAVITY]-drag*np.linalg.norm(velocity)*velocity]

    def plane(t, state):
        return state[0]

    # Scalar quadratic drag preserves the sign of longitudinal velocity.
    # There can be only one isolated crossing on a non-degenerate flight.
    if duration<=0 or not np.isfinite(launch).all() or not np.isfinite(drag):
        return dict(status="unavailable")
    if abs(launch[3])<1e-10:
        return dict(status="no_plane_crossing")
    solution=solve_ivp(dynamics,(0,duration),launch,events=plane,method="DOP853",rtol=1e-10,atol=1e-12)
    if not solution.success:
        return dict(status="unavailable")
    if not len(solution.t_events[0]):
        return dict(status="no_plane_crossing")
    dt=solution.t_events[0][0]
    _,y,z=solution.y_events[0][0,:3]
    top=net_height(y)
    result=dict(time_from_launch_s=float(dt),lateral_m=float(y),height_m=float(z))
    if np.isnan(top):
        return dict(status="outside_posts",**result)
    margin=z-top
    return dict(status="above_net" if margin>0 else "at_or_under_net",
                clearance_m=float(margin),local_top_m=float(top),**result)


def summary(rows):
    margins=[r["clearance_m"] for r in rows if "clearance_m" in r]
    counts=Counter(r["status"] for r in rows)
    return dict(denominator=len(rows),counts={k:counts[k] for k in
                ("above_net","at_or_under_net","outside_posts","no_plane_crossing","unavailable")},
                lowest_m=min(margins) if margins else None,
                median_m=float(np.median(margins)) if margins else None)


def main():
    events=read_json_preserving_bom(CONFIG/"real_events.json")
    all_rows=[]
    for rally,info in events.items():
        cases=read_json_preserving_bom(OUT/(rally+".json"))["variants"]
        if rally.startswith("fuzhou_"):
            players=[e["player"] for e in selected_events(ROOT/"data/raw/shuttleset/set3.csv",
                      rally.split("_",1)[1],info["shuttleset_offset"])]
            assert all(a!=b for a,b in zip(players,players[1:]))
        else:
            # Each annotated event was reviewed on source imagery; every singles return switches hitter.
            players=["odd_hitter" if j%2==0 else "even_hitter" for j in range(len(info["contact_frames"]))]
        for name in ("independent_65","joint_terminal"):
            fit=cases[name]
            tau=np.asarray(fit["contact_times_s"])
            assert len(players)==len(tau)
            for j,duration in enumerate(np.diff(tau)):
                row=dict(rally=rally,method=name,flight=j+1,
                         left_censored_launch=bool(j==0 and info["opening"]=="left_censored_service"),
                         hitter=players[j],receiver=players[j+1],duration_s=float(duration))
                if fit["segments"][j]!="ok":
                    row.update(status="unavailable",reason=fit["segments"][j])
                else:
                    row.update(crossing(np.asarray(fit["launches"][j],float),fit["drag"][j],duration))
                all_rows.append(row)
    totals={m:summary([r for r in all_rows if r["method"]==m]) for m in ("independent_65","joint_terminal")}
    per_rally={name:{m:summary([r for r in all_rows if r["method"]==m and r["rally"]==name])
                    for m in totals} for name in events}
    write_json(OUT/"net-clearance.json",dict(
        method="DOP853 x=0 event within consecutive fitted contact times, centre altitude minus local quadratic top; both fits use feet but impose no net clearance on these flights.",
        denominator="All successive opponent returns including both nominal launches of left-censored Fuzhou service; four last flights without a next opposing contact are ineligible.",
        summary=totals,by_rally=per_rally,flights=all_rows))


if __name__=="__main__":
    main()

"""Independent numerical checks on geometry, saved estimates and fixed-denominator scores."""

import csv

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from badminton.court import DOUBLES_HALF_WIDTH, net_height
from badminton.depth_information import scaled_jacobian, whiten_pixels
from badminton.flight import GRAVITY
from badminton.inverse import predict_positions
from scripts.depth_design import DEFAULT_CONFIG, DEFAULT_OUT, Experiment, ROOT, json_write, read
from scripts.depth_diagnose import cameras


def load_csv(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def direct(x, end, k):
    def deriv(t, state):
        v = state[3:]
        return np.r_[v, [0,0,-GRAVITY] - k*np.linalg.norm(v)*v]
    return solve_ivp(deriv,(0,end),x,method="DOP853",dense_output=True,atol=2e-12,rtol=1e-10).sol


def check_design(exp):
    # Metric invariance in whitened observation space with anisotropic correlated noise.
    cov = np.array([[1.5,.45],[.45,2.]])
    fun = lambda x: exp.camera.project(predict_positions(x, exp.score, exp.k))
    j = scaled_jacobian(fun,exp.truth,exp.scale)
    finer = scaled_jacobian(fun,exp.truth,exp.scale,5e-5)
    relative = np.linalg.norm(j-finer)/np.linalg.norm(finer)
    assert relative < 1e-6
    white = whiten_pixels(j,cov)
    np.testing.assert_allclose(white.T @ white, np.einsum("tip,ij,tjq->pq",j,np.linalg.inv(cov),j),
                               atol=1e-9)
    flow = direct(exp.truth,1.,exp.k)
    p,v = np.split(flow(.28),2)
    g = np.array([0.,0.,-GRAVITY])
    a = g - exp.k*np.linalg.norm(v)*v
    curvature_errors = {}
    for name,cam in cameras(exp).items():
        ray = p-cam.center
        rho = np.linalg.norm(ray)
        d = ray/rho
        drho = d @ v
        vp = (v-drho*d)/rho
        vpp = (a-(vp@v+d@a)*d-2*drho*vp)/rho
        n = np.cross(d,vp)
        if name=="in_plane":
            assert abs(n@g) < 1e-10 and abs(n@vpp) < 1e-10
        else:
            curvature_errors[name]=abs((n@g)/(n@vpp)-rho)
            assert curvature_errors[name] < 1e-9
    raw = load_csv(DEFAULT_OUT/"paired-runs.csv")
    summary = load_csv(DEFAULT_OUT/"design-summary.csv")
    for arm in summary:
        group = [r for r in raw if r["design"]==arm["design"] and r["status"]=="ok"]
        assert len(group)==int(arm["fitted"])
        sse, denom = 0., 0
        for r in group:
            np.testing.assert_allclose(float(r["ray_rmse_m"])**2+float(r["cross_rmse_m"])**2,
                                       float(r["xyz_rmse_m"])**2,rtol=1e-10)
            n=int(r["n_score"])
            sse += n*float(r["xyz_rmse_m"])**2
            denom += n
        assert denom == int(arm["scored_times"])
        np.testing.assert_allclose(np.sqrt(sse/denom),float(arm["xyz_rmse_m"]))
    profile = read(DEFAULT_OUT/"profile-and-clock.json")
    assert profile["clock"]["max_pixel_px"]<1e-5
    rs = load_csv(DEFAULT_OUT/"profiles.csv")
    tracks=[]
    for depth in profile["competition"]["depths_m"]:
        row=next(r for r in rs if float(r["depth_m"])==depth and r["drag"]=="fixed" and r["span_s"]=="0.12")
        x=np.array([float(row[k]) for k in ("x","y","z","vx","vy","vz")])
        tracks.append(direct(x,.72,exp.k)(exp.score[:4])[:3].T)
    difference=exp.camera.project(tracks[1])-exp.camera.project(tracks[0])
    gap=np.linalg.norm(difference)/np.sqrt(len(difference))
    np.testing.assert_allclose(gap,profile["competition"]["four_frame_pixel_rms_gap"],atol=2e-5)
    return dict(jacobian_step_relative_error=relative,analytic_depth_absolute_errors_m=curvature_errors,
                checked_runs=len(raw),profile_independent_pixel_gap=gap)


def check_passages():
    cfg=read(ROOT/"configs/depth-study/passage.json")
    rows=load_csv(ROOT/"results/depth-study/passage/runs.csv")
    end=cfg["receive_time_s"]
    score=np.linspace(0,end,19)
    checked=0
    max_delta=0.
    min_clearance=np.inf
    for row in rows:
        if row["ok"]!="1":
            continue
        x=np.array([float(row[k]) for k in ("x","y","z","vx","vy","vz")])
        curve=direct(x,end,cfg["k_m_inv"])
        truth=direct(cfg["held_out_states"][int(row["shape"])],end,cfg["k_m_inv"])
        rmse=np.linalg.norm(curve(score)[:3]-truth(score)[:3])/np.sqrt(len(score))
        delta=abs(rmse-float(row["xyz_m"]))
        assert delta < 2e-5
        max_delta=max(delta,max_delta)
        if row["method"]=="verified_passage":
            assert x[0]<0<curve(end)[0] and curve(end)[2]>=-2e-6
            t=brentq(lambda s:curve(s)[0],0,end)
            _,y,z=curve(t)[:3]
            assert abs(y) <= DOUBLES_HALF_WIDTH+2e-6
            clearance=z-net_height(np.clip(y,-DOUBLES_HALF_WIDTH,DOUBLES_HALF_WIDTH))
            assert clearance>=-2e-6
            min_clearance=min(min_clearance,clearance)
            checked+=1
    return dict(scored_runs=len(rows),independent_feasible_crossings=checked,
                minimum_clearance_m=min_clearance,max_rmse_disagreement_m=max_delta)


if __name__=="__main__":
    validation=dict(design=check_design(Experiment(read(DEFAULT_CONFIG))),passage=check_passages())
    json_write(DEFAULT_OUT/"validation.json",validation)
    print(validation)

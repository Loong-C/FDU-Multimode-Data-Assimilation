"""Small independent checks of joint derivatives, contact continuity, isolation and terminal support."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp

from badminton.camera import look_at_camera
from badminton.flight import DEFAULT_DRAG, GRAVITY
from badminton.observations import ContactWindow
from badminton.rally import AudioTime, RallyObservations, TerminalEvent, _RallyProblem, fit_rally


def solution(position, velocity):
    def ode(t, state):
        v = state[3:]
        return np.r_[v, -DEFAULT_DRAG*np.linalg.norm(v)*v - [0.,0.,GRAVITY]]
    def floor(t, state):
        return state[2]
    floor.direction = -1
    return solve_ivp(ode,(0.,3.),np.r_[position,velocity],dense_output=True,method="DOP853",
                     rtol=1e-12,atol=1e-13,events=floor)


def fixture():
    camera = look_at_camera((-8.,-13.,6.),(0.,0.,2.),850.,(1280,720))
    tau = np.array([.011,.431,.851])
    p = np.array([-3.,.2,1.8])
    paths, feet = [], []
    for j,v in enumerate(([15.,2.,5.],[-18.,-1.,1.],[12.,-.6,-1.])):
        feet.append(p[:2])
        path = solution(p,v)
        paths.append(path)
        if j < 2:
            p = path.sol(tau[j+1]-tau[j])[:3]
    ground = tau[-1]+float(paths[-1].t_events[0][0])
    t = np.arange(.02,ground+.14,.04)
    owner = np.searchsorted(tau,t,side="right")-1
    xyz = np.array([paths[j].sol(min(s,ground)-tau[j])[:3] for j,s in zip(owner,t)])
    uv = camera.project(xyz) + np.random.default_rng(7717).normal(0.,.3,(len(t),2))
    windows = [ContactWindow(s,s-.025,s+.025,"fixture visual candidate") for s in tau]
    cov = np.broadcast_to([[1.,.11],[.11,1.6]],(len(t),2,2))
    obs = RallyObservations(t,uv,windows,source="synthetic sensor", feet_xy_m=feet,covariance_px2=cov,
                            terminal=TerminalEvent("ground",ground,"DOP853 landing"),
                            audio=(AudioTime(1,tau[1]+.004,.015,.7,"synthetic microphone"),))
    return camera, obs, np.arange(len(t))%5!=3


class JointFlightChecks(unittest.TestCase):
    def test_conditional_net_gradient_and_isolation(self):
        cam, obs, mask = fixture()
        obs = replace(obs, audio=())
        for mode in ("fixed", "shared", "per_stroke"):
            args = cam, obs, mask, True, mode, DEFAULT_DRAG, False, True, None
            unconditioned = _RallyProblem(*args)
            confirmed = _RallyProblem(*args, confirmed_crossings=(1,))
            x = confirmed.x0.copy()
            x[:9] = [-2., .2, 1.05, 15., .3, 2., -15., .1, -1.]
            baseline = unconditioned.evaluate(x, False)[0]
            residual, jac, *_ = confirmed.evaluate(x, True)
            np.testing.assert_array_equal(residual[:-4], baseline)
            self.assertLess(residual[-1], -1.)
            for direction in np.random.default_rng(713).normal(size=(2, len(x))):
                h = 2e-6
                plus = confirmed.evaluate(x+h*direction, False)[0][-4:]
                minus = confirmed.evaluate(x-h*direction, False)[0][-4:]
                np.testing.assert_allclose(jac[-4:] @ direction, (plus-minus)/(2*h),
                                           rtol=2e-3, atol=2e-3)
            with self.assertRaises(ValueError):
                _RallyProblem(*args, confirmed_crossings=(len(obs.contacts)-1,))

    def test_joint_jacobian(self):
        cam, obs, mask = fixture()
        for mode in ("shared","per_stroke"):
            problem = _RallyProblem(cam,obs,mask,True,mode,DEFAULT_DRAG,True,True,None)
            x = problem.x0.copy()
            r,j,*_ = problem.evaluate(x,True)
            np.testing.assert_allclose(r,problem.evaluate(x,False)[0],atol=1e-10)
            # Full directional checks exercise every velocity, time, camera
            # whitening, transported contact, log-k and the implicit ground root.
            for direction in np.random.default_rng(7751).normal(size=(3,len(x))):
                h = 1e-6
                plus = problem.evaluate(x+h*direction,False)[0]
                minus = problem.evaluate(x-h*direction,False)[0]
                num = (plus-minus)/(2*h)
                d = j @ direction
                self.assertLess(np.linalg.norm(num-d)/np.linalg.norm(num), 2e-4)
                self.assertLess(np.max(abs(num-d)/(1+abs(num))), .01)

    def test_exact_shooting_blind_inputs_and_ground(self):
        cam, obs, mask = fixture()
        fit = fit_rally(cam,obs,mask)
        self.assertTrue(fit.success,fit.segment_status)
        self.assertTrue(np.isfinite(fit.contact_position_sd_m).all())
        self.assertTrue(np.isfinite(fit.contact_time_sd_s).all())
        for a,b in zip(range(2),range(1,3)):
            path = solution(fit.launches[a,:3], fit.launches[a,3:])
            np.testing.assert_allclose(path.sol(fit.contact_times_s[b]-fit.contact_times_s[a])[:3],
                                       fit.launches[b,:3],atol=3e-7)
        pred, status = fit.predict([fit.terminal_time_s,fit.terminal_time_s+.001],include_unreliable=True)
        self.assertLess(abs(pred[0,2]),1e-6)
        self.assertTrue(np.isnan(pred[1]).all() and status[1]=="after_ground")
        alt = obs.uv.copy()
        alt[~mask] += 300.
        again = fit_rally(cam,replace(obs,uv=alt),mask)
        np.testing.assert_array_equal(fit.launches,again.launches)
        self.assertTrue(all(a.earliest_s<=b<=a.latest_s for a,b in zip(obs.contacts,fit.contact_times_s)))

    def test_censoring_and_sparse_segment(self):
        cam, obs, mask = fixture()
        censor = TerminalEvent("out_of_view",obs.terminal.time_s-.16,"synthetic field of view exit")
        mask = mask & ~((obs.times_s>obs.contacts[1].earliest_s)&(obs.times_s<obs.contacts[2].latest_s))
        fit = fit_rally(cam,replace(obs,terminal=censor),mask)
        self.assertEqual(fit.segment_status[1],"insufficient_observations")
        query = [.66,censor.time_s+.1]
        xyz, status = fit.predict(query)
        self.assertTrue(np.isnan(xyz).all())
        self.assertEqual(list(status),["insufficient_observations","out_of_view"])
        xyz,_ = fit.predict(query,include_unreliable=True)
        self.assertTrue(np.isfinite(xyz[0]).all() and np.isnan(xyz[1]).all())

    def test_boundary_handoff_keeps_observed_pixels(self):
        cam, obs, mask = fixture()
        w = list(obs.contacts)
        t = obs.times_s[10]
        w[1] = ContactWindow(t,t-.03,t+.03,w[1].source)
        problem = _RallyProblem(cam,replace(obs,contacts=w),mask,True,"fixed",DEFAULT_DRAG,True,True,None)
        x = problem.x0.copy()
        delta = np.zeros_like(x)
        delta[problem.tv+1] = 1e-8
        lower = problem.evaluate(x-delta,False)[0]
        upper = problem.evaluate(x+delta,False)[0]
        self.assertTrue(problem.fit_mask[10])
        self.assertLess(np.max(np.abs(lower-upper)), 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

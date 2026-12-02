"""Nonlinear joint state/clock importance weights for the existing fixed-drag rally factors."""
from dataclasses import replace

import numpy as np
from scipy.special import gammaln,logsumexp,ndtri
from scipy.stats import chi2,qmc

from .depth2_rally import _bounded_clock,_foot_model,_posture
from .depth3_rally import _ClockLikelihood,_path
from .flight import DEFAULT_DRAG
from .inverse import LOWER,UPPER
from .posterior import flight_states,soft_l1_residual
from .rally import _RallyProblem


def setup(camera,obs,mask):
    corrected,feet=_foot_model(camera,obs)
    corrected=replace(corrected,covariance_px2=obs.covariance_px2+1.5**2*np.eye(2))
    p=_RallyProblem(camera,corrected,mask,True,"fixed",DEFAULT_DRAG,False,False,None,contact_evidence=feet)
    if len(p.vary)!=2 or p.n!=3 or not np.array_equal(p.vary,[1,2]):
        raise ValueError("This pilot is for a three-hit rally with two manual clock windows")
    return p,_ClockLikelihood(p)


def nonlinear(likelihood,x,corr):
    p=likelihood.problem
    if np.any(x<p.low) or np.any(x>p.high):
        return -np.inf,None,False
    keep=p.time_sd
    p.time_sd=np.full_like(keep,np.inf)
    try:
        r,_,pos,_=p.evaluate(x,False)
    finally:
        p.time_sd=keep
    n=likelihood.pixel_count
    depth_ok=np.all(r[n:n+len(p.t)]==0.)
    for indices,T,_ in likelihood.transform(x,corr):
        r[indices]=T@r[indices]
    r[:n]=soft_l1_residual(r[:n],2.)
    tau,v,k=p.unpack(x)
    posture=_posture(pos,v)
    energy=.5*(r@r+posture@posture)+likelihood.log_normalizer(x,corr)
    z=flight_states(np.r_[pos[-1],v[-1]],[p.t[-1]-tau[-1]],k[-1])[0,2]
    # With gravity and antiparallel drag the vertical motion has at most one
    # apex. Nonnegative adjoining contacts plus the terminal training endpoint
    # suffice to check the interval's minimum height.
    feasible=bool(depth_ok and np.all(pos>=LOWER[:3]-.005) and np.all(pos<=UPPER[:3]+.005) and z>=-.005)
    return float(-energy),pos,feasible


def cell(likelihood,opt,corr):
    p=likelihood.problem
    jac=likelihood.evaluate(opt.x,True,corr)
    ju=jac[:,:p.tv]*p.scale[:p.tv]
    jc=jac[:,p.tv:]*p.scale[p.tv:]
    U,s,Vt=np.linalg.svd(ju,full_matrices=False)
    if s[-1]<=1e-10*s[0]:
        raise ValueError("Conditional proposal is rank deficient")
    inv=(Vt.T/s)@U.T
    pivot=opt.x[:p.tv]-p.scale[:p.tv]*(inv@opt.fun)
    drift=-p.scale[:p.tv,None]*(inv@jc)/p.scale[None,p.tv:]
    root=p.scale[:p.tv,None]*(Vt.T/s)
    logdet=np.log(p.scale[:p.tv]).sum()-np.log(s).sum()
    return dict(pivot=pivot,drift=drift,root=root,logdet=logdet,
                residual=opt.fun-U@(U.T@opt.fun),clock_residual=(jc-U@(U.T@jc))/p.scale[None,p.tv:],
                clock=opt.x[p.tv:].copy(),log_pixel_norm=likelihood.log_normalizer(opt.x,corr))


class Proposal:
    def __init__(self,likelihood,joint,corr,cfg,coarse=None):
        p=likelihood.problem
        self.cfg=cfg
        self.dim=p.tv
        self.low=p.low[p.tv:].copy()
        self.high=p.high[p.tv:].copy()
        k=cfg["coarse_bins_per_clock"] if coarse is None else coarse
        inner=cfg["fine_bins_per_coarse_coordinate"] if k!=1 else 48
        self.fine=k*inner
        self.width=(self.high-self.low)/self.fine
        self.cells=[]
        self.cell_ids=[]
        self.coordinates=[]
        logmass=[]
        for ix in range(k):
            for iy in range(k):
                coord=np.array([ix,iy])
                center=self.low+(coord+.5)*(self.high-self.low)/k
                opt=joint if k==1 else likelihood.fit(joint.x[:p.tv],corr,180,clock=center)
                if not opt.success:
                    # The retained global component still has full support; it
                    # is used only as a proposal here, never as a target value.
                    opt=joint
                model=cell(likelihood,opt,corr)
                ident=len(self.cells)
                self.cells.append(model)
                sub=np.stack(np.meshgrid(np.arange(inner),np.arange(inner),indexing="ij"),axis=-1).reshape(-1,2)
                coords=coord*inner+sub
                centers=self.low+(coords+.5)*self.width
                rc=model["residual"]+(centers-model["clock"])@model["clock_residual"].T
                logmass.extend(-.5*np.sum(rc**2,axis=1)+model["logdet"]-model["log_pixel_norm"])
                self.cell_ids.extend([ident]*len(coords))
                self.coordinates.extend(coords)
        self.coordinates=np.asarray(self.coordinates)
        self.cell_ids=np.asarray(self.cell_ids)
        probs=np.exp(np.asarray(logmass)-logsumexp(logmass))
        u=cfg["uniform_clock_proposal_mass"]
        self.prob=(1-u)*probs+u/len(probs)
        self.cdf=np.cumsum(self.prob)
        self.cdf[-1]=1.

    def draw(self,power,seed):
        cfg=self.cfg
        d=self.dim
        u=qmc.Sobol(d+5,scramble=True,seed=seed).random_base2(power)
        u=np.clip(u,1e-14,1.-1e-14)
        bins=np.searchsorted(self.cdf,u[:,0])
        clocks=self.low+(self.coordinates[bins]+u[:,1:3])*self.width
        e=ndtri(u[:,5:])
        df=cfg["student_df"]
        width=cfg["student_scale"]
        frac=cfg["student_state_proposal_mass"]
        heavy=u[:,3]<frac
        e[heavy]*=(width*np.sqrt(df/chi2.ppf(u[heavy,4],df)))[:,None]
        sq=np.sum(e**2,axis=1)
        logn=np.log1p(-frac)-.5*(d*np.log(2*np.pi)+sq)
        logt=(np.log(frac)+gammaln((df+d)/2)-gammaln(df/2)-.5*d*np.log(df*np.pi)-d*np.log(width)
              -.5*(df+d)*np.log1p(sq/(df*width**2)))
        logq=np.log(self.prob[bins])-np.log(self.width).sum()+np.logaddexp(logn,logt)
        xx=np.empty((len(e),d+2))
        xx[:,d:]=clocks
        for i,b in enumerate(self.cells):
            take=self.cell_ids[bins]==i
            xx[take,:d]=b["pivot"]+(clocks[take]-b["clock"])@b["drift"].T+e[take]@b["root"].T
            logq[take]-=b["logdet"]
        return xx,logq


def normalize(logw):
    total=logsumexp(logw)
    if not np.isfinite(total):
        raise RuntimeError("No finite importance weights")
    weight=np.exp(logw-total)
    return weight,dict(ess=float(1/(weight@weight)),maximum_weight=float(weight.max()),
                       log_mass_minus_common_constant=float(total-np.log(len(weight))))


def sample(p,likelihood,cfg,time):
    clean=likelihood.fit(p.x0,False,180)
    noisy=likelihood.fit(clean.x,True,180)
    if not clean.success or not noisy.success:
        raise RuntimeError("A native noise branch failed")
    sets=[]
    laplace=[]
    branch_meta=[]
    for c,opt in enumerate((clean,noisy)):
        corr=bool(c)
        mean,mass=_bounded_clock(p,opt)
        laplace.append((mean,mass-likelihood.log_normalizer(opt.x,corr)))
        expected=likelihood.evaluate(opt.x,False,corr)
        value,_,_=nonlinear(likelihood,opt.x,corr)
        mismatch=abs(value+.5*expected@expected+likelihood.log_normalizer(opt.x,corr))
        if mismatch>1e-7:
            raise AssertionError("Importance likelihood changed native residuals")
        guide=Proposal(likelihood,opt,corr,cfg)
        # A separate, single-MAP proposal integrates the local Gaussian
        # reference. Scoring both integrals in physical coordinates makes the
        # two noise branches directly comparable for each representation.
        linear_guide=Proposal(likelihood,opt,corr,cfg,coarse=1)
        xx,logq=linear_guide.draw(cfg["linear_reference_power"],952133+c)
        rr=opt.fun+(xx-opt.x)@opt.jac.T
        approximate=-.5*np.sum(rr**2,axis=1)-likelihood.log_normalizer(opt.x,corr)-logq
        approximate[np.any((xx<p.low)|(xx>p.high),axis=1)]=-np.inf
        before=logsumexp(approximate)
        for i in np.flatnonzero(np.isfinite(approximate)):
            if not nonlinear(likelihood,xx[i],corr)[2]:
                approximate[i]=-np.inf
        linweight,linstats=normalize(approximate)
        linstats["rejected_physical_mass_fraction"]=1-np.exp(logsumexp(approximate)-before)
        branch_meta.append(dict(branch=c,local_density_parity=mismatch,laplace_replicate=linstats))
        sets.append(dict(branch=c,lap_x=xx,lap_weight=linweight,lap_mass=logsumexp(approximate),draws=[]))
        for rep,seed in enumerate(cfg["scrambles"]):
            x,prop=guide.draw(cfg["sobol_power_per_branch_per_scramble"],seed+19997*c)
            w=np.full(len(x),-np.inf)
            unconditioned=w.copy()
            contacts=np.full((len(x),p.n,3),np.nan)
            inside=feasible=0
            for i,xx in enumerate(x):
                val,pos,ok=nonlinear(likelihood,xx,corr)
                if pos is not None:
                    inside+=1
                    unconditioned[i]=val-prop[i]
                    if ok:
                        w[i]=unconditioned[i]
                        contacts[i]=pos
                        feasible+=1
            weight,stats=normalize(w)
            stats.update(rep=rep,inside_bounds=inside,physically_feasible=feasible,
                         rejected_physical_mass_fraction=1-np.exp(logsumexp(w)-logsumexp(unconditioned)))
            sets[-1]["draws"].append(dict(x=x,logw=w,contacts=contacts,stats=stats))
    lm=np.array([z for _,z in laplace])
    lp=np.exp(lm-logsumexp(lm))
    native=lp@np.array([m for m,_ in laplace])
    draws=[(c,rep,record) for c,group in enumerate(sets) for rep,record in enumerate(group["draws"])]
    x=np.concatenate([r["x"] for _,_,r in draws])
    logw=np.concatenate([r["logw"] for _,_,r in draws])
    contact=np.concatenate([r["contacts"] for _,_,r in draws])
    label=np.concatenate([np.full(len(r["x"]),c) for c,_,r in draws])
    replica=np.concatenate([np.full(len(r["x"]),rep) for _,rep,r in draws])
    w,stats=normalize(logw)
    mean=w@x
    replicate_mean=[]
    for rep in range(len(cfg["scrambles"])):
        take=replica==rep
        wr,_=normalize(logw[take])
        replicate_mean.append(wr@x[take])
    rep_shift=np.linalg.norm(_path(p,replicate_mean[0],time)-_path(p,replicate_mean[1],time))/np.sqrt(len(time))
    stats.update(scramble_path_rms_difference_m=rep_shift,coherent_probability=w[label==1].sum(),
        native_coherent_probability=lp[1],samples=len(w),branch_replicates=[dict(branch=c,**r["stats"]) for c,_,r in draws],
        branches=branch_meta)
    # Stratified equal-mass quantiles of the empirical weighted distributions
    # keep all three strokes and every native time for each propagated sample.
    def resample(xx,ww):
        cdf=np.cumsum(ww)
        cdf[-1]=1.
        u=(np.arange(cfg["path_draws"])+.5)/cfg["path_draws"]
        return np.array([_path(p,xx[i],time) for i in np.searchsorted(cdf,u)])
    paths=resample(x,w)
    lx=np.concatenate([g["lap_x"] for g in sets])
    linear_mass=np.array([g["lap_mass"] for g in sets])
    linear_prob=np.exp(linear_mass-logsumexp(linear_mass))
    lw=np.concatenate([linear_prob[g["branch"]]*g["lap_weight"] for g in sets])
    linear_paths=resample(lx,lw)
    return dict(mean=mean,native=native,paths=paths,linear_paths=linear_paths,
                samples_x=x,weights=w,sample_contacts=contact,branch=label,replica=replica,diagnostics=stats)

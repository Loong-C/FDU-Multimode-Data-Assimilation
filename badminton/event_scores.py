"""Order-preserving one-to-one matching for racket times on a common clock."""

import numpy as np


def match_times(reference, detected, tolerance_s=.10):
    """Maximize matches inside a closed tolerance, then minimize absolute time error."""
    ref, det = np.asarray(reference,float),np.asarray(detected,float)
    if (not np.isfinite(tolerance_s) or tolerance_s < 0 or any(
            a.ndim != 1 or not np.isfinite(a).all() or np.any(np.diff(a)<0) for a in (ref,det))):
        raise ValueError("Expected ordered finite clock readings and a nonnegative tolerance")
    n,m=len(ref),len(det)
    counts = np.zeros((n+1,m+1),int)
    costs = np.zeros((n+1,m+1))
    moves = np.zeros((n+1,m+1),np.int8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            options=[(counts[i-1,j],-costs[i-1,j],1),(counts[i,j-1],-costs[i,j-1],2)]
            delta=abs(ref[i-1]-det[j-1])
            if delta<=tolerance_s+1e-12:
                options.append((1+counts[i-1,j-1],-costs[i-1,j-1]-delta,3))
            count,negative_cost,action=max(options)
            counts[i,j],costs[i,j],moves[i,j]=count,-negative_cost,action
    pairs=[]
    i,j=n,m
    while i and j:
        move=moves[i,j]
        if move==3:
            pairs.append((i-1,j-1))
        i-=int(move!=2)
        j-=int(move!=1)
    return pairs[::-1]


def event_metrics(reference,detected,tolerance_s=.10):
    matches=match_times(reference,detected,tolerance_s)
    error=[float(detected[j]-reference[i]) for i,j in matches]
    n,m=len(reference),len(detected)
    return dict(reference_count=n,predicted_count=m,tp=len(matches),fp=m-len(matches),fn=n-len(matches),
                precision=len(matches)/m if m else None,recall=len(matches)/n if n else None,
                mae_ms=float(np.mean(np.abs(error))*1000) if error else None,
                bias_ms=float(np.mean(error)*1000) if error else None,matches=matches,signed_error_s=error)

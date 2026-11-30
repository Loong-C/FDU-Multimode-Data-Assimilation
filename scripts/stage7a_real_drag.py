"""Post-unblinding sensitivity. Hold event evidence, initialization and all scores fixed across drag models."""
from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits

from badminton.rally import fit_rally
from badminton.reconstruct import write_json
from scripts.stage7a_real import CONFIG, OUT, load_reference, read_json_preserving_bom, score


def evaluate(case):
    ref=load_reference(case)
    old=read_json_preserving_bom(OUT/(case+".json"))["variants"]["joint_terminal"]
    output={"shared":{k:old[k] for k in ("segments","drag","scores","nfev")}}
    with threadpool_limits(limits=1):
        for drag in ("fixed","per_stroke"):
            fit=fit_rally(ref.camera,ref.obs,~ref.hold_schedule,drag=drag,use_terminal=True)
            xyz,st=fit.predict(ref.obs.times_s)
            scores,_,_,_=score(ref,xyz,st,fit.contact_times_s,fit.launches,fit.k,fit.segment_status)
            output[drag]=dict(segments=fit.segment_status,drag=fit.k.tolist(),scores=scores,nfev=fit.nfev)
    return case,output


if __name__=="__main__":
    cases=read_json_preserving_bom(CONFIG/"real.json")["test_rallies"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        output=dict(pool.map(evaluate,cases))
    write_json(OUT/"terminal-drag-sensitivity.json",dict(
        design="Post-unblinding diagnostic. Same terminal event, training masks, optimizer and held-out endpoints across methods.",
        cases=output))

"""Paired refits with and without a noisy published stroke-category observation."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from badminton.depth2_broadcast_pose import BodyContact
from badminton.rally import fit_rally
from badminton.reconstruct_rally import from_bundle
from scripts.depth2_broadcast_features import CFG as BODY, OUT, read_json, source, write_json
from scripts.depth2_broadcast_recovery import ground_prefix
from scripts.depth2_broadcast_recovery_data import DEST as RECOVERY
from scripts.depth4_shot_labels import CFG, DEST, event_digest, published_events


class ActionEvidence:
    def __init__(self, base, events, cal):
        self.base = base
        self.ids = np.array([i for i, e in enumerate(events) if e["group"] in cal["groups"]], int)
        prior = cal["base"]
        q = np.array([cal["groups"][events[i]["group"]]["p"] for i in self.ids])
        q = (1 - CFG["contamination"]) * q + CFG["contamination"] * prior
        self.high = q / prior
        self.low = (1 - q) / (1 - prior)
        self.hi = np.maximum(self.high, self.low)

    def __call__(self, positions):
        ids, base_res, base_grad = self.base(positions)
        s = expit((positions[self.ids, 2] - CFG["net_threshold_m"]) / CFG["transition_m"])
        weight = self.low + (self.high - self.low) * s
        res = np.sqrt(2 * np.maximum(0.0, np.log(self.hi / weight)))
        grad = np.zeros((len(s), 3))
        grad[:, 2] = np.divide(
            -(self.high - self.low) * s * (1 - s) / CFG["transition_m"],
            weight * res,
            out=np.zeros_like(s),
            where=res > 1e-9,
        )
        return np.r_[ids, self.ids], np.r_[base_res, res], np.vstack([base_grad, grad])


def observations(tag):
    if not tag.startswith("fuzhou"):
        return read_json(RECOVERY / "inputs" / (tag + ".json"))
    auto = source(tag)[0]
    feat = read_json(OUT / "features" / (tag + ".json"))
    return dict(
        auto,
        terminal=feat["terminal"],
        variants=dict(original=dict(rows=feat["rows"], contacts=feat["contacts"])),
    )


def challenge(t, uv, hit, terminal, tag, pattern, amplitude):
    xy = np.array(uv, float)
    if pattern == "nominal":
        return xy, 0, None
    use = np.isfinite(xy).all(1)
    times = np.array([w["time_s"] for w in hit] + [terminal["time_s"]])
    use &= (t >= times[0]) & (t <= times[-1])
    j = None
    if pattern == "short_horizontal":
        eligible = np.arange(1 if tag.startswith("fuzhou") else 0, len(times) - 1)
        j = int(eligible[np.argmin(np.diff(times)[eligible])])
        use &= (t >= times[j]) & (t < times[j + 1])
    xy[use, 0 if pattern == "short_horizontal" else 1] += amplitude
    return xy, int(use.sum()), j


def run(job):
    tag, mode = job
    data = observations(tag)
    e = data["variants"]["original"]
    t = np.asarray(data["times_s"])
    before = (
        np.asarray(data["fit_mask"], bool)
        & np.asarray(data["view_mask"], bool)
        & (np.arange(len(t)) % 4 != 2)
    )
    raw = np.array(data["uv"], float)
    raw[~before] = np.nan
    events = published_events(tag, data)
    prior = read_json(DEST / "training.json")["prior"]
    bundle = dict(
        times_s=t,
        camera=data["camera"],
        contacts=e["contacts"],
        terminal=data["terminal"],
        feet_xy_m=[r["foot_xy"] or [None, None] for r in e["rows"]],
        fit_mask=before,
        source="Automatic ball and body with supplied event windows; optional published action class.",
    )
    arrays = {}
    rows = {}
    cases = [("nominal", 0)] + [(p, a) for p in CFG["challenges"] for a in CFG["amplitudes_px"]]
    for pattern, amp in cases:
        label = f"{pattern}_{amp}"
        xy, nmove, stroke = challenge(t, raw, e["contacts"], data["terminal"], tag, pattern, amp)
        cam, obs, use = from_bundle(dict(bundle, uv=xy))
        if obs.terminal.kind == "ground":
            use &= t <= obs.terminal.time_s - 2 * obs.terminal.sigma_s + 1e-8
        body = BodyContact(cam, e["rows"], "forearm_tip", BODY)
        evidence = ActionEvidence(body, events, prior) if mode == "action" else body
        with threadpool_limits(limits=1):

            def one(budget, warm=None):
                fit = fit_rally(
                    cam,
                    obs,
                    use,
                    max_nfev=budget,
                    fixed_k=0.217,
                    contact_evidence=evidence,
                    warm_start=warm,
                )
                ground_prefix(fit, cam, obs, use)
                return fit

            fit = one(180)
            attempts = [fit.optimizer_message]
            if "optimizer_failed" in fit.segment_status:
                next_fit = one(540, fit)
                attempts.append(next_fit.optimizer_message)
                fit = max((fit, next_fit), key=lambda f: (f.segment_status.count("ok"), -f.cost))
            xyz, status = fit.predict(t)
        arrays[label] = xyz
        arrays[label + "_contacts"] = fit.launches[:, :3]
        arrays[label + "_times"] = fit.contact_times_s
        rows[label] = dict(
            status=fit.segment_status,
            training_frame_ids=np.flatnonzero(fit.fit_mask).tolist(),
            cost=float(fit.cost),
            attempts=attempts,
            shifted_input_frames=nmove,
            stroke_0based=stroke,
        )
    out = DEST / "fits"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{tag}-{mode}.npz", **arrays)
    write_json(
        out / f"{tag}-{mode}.json",
        dict(
            tag=tag,
            method=mode,
            source_action_sequence_sha256=event_digest(events),
            mapped_count=sum(e["group"] is not None for e in events),
            results=rows,
        ),
    )
    print(tag, mode, [(k, r["status"].count("ok")) for k, r in rows.items()], flush=True)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--workers", type=int, default=3)
    args = cmd.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, [(t, m) for t in reversed(CFG["rallies"]) for m in ("body", "action")]))

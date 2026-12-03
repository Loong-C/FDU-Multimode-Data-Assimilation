"""Warm-start contact detection with explicitly promoted raw training clips.

Only the two BFMD validation matches select checkpoints and decoder policies.
Raw references supervise hit/timing targets. The frozen warm-start model supplies
soft auxiliary targets where the raw references lack exhaustive serve/live/bounce
annotations. Cut edits, non-main views and left-censored openings have no loss.
An opt-in extension adds six already-opened development clips with sparse,
reviewed supervision and independent camera segments on their original clocks.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from badminton import hit_kinematics as kin, hit_multimodal as visual, hit_rally_model as rhm
from badminton.video_rally import read_shuttle
from scripts import train_hit_rally as training
from scripts.probe_hit_multimodal import ROOT, clips, reference, score, read
from scripts.stage7_fetch_tracknet import digest
from scripts.train_hit_detector import SEED, STRESS_SEED, perturb_track
from scripts.hit_training_data import iter_matches


# Development-frame review identified disputed supervision. The published
# reference lists remain unchanged for scoring. These windows only mask loss.
DISPUTED_REFERENCE_WINDOWS = {
    "match1_1_01_00": [(563, 575)],
    "3_18_17": [(445, 460)],
}
CAMERA_TARGET_POLICIES = ("source-context-v1", "visible-events-v2")


def camera_sequence_targets(clock, hits_s, bounces_s, policy="source-context-v1"):
    """Construct targets on the actual encoded clock, retaining source identities.

    V1 retains the complete source targets for reproducibility. V2 uses the
    closed interval of timestamps actually supplied to the network, including
    the actual last sample after 25 fps augmentation. It does not extrapolate a
    further frame interval. A 1 ns tolerance handles floating-point boundaries.
    """
    if policy not in CAMERA_TARGET_POLICIES:
        raise ValueError(f"Unknown camera target policy: {policy}")
    original = training.build_sequence_targets(clock, hits_s, bounces_s)
    if policy == "source-context-v1":
        return original
    clock = np.asarray(clock, dtype=float)
    hits = np.asarray(hits_s, dtype=float)
    bounces = np.asarray(bounces_s, dtype=float)
    hit_in = (hits >= clock[0] - 1e-9) & (hits <= clock[-1] + 1e-9)
    bounce_in = (bounces >= clock[0] - 1e-9) & (bounces <= clock[-1] + 1e-9)
    targets = training.build_sequence_targets(clock, hits[hit_in], bounces[bounce_in])
    # A later retained contact is never promoted to serve. Live describes the
    # original rally, even if this short camera view contains no contact at all.
    targets[:, 1] = original[:, 1] if len(hits) and hit_in[0] else 0
    targets[:, 3] = original[:, 3]
    return targets


def raw_loss_mask(group, tag, times, main_view, hit_frames):
    valid = np.asarray(main_view, dtype=bool).copy()
    intervals = []
    if group == "match1":
        spec = read(ROOT / "configs/stage75/real-reference.json")[tag]
        left_censored = not spec["source_complete"]
        intervals = spec.get("omitted_video_transitions", [])
    elif group == "stage7b" and tag != "bangkok_1_05_02":
        spec = read(ROOT / "configs/stage7/real_events.json")[tag]
        left_censored = spec.get("opening") == "left_censored_service"
    else:
        left_censored = False
    if left_censored:
        valid[times < times[hit_frames[0]] - .12] = False
    for start, stop in intervals:
        valid[(times >= times[start] - .12) & (times <= times[stop] + .12)] = False
    disputed = DISPUTED_REFERENCE_WINDOWS.get(tag, [])
    for start, stop in disputed:
        valid[start:stop] = False
    # Keep the complete context as input while withholding ambiguous supervision.
    cut_frames = np.flatnonzero(~np.asarray(main_view, dtype=bool))
    for frame in cut_frames:
        valid[np.abs(times - times[frame]) <= .12] = False
    return valid, dict(left_censored=left_censored, omitted_transitions=intervals,
                       disputed_reference_windows=disputed,
                       excluded_loss_frames=np.flatnonzero(~valid).tolist())


def load_raw_training():
    records, provenance = [], []
    for group, tag, video, cache, expected_sha in clips():
        if digest(video) != expected_sha:
            raise ValueError(f"Unexpected source movie for {tag}")
        try:
            meta = read(cache / "shuttle.json")
        except (FileNotFoundError, PermissionError):
            cache = ROOT / f"data/work/hit_v2_probe/{tag}/shuttle"
            meta = read(cache / "shuttle.json")
        if meta["cache_key"]["video_sha256"] != expected_sha:
            raise ValueError(f"Unexpected detector cache for {tag}")
        for name in ("shuttle.csv", "shuttle-heatmaps.npz"):
            if digest(cache / name) != meta["output_sha256"][name]:
                raise ValueError(f"Changed cached detector output for {tag}: {name}")
        cue_cache = cache if group == "fuzhou" else ROOT / f"data/work/hit_v2_probe/{tag}"
        cues = visual.extract_player_and_swing_cues(video, cache_dir=cue_cache)
        times, xy, _ = read_shuttle(cache / "shuttle.csv")
        size = cues["image_size"]
        enhanced, _, _ = visual.enhance_shuttle_from_heatmaps(
            times, xy, cache / "shuttle-heatmaps.npz", size, main_view=cues["main_view"])
        frames, fps = reference(group, tag)
        loss_mask, excluded = raw_loss_mask(group, tag, times, cues["main_view"], frames)
        for variant, points in (("track", xy), ("enhanced", enhanced)):
            records.append(dict(id=f"{tag}/{variant}", match=tag, split="train", fps=fps,
                                image_size=size, times_s=times, xy_px=points,
                                visual_frames=np.asarray(frames, dtype=int), loss_mask=loss_mask,
                                hits_s=times[frames], bounces_s=np.array([], dtype=float)))
        provenance.append(dict(id=tag, group=group, use="training", source_sha256=expected_sha,
                               cache_sha256=meta["output_sha256"], contacts=len(frames),
                               reference_note="bangkok_1_02_00 uses model-assisted reviewed contact_frames"
                               if tag == "bangkok_1_02_00" else "existing project development reference",
                               **excluded))
    return records, provenance


def encode_record(record, teacher, *, raw=False):
    times = record["times_s"]
    hits = record["hits_s"]
    camera_policy = record.get("camera_target_policy", "source-context-v1")
    if raw and camera_policy != "source-context-v1":
        raise ValueError("Visible-events camera targets are only defined for BFMD camera views")
    conversion = None
    if raw:
        predictions = rhm.score_track(times, record["xy_px"], record["image_size"], teacher)
        clean_seen = predictions["clean_seen"]
        frames = record["visual_frames"]
        departure = np.minimum(frames + 1, len(times) - 1)
        # Prefer an exact inverse of align_visual_contacts. A visible next frame
        # shifts back onto contact. An unseen contact frame remains in its gap.
        target = np.where(clean_seen[departure] | clean_seen[frames], departure, frames)
        aligned = np.where(clean_seen[target], np.maximum(0, target - 1), target)
        hits = times[target]
        conversion = dict(id=record["id"], shifted_contacts=int((target != frames).sum()),
                          gap_contacts=int((target == frames).sum()),
                          noninvertible_visual_frames=frames[aligned != frames].tolist())
    examples = []
    for indices, clock, features, _ in rhm.macro_runs(
        times, record["xy_px"], record["image_size"],
        pre_serve_window_s=float(teacher.get("pre_serve_window_s", kin.PRE_SERVE_WINDOW_S))
    ):
        targets = camera_sequence_targets(clock, hits, record["bounces_s"], camera_policy)
        valid = np.ones(len(indices), dtype=np.float32)
        if raw:
            targets[:, 1:4] = np.column_stack([predictions[key][indices]
                                               for key in ("p_serve", "p_bounce", "p_live")])
            valid = record["loss_mask"][indices].astype(np.float32)
        x = torch.from_numpy(rhm.encode_inputs(clock, features, teacher))
        y = torch.from_numpy(np.column_stack((targets, valid)).astype(np.float32))
        examples.append((x, y))
    return examples, conversion


def training_serve_visibility():
    delays = []
    after_second = 0
    for match in iter_matches("train"):
        clock = np.arange(len(match["xy_px"]), dtype=float) / match["fps"]
        _, _, clean = kin.kinematic_features(clock, match["xy_px"], match["image_size"])
        visible = np.flatnonzero(np.isfinite(clean).all(axis=1))
        for rally in match["rallies"]:
            hits = rally["source_hit_frames"]
            if not len(hits):
                continue
            first_visible = int(visible[np.searchsorted(visible, hits[0])])
            delays.append((first_visible - hits[0]) / match["fps"])
            after_second += int(len(hits) > 1 and first_visible > hits[1])
    delays = np.asarray(delays)
    long_count = int(np.count_nonzero(delays > .30 + 1e-9))
    return dict(serves=len(delays), over_0_3=long_count,
                over_0_6=int(np.count_nonzero(delays > .60 + 1e-9)),
                first_visible_after_second_hit=after_second,
                quantiles_s={str(q): float(np.quantile(delays, q)) for q in (0., .5, .75, .9, .95, .99, 1.)},
                long_probability_within_delayed_augmentation=min(1.0, long_count / (len(delays) * .38)))


def random_camera_views(record, rng, count, *, target_policy="source-context-v1"):
    """Simulate shot cuts independently of contact labels, retaining their source clock.

    Keep the original hits and bounces even when they fall outside the crop. This
    preserves the original serve identity and live target instead of relabeling
    the first retained contact as a new serve or the last as the rally ending.
    """
    if count < 0:
        raise ValueError("Camera crop count must be nonnegative")
    if target_policy not in CAMERA_TARGET_POLICIES:
        raise ValueError(f"Unknown camera target policy: {target_policy}")
    times = np.asarray(record["times_s"])
    n = len(times)
    minimum = max(3, int(np.ceil(.6 / np.median(np.diff(times))))) if n > 1 else n
    if n <= minimum:
        return []
    views = []
    for index in range(count):
        length = int(rng.integers(minimum, n))
        kind = int(rng.integers(3))
        start = 0 if kind == 0 else n-length if kind == 1 else int(rng.integers(n-length+1))
        stop = start + length
        view = dict(record, id=record["id"] + f"/camera-{index}",
                    times_s=times[start:stop].copy(), xy_px=record["xy_px"][start:stop].copy())
        if target_policy != "source-context-v1":
            view["camera_target_policy"] = target_policy
        views.append(view)
    return views


def build_dataset(bfmd, raw, teacher, raw_repeats, *, max_serve_delay_s=.26,
                  long_serve_delay_probability=0., camera_views=0,
                  camera_target_policy="source-context-v1", boundary_negative_views=0,
                  boundary_audit=None, boundary_positive_views=0, boundary_positive_audit=None):
    if boundary_negative_views not in (0, 1):
        raise ValueError("Boundary negative views must be 0 or 1 per native BFMD rally")
    if boundary_positive_views not in (0, 1):
        raise ValueError("Boundary positive views must be 0 or 1 per native BFMD rally")
    dataset, conversions = [], []
    stress = np.random.default_rng(SEED)
    raw_rng1 = np.random.default_rng(SEED + 101)
    raw_rng2 = np.random.default_rng(SEED + 202)
    camera_rng = np.random.default_rng(SEED + 303)
    boundary_examples, boundary_records = [], []
    positive_examples, positive_records = [], []
    if boundary_negative_views:
        from scripts.hit_boundary_training import make_boundary_negative_view

        boundary_rng = np.random.default_rng(SEED + 404)
    if boundary_positive_views:
        from scripts.hit_boundary_training import make_boundary_positive_view

        positive_rng = np.random.default_rng(SEED + 505)
    camera_sequences = 0
    for record in bfmd:
        variants = [record, dict(record, xy_px=perturb_track(record, stress)),
                    training.augment_raw_domain(record, raw_rng1, max_serve_delay_s=max_serve_delay_s,
                                                long_serve_delay_probability=long_serve_delay_probability),
                    training.augment_raw_domain(record, raw_rng2, max_serve_delay_s=max_serve_delay_s,
                                                long_serve_delay_probability=long_serve_delay_probability)]
        for variant in variants:
            examples, _ = encode_record(variant, teacher)
            dataset.extend(examples)
            for view in random_camera_views(variant, camera_rng, camera_views, target_policy=camera_target_policy):
                examples, _ = encode_record(view, teacher)
                dataset.extend(examples)
                camera_sequences += len(examples)
        if boundary_negative_views:
            # Only the native padded record is sampled, once. Keep the existing
            # augmentation RNGs and the complete original dataset prefix intact.
            view, audit = make_boundary_negative_view(
                record, boundary_rng,
                pre_serve_window_s=float(teacher.get("pre_serve_window_s", kin.PRE_SERVE_WINDOW_S)))
            extra, _ = encode_record(view, teacher) if view is not None else ([], None)
            audit["encoded_sequences"] = len(extra)
            boundary_examples.extend(extra)
            boundary_records.append(audit)
        if boundary_positive_views:
            view, audit = make_boundary_positive_view(
                record, positive_rng,
                pre_serve_window_s=float(teacher.get("pre_serve_window_s", kin.PRE_SERVE_WINDOW_S)))
            extra, _ = encode_record(view, teacher) if view is not None else ([], None)
            audit["encoded_sequences"] = len(extra)
            positive_examples.extend(extra)
            positive_records.append(audit)
    raw_examples = []
    for record in raw:
        for variant in (record, dict(record, id=record["id"] + "/perturbed",
                                     xy_px=perturb_track(record, stress))):
            examples, conversion = encode_record(variant, teacher, raw=True)
            raw_examples.extend(examples)
            conversions.append(conversion)
    counts = dict(bfmd_sequences=len(dataset), camera_cut_sequences=camera_sequences,
                  raw_sequences=len(raw_examples), raw_repeats=raw_repeats)
    dataset.extend(raw_examples * raw_repeats)
    if boundary_negative_views:
        dataset.extend(boundary_examples)
        counts.update(boundary_negative_sequences=len(boundary_examples),
                      boundary_negative_source_records=len(boundary_records),
                      boundary_negative_candidates=sum(row["attempts"] for row in boundary_records),
                      boundary_negative_accepted=sum(row["accepted"] for row in boundary_records),
                      boundary_negative_rejected=sum(row["attempts"] and not row["accepted"]
                                                     for row in boundary_records),
                      boundary_negative_no_candidate=sum(not row["attempts"] for row in boundary_records))
        if boundary_audit is not None:
            boundary_audit.extend(boundary_records)
    if boundary_positive_views:
        # Keep the entire original + negative dataset prefix and all its RNGs.
        dataset.extend(positive_examples)
        counts.update(boundary_positive_sequences=len(positive_examples),
                      boundary_positive_source_records=len(positive_records),
                      boundary_positive_candidates=sum(row["attempts"] for row in positive_records),
                      boundary_positive_accepted=sum(row["accepted"] for row in positive_records),
                      boundary_positive_rejected=sum(row["attempts"] and not row["accepted"]
                                                     for row in positive_records),
                      boundary_positive_no_candidate=sum(not row["attempts"] for row in positive_records))
        if boundary_positive_audit is not None:
            boundary_positive_audit.extend(positive_records)
    return dataset, counts, conversions


def adaptation_epoch(net, dataset, rng, optimizer, scheduler, device):
    net.train()
    order = rng.permutation(len(dataset)).tolist()
    batches = []
    for start in range(0, len(order), 256):
        pool = sorted(order[start:start + 256], key=lambda index: len(dataset[index][0]))
        batches.extend(pool[offset:offset + 32] for offset in range(0, len(pool), 32))
    rng.shuffle(batches)
    losses = []
    for batch in batches:
        inputs, targets = zip(*(dataset[index] for index in batch))
        lengths = torch.tensor([len(x) for x in inputs], dtype=torch.long)
        x = pad_sequence(inputs, batch_first=True).to(device)
        y = pad_sequence(targets, batch_first=True).to(device)
        mask = (torch.arange(x.shape[1], device=device)[None, :] < lengths.to(device)[:, None]).float()
        mask *= y[:, :, 6]
        loss = training.compute_loss(net(x, lengths), y[:, :, :6], mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 4.)
        optimizer.step()
        losses.append(float(loss.detach()))
    scheduler.step()
    return float(np.mean(losses))


def raw_metrics(records, model):
    rows = {}
    for record in records:
        events = rhm.detect(record["times_s"], record["xy_px"], record["image_size"],
                            model=model, timing="visual")
        rows[record["id"]] = score(record["visual_frames"].tolist(), record["fps"], events)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/work/hit_v3_context/rally_hit_context.npz"))
    parser.add_argument("--output", type=Path, default=Path("data/work/hit_raw_adaptation/rally_hit_raw.npz"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--raw-repeats", type=int, default=4)
    parser.add_argument("--max-serve-delay", type=float, default=.26,
                        help="Training-only long-delay maximum; validation retains the 0.26 s protocol")
    parser.add_argument("--camera-views", type=int, default=0,
                        help="Additional label-independent partial camera views per BFMD train variant")
    parser.add_argument("--camera-target-policy", choices=CAMERA_TARGET_POLICIES, default="source-context-v1",
                        help="Camera views only: retain full source targets (v1) or encoded-window events (v2)")
    parser.add_argument("--boundary-negative-views", type=int, choices=(0, 1), default=0,
                        help="Training only: append at most one label-safe visible-flight crop per native BFMD rally")
    parser.add_argument("--boundary-positive-views", type=int, choices=(0, 1), default=0,
                        help="Training only: append at most one crop with a complete early-contact envelope per native BFMD rally")
    parser.add_argument("--include-exposed-v2", action="store_true",
                        help="Explicitly promote the six opened native-v2 development clips into training")
    parser.add_argument("--fuzhou-review", action="store_true",
                        help="Use frozen pixel-reviewed Fuzhou points and exclude interval-only supervision")
    parser.add_argument("--norm-scope", choices=rhm.NORM_VERSIONS,
                        help="Student normalization scope (defaults to the parent model's scope)")
    parser.add_argument("--gru-training-backend", choices=rhm.GRU_TRAINING_BACKENDS, default="auto",
                        help="Auto avoids the observed Windows CUDA cuDNN training/dropout exit failure; cudnn reproduces the legacy path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    teacher = rhm.load_model(args.model, device=args.device)
    student_scope = args.norm_scope or teacher["norm_scope"]
    student_meta = dict(norm_scope=student_scope, version=rhm.NORM_VERSIONS[student_scope])
    visibility = training_serve_visibility()
    long_probability = visibility["long_probability_within_delayed_augmentation"] if args.max_serve_delay > .26 else 0.
    print("Training serve visibility", json.dumps(visibility), flush=True)
    raw_records, provenance = load_raw_training()
    # Keep the original full-clip diagnostic labels, including when training
    # supervision is replaced by the opt-in, post-hoc pixel review below.
    diagnostic_records = raw_records
    reviewed_provenance = None
    if args.fuzhou_review:
        from scripts.hit_reviewed_training import apply_fuzhou_review

        raw_records, provenance, reviewed_provenance = apply_fuzhou_review(raw_records, provenance)
    promoted_provenance = None
    if args.include_exposed_v2:
        from scripts.hit_exposed_training import load_exposed_raw_training

        promoted, promoted_provenance = load_exposed_raw_training()
        raw_records = raw_records + promoted
    pre_serve_window = float(teacher.get("pre_serve_window_s", kin.PRE_SERVE_WINDOW_S))
    bfmd = [training.pad_missing_context(r, before_s=pre_serve_window + .25)
            for r in training.iter_rich_rallies("train")]
    validation = [training.pad_missing_context(r, before_s=pre_serve_window + .25)
                  for r in training.iter_rich_rallies("validation")]
    stress_rng = np.random.default_rng(STRESS_SEED)
    raw_rng = np.random.default_rng(STRESS_SEED + 77)
    groups = [validation, [dict(r, xy_px=perturb_track(r, stress_rng)) for r in validation],
              [training.augment_raw_domain(r, raw_rng) for r in validation]]
    # The historical nine-clip diagnostic uses frame/fps references. Promoted
    # camera segments retain absolute source times and sparse labels; score their
    # full clips separately with evaluate_hit_native after training instead.
    baseline_raw = raw_metrics(diagnostic_records, teacher)
    boundary_audit = [] if args.boundary_negative_views else None
    positive_audit = [] if args.boundary_positive_views else None
    dataset, counts, conversions = build_dataset(
        bfmd, raw_records, teacher, args.raw_repeats, max_serve_delay_s=args.max_serve_delay,
        long_serve_delay_probability=long_probability, camera_views=args.camera_views,
        camera_target_policy=args.camera_target_policy,
        boundary_negative_views=args.boundary_negative_views, boundary_audit=boundary_audit,
        boundary_positive_views=args.boundary_positive_views, boundary_positive_audit=positive_audit)
    boundary_provenance = None
    if args.boundary_negative_views:
        from scripts.hit_boundary_training import POLICY as boundary_policy

        helper_path = ROOT / "scripts/hit_boundary_training.py"
        boundary_provenance = dict(policy=boundary_policy, seed=SEED+404,
            helper_sha256=digest(helper_path),
            scope="Only native padded BFMD train rallies; manual labels select training crops and targets, never inference features.",
            ordering="Accepted sequences appended after the complete original BFMD/camera/raw-repeats dataset; original RNGs/order unchanged.",
            target_policy="visible-events-v2; original source hits/bounces and serve/live identity retained; ordinary BFMD encoding, no raw teacher targets.",
            records=boundary_audit)
    positive_provenance = None
    if args.boundary_positive_views:
        from scripts.hit_boundary_training import POSITIVE_POLICY

        positive_provenance = dict(policy=POSITIVE_POLICY, seed=SEED+505,
            helper_sha256=digest(ROOT / "scripts/hit_boundary_training.py"),
            scope="Only native padded BFMD train rallies; labels select training crops, never inference features.",
            ordering="Appended after the complete original BFMD/camera/raw-repeats and optional negative sequences; old RNGs/order unchanged.",
            target_policy="visible-events-v2; non-serve departure 2 or 3 frames after start; complete [departure-40ms,departure] envelope inside first120ms; original serve/live identity retained.",
            records=positive_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Dataset", json.dumps(counts), flush=True)
    members, histories = [], []
    for index, source in enumerate(teacher["networks"]):
        seed = SEED + index * 10000
        torch.manual_seed(seed)
        net = copy.deepcopy(source)
        net.set_norm_scope(student_scope)
        net.set_gru_training_backend(args.gru_training_backend)
        gru_backend = net.gru_backend_info(args.device, training=True)
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.learning_rate, weight_decay=.015)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.learning_rate * .1)
        wrapped = dict(teacher, networks=[net], **student_meta)
        baseline = training.evaluate_policy_grid(training.score_validation_groups(groups, wrapped))
        history = {"0": baseline}
        best = (baseline["objective"], 0, copy.deepcopy(net.state_dict()))
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            loss = adaptation_epoch(net, dataset, rng, optimizer, scheduler, args.device)
            print(f"Member {index} epoch {epoch} loss {loss:.5f} ({time.perf_counter()-started:.1f}s)", flush=True)
            if epoch % 2 == 0 or epoch == args.epochs:
                net.eval()
                policy = training.evaluate_policy_grid(training.score_validation_groups(groups, wrapped))
                history[str(epoch)] = policy
                print("Validation", index, epoch, json.dumps(policy), flush=True)
                if policy["objective"] > best[0]:
                    best = (policy["objective"], epoch, copy.deepcopy(net.state_dict()))
        net.load_state_dict(best[2])
        net.eval()
        members.append(net)
        histories.append(dict(seed=seed, selected_epoch=best[1], checkpoints=history,
                              gru_training_backend=gru_backend))
        args.output.with_suffix(".training.json").write_text(
            json.dumps(dict(parent_model_sha256=digest(args.model), parent_norm_scope=teacher["norm_scope"],
                            parent_model_version=teacher["version"], norm_scope=student_scope,
                            model_version=student_meta["version"], training_camera_views=args.camera_views,
                            training_camera_target_policy=args.camera_target_policy,
                            training_boundary_negative_views=args.boundary_negative_views,
                            training_boundary_positive_views=args.boundary_positive_views,
                            training_gru_backend=args.gru_training_backend,
                            training_fuzhou_review=(reviewed_provenance["policy"] if reviewed_provenance else None),
                            members=histories), indent=2) + "\n",
            encoding="utf-8")
    model = dict(teacher, networks=members, **student_meta)
    scored = training.score_validation_groups(groups, model)
    policy = training.evaluate_policy_grid(scored)
    model.update(policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rhm.save_model(args.output, members, model, policy)
    report = dict(parent_model_sha256=digest(args.model), model_sha256=digest(args.output),
                  parent_norm_scope=teacher["norm_scope"], parent_model_version=teacher["version"],
                  norm_scope=student_scope, model_version=student_meta["version"],
                  pre_serve_window_s=pre_serve_window,
                  training_serve_visibility=visibility,
                  training_augmentation_max_serve_delay_s=args.max_serve_delay,
                  training_long_delay_probability=long_probability,
                  validation_augmentation_max_serve_delay_s=.26,
                  training_camera_views=args.camera_views,
                  training_camera_target_policy=args.camera_target_policy,
                  training_boundary_negative_views=args.boundary_negative_views,
                  boundary_negative_training=boundary_provenance,
                  training_boundary_positive_views=args.boundary_positive_views,
                  boundary_positive_training=positive_provenance,
                  camera_cut_targets=("Original source-clock targets, including original serve/live boundaries; "
                                      "crop endpoints sampled without consulting labels. Validation groups unchanged."
                                      if args.camera_target_policy == "source-context-v1" else
                                      "Only BFMD camera views use hits/bounces/offsets inside each encoded clock's "
                                      "closed first-to-last-sample interval (1 ns numerical tolerance). Original "
                                      "serve identity is preserved and zero when outside; live retains the original "
                                      "whole-rally range. Crop geometry, uncropped/raw targets and validation groups unchanged."),
                  epochs=args.epochs, learning_rate=args.learning_rate, dataset=counts,
                  training_gru_backend=args.gru_training_backend,
                  raw_training_sources=provenance, raw_timing_conversion=conversions,
                  opened_raw_training_sources=promoted_provenance,
                  reviewed_raw_training_sources=reviewed_provenance,
                  timing_assumption="Visible departure targets shift one source frame after visual contact; "
                                    "hidden-contact targets stay in their gap. Noninvertible boundary cases are recorded.",
                  raw_auxiliary_targets="Frozen parent model soft serve, bounce and live probabilities",
                  validation_selection="Only BFMD validation native/stress/raw-augmentation groups",
                  members=histories, selected_policy=policy,
                  validation_native=training.detailed_dev_metrics(scored[0], policy),
                  validation_stress=training.detailed_dev_metrics(scored[1], policy),
                  validation_raw_domain=training.detailed_dev_metrics(scored[2], policy),
                  raw_metric_scope="Historical nine full clips only; promoted sparse camera segments are not scored here",
                  raw_training_baseline=baseline_raw, raw_training_after=raw_metrics(diagnostic_records, model))
    args.output.with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", args.output, report["model_sha256"], flush=True)
    print("Selected policy", json.dumps(policy), flush=True)


if __name__ == "__main__":
    main()

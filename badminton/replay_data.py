"""Stage 9A broadcast catalogue; reads original results, never modifies inference outputs."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .replay_broadcast_tracks import check_clock, make_variant


ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT/"results/stage75/real"
ASSISTED = ROOT/"results/stage7a/real"
MATCHES = {
    "bangkok": "曼谷 · TrackNetV2",
    "fuzhou": "福州 · TrackNetV2",
    "match1": "职业比赛 1 · TrackNetV2",
    "kapal": "印尼公开赛 · BFMD",
    "victor": "中国公开赛 · BFMD",
    "yonex": "全英公开赛 · BFMD",
}
# Released MP4 digest from fetch_monotrack/fetch_tracknetv3, followed by
# the matching Stage 7B player cache digest recorded for this replay release.
ARCHIVE_HASHES = {
    "bangkok_1_02_00": ("764947ee4424f82ea982fba454a15cca190e96d38fa7b78d9763d34b5775fb3c",
                         "29357e26713b53e12612bbbf90c89cd57d780bae4ad9dc9ead9679cfd70572cf"),
    "fuzhou_3_02_00": ("439a0af8cb29ea50e249cdc9935850f1e25010f2893d6725055baaabd16cf658",
                        "a81685985283e80fb3b85e38c8667b45620449c5fa7fd2b04263e7621265233c"),
    "fuzhou_3_07_05": ("949ff5be9c3605e0cd6b5b455acd68935d0b50f9d734a0b5daa0ec80051d461b",
                        "a3a1abb7476009ec6fa773291bf2dc5ef3de761d3537f5869cd61b3899b68380"),
}
ISSUES = {
    "camera_rejected": "相机标定失败", "untrusted_flight_segments": "存在被拒绝的飞行区间",
    "impact_unconfirmed": "终止碰撞未经确认", "possibly_left_censored": "首拍可能已被截断",
    "incomplete_frame_support": "部分活动帧没有三维输出", "competing_structures": "多种击球结构代价相近",
    "unexplained_motion_before_first_contact": "首次候选触拍前存在未解释的运动",
    "no_racket_event": "未选出触拍事件", "insufficient_observations": "观测不足",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _event(key, time, kind, label, source, **fields):
    return dict(id=key, time=time, kind=kind, label=label, source=source, **fields)


def _stage75_events(obs, fit, pool):
    tau, ids = fit["contact_times_s"], fit["selected_indices"]
    if (len(ids) != len(tau) or len(set(ids)) != len(ids)
            or any(not isinstance(i, int) or not 0 <= i < len(pool) for i in ids)):
        raise ValueError("所选候选编号与此观测表不匹配")
    final = {index: (j+1, t) for j, (index, t) in enumerate(zip(ids,tau))}
    events = []
    for i, c in enumerate(pool):
        name = str(c["id"])
        src = c.get("source") or " + ".join(c.get("sources", []))
        nominal = c["time_s"]
        attrs = dict(candidateId=name, nominal=nominal, window=[c["earliest_s"], c["latest_s"]],
                     baseline=bool(c["baseline"]), sources=c.get("sources", []))
        events.append(_event("candidate-"+name, nominal, "candidate", "候选 "+name, src, **attrs))
        if i in final:
            stroke, t = final[i]
            kind = "hit" if c["baseline"] else "added"
            label = "保留" if kind == "hit" else "新增"
            events.append(_event("final-"+name, t, kind, f"第 {stroke} 拍 · {label}", src, stroke=stroke, **attrs))
        elif c["baseline"] and fit.get("optimizer_message") not in ("camera_rejected", "insufficient_observations"):
            events.append(_event("drop-"+name, nominal, "dropped", "删除 "+name, src, **attrs))
    return events, [pool[i] for i in ids]


def _simple_events(obs, fit):
    """Stage 7 retains a fixed candidate sequence; failed views have no fitted identities."""
    events = []
    raw = obs.get("contacts", [])
    details = obs.get("event_details", [])
    feet = obs.get("feet_xy_m", [])
    contacts = []
    for i, c in enumerate(raw):
        attrs = dict(c)
        attrs.update(details[i] if i < len(details) else {})
        attrs["feet_xy_m"] = feet[i] if i < len(feet) else None
        contacts.append(attrs)
        events.append(_event(f"candidate-{i+1}", c["time_s"], "candidate", f"候选 {i+1}", c.get("source", "原始候选"),
                             window=[c["earliest_s"], c["latest_s"]]))
    for i,t in enumerate(fit["contact_times_s"]):
        events.append(_event(f"hit-{i+1}", t, "hit", f"第 {i+1} 拍", "固定候选的拟合时刻", stroke=i+1))
    return events, contacts


def adapt_joint(bundle, fit, id, label, *, review=None, matches=None, source="badminton.joint_video · rally.json"):
    """Adapt an actual standalone Stage 7.5 run, or a sealed candidate table and fit."""
    check_clock(bundle["times_s"], fit["times_s"])
    # Standalone joint_video bundles have just "candidates". Sealed multivariant
    # experiments index a different pool for the audio arm and visual arms.
    pool = bundle.get("candidates")
    if fit.get("arm") == "audio" and "candidates_av" in bundle:
        pool = bundle["candidates_av"]
    if pool is None or "selected_indices" not in fit:
        raise ValueError("需要同一次重建的候选观测表及带 selected_indices 的结果")
    events, contacts = _stage75_events(bundle, fit, pool)
    arm = "留出帧 2 mod 4 的球心" if bundle.get("holdout") else "全部源帧参与"
    sound = {"no_audio_stream":"原片无音轨", "disabled":"关闭声音"}.get(bundle.get("audio_status"), "含音频候选提议")
    support = {"partial": "仅部分回合获得支持", "complete": "满足模型内部的整回合支持条件",
               "unrecoverable": "无可恢复的三维飞行"}.get(fit.get("reliability"), "未报告整回合可靠性")
    v = make_variant(fit, key=id, label=label, mode="automatic",
                     inputs=f"原始 MP4，自动标定、球心、脚点和击球候选。{arm}，{sound}。算法判定为{support}。",
                     source=source, contacts=contacts, events=events, review=review, matches=matches)
    v["issues"] = [ISSUES.get(code, code) for code in fit.get("whole_rally_issues", [])]
    v["issueCodes"] = fit.get("whole_rally_issues", [])
    return v


def _review75(report, times):
    # The scoring clock has one-to-two frame uncertainty. Delineate unambiguous
    # non-flight outside the same 100 ms tolerance used to score event identity.
    end = report["reference_terminal"]
    cuts = [right for _, right in report["source_splices"]]
    return dict(serve_before=report["reference_hit_s"][0]-.1 if report["source_complete"] else None,
                after=end["time_s"]+.1, terminal=end, cuts=cuts, cut_times=[times[i] for i in cuts],
                source=report["clock_reference"])


def _assisted(tag, info, net):
    metrics = read(ASSISTED/(tag+".json"))
    with (ASSISTED/(tag+".csv")).open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    fps = info["fps"]
    end = info["terminal"]
    review = dict(serve_before=None, after=end["review_range"][1]/fps,
                  terminal=dict(time_s=end["frame"]/fps, kind=end["kind"]), source=end["source"])
    variants = []
    for name, key, label in (("joint_terminal", "assisted7a", "Stage 7A · 人工辅助"),
                             ("independent_65", "independent65", "Stage 6.5 · 逐拍基线")):
        rows = [r for r in records if r["variant"] == name]
        if [int(r["frame"]) for r in rows] != list(range(info["frames"])):
            raise ValueError(f"{tag}/{name} 的记录与原片帧号不一致")
        m = metrics["variants"][name]
        times = [float(r["t_s"]) for r in rows]
        tau = m["contact_times_s"]
        fit = dict(times_s=times, camera=metrics["camera"], contact_times_s=tau,
                   segment_status=m["segments"], launches=m["launches"], k_m_inv=m["drag"],
                   frame_status=[r["quality"] for r in rows], terminal_time_s=m.get("end_time_s"),
                   terminal_kind=m.get("end_kind"),
                   position_m=[[float(r[k]) if r[k] else None for k in ("x_m","y_m","z_m")] for r in rows])
        # Use the model-independent lower bound of the reviewed service window.
        if info["opening"] == "visible_service_preparation":
            review["serve_before"] = (info["contact_frames"][0]-2)/fps
        src = f"results/stage7a/real/{tag}.csv · {name}"
        events = [_event(f"hit-{j+1}", t, "hit", f"第 {j+1} 拍", "人工击球候选 / 模型起点", stroke=j+1)
                  for j,t in enumerate(tau)]
        sources = "人工球心、触拍窗口、球员脚点与标定，每四帧留出一帧球心。"
        extra = "采用人工终止类型和时间窗口。" if name == "joint_terminal" else "独立逐拍拟合，原模型的终局后外推照录。"
        net_rows = {r["flight"]-1: r for r in net if r["rally"] == tag and r["method"] == name}
        variants.append(make_variant(fit, key=key, label=label, mode="assisted", inputs=sources+extra,
                                     source=src, contacts=[], events=events, review=review, net_rows=net_rows))
    return times, variants, review


def _players(cache, variant, stable, video_sha, player_sha):
    """Backproject only measured/interpolated detector feet from the original player cache."""
    path = cache/"players.npz"
    if not path.is_file() or not variant["camera"] or not player_sha:
        return
    meta = cache/"shuttle"/"shuttle.json"
    try:
        cache_video = read(meta)["cache_key"]["video_sha256"]
        cache_players = sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError):
        return
    if cache_video != video_sha or cache_players != player_sha:
        return
    from .camera import Camera
    cam = Camera.from_dict(variant["camera"])
    with np.load(path, allow_pickle=False) as data:
        feet, conf = data["feet_px"], data["confidence"]
    if feet.shape != (len(stable), 2, 2) or conf.shape != feet.shape[:2]:
        return
    valid = np.isfinite(feet).all(axis=2) & (conf > 0) & np.asarray(stable)[:,None]
    if not valid.any():
        return
    center, rays = cam.rays(feet[valid])
    scale = np.divide(-center[2], rays[:,2], out=np.full(len(rays), np.nan), where=abs(rays[:,2]) > 1e-8)
    xyz = center+scale[:,None]*rays
    frames = [[None, None] for _ in stable]
    for (frame, side), point, depth in zip(np.argwhere(valid), xyz, scale):
        if depth > 0:
            frames[frame][side] = [float(point[0]),float(point[1]),0.]
    variant["players"] = frames
    variant["playersSource"] = "逐帧 SSDLite 脚点的地面投影，包含原检测模块的短时插值"


def _stage7(obs, fit, key, label, source, review, matches=None):
    check_clock(obs["times_s"], fit["times_s"])
    events, contacts = _simple_events(obs, fit)
    inputs = "原始 MP4 的自动标定、球心、脚点和固定击球候选。"
    inputs += "球心按 2 mod 4 留出。" if obs.get("holdout") else "全部源帧参与。"
    return make_variant(fit, key=key, label=label, mode="automatic", inputs=inputs, source=source,
                        contacts=contacts, events=events, review=review, matches=matches)


def _depth_variants(sample, review):
    modes = (("reviewed_end", "人工时钟与终止", "自动球心、相机和球员脚点。"),
             ("wrist_reach", "手腕可及域", "另用自动提取的腕部可及区域。"),
             ("feasible_passage", "手腕与过网可行域", "另用腕部可及区域与已知普通回球不等式。"))
    for mode, label, extra in modes:
        path = ROOT/"results/depth-study/broadcast/fits"/f"{sample['id']}-{mode}.json"
        fit = read(path)
        check_clock(sample["times"], fit["times_s"])
        if fit["video_sha256"] != sample["videoSha256"]:
            raise ValueError("深度研究与回放所用原片不一致")
        obs = dict(contacts=fit["contact_inputs"], feet_xy_m=fit["automatic_feet"])
        events, contacts = _simple_events(obs, fit)
        yield make_variant(fit, key="depth-"+mode, label="深度研究 · "+label, mode="assisted",
                           inputs="人工击球窗、确认终止，每四帧留出一帧球心。"+extra,
                           source=path.relative_to(ROOT).as_posix(), contacts=contacts, events=events,
                           review=review, net_rows=dict(enumerate(fit["net"])))


def broadcast_samples(*, include_depth2=False):
    """Yield (sample, original movie Path), with comparisons only for a common verified clock."""
    older = read(ROOT/"configs/stage7/video.json")["test"]
    current = read(ROOT/"configs/stage75/real.json")["rallies"]
    info = read(ROOT/"configs/stage7/real_events.json")
    net = read(ASSISTED/"net-clearance.json")["flights"]
    reports = read(REAL/"per-rally.json")
    tags = ("bangkok_1_02_00", "bangkok_1_03_02", "match1_1_01_00", "match1_1_02_00",
            "kapal", "victor", "yonex", "fuzhou_3_02_00", "fuzhou_3_07_05")
    descriptions = {
        "bangkok_1_02_00": "完整发球至落地，22 拍。人工辅助模型通过覆盖验收，其中两段低于网顶。",
        "bangkok_1_03_02": "同一段曼谷原片可对比人工辅助、固定事件及自动增删事件的结果。",
        "match1_1_01_00": "独立比赛的完整回合，可检查发球准备期间的误报。",
        "match1_1_02_00": "开头已在飞行，原片存在两处剪接，没有为省略的击球补时。",
        "yonex": "相机标定失败。保留原片和未能判定的候选，全部源帧无三维解。",
        "kapal": "含原始音轨的自动重建，显示保留、新增、删除和未采用候选。",
        "victor": "短局部自动飞行与终止类型误判的对照。",
    }
    labels = {
        "bangkok_1_02_00": "第一局 2–0 · 完整 22 拍",
        "bangkok_1_03_02": "第一局 3–2 · 跨阶段对比",
        "match1_1_01_00": "第一局 1–0 · 发球准备",
        "match1_1_02_00": "第一局 2–0 · 两处剪接",
        "kapal": "Kapal · 视听候选",
        "victor": "Victor · 终止判定",
        "yonex": "Yonex · 相机标定失败",
        "fuzhou_3_02_00": "第三局 2–0 · 开头截断",
        "fuzhou_3_07_05": "第三局 7–5 · 末拍触网",
    }
    for tag in tags:
        group = tag.partition("_")[0]
        file = current[tag]["movie"] if tag in current else older[tag]
        sample = dict(id=tag, match=MATCHES[group], label=labels[tag], space="court",
                      description=descriptions.get(tag, "源片从发球后开始，发球时刻被截断。"),
                      variants=[], times=[])
        variants = sample["variants"]
        if tag in info:
            times, assisted, review = _assisted(tag, info[tag], net)
            depth_review = review
            sample["times"] = times
            variants.extend(assisted)
        if tag in current:
            cache = ROOT/current[tag]["cache"]
            for mode, mode_label in (("holdout","留出"),("deployment","部署")):
                prefix = tag+"-"+mode
                obs = read(REAL/"observations"/(prefix+".json"))
                if sample["times"]:
                    check_clock(sample["times"], obs["times_s"])
                else:
                    sample["times"] = obs["times_s"]
                if sample.get("videoSha256", obs["video_sha256"]) != obs["video_sha256"] or obs["movie"] != file:
                    raise ValueError("跨阶段原片身份不同")
                sample["videoSha256"] = obs["video_sha256"]
                player_sha = obs["feature_sha256"]["players.npz"]
                report = reports[mode][tag]
                review = _review75(report, sample["times"])
                for arm in ("audio","stage7"):
                    path = REAL/"predictions"/f"{prefix}-{arm}.json"
                    fit = read(path)
                    matches = {j:i for i,j in report["methods"][arm]["events"]["matches"]}
                    src = path.relative_to(ROOT).as_posix()
                    if arm == "audio":
                        v = adapt_joint(obs, fit, "stage75-"+mode, "Stage 7.5 · 自动"+mode_label,
                                        review=review, matches=matches, source=src)
                    else:
                        v = _stage7(obs, fit, "stage7-"+mode, "Stage 7 · 自动"+mode_label, src, review, matches)
                    _players(cache, v, obs["view_mask"], sample["videoSha256"], player_sha)
                    variants.append(v)
        else:
            # The original Stage 7B archived holdout run uses the same physical source file.
            original = ROOT/"results/stage7b/rallies"/(tag+".json")
            archive = read(original)
            obs = archive["observations"]
            check_clock(sample["times"], obs["times_s"])
            v = _stage7(obs, archive["fit"], "stage7-holdout", "Stage 7B · 自动留出",
                        original.relative_to(ROOT).as_posix(), review)
            cache = ROOT/"data/work/stage7/auto"/tag
            sample["videoSha256"], player_sha = ARCHIVE_HASHES[tag]
            _players(cache, v, obs["view_mask"], sample["videoSha256"], player_sha)
            variants.append(v)
        if tag in info:
            variants.extend(_depth_variants(sample, depth_review))
        # In assisted views the same source-frame detector tracks are a display layer only.
        # Reproject native foot pixels with the selected variant's own camera.
        for v in variants:
            if v["mode"] == "assisted":
                _players(cache, v, obs["view_mask"], sample["videoSha256"], player_sha)
        if include_depth2:
            from .depth2_broadcast_replay import variants as body_variants
            variants.extend(body_variants(sample))
            from .depth9_replay import variants as depth9_variants
            variants.extend(depth9_variants(sample))
            if tag=="yonex":
                sample["label"]="Yonex · 灰色场地标定对照"
                sample["description"]="原流程拒绝灰色场地。深度研究版本用多帧亮线恢复相机并保留原版拒绝记录。"
        yield sample, ROOT/file
    if include_depth2:
        from .depth2_broadcast_replay import extra_samples
        yield from extra_samples()

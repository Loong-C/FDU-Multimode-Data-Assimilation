"""Read-only replay adapters for Depth9 development archives, without refitting."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

from .court import net_height
from .posterior import flight_states
from .rally import RallyFit
from .replay_broadcast_tracks import check_clock, make_variant


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/depth9"
TAGS = ("fuzhou_3_02_00", "fuzhou_3_07_05")
GROUND_LABELS = {
    "full_pixels": "原像素 · 触地对照",
    "remove_reused_pixels": "移除同源像素 · 触地对照",
    "automatic_impact_anchor": "自动触地候选 · 同源像素去重",
}
BVP_LABELS = {
    "feet_posture_white": "身体混合先验 · 单打靶对照",
    "bvp_mixture": "相同模型 · 边值参数化",
    "bvp_mixture_net": "边值参数化 + 已知普通回球软约束",
}
PIXEL_LABELS = {
    "original-pixels": "末尾球心缺失 0.48 秒 · 原像素",
    "RGB-missing-only": "末尾缺失 0.48 秒 · 仅补 RGB 漏点",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def archive_digest(path):
    """Use the repository's portable archive digest (normalize CRLF)."""
    return sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def native_prediction(fit):
    """Reintegrate archived states only; this neither initializes nor optimizes."""
    model = SimpleNamespace(contact_times_s=np.asarray(fit["contact_times_s"], float),
        launches=np.asarray(fit["launches"], float), k=np.asarray(fit["k_m_inv"], float),
        segment_status=fit["segment_status"], terminal_kind=fit["terminal_kind"],
        terminal_time_s=fit["terminal_time_s"])
    return RallyFit.predict(model, np.asarray(fit["times_s"], float))


def verify_native(fit):
    xyz, statuses = native_prediction(fit)
    archived = np.asarray(fit["position_m"], float)
    if archived.shape != xyz.shape or not np.array_equal(np.isfinite(archived), np.isfinite(xyz)):
        raise ValueError("Depth9 archived/native prediction coverage differs")
    valid = np.isfinite(xyz).all(axis=1)
    error = float(np.max(np.abs(xyz[valid] - archived[valid]))) if valid.any() else 0.
    if error > 1e-8:
        raise ValueError(f"Depth9 archived/native coordinates differ by {error} m")
    if "frame_status" in fit and list(fit["frame_status"]) != statuses.tolist():
        raise ValueError("Depth9 archived/native frame statuses differ")
    return statuses.tolist(), error


def _native_net_audit(fit):
    """Read crossing events from archived launches; never infer a missing flight."""
    output = []
    for j, duration in enumerate(np.diff(fit["contact_times_s"])):
        if fit["segment_status"][j] != "ok":
            output.append(dict(status="unavailable"))
            continue
        launch, k = fit["launches"][j], fit["k_m_inv"][j]
        def state(time):
            return flight_states(launch, [time], k)[0, :3]
        start, end = state(0.), state(duration)
        if start[0]*end[0] > 0 or abs(start[0]-end[0]) < 1e-10:
            output.append(dict(status="no_plane_crossing"))
            continue
        dt = brentq(lambda t:state(t)[0], 0., duration)
        _, y, z = state(dt)
        top = net_height(y)
        status = "outside_posts" if not np.isfinite(top) else "above_net" if z > top else "at_or_under_net"
        output.append(dict(status=status, time_from_launch_s=float(dt), lateral_m=float(y), height_m=float(z),
            clearance_m=float(z-top) if np.isfinite(top) else None))
    return output


def _context(sample):
    tag = sample["id"]
    feature_path = ROOT / "results/depth2/broadcast/features" / (tag + ".json")
    automatic_path = ROOT / "results/stage7b/rallies" / (tag + ".json")
    features, automatic = read(feature_path), read(automatic_path)["observations"]
    if sample["videoSha256"] != features["video_sha256"]:
        raise ValueError("Depth9 video SHA-256 differs from the replay source")
    check_clock(sample["times"], automatic["times_s"])
    return features, automatic, feature_path, automatic_path


def _check_record(sample, fit, features, automatic):
    if fit["video_sha256"] != sample["videoSha256"]:
        raise ValueError("Depth9 fit video SHA-256 differs from the replay source")
    check_clock(sample["times"], fit["times_s"])
    if fit["contacts"] != features["contacts"] or fit["reviewed_terminal"] != features["terminal"]:
        raise ValueError("Depth9 event inputs differ from the archived source")
    if fit["camera"] != automatic["camera"]:
        raise ValueError("Depth9 camera differs from the automatic source")


def records(sample):
    """Canonical records, including failed fits, with their native status audit."""
    tag = sample["id"]
    if tag not in TAGS:
        return
    features, automatic, feature_path, automatic_path = _context(sample)
    censored = bool(features["left_censored"])
    confirmed = list(range(int(censored), len(features["contacts"]) - 1))
    for method, label in GROUND_LABELS.items():
        path = DATA / "ground-fit" / f"{tag}-{method}.json"
        if not path.is_file():
            continue
        fit = read(path)
        if fit["tag"] != tag or fit["method"] != method or fit["pattern"] != "original" or fit["offset_px"] != [0., 0.]:
            raise ValueError("Depth9 replay expects the named, unperturbed ground fit")
        _check_record(sample, fit, features, automatic)
        statuses, error = verify_native(fit)
        yield dict(fit=fit, key="depth9-ground-" + method, label=label, method=method,
            family="ground", path=path, left_censored=censored, confirmed_return_indices=confirmed,
            native_maximum_error_m=error, native_frame_status=statuses,
            provenance={str(p.relative_to(ROOT)).replace("\\", "/"):archive_digest(p)
                        for p in (feature_path, automatic_path)})
    for method, label in PIXEL_LABELS.items():
        path = DATA / "ground-dropout/pixel-fits" / f"{tag}-dropout-0.48-{method}.json"
        if not path.is_file():
            continue
        fit = read(path)
        if fit["tag"] != tag or fit["arm"] != method or fit["duration_s"] != .48 or fit["automatic_anchor"] is not None:
            raise ValueError("Depth9 replay expects the named detector-dropout fit without a summary anchor")
        _check_record(sample, fit, features, automatic)
        statuses, error = verify_native(fit)
        fit["net"] = _native_net_audit(fit)
        yield dict(fit=fit, key="depth9-dropout-" + method.lower(), label=label, method=method,
            family="dropout_pixels", path=path, left_censored=censored, confirmed_return_indices=confirmed,
            native_maximum_error_m=error, native_frame_status=statuses,
            provenance={str(p.relative_to(ROOT)).replace("\\", "/"):archive_digest(p)
                        for p in (feature_path, automatic_path)})
    path = DATA / "bvp/broadcast/results.json"
    if not path.is_file():
        return
    packages = [p for p in read(path)["results"] if p["tag"] == tag]
    if len(packages) != 1:
        raise ValueError("Depth9 BVP archive needs exactly one package per source")
    package = packages[0]
    for name, digest in package["input_hashes"].items():
        if archive_digest(ROOT / name) != digest:
            raise ValueError("Depth9 BVP input archive hash changed: " + name)
    required = {str(p.relative_to(ROOT)).replace("\\", "/") for p in (feature_path, automatic_path)}
    if not required.issubset(package["input_hashes"]):
        raise ValueError("Depth9 BVP is missing input provenance")
    for row in package["rows"]:
        method = row["method"]
        if method not in BVP_LABELS or row["left_censored"] != censored or row["confirmed_return_indices"] != confirmed:
            raise ValueError("Depth9 BVP event semantics differ from the source")
        fit = dict(row, times_s=row["source_times_s"], camera=package["camera"],
            reviewed_terminal=row["terminal"], video_sha256=features["video_sha256"])
        _check_record(sample, fit, features, automatic)
        if row["status"] == "failed":
            # Preserve rejection and every source timestamp; never omit a hard case.
            count = len(row["contacts"])
            fit.update(position_m=[[None]*3 for _ in fit["times_s"]],
                contact_times_s=[c["time_s"] for c in row["contacts"]], launches=[[None]*6 for _ in range(count)],
                k_m_inv=[None]*count, segment_status=["optimizer_failed"]*count,
                terminal_kind="unknown", terminal_time_s=None, net=[],
                whole_rally_issues=[row.get("reason", "Failed archived fit")])
        else:
            fit["k_m_inv"] = row["k"]
        statuses, error = verify_native(fit)
        fit["frame_status"] = statuses
        yield dict(fit=fit, key="depth9-bvp-" + method, label=BVP_LABELS[method], method=method,
            family="bvp", path=path, left_censored=censored, confirmed_return_indices=confirmed,
            native_maximum_error_m=error, native_frame_status=statuses, provenance=package["input_hashes"])


def _boundary_semantics(variant):
    """The first synthetic node represents a video cut, not a racket event."""
    variant["markers"] = [m for m in variant["markers"] if not (m["stroke"] == 1 and m["kind"] in {"hit", "net"})]
    for item in variant["segments"] + variant["intervals"]:
        if item.get("status") == "before_first_contact":
            item["quality"] = "missing"
            item["reason"] = "模型初始裁切状态之前，未输出坐标"
        if item["stroke"] != 1:
            continue
        # The shared adapter screens every launch as a hit. Its first-height
        # warning is inapplicable here; retain genuine below-ground warnings.
        reason = re.sub(r"触球高度 .*? m 超出既有筛查范围 0.15–4.0 m", "", item["reason"]).strip(" ·")
        if reason != item["reason"]:
            item["reason"] = reason or "裁切时刻的模型状态，不是已知触球"
            if not reason:
                item["quality"] = "normal"
        if "points" in item:
            item["label"] = "开头截断航段"


def variants(sample):
    for record in records(sample):
        fit, censored = record["fit"], record["left_censored"]
        windows = fit["contacts"]
        contacts = deepcopy(windows)
        if censored:
            contacts[0].pop("feet_xy_m", None)
            contacts[0].pop("side", None)
        events = []
        for i, contact in enumerate(windows):
            boundary = censored and i == 0
            events.append(dict(id=f"clock-{i+1}", kind="candidate", time=contact["time_s"],
                window=[contact["earliest_s"], contact["latest_s"]],
                label="录像裁切边界（非已知触球）" if boundary else f"标记第 {i+1} 节点触球",
                source="left_censored 原片裁切记录" if boundary else contact["source"]))
        events.extend(dict(id=f"hit-{i+1}", kind="hit", time=t, stroke=i+1,
            label=f"模型第 {i+1} 节点触球", source=windows[i]["source"])
            for i, t in enumerate(fit["contact_times_s"])
            if not (censored and i == 0) and fit["segment_status"][i] == "ok")
        terminal = fit["reviewed_terminal"]
        review = dict(serve_before=None if censored else windows[0]["earliest_s"],
            after=terminal["time_s"] + terminal["sigma_s"], terminal=terminal, source=terminal["source"])
        inputs = "研发对照。人工击球时间窗与终止类型；自动球心、相机及身体观测。未用独立三维真值验证精度。"
        if record["family"] == "ground":
            inputs += "相同单打靶模型。"
            if record["method"] != "full_pixels":
                inputs += "移除触地提取使用的同源训练球心。"
            if record["method"] == "automatic_impact_anchor":
                inputs += "加入原画面运动转折得到的首次触地候选软锚；最终静止点不作为落地点。球头高度与滑动不确定性尚未独立标定。"
        elif record["method"] == "bvp_mixture":
            inputs += "与单打靶对照使用相同动力学、身体混合先验和观测，仅改变参数化。"
        elif record["method"] == "bvp_mixture_net":
            inputs += "另加已知普通回球的单侧软过网因子；不保证全部过网。"
        elif record["family"] == "dropout_pixels":
            inputs += "人为隐藏从原名义终止前 0.48 秒起的自动球心，原画面保持可见，模拟检测失败而非真实遮挡。"
            if record["method"] == "RGB-missing-only":
                inputs += "仅由三个早期自动球心引导，补回 6 个原画面训练球心；已有像素不替换，每帧只用一个 2.5 px 因子，不加汇总触地锚。"
            inputs += "原像素版本末拍本已通过输出门槛；补点只多恢复一个原活动帧。无独立三维真值，短缺失条件也存在失败。"
        if censored:
            inputs += "首节点为录像裁切边界，不是已知击球，不要求首段必过网。"
        net_rows = {i:n for i, n in enumerate(fit["net"]) if i in record["confirmed_return_indices"]}
        result = make_variant(fit, key=record["key"], label="深度 IX · " + record["label"], mode="assisted",
            inputs=inputs, source=record["path"].relative_to(ROOT).as_posix(), events=events,
            contacts=contacts, review=review, net_rows=net_rows)
        if censored:
            _boundary_semantics(result)
        result["developmentAudit"] = dict(leftCensored=censored,
            confirmedReturnIndices=record["confirmed_return_indices"],
            videoSha256=fit["video_sha256"], inputHashes=record["provenance"],
            nativeMaximumErrorM=record["native_maximum_error_m"],
            removedSourceFrames=fit.get("removed_source_frames", []),
            threeDAccuracyValidated=False, uncertaintyCoverageCalibrated=False)
        yield result

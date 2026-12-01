"""Read frozen NYCU flights in the authors' metric laboratory coordinate system."""

import configparser
import csv
import json
import sys
from hashlib import sha256
from itertools import groupby
from pathlib import Path

import numpy as np

from .posterior import flight_states


ROOT = Path(__file__).resolve().parents[1]
SIX = "results/stage6/nycu-stereo.json"
SIX_FIVE = "results/stage65/nycu/blind-fits.json"
SEVEN = "results/stage7a/stereo/left-fits.json"
SEVEN_FIVE = "results/stage75/stereo.json"
# CameraReaderL files from the upstream ZIP pinned by the Stage 6/6.5
# ingestion scripts. The paired right-camera movie has exactly the same clock.
LEFT_CFG = "1c555fd47e4ee376602265c9e0fefbe0dc8de71c661b3a0e9fb82bb3bc0fdeb7"
LEFT_SOURCE = {
    "002": {"video": "a32a7264ad4753dbea7fb2ca6b4372ad347e3d74135e5332f05372af0fc38bed",
            "labels": "b22936c13398e60bd64e08337f05ed62ee899e9b0e887f8f8d923a72bddec8be"},
    "004": {"video": "518e6411ae793d023a074b1b90f63baab4c80a0464778cbafae763c4d5689c2c",
            "labels": "1215be01c478b1c411cc10d4125464fbe53948b9e28ef99a623f2fd0b5e1215e"},
}


def _json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _camera(directory):
    config = configparser.ConfigParser()
    config.read(directory / "CameraReaderL.cfg", encoding="utf-8")
    cam = config["Other"]
    extrinsic = np.asarray(json.loads(cam["extrinsic_mat"]), dtype=float)
    intrinsic = json.loads(cam["ks"])
    rotation, translation = extrinsic[:, :3], extrinsic[:, 3]
    return dict(center_world_m=np.linalg.solve(rotation, -translation).tolist(),
                R=rotation.tolist(), K=intrinsic, image_size=[1440, 1080],
                dist=json.loads(cam["dist"])[0])


def _variant(key, label, source, detail, times, positions, camera, *, reference=False):
    if len(times) != len(positions):
        raise ValueError(f"{key}: position count differs from native camera clock")
    positions = np.asarray(positions, dtype=float)
    valid = np.isfinite(positions).all(axis=1)
    segments, intervals = [], []
    for accepted, group in groupby(range(len(times)), key=lambda i: bool(valid[i])):
        indices = list(group)
        first, last = indices[0], indices[-1]
        quality = "normal" if accepted else "missing"
        reason = detail if accepted else "此帧无通过筛选的三维位置"
        intervals.append(dict(start=times[first], end=times[min(last + 1, len(times) - 1)],
                              quality=quality, reason=reason, stroke=1))
        if accepted:
            points = [[times[i], *positions[i].tolist()] for i in indices]
            segments.append(dict(id=f"flight-1-{first}", stroke=1, label="单拍测量窗",
                                 start=times[first], end=times[last],
                                 quality=quality, reason=reason, points=points))
    markers = []
    # The published clips start and stop inside a measurement window. Neither
    # endpoint identifies contact. Only label an interior, supported model apex.
    if not reference:
        for segment in segments:
            points = segment["points"]
            peak = max(range(len(points)), key=lambda i: points[i][3])
            if 0 < peak < len(points) - 1:
                p = points[peak]
                markers.append(dict(time=p[0], kind="apex", xyz=p[1:], stroke=1,
                                    label="模型最高采样点"))
    return dict(id=key, label=label, mode="reference" if reference else "assisted",
                input=detail, source=source, camera=camera, segments=segments,
                intervals=intervals, markers=markers, events=[])


def _trial_002(times, camera):
    fit = next(f for f in _json(SIX)["trials"] if f["trial"] == "002")
    if len(times) != fit["n_frames"]:
        raise ValueError("NYCU 002: frozen fit and source camera lengths differ")
    states = flight_states(fit["a_fit_theta"], times, fit["a_fit_k_m_inv"])
    xyz = states[:, :3].copy()
    xyz[np.asarray(times) > fit["predicted_landing_s"]] = np.nan
    variants = [_variant("stage6", "Stage 6 · 固定阻力", SIX,
                         "左机位发布球心与标定；右机位球心独立留出", times, xyz, camera)]
    # Verbatim selected columns of artifacts/stage6/nycu/002.csv. The latter is
    # an ignored experiment product and need not exist in a new checkout.
    path = ROOT / "results/stage9a/nycu-002-stereo-reference.csv"
    rows = _rows(path)
    if [int(r["frame_index"]) for r in rows] != list(range(len(times))):
        raise ValueError("NYCU 002: frame identities differ from stereo reference")
    np.testing.assert_allclose([float(r["t_s"]) for r in rows], times, atol=1e-12, rtol=0)
    ref = [[float(r[axis + "_ref_m"]) for axis in "xyz"] if r["reference"] == "triangulated"
           else [None, None, None] for r in rows]
    variants.append(_variant("stereo-reference", "双机位 · 三角参考", path.relative_to(ROOT).as_posix(),
                             "同步左右球心与双目标定；参考与拟合共用左侧球心",
                             times, ref, camera, reference=True))
    return variants


def _trial_004(times, camera):
    trial = "004"
    fits = [(SIX_FIVE, _json(SIX_FIVE)[trial]["transfer_robust"], "stage65",
             "Stage 6.5 · 阻力迁移", "左机位发布球心；阻力取自 001–003 双机位校准"),
            (SEVEN, _json(SEVEN)["fits"][trial]["shared"], "stage7a",
             "Stage 7A · 共享阻力", "004–009 六条独立飞行的左机位球心，共享阻力")]
    variants = []
    for source, fit, key, label, inputs in fits:
        if fit["status"] != "ok":
            continue
        xyz = flight_states(fit["theta"], times, fit["k_m_inv"])[:, :3]
        variants.append(_variant(key, label, source, inputs, times, xyz, camera))
    fit = _json(SEVEN_FIVE)["left_fits"][trial]["visual"]
    variant = _variant("stage75", "Stage 7.5 · 事件搜索", SEVEN_FIVE,
                       "左机位发布球心与标定；单拍测量窗内的视觉事件搜索",
                       times, fit["position_m"], camera)
    for i, (when, source) in enumerate(zip(fit["candidate_times_s"], fit["candidate_sources"])):
        # The measurement origin provides t=0 to the solver, never a stroke event.
        origin = source == "measurement_origin"
        name = "测量窗起点" if origin else "窗内击球候选"
        variant["events"].append(dict(id=f"proposal-{i}", time=when, kind="candidate",
                                      label=name, source=source))
        if i not in fit["selected_indices"]:
            variant["events"].append(dict(id=f"rejected-{i}", time=when, kind="dropped",
                                          label="删除窗内候选", source=source))
        elif not origin:
            variant["events"].append(dict(id=f"retained-{i}", time=when, kind="hit",
                                          label="保留的窗内击球假设", source=source))
    return [*variants, variant]


def nycu_samples(raw=None):
    """Yield (replay, original left-camera AVI). Rendering never fits a new model."""
    raw = ROOT / "data/raw" if raw is None else Path(raw)
    for trial, folder, builder in (("002", "nycu-stereo6", _trial_002),
                                   ("004", "nycu-stage65", _trial_004)):
        directory = raw / folder / "vicon_dataset" / trial
        movie = directory / "CameraReaderL.avi"
        if not directory.is_dir():
            continue
        try:
            labels = directory / "CameraReaderL_ball.csv"
            for path, expected in ((directory / "CameraReaderL.cfg", LEFT_CFG),
                                   (labels, LEFT_SOURCE[trial]["labels"])):
                if sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"{path.name} 与发布的左机位文件 SHA-256 不匹配")
            observations = _rows(labels)
            times = [float(r["Timestamp"]) for r in observations]
            indices = [int(r["Frame"]) for r in observations]
            if indices != list(range(len(times))) or not np.allclose(
                    times, np.arange(len(times)) / 120, rtol=0, atol=1e-12):
                raise ValueError("左机位帧号与原始时间不匹配")
            variants = builder(times, _camera(directory))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError, StopIteration,
                configparser.Error) as error:
            print(f"跳过 NYCU {trial}：{error}", file=sys.stderr)
            continue
        yield (dict(id=f"nycu-{trial}", match="NYCU 双机位实验", label=f"实验单拍 {trial}",
                    description="同步 120 Hz 左机位原片；实验室米制坐标，测量窗起止未标注触球或落地。",
                    space="lab", times=times, variants=variants,
                    videoSha256=LEFT_SOURCE[trial]["video"]), movie)

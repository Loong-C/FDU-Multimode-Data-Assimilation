"""Export the first preselected trial in each external date block to Shuttle Replay Lab JSON."""

from hashlib import sha256
from itertools import groupby

import numpy as np

from badminton.replay_nycu import _camera, _variant
from scripts.depth2_nycu_external_confirm import DEST, RAW, locked, left_record
from scripts.depth2_nycu_develop import OUT, read_json, write_json
from scripts.depth2_nycu_field import predict
from scripts.depth_nycu_fit import stream


def export():
    lock = locked()
    manifest = read_json(DEST / "left-seal.json")
    scores = read_json(DEST / "scores.json")
    if scores["selection_sha"] != lock["seal_sha"]:
        raise ValueError("Unexpected external score seal")
    upstream = read_json(OUT / "external-manifest.json")["selected"]
    directory = DEST / "replay"
    directory.mkdir(exist_ok=True)
    catalog = []
    primary = lock["protocol"]["primary"]
    body = lock["protocol"]["unassisted_comparison"]
    names = {
        "frozen": "冻结标定阻力",
        body: "自动足腕与阻力收缩",
        primary: "自动足腕、阻力收缩与已知落地窗",
    }
    for key in ("009", "112", "183"):
        fits = left_record(key, lock, manifest)
        p = RAW / key
        native, _, t, seen, uv = stream(p, "L")
        camera = _camera(p)
        video_sha = upstream[key]["sha256"]["CameraReaderL.avi"]
        if video_sha != sha256((p / "CameraReaderL.avi").read_bytes()).hexdigest():
            raise ValueError("Video mismatch")
        variants = []
        for scenario, method, shift in (
            ("native", "frozen", False),
            ("native", body, False),
            ("native", primary, False),
            ("native", "frozen", True),
            ("native", primary, True),
            ("occlusion", primary, False),
        ):
            run = fits[scenario]
            z = run["changes"]["short_block"]["3"][method]["fit"] if shift else run["nominal"][method]
            xyz = predict(z, t)[:, :3] if z["status"] == "ok" else np.full((len(t), 3), np.nan)
            reason = names[method]
            if shift:
                reason += "，原始中段球心平移 3 px 后完整重拟合"
            if scenario == "occlusion":
                reason += "，隐藏 70%–90% 时间段左球心"
            if method == primary:
                reason += "。作者将主数据剪辑到落地，以最后一帧的时间容差约束高度"
            else:
                reason += "。未加入末帧落地条件"
            if not shift and scenario == "native":
                met = scores["trials"][key]["methods"][method]["score"]
                if met["n"] and met["nr"]:
                    reason += f"。独立右图 {np.sqrt(met['right_sse']/met['nr']):.1f} px，三角参考 {np.sqrt(met['sse']/met['n']):.3f} m"
            title = names[method] + (
                " · 中段 +3 px" if shift else " · 遮挡" if scenario == "occlusion" else ""
            )
            ident = f"{scenario}-{method}" + ("-3px" if shift else "")
            source = "results/depth2/nycu/external-confirmation/left/" + key + ".json"
            variant = _variant(ident, title, source, reason, t.tolist(), xyz, camera)
            if scenario == "occlusion" and z["status"] == "ok":
                observed = set(run["seen"])
                seg = []
                interval = []
                for supported, ids in groupby(range(len(t)), key=lambda i: i in observed):
                    indices = list(ids)
                    lo, hi = indices[0], indices[-1]
                    quality = "normal" if supported else "uncertain"
                    detail = reason if supported else "此段无左侧球心，由其余时刻和已知落地窗推断"
                    seg.append(
                        dict(
                            id=f"stroke-1-{lo}",
                            stroke=1,
                            label="单拍",
                            start=t[lo],
                            end=t[hi],
                            quality=quality,
                            reason=detail,
                            points=[[t[i], *xyz[i].tolist()] for i in indices],
                        )
                    )
                    interval.append(
                        dict(
                            start=t[lo],
                            end=t[min(hi + 1, len(t) - 1)],
                            quality=quality,
                            reason=detail,
                            stroke=1,
                        )
                    )
                variant.update(segments=seg, intervals=interval)
            variants.append(variant)
        sample = dict(
            id=f"nycu-main-{key}",
            match="NYCU 三日期球场实验",
            label=f"球场单拍 {key}",
            description="120 Hz 发布左目原片与球心，按采集日期留出训练；三维坐标使用原作者球场坐标系。",
            space="lab",
            times=t.tolist(),
            variants=variants,
            videoSha256=video_sha,
        )
        write_json(directory / (sample["id"] + ".json"), sample)
        catalog.append(
            dict(
                id=sample["id"], source=f"data/raw/nycu-depth2/trajectories_dataset/{key}/CameraReaderL.avi"
            )
        )
    write_json(directory / "catalog.json", catalog)
    print(catalog)


if __name__ == "__main__":
    export()

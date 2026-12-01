"""Read sealed left-only NYCU estimates and their finite-pixel perturbations."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .depth2_nycu_model import states


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/depth2/nycu"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def variants(trial,times,camera,source_hashes,maker):
    path=OUT/"left"/(trial+".json")
    if not path.exists():
        return []
    row=read(path)
    manifest=read(OUT/"left-seal.json")
    if (digest(row)!=manifest["trial_hashes"][trial] or row["seal_sha"]!=manifest["seal_sha"]
            or row["left_sha"]!=source_hashes):
        raise ValueError("NYCU second-round replay differs from its sealed left-camera source")
    native=row["scenarios"]["native"]
    if native["observed_frames"]!=list(range(len(times))):
        raise ValueError("NYCU second-round fit and source frame IDs differ")
    choices=[("native","frozen",None,"独立标定阻力"),
             ("native","calibrated_field",None,"共享加速度"),
             ("native","raw_landmark_field",None,"原图定位"),
             ("native","terminal_assisted",None,"原图定位 + 裁剪末高辅助"),
             ("native","frozen","independent_jitter","基线 + 球心随机移 3 px"),
             ("native","raw_landmark_field","independent_jitter","原图定位 + 球心随机移 3 px"),
             ("occlusion","raw_landmark_field",None,"原图定位 + 20% 连续遮挡"),
             ("occlusion","raw_landmark_field","independent_jitter","原图定位 + 遮挡 + 随机移 3 px")]
    result=[]
    for scenario,method,perturbation,label in choices:
        record=row["scenarios"][scenario]
        fit=record["nominal"][method] if perturbation is None else record["changes"][perturbation]["3"]["models"][method]["fit"]
        xyz=np.full((len(times),3),np.nan)
        if fit["status"]=="ok":
            xyz=states(np.asarray(fit["theta"]),np.asarray(times),fit["k"],fit.get("gamma",0.),
                       fit.get("wind_xy",(0.,0.)),fit.get("accel_xy",(0.,0.)))[:,:3]
        detail="只用左机位拟合，训练参数来自另外 12 条开发飞行。测试右图独立评分。"
        if method!="frozen":
            detail+="本轮未达到独立精度改善目标，保留作失败对照。"
        if method=="terminal_assisted":
            detail+="末高来自实验室裁剪规律，未经人工确认落地。"
        if scenario=="occlusion":
            detail+="隐藏原时钟 70%–90% 的连续观测，仍在全部原帧评分。"
        if perturbation:
            detail+="每个可见球心随机移动 3 px 后，从移动后的原图区域重新提取定位并完整重解。"
        result.append(maker("depth2-"+scenario+"-"+method+("-3px" if perturbation else ""),
                            "深度 II · "+label,path.relative_to(ROOT).as_posix(),detail,
                            times,xyz,camera,supported_quality="uncertain" if scenario=="occlusion" else "normal"))
    return result


def external_samples(raw):
    """Load already exported court-recording comparisons in original NYCU coordinates."""
    directory=OUT/"external-confirmation/replay"
    catalog=directory/"catalog.json"
    if not catalog.is_file():
        return
    upstream=read(OUT/"external-manifest.json")["selected"]
    for entry in read(catalog):
        sample=read(directory/(entry["id"]+".json"))
        key=entry["id"].removeprefix("nycu-main-")
        expected=upstream[key]["sha256"]
        if sample["id"]!=entry["id"] or sample["space"]!="lab" or sample["videoSha256"]!=expected["CameraReaderL.avi"]:
            raise ValueError("External replay metadata differs from its original NYCU recording")
        if len(sample["times"])==0 or np.any(np.diff(sample["times"])<=0):
            raise ValueError("External replay has invalid source timestamps")
        movie=Path(raw)/"nycu-depth2/trajectories_dataset"/key/"CameraReaderL.avi"
        yield sample,movie

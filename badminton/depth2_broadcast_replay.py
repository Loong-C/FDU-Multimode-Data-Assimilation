"""Replay adapters for frozen body estimates and the separate terminal/camera repair studies."""
from pathlib import Path
from hashlib import sha256
import json

from .replay_broadcast_tracks import check_clock,make_variant

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/depth2/broadcast"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def variants(sample):
    tag=sample["id"]
    candidates=[(DATA/"fits"/f"{tag}-forearm_tip.json","body-r1","前臂可及域 · 原时钟",False)]
    candidates.append((DATA/"rgb"/"fits"/f"{tag}.json","rgb","原画面球心修正 + 前臂",False))
    branches=DATA/"rgb"/"competition"
    nominal=branches/f"{tag}-nominal-selected.json"
    if not nominal.exists():
        nominal=DATA/"rgb"/"multistart"/"fits"/f"{tag}.json"
    candidates.append((nominal,"rgb-multi","原画面球心修正 + 双初值",False))
    for kind,label in (("selected","较低训练代价"),("alternative","竞争解")):
        candidates.append((branches/f"{tag}-challenge-{kind}.json","rgb-challenge-"+kind,"短拍扰动 −2 px · "+label,False))
    for key in ("original","revised"):
        for arm,label in (("body","地面与相机修复"),("known_returns","修复 + 已知过网")):
            suffix=" · 复核补一拍" if key=="revised" else " · 原时钟"
            path=DATA/"recovery"/"fits"/f"{tag}-{key}-{arm}.json"
            candidates.append((path,"repair-"+key+"-"+arm,label+suffix,arm=="known_returns"))
    for arm,label in (("body","多方向场线 + 前臂"),("known_returns","多方向场线 + 已知过网")):
        path=DATA/"oblique"/"fits"/f"{tag}-{arm}.json"
        candidates.append((path,"oblique-"+arm,label,arm=="known_returns"))
    candidates.append((DATA/"oblique"/"continuation"/f"{tag}.json","net-continued","延长求解 · 已知过网",True))
    candidates.append((DATA/"ground-pixel"/"fits"/f"{tag}-ground.json","ground-pixel","自动落地窗球心 + 前臂",False))
    prediction_seal=DATA/"passage"/"predictions.json"
    if prediction_seal.is_file():
        predictions=read(prediction_seal)["files"]
        for arm,label in (("baseline","同输入基线"),("known_returns","已确认普通回球 · 固定求解预算")):
            path=DATA/"passage"/"fits"/f"{tag}-{arm}.json"
            if path.name in predictions:
                if sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=predictions[path.name]:
                    raise ValueError("回放轨迹与原片确认实验的预测摘要不一致")
                candidates.append((path,"passage-"+arm,label,arm=="known_returns"))
        supplement=DATA/"passage"/"supplement"/f"{tag}-original.json"
        if supplement.is_file():
            candidates.append((supplement,"passage-original","原冻结脚点模型 · 事后对照",False))
    for path,identifier,label,conditioned in candidates:
        if not path.is_file():
            continue
        fit=read(path)
        check_clock(sample["times"],fit["times_s"])
        if fit["video_sha256"]!=sample["videoSha256"]:
            raise ValueError("深度模型与回放不是同一原片")
        windows=fit["contacts"]
        contacts=[dict(c,feet_xy_m=p) for c,p in zip(windows,fit["feet_xy_m"])]
        events=[dict(id=f"clock-{i+1}",kind="candidate",time=c["time_s"],window=[c["earliest_s"],c["latest_s"]],
                     label=f"标记第 {i+1} 拍",source=c["source"]) for i,c in enumerate(windows)]
        events.extend(dict(id=f"hit-{i+1}",kind="hit",time=t,stroke=i+1,label=f"模型第 {i+1} 拍",
                           source=windows[i]["source"]) for i,t in enumerate(fit["contact_times_s"]))
        end=fit["reviewed_terminal"]
        review=dict(serve_before=windows[0]["earliest_s"],after=end["time_s"]+end["sigma_s"],terminal=end,source=end["source"])
        note=("发布者人工时钟与终止" if tag in ("kapal","yonex","victor","petronas") else
              "AI 辅助原片时钟复核与终止" if tag.startswith(("match1_","test_match","professional_match")) else "比赛事件标记与终止复核")
        inputs=note+"。自动球心、场线、站位与手臂；每四帧留出一帧球心。"
        if conditioned:
            inputs+="对已知普通回球施加过网不等式。"
        if identifier.startswith("rgb"):
            inputs+="用原画面运动前景中心对检测点作 50% 修正，每帧仍只使用一个训练球心。"
        if identifier=="rgb-multi":
            inputs+="逐拍拟合与独立脚点初始化分别求解，按支持拍数及相同目标的训练代价择优。"
        if "challenge" in identifier:
            inputs+="敏感性实验将一段训练球心水平向左移 2 px 后重新截取原画面。原视频与手工时钟保持一致。"
        if "competing_depth_ranges" in fit:
            inputs+="逐帧范围来自同一输入的两个起点，是观测到的解差；区间未作概率覆盖率标定。"
        if identifier=="net-continued":
            inputs+="此版本在看到迭代预算耗尽之后，从同一约束问题的上次迭代点继续求解。"
        if identifier=="ground-pixel":
            inputs+="用终止小窗内的自动训练球心估计首次落地位置和误差。该小窗从常规像素拟合中移除。"
        if identifier=="passage-known_returns":
            inputs+="仅在有相邻对手触球证据的拍间强制球路穿过网柱内、网顶上方。末拍单独处理。"
        if identifier=="passage-original":
            inputs=note+"。原有固定阻力、自动脚点与鲁棒球心模型，使用原始训练掩码和 180 次预算。在确认评分后补算。"
        if "revised" in identifier:
            inputs+="在看到九拍失败后，AI 复核原片补入远端第 569 帧附近的挥拍。"
        if not fit["camera"]:
            fit=dict(fit,segment_status=[])
        result=make_variant(fit,key="depth2-"+identifier,label="深度 II · "+label,mode="assisted",inputs=inputs,
                           source=path.relative_to(ROOT).as_posix(),contacts=contacts,events=events,review=review,
                           net_rows=dict(enumerate(fit["net"])) if fit["camera"] else {})
        if "competing_depth_ranges" in fit:
            result["competingDepthRanges"]=fit["competing_depth_ranges"]
        yield result


def extra_samples():
    fresh=[("petronas","马来西亚公开赛 · BFMD","Petronas · 发布者五拍",ROOT/"data/raw/bfmd/demo_petronas.mp4")]
    for name in ("extra-match","timing-test","timing-test-professional"):
        cfg=read(ROOT/"configs/hit-events"/(name+".json"))
        for row in cfg["clips"]:
            code=row["id"].split("_",2)[-1]
            group="职业比赛 2" if name=="timing-test-professional" else ("澳大利亚 · 斜视角" if name=="extra-match" else "TrackNetV2 测试比赛 2")
            fresh.append((row["id"],group,code.replace("_","–")+" · 完整回合",ROOT/row["video"]))
    for tag,group,label,movie in fresh:
        path=DATA/("oblique" if tag!="petronas" else "recovery")/"inputs"/(tag+".json")
        if not path.is_file():
            continue
        meta=read(path)
        sample=dict(id=tag,space="court",match=group,label=label,description="比较已标记时刻下的普通录像动力学与条件过网模型。",
                    times=meta["times_s"],videoSha256=meta["video_sha256"])
        sample["variants"]=list(variants(sample))
        if sample["variants"]:
            yield sample,movie
    archive=DATA/"passage"
    if (archive/"predictions.json").is_file():
        for row in read(ROOT/"configs/depth2/broadcast-passage-sources.json")["clips"]:
            tag=row["id"]
            meta=read(archive/"inputs"/(tag+".json"))
            sample=dict(id=tag,space="court",match=row.get("match_name","常州 · 职业比赛 3"),
                        label=Path(row["video"]).stem.replace("_","–")+" · 完整回合",
                        description="在相同击球与终止时间窗下比较基本动力学与条件过网解。",
                        times=meta["times_s"],videoSha256=meta["video_sha256"])
            sample["variants"]=list(variants(sample))
            if sample["variants"]:
                yield sample,ROOT/row["video"]

"""Verify native raw heatmaps and score a frozen tracking network against released evaluation labels."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from badminton.reconstruct import ROOT, write_json, write_rows
from badminton.video_shuttle import OUTPUTS, SETTINGS, SIZE
from scripts.stage7_fetch_tracknet import DEFAULT_DIR, FILES, digest


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def verify_movie(video,stored):
    manifest=json.loads((stored/"shuttle.json").read_text(encoding="utf-8"))
    assert manifest["cache_key"]==dict(video_sha256=digest(video),settings=SETTINGS)
    assert manifest["output_sha256"]=={f:digest(stored/f) for f in OUTPUTS}
    source=cv2.VideoCapture(str(video))
    try:
        assert source.isOpened()
        w,h=int(source.get(cv2.CAP_PROP_FRAME_WIDTH)),int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n=int(source.get(cv2.CAP_PROP_FRAME_COUNT))
        assert (w,h,n)==(manifest["width"],manifest["height"],manifest["frames"])
    finally:
        source.release()
    table=rows(stored/"shuttle.csv")
    assert len(table)==n and np.all(np.diff([float(r["t_s"]) for r in table])>0)
    idx=0
    ties=0
    with np.load(stored/"shuttle-heatmaps.npz",allow_pickle=False) as maps:
        for name in sorted(maps.files):
            assert name==f"heat_{idx:08d}"
            block=maps[name]
            assert block.dtype==np.float32 and block.shape[1:]==(SIZE[1],SIZE[0])
            assert np.all((block>=0.) & (block<=1.))
            for image in block:
                row=table[idx]
                assert int(row["frame"])==idx
                # Independently compute eight-connected foreground components.
                # The upstream contour rule permits either rectangle on area ties.
                count,_,stats,_=cv2.connectedComponentsWithStats((image>.5).astype("uint8"))
                if count==1:
                    assert int(row["visible"])==0 and row["u_px"]==row["v_px"]==""
                    np.testing.assert_equal(float(row["confidence"]),float(image.max()))
                else:
                    areas=stats[1:,cv2.CC_STAT_WIDTH]*stats[1:,cv2.CC_STAT_HEIGHT]
                    choices=stats[1:][areas==areas.max()]
                    ties+=int(len(choices)>1)
                    options=[]
                    for x,y,bw,bh,_ in choices:
                        options.append((int(int(x+bw/2)*w/SIZE[0]),int(int(y+bh/2)*h/SIZE[1]),
                                        float(image[y:y+bh,x:x+bw].max())))
                    assert int(row["visible"])==1 and (int(row["u_px"]),int(row["v_px"]),float(row["confidence"])) in options
                idx+=1
    assert idx==n
    return table,manifest,ties


def evaluate(table,labels,width,height,edges):
    ref={int(r["Frame"]):r for r in rows(labels)}
    if any(i<0 or i>=len(table) for i in ref):
        raise ValueError("Reference indices fall outside the source movie")
    tp=fp=fn=tn=0
    available_truth=predicted=joint=0
    sse=0.
    gross=0
    worst=None
    bins=[dict(n=0,predicted=0,reference_visible=0,both=0,located=0,sse=0.) for _ in edges[:-1]]
    for idx,r in enumerate(table):
        if idx not in ref:
            continue
        actual=bool(int(ref[idx]["Visibility"]))
        detected=bool(int(r["visible"]))
        conf=float(r["confidence"])
        b=bins[np.searchsorted(edges[1:],conf,side="right")]
        b["n"]+=1
        b["predicted"]+=int(detected)
        b["reference_visible"]+=int(actual)
        close=False
        if actual and detected:
            error=np.array([int(r["u_px"])-float(ref[idx]["X"]),int(r["v_px"])-float(ref[idx]["Y"])])
            distance=float(error@error)
            close=np.linalg.norm(error*np.array(SIZE)/[width,height])<=4.
            b["sse"]+=distance
            b["located"]+=int(close)
            b["both"]+=1
            sse+=distance
            joint+=1
            gross+=int(distance>50**2)
            if worst is None or distance>worst["error_px"]**2:
                worst=dict(frame=idx,error_px=float(np.sqrt(distance)),confidence=conf)
        available_truth+=int(actual)
        predicted+=int(detected)
        tp+=int(close)
        fp+=int(detected and not close)
        fn+=int(actual and not close)
        tn+=int(not detected and not actual)
    for data in bins:
        data["native_px_rmse_if_both_visible"]=np.sqrt(data["sse"]/data["both"]) if data["both"] else None
        data["localized_given_detection"]=data["located"]/data["predicted"] if data["predicted"] else None
    return dict(released_frames=len(ref),missing_label_rows=len(table)-len(ref),visible_reference=available_truth,
                predicted_visible_on_labeled=predicted,both_visible=joint,located=tp,
                false_positive=fp,false_negative=fn,true_negative=tn,
                recall=tp/(tp+fn) if tp+fn else None,precision=tp/(tp+fp) if tp+fp else None,
                sum_squared_native_px=sse,native_px_rmse_if_both_visible=np.sqrt(sse/joint) if joint else None,
                jointly_visible_err_gt50px=gross,worst_jointly_visible=worst,
                confidence_bins=bins)


def pooled(data):
    def sums(fields,items):
        return {field:sum(item[field] for item in items) for field in fields}
    totals=sums(("source_frames","released_frames","visible_reference","predicted_visible_on_labeled","both_visible",
                 "located","false_positive","false_negative","sum_squared_native_px",
                 "jointly_visible_err_gt50px","elapsed_seconds"),data)
    totals["precision"]=totals["located"]/totals["predicted_visible_on_labeled"]
    totals["recall"]=totals["located"]/totals["visible_reference"]
    totals["native_px_rmse_if_both_visible"]=np.sqrt(totals["sum_squared_native_px"]/totals["both_visible"])
    totals["confidence_bins"]=[]
    for group in zip(*(row["confidence_bins"] for row in data)):
        entry=sums(("n","reference_visible","predicted","both","located","sse"),group)
        entry["localized_given_detection"]=entry["located"]/entry["predicted"] if entry["predicted"] else None
        entry["native_px_rmse_if_both_visible"]=np.sqrt(entry["sse"]/entry["both"]) if entry["both"] else None
        totals["confidence_bins"].append(entry)
    return totals


def main():
    config=json.loads((ROOT/"configs/stage7/video.json").read_text(encoding="utf-8"))
    dev="2_14_17"
    videos={dev:"data/raw/tracknetv3/Professional/match4/video/2_14_17.mp4",**config["test"]}
    cached={}
    # Seal and independently inspect every detector output before accessing
    # any test labels, which are unnecessary for raw inference.
    for key,path in videos.items():
        cached[key]=verify_movie(ROOT/path,ROOT/"data/work/stage7/auto"/key/"shuttle")
    result=dict(passed=True,architecture_revision=SETTINGS["upstream_model_commit"],asset_sha256=FILES,
                localization_criterion="Euclidean distance <= 4 pixels after scaling axes separately to 512 x 288",
                interpretation="Precision and recall count a misplaced visible detection as both FP and FN. Native RMSE includes all jointly visible detections and gross errors. Omitted reference rows are unknown.",
                confidence_edges=config["confidence_bins"],rallies={})
    assert all(digest(DEFAULT_DIR/n)==sha for n,sha in FILES.items())
    detections=[]
    for key,path in videos.items():
        video=ROOT/path
        label=video.parent.parent/"csv"/(video.stem+"_ball.csv")
        table,metadata,ties=cached[key]
        result["rallies"][key]=dict(role="development" if key==dev else "test",video_sha256=digest(video),
            labels_sha256=digest(label),detector_outputs=metadata["output_sha256"],source_frames=metadata["frames"],
            elapsed_seconds=metadata["elapsed_seconds"],device=metadata["device"],contour_ties=ties,
            **evaluate(table,label,metadata["width"],metadata["height"],result["confidence_edges"]))
        detections.extend(dict(clip=key,**r) for r in table)
    result["groups"]={key:pooled([row for name,row in result["rallies"].items() if row["role"]=="test" and name.startswith(prefix)])
                      for key,prefix in (("all_test",""),("upstream_training_fuzhou","fuzhou"),("upstream_test_bangkok","bangkok"))}
    out=ROOT/"results/stage7b/shuttle"
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"validation.json",result)
    write_rows(out/"detections.csv",detections)
    print(f"Checked {len(detections)} source frames, original sigmoid heatmaps and detection scores")


if __name__=="__main__":
    main()

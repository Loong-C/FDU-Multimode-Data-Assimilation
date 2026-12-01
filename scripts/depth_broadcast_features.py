"""Extract wrist hypotheses on reviewed hit windows, using only automatic visual inputs."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from urllib.request import urlretrieve

import cv2
import numpy as np
from scipy.special import expit

from badminton.camera import Camera
from badminton.depth_broadcast import upright_plane
from badminton.observations import ContactWindow
from badminton.rally import TerminalEvent
from badminton.real_shots import read_json
from badminton.reconstruct import ROOT, write_json
from badminton.video_players import _floor
from scripts.stage65_broadcast import selected_events

CFG = read_json(ROOT/"configs/depth-study/broadcast.json")
OUT = ROOT/"results/depth-study/broadcast"
WEIGHT = ROOT/"data/raw/depth-pose/pose.onnx"


def archive_hash(path):
    # Git stores text with LF; release checkouts can use CRLF on Windows.
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def human_events(tag):
    info = read_json(ROOT/"configs/stage7/real_events.json")[tag]
    fps = info["fps"]
    if tag.startswith("fuzhou"):
        rows = selected_events(ROOT/"data/raw/shuttleset/set3.csv", tag.split("_",1)[1], info["shuttleset_offset"])
        frames = [e["frame"] for e in rows]
        source = "ShuttleSet published manual hit times registered to clip"
    else:
        frames = info["contact_frames"]
        source = "Stage 7A original-video reviewed hit times"
    hits = [asdict(ContactWindow.from_frames(f/fps, CFG["contact_radius_frames"], fps, source)) for f in frames]
    end = info["terminal"]
    sigma = (end["review_range"][1]-end["review_range"][0])/(2*fps)
    terminal = asdict(TerminalEvent(end["kind"],end["frame"]/fps,end["source"],sigma))
    return hits, terminal, info["opening"]=="left_censored_service"


def estimate_phase(camera, frames, uv, feet, training, censored):
    """Choose between two alternating hitter sequences by distance to the projected body."""
    scores = np.zeros(2)
    proxies = []
    for j, f in enumerate(frames):
        ids = np.flatnonzero(training & np.isfinite(uv).all(axis=1) & (abs(np.arange(len(uv))-f)<=2))
        if not len(ids) or (j==0 and censored):
            proxies.append(None)
            continue
        nearest = ids[np.argmin(abs(ids-f))]
        point = uv[nearest]
        proxies.append(point.tolist())
        distance = []
        for side in (0,1):
            floor = _floor(camera,feet[f,side]) if np.isfinite(feet[f,side]).all() else None
            if floor is None:
                break
            bottom, top = camera.project([[*floor,.2],[*floor,3.4]])
            spine = top-bottom
            fraction = np.clip((point-bottom) @ spine/(spine @ spine), 0, 1)
            distance.append(min(2., np.linalg.norm(point-bottom-fraction*spine)/np.linalg.norm(spine)))
        if len(distance)==2:
            for phase in (0,1):
                scores[phase] += distance[(phase+j)%2]
    return int(np.argmin(scores)), scores.tolist(), proxies


def image_wrists(net, frame, camera, foot, cfg):
    floor = _floor(camera, foot)
    if floor is None:
        return []
    head = camera.project([*floor, cfg["crop_upright_height_m"]])
    centre = (foot+head)*.5
    width = np.linalg.norm(foot-head)*cfg["crop_scale"]
    if width < 8:
        return []
    offset = centre-width/2
    matrix = np.array([[width/256,0,offset[0]], [0,width/256,offset[1]]])
    crop = cv2.warpAffine(frame,matrix,(256,256),flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    rgb = cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    net.setInput(rgb[None,...])
    output = dict(zip(net.getUnconnectedOutLayersNames(), net.forward(net.getUnconnectedOutLayersNames())))
    landmarks, confidence = output["Identity"], output["Identity_1"]
    if float(confidence.item()) < cfg["pose_threshold"]:
        return []
    landmarks = landmarks.reshape(39,5)
    coords = landmarks[:,:2]*width/256+offset
    # A crop can include both players. Require the predicted ankle midpoint to
    # belong to this detector track before accepting shoulder/wrist pairs.
    if np.linalg.norm(coords[[27,28]].mean(axis=0)-foot) > .35*width:
        return []
    output = []
    for shoulder, wrist in ((11,15),(12,16)):
        confidence = float(expit(landmarks[[shoulder,wrist],3:5]).min())
        if confidence < cfg["joint_visibility_threshold"]:
            continue
        arm = upright_plane(camera,floor,coords[[shoulder,wrist]])
        if np.linalg.norm(arm[1]-arm[0]) > 1.1:
            continue
        output.append(dict(hand=int(wrist==16), uv=coords[wrist].tolist(), xyz=arm[1].tolist(),
                           shoulder_uv=coords[shoulder].tolist(), visibility=confidence))
    return output


def extract(tag, net):
    cache = ROOT/"data/work/stage7/auto"/tag
    archive = ROOT/"results/stage7b/rallies"/(tag+".json")
    obs = read_json(archive)["observations"]
    camera = Camera.from_dict(obs["camera"])
    with np.load(cache/"players.npz", allow_pickle=False) as detector:
        feet = detector["feet_px"]
    hits, end, censored = human_events(tag)
    times = np.array(obs["times_s"])
    frames = [int(abs(times-h["time_s"]).argmin()) for h in hits]
    view = np.array(obs["view_mask"],bool)
    phase, scores, proxies = estimate_phase(camera,frames,np.array(obs["uv"],float),feet,
                                           view & np.array(obs["fit_mask"],bool),censored)
    movie = ROOT/read_json(ROOT/"configs/stage7/video.json")["test"][tag]
    digest = sha256(movie.read_bytes()).hexdigest()
    if digest != read_json(cache/"shuttle/shuttle.json")["cache_key"]["video_sha256"]:
        raise ValueError("Detector cache belongs to a different video")
    cap = cv2.VideoCapture(str(movie))
    rows = []
    try:
        for j, f in enumerate(frames):
            side = (phase+j)%2
            floor = _floor(camera,feet[f,side]) if np.isfinite(feet[f,side]).all() and view[f] else None
            if j==0 and censored:
                floor=None
            wrists = []
            if floor is not None:
                for delta in CFG["pose_frame_offsets"]:
                    i = f+delta
                    if not (0 <= i < len(times) and view[i] and np.isfinite(feet[i,side]).all()):
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Failed to decode {movie} frame {i}")
                    wrists.extend(dict(frame=i, **w) for w in image_wrists(net,frame,camera,feet[i,side],CFG))
            rows.append(dict(frame=f,side=side,foot_xy=floor.tolist() if floor is not None else None,
                             ball_proxy_uv=proxies[j],wrists=wrists))
    finally:
        cap.release()
    return dict(video_sha256=digest, stage7b_archive_sha256=archive_hash(archive),
                players_sha256=sha256((cache/"players.npz").read_bytes()).hexdigest(),pose_sha256=CFG["pose_sha256"],
                phase_costs=scores, left_censored=censored, contacts=hits, reviewed_terminal=end, rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch-model", action="store_true")
    args=cli.parse_args()
    if args.fetch_model and not WEIGHT.is_file():
        WEIGHT.parent.mkdir(parents=True,exist_ok=True)
        part = WEIGHT.with_suffix(".download")
        urlretrieve(CFG["pose_model_url"],part)
        if sha256(part.read_bytes()).hexdigest() != CFG["pose_sha256"]:
            raise ValueError("Downloaded model checksum mismatch")
        part.replace(WEIGHT)
    if sha256(WEIGHT.read_bytes()).hexdigest()!=CFG["pose_sha256"]:
        raise ValueError("Pose model checksum mismatch")
    net=cv2.dnn.readNet(str(WEIGHT))
    (OUT/"features").mkdir(parents=True,exist_ok=True)
    for tag in CFG["rallies"]:
        features=extract(tag,net)
        write_json(OUT/"features"/(tag+".json"),features)
        print(tag, sum(bool(r["wrists"]) for r in features["rows"]),"/",len(features["rows"]),flush=True)


if __name__=="__main__":
    main()

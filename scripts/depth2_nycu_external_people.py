"""Extract ground-referenced players in fixed tiles of the first left frame, independent of shuttle labels."""

from hashlib import sha256

import cv2
import numpy as np
from scipy.special import expit

from badminton.video_players import _detector, _floor
from badminton.depth_broadcast import upright_plane
from scripts.depth2_nycu_develop import ROOT, OUT, read_json, write_json
from scripts.depth2_nycu_external_index import INDEX, RAW
from scripts.nycu_stereo6 import SourceCamera


POSE = ROOT / "data/raw/depth-pose/pose.onnx"
PEOPLE = OUT / "external-people.json"


def get_boxes(im):
    import torch
    from torchvision.ops import nms

    model, device = _detector()
    h, w = im.shape[:2]
    tiles = [(0, 0, w, h)]
    for y in (0, int(0.28 * h)):
        for x in (0, int(0.25 * w), int(0.5 * w)):
            tiles.append((x, y, x + w // 2, min(h, y + int(0.65 * h))))
    boxes, scores = [], []
    batch = [
        torch.from_numpy(cv2.cvtColor(im[y:v, x:u], cv2.COLOR_BGR2RGB))
        .permute(2, 0, 1)
        .to(device, dtype=torch.float32)
        / 255
        for x, y, u, v in tiles
    ]
    with torch.inference_mode():
        outputs = model(batch)
    for (x, y, u, v), o in zip(tiles, outputs):
        good = (o["labels"] == 1) & (o["scores"] >= 0.20)
        boxes.extend((o["boxes"][good] + o["boxes"].new_tensor([x, y, x, y])).cpu().tolist())
        scores.extend(o["scores"][good].cpu().tolist())
    if not boxes:
        return []
    keep = nms(torch.tensor(boxes), torch.tensor(scores), 0.35)
    return [(np.array(boxes[i]), float(scores[i])) for i in keep]


def pose_joints(net, im, box):
    w, h = box[2:] - box[:2]
    size = 1.35 * max(w, h)
    offset = (box[2:] + box[:2]) / 2 - size / 2
    mat = np.array([[size / 256, 0, offset[0]], [0, size / 256, offset[1]]])
    crop = cv2.warpAffine(im, mat, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    net.setInput(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0)
    names = net.getUnconnectedOutLayersNames()
    out = dict(zip(names, net.forward(names)))
    if float(out["Identity_1"].item()) < 0.35:
        return {}
    lm = out["Identity"].reshape(39, 5)
    joint = {}
    for j in (11, 12, 13, 14, 15, 16, 27, 28):
        if expit(lm[j, 3:5]).min() >= 0.50:
            joint[str(j)] = (lm[j, :2] * size / 256 + offset).tolist()
    return joint


def geometries(im, cam, net):
    candidates = []
    for box, score in get_boxes(im):
        w, h = box[2:] - box[:2]
        if h < 16 or w > 1.6 * h:
            continue
        foot = np.array([(box[0] + box[2]) / 2, box[3]])
        world = _floor(cam, foot)
        if world is None or abs(world[0]) > 5.5 or abs(world[1]) > 9.7:
            continue
        height_px = np.linalg.norm(cam.project(np.r_[world, 1.70]) - foot)
        if not 0.40 * height_px < h < 1.65 * height_px:
            continue
        joints = pose_joints(net, im, box)
        ankles = [joints[k] for k in ("27", "28") if k in joints]
        if len(ankles) == 2:
            ankle = np.mean(ankles, axis=0)
            if np.linalg.norm(ankle - foot) < 0.20 * h:
                # COCO boxes extend to soles whereas pose locates ankle joints above them.
                ankle_world = _floor(cam, ankle + [0.0, 0.025 * h])
                if ankle_world is not None and np.linalg.norm(ankle_world - world) < 1.0:
                    world = 0.5 * (ankle_world + world)
        wrists = []
        for sh, el, wr in (("11", "13", "15"), ("12", "14", "16")):
            if wr not in joints or sh not in joints:
                continue
            lifted = upright_plane(cam, world, np.array([joints[sh], joints[wr]]))
            if np.linalg.norm(lifted[1] - lifted[0]) > 1.0:
                continue
            wrists.append(dict(uv=joints[wr], xyz=lifted[1].tolist(), hand=wr))
        candidates.append(
            dict(
                xy=world.tolist(),
                foot_uv=foot.tolist(),
                box=box.tolist(),
                score=score,
                wrists=wrists,
                joints=joints,
            )
        )
    return candidates


def associate(people, uv):
    choices = []
    for p in people:
        box = np.array(p["box"])
        h = box[3] - box[1]
        torso = np.array([0.5 * (box[0] + box[2]), box[1] + 0.32 * h])
        refs = [torso] + [np.asarray(w["uv"]) for w in p["wrists"]]
        distance = min(np.linalg.norm(q - uv) for q in refs) / h
        if distance <= 1.8:
            choices.append((distance + 0.10 * (1 - p["score"]), p))
    return min(choices, key=lambda row: row[0])[1] if choices else None


def main():
    ix = read_json(INDEX)
    net = cv2.dnn.readNetFromONNX(str(POSE))
    rows = {}
    for key in ix["trials"]:
        if key in ix["excluded"]:
            continue
        p = RAW / key
        cam = SourceCamera(p / "CameraReaderL.cfg", (1440, 1080))
        cap = cv2.VideoCapture(str(p / "CameraReaderL.avi"))
        ok, im = cap.read()
        cap.release()
        if not ok:
            raise ValueError(key)
        rows[key] = geometries(im, cam, net)
    write_json(PEOPLE, dict(pose_sha=sha256(POSE.read_bytes()).hexdigest(), trials=rows))
    print("left frames with valid court player", sum(bool(v) for v in rows.values()), "/", len(rows))


if __name__ == "__main__":
    main()

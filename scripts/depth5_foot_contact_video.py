"""Inventory two existing development broadcasts and render local RGB foot sequences."""
from hashlib import sha256
import json

import cv2
import numpy as np

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
from badminton.reconstruct import write_json
from scripts.depth2_broadcast_features import source


def inspect(tag, output):
    auto,_,cache,movie = source(tag)
    features = json.loads((ROOT/"results/depth2/broadcast/features"/(tag+".json")).read_text())
    assert sha256(movie.read_bytes()).hexdigest() == features["video_sha256"]
    with np.load(cache/"players.npz") as bank:
        feet = bank["feet_px"]
    camera = Camera.from_dict(auto["camera"])
    cap = cv2.VideoCapture(str(movie))
    fps = cap.get(cv2.CAP_PROP_FPS)
    stride = max(1,round(.10*fps))
    offsets = [-4,-2,0,2,4]
    width,height = 116,78
    rows = []
    mosaic = []
    try:
        for j, hit in enumerate(features["rows"]):
            if j==0 and features["left_censored"]:
                continue
            center = hit["frame"]
            side = hit["side"]
            strip = []
            boxes = []
            for delta in offsets:
                frame = center+delta
                tile = np.full((height,width,3),36,np.uint8)
                if 0<=frame<len(feet) and np.isfinite(feet[frame,side]).all():
                    px = feet[frame,side]
                    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                    ok,image = cap.read()
                    if not ok:
                        raise RuntimeError(f"Missing RGB at {tag} frame {frame}")
                    # Original pixel scale. Keep peripheral floor and shadow cues.
                    tile = cv2.getRectSubPix(image,(width,height),(float(px[0]),float(px[1])-11))
                    centre, direction = camera.rays(px)
                    flat = centre + (0.-centre[2])/direction[2]*direction
                    high = centre + (.22-centre[2])/direction[2]*direction
                    error = max(np.linalg.norm(camera.project(x)-px) for x in (flat,high))
                    boxes.append(dict(frame=frame, on_detector_schedule=frame%stride==0 or frame==len(feet)-1,
                                      xy_if_ground_m=flat[:2].tolist(),
                                      horizontal_difference_if_air_m=float(np.linalg.norm(flat[:2]-high[:2])),
                                      maximum_pixel_reprojection_error=float(error)))
                strip.append(tile)
            label = np.full((height,75,3),28,np.uint8)
            for line,what in enumerate((f"hit {j+1}",f"f{center}","near" if side else "far")):
                cv2.putText(label,what,(3,18+19*line),cv2.FONT_HERSHEY_SIMPLEX,.47,(235,235,235),1,cv2.LINE_AA)
            mosaic.append(np.hstack([label,*strip]))
            velocities = [np.linalg.norm(np.subtract(b["xy_if_ground_m"],a["xy_if_ground_m"])) *
                          fps/(b["frame"]-a["frame"]) for a,b in zip(boxes,boxes[1:])]
            rows.append(dict(contact=j+1,center_frame=center,cached_side=side,
                             center_present=any(b["frame"]==center for b in boxes),
                             center_on_detector_schedule=(center%stride==0 or center==len(feet)-1),
                             boxes=boxes, flat_hypothesis_max_sampled_speed_m_s=max(velocities,default=None)))
    finally:
        cap.release()
    top=np.full((26,mosaic[0].shape[1],3),28,np.uint8)
    for i,offset in enumerate(offsets):
        cv2.putText(top,f"{1000*offset/fps:+.0f} ms", (78+width*i,19),cv2.FONT_HERSHEY_SIMPLEX,
                    .5,(235,235,235),1,cv2.LINE_AA)
    if not cv2.imwrite(str(output/(tag+".jpg")),np.vstack([top,*mosaic]),[cv2.IMWRITE_JPEG_QUALITY,92]):
        raise RuntimeError("Failed to write raw-crop mosaic")
    return dict(tag=tag,fps=fps,bbox_stride=stride,video_sha256=features["video_sha256"],
                input_contacts=len(features["rows"]),left_censored_skipped=int(features["left_censored"]),
                independent_contact_state_labels=0,rows=rows)


if __name__ == "__main__":
    output=ROOT/"results/depth5/foot-contact/video"
    output.mkdir(parents=True,exist_ok=True)
    tags=json.loads((ROOT/"configs/depth2/broadcast.json").read_text())["development"]
    write_json(output/"inventory.json",[inspect(tag,output) for tag in tags])

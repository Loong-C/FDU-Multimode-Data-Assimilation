"""Input separation, static-feature rejection, and plane-projection checks."""
import numpy as np

from badminton.camera import Camera
from badminton.depth2_cases import ROOT
from badminton.depth9_ground import ground_anchor, impact_fit
from badminton.reconstruct import write_json
from scripts.depth2_evaluate import read, source_digest


def main():
    base = read(ROOT/"configs/depth9/ground.json")
    config = {**base, **read(ROOT/"configs/depth9/ground-kink.json")}
    t = np.arange(25)/25.
    training = np.arange(len(t))%4 != 2
    terminal = dict(kind="ground", time_s=.48, sigma_s=.06)
    status = []
    for name, pixel in (("static", np.tile([700., 500.], (len(t), 1))),
                         ("straight", [700., 500.]+t[:, None]*[80., 240.])):
        rows = [dict(frame=i, time_s=float(t[i]), points=[dict(uv=pixel[i].tolist())]) for i in np.flatnonzero(training)]
        result = impact_fit(rows, t, pixel, training, terminal, config)
        assert result["status"] == "rejected", name
        status.append(dict(case=name, status=result["status"]))
    dt = t-.487
    pixel = np.array([700., 500.])+np.minimum(dt, 0.)[:, None]*[150., 450.]+np.maximum(dt, 0.)[:, None]*[30., -150.]
    pixel += np.minimum(dt, 0.)[:, None]**2*[-10., 30.]+np.maximum(dt, 0.)[:, None]**2*[-15., 100.]
    rows = [dict(frame=i, time_s=float(t[i]), points=[dict(uv=pixel[i].tolist())]) for i in np.flatnonzero(training)]
    result = impact_fit(rows, t, pixel, training, terminal, config)
    assert result["status"] == "accepted_motion_kink" and abs(result["time_s"]-.487) < .0041
    status.append(dict(case="known_image_kink", fitted_time_s=result["time_s"], true_time_s=.487))
    movie = read(ROOT/"results/depth9/ground/kink/fuzhou_3_02_00.json")
    camera = Camera.from_dict(movie["camera"])
    assert ground_anchor(camera, result, dict(terminal, kind="net"), config) is None
    validations = []
    for tag in base["development"]:
        record = read(ROOT/f"results/depth9/ground/kink/{tag}.json")
        assert not any(i%4 == 2 for i in record["background_frames"]+record["eligible_RGB_frames"])
        for variant in record["variants"]:
            assert not any(i%4 == 2 for i in variant["guide"]["input_frames"])
            anchor = variant["anchor"]
            if anchor is not None:
                assert record["terminal"]["kind"] == "ground" and variant["shift_px"] == [0, 0]
                assert not any(i%4 == 2 for i in anchor["source_frames"])
                assert anchor["fit_frames_to_remove"] == anchor["source_frames"]
                projection_error = float(np.linalg.norm(Camera.from_dict(record["camera"]).project(anchor["xyz_m"])-anchor["uv"]))
                assert projection_error < 1e-9
                eigenvalues = np.linalg.eigvalsh(anchor["covariance_xyz_m2"])
                assert eigenvalues.min() > 0
                validations.append(dict(tag=tag, projection_roundtrip_error_px=projection_error,
                    minimum_covariance_eigenvalue_m2=float(eigenvalues.min()), source_frames=anchor["source_frames"]))
    files = ["badminton/depth9_ground.py", "scripts/depth9_ground_verify.py", "configs/depth9/ground.json",
             "configs/depth9/ground-kink.json", "results/depth9/ground/kink/fuzhou_3_02_00.json",
             "results/depth9/ground/kink/fuzhou_3_07_05.json"]
    write_json(ROOT/"results/depth9/ground/verification.json", dict(synthetic_image_checks=status,
        real_input_checks=validations, net_terminal_rejected=True, source_hashes={s:source_digest(ROOT/s) for s in files},
        scope="Software and input-split checks, not independent 3D accuracy or calibrated uncertainty verification."))


if __name__ == "__main__":
    main()

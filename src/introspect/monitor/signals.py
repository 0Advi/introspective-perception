"""Cheap per-frame signals for the PRELIMINARY failure monitor.

Computed from the detector output (all detections with conf >= the detector threshold), the image the
detector saw, and the ego speed, so the same code runs live and on stored episodes.
"""
import cv2
import numpy as np

FEATURES = ["n_det", "n_uncertain", "max_conf", "mean_conf", "top3_conf", "conf_entropy", "centre_max_conf",
            "brightness", "contrast", "log_sharpness", "saturated_frac", "dark_frac", "speed"]
DETECTOR_ONLY = ["n_det", "n_uncertain", "max_conf", "mean_conf", "top3_conf", "conf_entropy", "centre_max_conf",
                 "speed"]


def frame_signals(boxes, confs, img, speed: float) -> list:
    """`boxes` (N, 4) xyxy pixels, `confs` (N,), `img` BGR uint8 as given to the detector, speed in m/s."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    confs = np.asarray(confs, np.float64).reshape(-1)
    H, W = img.shape[:2]
    conf = np.sort(confs)[::-1]
    strong = conf[conf >= 0.25]
    p = np.clip(conf, 1e-4, 1 - 1e-4)
    ent = float(np.mean(-p * np.log(p) - (1 - p) * np.log(1 - p))) if len(p) else 0.0
    centre = [c for (x1, y1, x2, y2), c in zip(boxes, confs)
              if abs((x1 + x2) / 2 - W / 2) < 0.2 * W and y2 > 0.45 * H]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return [
        len(strong), int(((conf >= 0.1) & (conf < 0.25)).sum()),
        float(conf[0]) if len(conf) else 0.0, float(conf.mean()) if len(conf) else 0.0,
        float(conf[:3].mean()) if len(conf) else 0.0, ent, float(max(centre, default=0.0)),
        float(g.mean() / 255), float(g.std() / 255), float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var())),
        float((g > 250).mean()), float((g < 20).mean()), float(speed),
    ]


def detection_signals(dets, img, speed: float) -> list:
    """Same, from a list of `Detection`s (live)."""
    return frame_signals([d.box for d in dets], [d.conf for d in dets], img, speed)


def episode_signals(ep, i: int, img) -> list:
    """Same, for frame i of a stored `Episode` (img = ep.image(i))."""
    d = ep.frame_dets(i)
    return frame_signals(d["box"], d["conf"], img, float(ep.frames["speed"][i]))

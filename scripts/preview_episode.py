"""Drive one episode under a condition schedule and write an annotated video.

    uv run python scripts/preview_episode.py --seed 905 --ramp fog:0.9 --steps 250
    uv run python scripts/preview_episode.py --seed 905 --constant night:0.6,rain:0.4

Overlay: green = detected GT, red = missed GT in the braking zone, orange = missed elsewhere,
magenta = phantom in the braking zone, thin blue = other detections. Header shows levels and labels.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from introspect.corrupt import Corruptor, Schedule, Segment
from introspect.labels.failure import LabelConfig, detectable, label_frame
from introspect.perception.detector import Detector
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig

ROOT = Path(__file__).resolve().parent.parent


def parse_levels(s):
    return {k: float(v) for k, v in (kv.split(":") for kv in s.split(","))} if s else {}


def draw(img, frame, dets, lab, levels, cfg):
    vis = img.copy()
    det_on_gt = set()
    for o in frame.objects:
        if not detectable(o, cfg):
            continue
        hit = lab["hits"].get(o.obj_id, (False, 0))[0]
        col = (0, 200, 0) if hit else (0, 0, 255) if o.obj_id in lab["missed"] else (0, 140, 255)
        x1, y1, x2, y2 = map(int, o.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis, f"{o.dist:.0f}m", (x1, max(10, y1 - 3)), 0, 0.4, col, 1)
    for j, d in enumerate(dets):
        if d.conf < cfg.det_conf:
            continue
        x1, y1, x2, y2 = map(int, d.box)
        col, w = ((255, 0, 255), 2) if j in lab["phantoms"] else ((255, 140, 0), 1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, w)
    bar = np.zeros((44, vis.shape[1], 3), np.uint8)
    lv = " ".join(f"{k}={v:.2f}" for k, v in levels.items()) or "clear"
    status = "FAILURE" if lab["failure"] else "ok"
    cv2.putText(bar, f"t={frame.t:3d}  v={frame.ego.speed:4.1f} m/s  zone={lab['zone']:4.1f} m  [{lv}]",
                (6, 16), 0, 0.45, (255, 255, 255), 1)
    cv2.putText(bar, f"{status}  missed={len(lab['missed'])} phantoms={len(lab['phantoms'])} "
                     f"relevant={lab['n_relevant']}", (6, 36), 0, 0.45,
                (80, 80, 255) if lab["failure"] else (120, 255, 120), 1)
    return np.vstack([bar, vis])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=905)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--ramp", default="", help="effect:level,... ramped in over steps 60-160")
    ap.add_argument("--constant", default="", help="effect:level,... for the whole episode")
    ap.add_argument("--speed", type=float, default=50.0, help="ego cruise speed, km/h")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    segs = [Segment(e, 0, 0, lv) for e, lv in parse_levels(args.constant).items()]
    segs += [Segment(e, 60, 160, lv) for e, lv in parse_levels(args.ramp).items()]
    schedule = Schedule(segs, {"sun_uv": (0.62, 0.32), "angle_deg": 0.0})
    name = args.out or f"preview_s{args.seed}_{(args.ramp or args.constant or 'clear').replace(':', '').replace(',', '_')}"
    out = ROOT / "data" / "previews" / f"{name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    det, cor, cfg = Detector(), Corruptor(), LabelConfig()
    writer, fails = None, []
    with MetaDriveBackend(MetaDriveConfig(ego_speed_kmh=args.speed, traffic_density=0.3), rng_seed=args.seed) as sim:
        frame = sim.reset(args.seed)
        for t in range(args.steps):
            frame = sim.step()
            levels = schedule.levels(t)
            img = cor(frame.rgb, frame.depth, levels, rng=np.random.default_rng(t), **schedule.ctx)
            dets = det(img)
            lab = label_frame(frame, dets, cfg)
            fails.append(lab["failure"])
            vis = draw(img, frame, dets, lab, levels, cfg)
            if writer is None:
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            if t in (40, 120, 200):
                cv2.imwrite(str(out.with_name(f"{name}_t{t}.jpg")), vis)
    writer.release()
    f = np.array(fails)
    print(f"wrote {out.relative_to(ROOT)}: failure rate {f.mean():.3f} "
          f"(first 60 steps {f[:60].mean():.3f}, after ramp {f[160:].mean() if len(f) > 160 else float('nan'):.3f})")


if __name__ == "__main__":
    main()

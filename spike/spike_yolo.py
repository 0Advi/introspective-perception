"""Week-1 feasibility spike: does a frozen YOLOv8n see MetaDrive objects well enough?

Go criterion (IMPLEMENTATION_PLAN.md): recall >= 0.5 on braking-zone objects in clear conditions.
Also checks that synthetic fog/night actually degrade detection (the premise of the project)
and measures per-frame latency on this machine.

Run (needs window-server access, so not inside a sandbox):
    uv run python spike/spike_yolo.py [--seeds 4] [--steps 300]
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import introspect.sim.macos_compat  # noqa: F401  (must precede MetaDriveEnv creation)
import numpy as np
import torch
from introspect.sim.sensors import CpuDepthCamera
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.policy.idm_policy import IDMPolicy
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "spike" / "out"
W, H = 640, 360
VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO car, motorcycle, bus, truck
PERSON_CLASSES = {0}
DET_CONF = 0.25
IOU_MATCH = 0.5
T_REACT, DECEL, ZONE_FLOOR = 1.0, 4.0, 10.0  # braking zone d = v*t_r + v^2/(2a), at least ZONE_FLOOR m
LANE_HALF = 2.5  # m, ego-lane corridor half-width (camera x)


# ---------- conditions (quick versions; the real ones go in introspect/corrupt) ----------
def fog(img, depth, beta=0.06, airlight=200):
    t = np.exp(-beta * np.minimum(depth, 1000.0))[..., None]
    return (img * t + airlight * (1 - t)).astype(np.uint8)


def night(img, depth, gain=0.35, gamma=1.3, noise=5.0, rng=np.random.default_rng(0)):
    x = (img / 255.0) ** gamma * gain
    x = x * 255 + rng.normal(0, noise, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


CONDITIONS = {"clear": lambda i, d: i, "fog": fog, "night": night}


# ---------- ground truth ----------
def intrinsics(lens):
    hfov, vfov = lens.getFov()
    return W / 2 / math.tan(math.radians(hfov) / 2), H / 2 / math.tan(math.radians(vfov) / 2)


def gt_boxes(engine, ego, cam_np, lens, depth):
    """Project every vehicle/pedestrian's oriented bounds into the image, with depth-based occlusion."""
    fx, fy = intrinsics(lens)
    out = []
    for obj in engine.get_objects().values():
        if obj is ego:
            continue
        if isinstance(obj, BaseVehicle):
            kind = "vehicle"
        elif isinstance(obj, Pedestrian):
            kind = "person"
        else:
            continue
        bounds = body_bounds(obj)
        if bounds is None:
            continue
        lo, hi = bounds
        corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        cam_pts = np.array([tuple(cam_np.getRelativePoint(obj.origin, _p3(c))) for c in corners])
        fwd = cam_pts[:, 1]
        if fwd.max() < 1.0:
            continue
        fwd_c = np.maximum(fwd, 0.5)
        u = W / 2 + fx * cam_pts[:, 0] / fwd_c
        v = H / 2 - fy * cam_pts[:, 2] / fwd_c
        x1, x2 = np.clip([u.min(), u.max()], 0, W - 1)
        y1, y2 = np.clip([v.min(), v.max()], 0, H - 1)
        if x2 - x1 < 4 or y2 - y1 < 8:
            continue
        near, far = max(fwd.min(), 0.5), fwd.max()
        patch = depth[int(y1):int(y2) + 1, int(x1):int(x2) + 1]
        visible = float(((patch > near - 1.0) & (patch < far + 1.0)).mean())
        if visible < 0.25:
            continue
        centre = cam_pts.mean(axis=0)
        out.append(dict(kind=kind, box=(x1, y1, x2, y2), dist=float(near), lat=float(centre[0]),
                        height_px=float(y2 - y1), visible=visible))
    return out


def body_bounds(obj):
    """Oriented bounds in the object's own frame, from the body model down to the ground.

    Wheel nodes are skipped: on some MetaDrive models (LVehicle) they report bounds ~2 m wide.
    """
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for child in obj.origin.getChildren():
        if child.getName() == "wheel":
            continue
        b = child.getTightBounds(obj.origin)
        if b:
            lo, hi = np.minimum(lo, tuple(b[0])), np.maximum(hi, tuple(b[1]))
    if not np.isfinite(lo).all():
        return None
    lo[2] = min(lo[2], -obj.origin.getZ())  # ground plane is z=0 in world
    return lo, hi


def _p3(c):
    from panda3d.core import Point3
    return Point3(*c)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(gts, dets):
    """Greedy IoU matching; class must agree (vehicle vs person)."""
    used = set()
    for g in sorted(gts, key=lambda g: g["dist"]):
        best, best_j = 0.0, None
        for j, d in enumerate(dets):
            if j in used or d["kind"] != g["kind"]:
                continue
            o = iou(g["box"], d["box"])
            if o > best:
                best, best_j = o, j
        g["hit"] = best >= IOU_MATCH
        g["iou"] = best
        if g["hit"]:
            used.add(best_j)
    return [d for j, d in enumerate(dets) if j not in used]


def detect(model, img):
    r = model.predict(img, device="mps", conf=DET_CONF, imgsz=640, verbose=False)[0]
    dets = []
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        c = int(c)
        kind = "vehicle" if c in VEHICLE_CLASSES else "person" if c in PERSON_CLASSES else None
        if kind:
            dets.append(dict(kind=kind, box=(x1, y1, x2, y2), conf=s))
    return dets


def braking_zone(v):
    return max(v * T_REACT + v * v / (2 * DECEL), ZONE_FLOOR)


# ---------- scene setup ----------
def spawn_pedestrians(env, rng, n=4):
    ego = env.agent
    fwd = np.array(ego.heading)  # unit vector; lanes near spawn are too short to place along
    left = np.array([-fwd[1], fwd[0]])
    for _ in range(n):
        pos = np.array(ego.position) + fwd * rng.uniform(15, 70) + left * rng.choice([-1, 1]) * rng.uniform(0.0, 4.5)
        env.engine.spawn_object(Pedestrian, position=pos.tolist(),
                                heading_theta=ego.heading_theta + rng.uniform(-3.14, 3.14),
                                random_seed=int(rng.integers(1 << 30)))


def draw(img, gts, dets, phantoms):
    vis = img.copy()
    for g in gts:
        col = (0, 200, 0) if g.get("hit") else (0, 0, 255)
        x1, y1, x2, y2 = map(int, g["box"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis, f"{g['kind'][0]} {g['dist']:.0f}m", (x1, max(10, y1 - 3)), 0, 0.4, col, 1)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        col = (0, 165, 255) if d in phantoms else (255, 120, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=3, help="evaluate every n-th step")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)

    model = YOLO(str(ROOT / "models" / "yolov8n.pt"))
    rng = np.random.default_rng(0)
    env = MetaDriveEnv(dict(
        num_scenarios=args.seeds, start_seed=100, traffic_density=0.3, map=5,
        agent_policy=IDMPolicy, image_observation=True, use_render=False,
        vehicle_config=dict(image_source="rgb_camera"),
        sensors={"rgb_camera": (RGBCamera, W, H), "depth_camera": (CpuDepthCamera, W, H)},
        crash_vehicle_done=False, crash_object_done=False, out_of_road_done=False, horizon=args.steps + 5,
        show_interface=False, show_logo=False, show_fps=False, log_level=50,
    ))
    records, lat_det, lat_step, saved = [], [], [], 0
    try:
        for seed in range(100, 100 + args.seeds):
            if env.engine is not None:  # MetaDrive refuses to reset with our pedestrians still alive
                env.engine.clear_objects(lambda o: isinstance(o, Pedestrian), force_destroy=True)
            env.reset(seed=seed)
            spawn_pedestrians(env, rng)
            rgb_cam = env.engine.get_sensor("rgb_camera")
            depth_cam = env.engine.get_sensor("depth_camera")
            for step in range(args.steps):
                t0 = time.perf_counter()
                env.step([0, 0])
                lat_step.append(time.perf_counter() - t0)
                if step % args.every or step < 10:
                    continue
                if step % 60 == 0:
                    spawn_pedestrians(env, rng, n=2)
                img = rgb_cam.perceive(to_float=False)[..., :3].copy()
                depth = depth_cam.perceive()[..., 0]
                ego = env.agent
                v = float(ego.speed)
                zone = braking_zone(v)
                gts = gt_boxes(env.engine, ego, rgb_cam.cam, rgb_cam.lens, depth)
                for cond, fn in CONDITIONS.items():
                    cimg = fn(img, depth)
                    t0 = time.perf_counter()
                    dets = detect(model, cimg)
                    lat_det.append(time.perf_counter() - t0)
                    gcopy = [dict(g) for g in gts]
                    phantoms = match(gcopy, dets)
                    for g in gcopy:
                        g["in_zone"] = abs(g["lat"]) < LANE_HALF and g["dist"] < zone
                        records.append(dict(seed=seed, step=step, cond=cond, speed=v, zone=zone, **g))
                    for d in phantoms:
                        cx, by = (d["box"][0] + d["box"][2]) / 2, d["box"][3]
                        records.append(dict(seed=seed, step=step, cond=cond, kind=d["kind"], phantom=True,
                                            conf=d["conf"], bottom_y=by, centre_x=cx))
                    if saved < 40 and gts and step % 15 == 0:
                        cv2.imwrite(str(OUT / "frames" / f"s{seed}_t{step:03d}_{cond}.jpg"),
                                    draw(cimg, gcopy, dets, phantoms))
                        saved += cond == "night"
            print(f"seed {seed}: {len(records)} records so far", flush=True)
    finally:
        env.close()

    summary = summarise(records, lat_det, lat_step)
    (OUT / "spike_summary.json").write_text(json.dumps(summary, indent=2))
    with open(OUT / "spike_records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, default=lambda o: o.item()) + "\n")
    print(json.dumps(summary, indent=2))


def summarise(records, lat_det, lat_step):
    def recall(rows):
        return (round(sum(r["hit"] for r in rows) / len(rows), 3), len(rows)) if rows else (None, 0)

    gts = [r for r in records if not r.get("phantom")]
    s = {"latency_ms": {
        "sim_step_median": round(1000 * float(np.median(lat_step)), 1),
        "yolo_mps_median": round(1000 * float(np.median(lat_det)), 1),
        "yolo_mps_p95": round(1000 * float(np.percentile(lat_det, 95)), 1)},
        "torch": torch.__version__, "recall": {}}
    for cond in CONDITIONS:
        rows = [r for r in gts if r["cond"] == cond]
        entry = {}
        for kind in ("vehicle", "person"):
            k = [r for r in rows if r["kind"] == kind]
            entry[kind] = {
                "all_visible": recall(k),
                "within_50m": recall([r for r in k if r["dist"] < 50]),
                "ego_lane_40m": recall([r for r in k if abs(r["lat"]) < LANE_HALF and r["dist"] < 40]),
                "braking_zone": recall([r for r in k if r["in_zone"]]),
            }
        entry["phantoms_per_frame"] = round(
            sum(1 for r in records if r.get("phantom") and r["cond"] == cond)
            / max(1, len({(r["seed"], r["step"]) for r in rows})), 3)
        s["recall"][cond] = entry
    return s


if __name__ == "__main__":
    main()

import sys, cv2, numpy as np
from introspect.sim.hazards import HazardEvent
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig, is_wreck
from introspect.labels.failure import LabelConfig, braking_distance, detectable, relevant, label_frame
from introspect.perception.detector import Detector
det, cfg = Detector(), LabelConfig()
st = dict(placed=0, events=0, pre_hidden=0, pre_visible=0, rel_frames=0, rel_missed=0, failure_frames=0, frames=0, wrecks=0, released=0)
saved_curve = False
with MetaDriveBackend(MetaDriveConfig(pedestrians_on_reset=0, pedestrian_respawn_every=0), rng_seed=3) as sim:
    for seed in [int(a) for a in sys.argv[1:]]:
        ev = [HazardEvent("occluded_stepout", t, {"car_ahead": 55.0, "lateral": 3.5 * (-1) ** k, "trigger_time": 2.6,
                                                  "speed": 2.0, "truck": k % 2 == 1}) for k, t in enumerate((15, 95, 175))]
        sim.reset(seed, hazards=ev, ego_speed_kmh=45)
        released = set()
        for t in range(260):
            f = sim.step(); st["frames"] += 1
            for h in f.info["hazards"]:
                if h["kind"] == "occluded_stepout": st["events"] += 1; st["placed"] += bool(h.get("placed"))
                if h["kind"] == "occluded_go": released.add(h["obj_id"]); st["released"] += 1
            d = det(f.rgb); lab = label_frame(f, d, cfg); st["failure_frames"] += lab["failure"]
            zone = braking_distance(f.ego.speed, cfg)
            for o in f.objects:
                if o.hazard != "occluded_stepout" or o.dist > 60: continue
                if o.obj_id not in released and o.dist < 45:
                    st["pre_hidden" if not detectable(o, cfg) else "pre_visible"] += 1
                if detectable(o, cfg) and relevant(o, zone, cfg):
                    st["rel_frames"] += 1; st["rel_missed"] += o.obj_id in lab["missed"]
            if not saved_curve and f.route is not None and abs(f.route[min(20, len(f.route) - 1), 0]) > 8:
                img = f.rgb.copy(); Kx = f.intrinsics
                for x, y, s in f.route:
                    if y < 3: continue
                    u, v = int(Kx.cx + Kx.fx * x / y), int(Kx.cy + Kx.fy * 1.5 / y)  # camera ~1.5 m above ground
                    cv2.circle(img, (u, v), 2, (0, 255, 255), -1)
                for o in f.objects:
                    if o.box and o.route_s is not None and o.route_s < 80:
                        x1, y1, x2, y2 = map(int, o.box); col = (0, 0, 255) if abs(o.lane_lat) <= 2 else (200, 200, 200)
                        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(img, f"lat_cam {o.lat:.1f} lane {o.lane_lat:.1f}", (x1, max(10, y1 - 3)), 0, 0.35, col, 1)
                cv2.imwrite(f"spike/out/curve_route_{seed}_{t}.jpg", img); saved_curve = True
            if is_wreck(f): st["wrecks"] += 1; break
print(st)

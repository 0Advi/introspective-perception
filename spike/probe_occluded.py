import sys, cv2, numpy as np
from introspect.sim.hazards import HazardEvent
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig, is_wreck
from introspect.labels.failure import LabelConfig, braking_distance, detectable, in_zone, label_frame
from introspect.perception.detector import Detector
det, cfg = Detector(), LabelConfig()
stats = dict(events=0, placed=0, released=0, hidden_frames=0, vis_frames=0, zone_frames=0, missed_zone=0, wrecks=0)
with MetaDriveBackend(MetaDriveConfig(pedestrians_on_reset=0, pedestrian_respawn_every=0), rng_seed=3) as sim:
    for seed in [int(a) for a in sys.argv[1:]]:
        ev = [HazardEvent("occluded_stepout", t, {"car_ahead": 55.0, "lateral": 3.5 * (-1) ** k, "trigger_time": 2.5,
                                                  "speed": 2.0, "truck": k % 2 == 1}) for k, t in enumerate((15, 95, 175))]
        sim.reset(seed, hazards=ev, ego_speed_kmh=45)
        saved = 0
        for t in range(260):
            f = sim.step()
            for h in f.info["hazards"]:
                if h["kind"] == "occluded_stepout": stats["events"] += 1; stats["placed"] += bool(h.get("placed"))
                if h["kind"] == "occluded_go": stats["released"] += 1
            ped = [o for o in f.objects if o.hazard == "occluded_stepout" and o.dist < 60]
            if not ped: continue
            o = ped[0]
            stats["hidden_frames"] += o.box is None; stats["vis_frames"] += o.box is not None
            if detectable(o, cfg) and in_zone(o.dist, o.lat, braking_distance(f.ego.speed, cfg), cfg):
                stats["zone_frames"] += 1
                d = det(f.rgb); lab = label_frame(f, d, cfg)
                stats["missed_zone"] += o.obj_id in lab["missed"]
            if saved < 6 and t % 3 == 0 and o.dist < 40:
                img = f.rgb.copy()
                for q in f.objects:
                    if q.hazard and q.box:
                        x1, y1, x2, y2 = map(int, q.box); cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
                        cv2.putText(img, f"{q.hazard} vis={q.visibility:.2f}", (x1, max(10, y1 - 3)), 0, 0.35, (0, 0, 255), 1)
                cv2.putText(img, f"seed {seed} t={t} ped {o.dist:.0f}m lat {o.lat:.1f} visible={o.box is not None}", (5, 15), 0, 0.45, (255, 255, 255), 1)
                cv2.imwrite(f"spike/out/occl_{seed}_t{t:03d}.jpg", img); saved += 1
            if is_wreck(f): stats["wrecks"] += 1; break
print(stats)

import sys, cv2, numpy as np
from introspect.sim.hazards import HazardEvent
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig
from introspect.labels.failure import LabelConfig, braking_distance, detectable, in_zone
cfg = LabelConfig(t_react=1.5)
seeds = [int(a) for a in sys.argv[1:]] or [910, 911, 912]
with MetaDriveBackend(MetaDriveConfig(), rng_seed=1) as sim:
    for seed in seeds:
        ev = [HazardEvent("stalled_car", 10, {"after_bend": 10.0})] + [
              HazardEvent("ped_stepout", t, {"lead_time": 3.5, "speed": 1.5, "lateral": 5.0 * (-1) ** i}) for i, t in enumerate((40, 110, 180))]
        sim.reset(seed, hazards=ev)
        speeds, occ, haz_in_zone, saved, end = [], 0, 0, 0, "ok"
        for t in range(1, 301):
            f = sim.step()
            for h in f.info["hazards"]: print(f"  {seed} t={t} {h['kind']}: {h.get('placed')} ahead={h.get('ahead_m')} bend={h.get('after_bend')}")
            zone = braking_distance(f.ego.speed, cfg); speeds.append(f.ego.speed)
            rel = [o for o in f.objects if detectable(o, cfg) and in_zone(o.dist, o.lat, zone, cfg)]
            occ += bool(rel); haz_in_zone += any(o.hazard for o in rel)
            vis_h = [o for o in f.objects if o.hazard and o.box and o.dist < 50]
            if vis_h and saved < 4 and t % 6 == 0:
                img = f.rgb.copy()
                for o in vis_h:
                    x1, y1, x2, y2 = map(int, o.box); cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(img, f"{o.hazard} {o.dist:.0f}m", (x1, max(10, y1 - 3)), 0, 0.4, (0, 0, 255), 1)
                cv2.imwrite(f"spike/out/hazard_{seed}_t{t}.jpg", img); saved += 1
            if f.ego.crashed and (f.ego.collision != "human" or f.ego.speed > 2):
                end = f"WRECK {f.ego.collision} at t={t} v={f.ego.speed:.1f}"; break
        s = np.array(speeds)
        print(f"{seed}: {end}; speed p10/50/90 {np.percentile(s, [10, 50, 90]).round(1)}, zone occupied {occ / len(s):.2f}, hazard in zone {haz_in_zone / len(s):.2f}")

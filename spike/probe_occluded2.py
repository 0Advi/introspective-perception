import sys, numpy as np
from introspect.sim.hazards import HazardEvent
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig, is_wreck
from introspect.labels.failure import LabelConfig, detectable, match, Detection
from introspect.perception.detector import Detector
det, cfg = Detector(), LabelConfig()
rows = []
with MetaDriveBackend(MetaDriveConfig(pedestrians_on_reset=0, pedestrian_respawn_every=0), rng_seed=3) as sim:
    for seed in [int(a) for a in sys.argv[1:]]:
        ev = [HazardEvent("occluded_stepout", t, {"car_ahead": 55.0, "lateral": 3.5 * (-1) ** k, "trigger_time": 3.0,
                                                  "speed": 2.0, "truck": k % 2 == 1}) for k, t in enumerate((15, 95, 175))]
        sim.reset(seed, hazards=ev, ego_speed_kmh=45)
        for t in range(260):
            f = sim.step()
            for o in f.objects:
                if o.hazard == "occluded_stepout" and o.box and o.dist < 50 and detectable(o, cfg):
                    hits, ious, _ = match([o], det(f.rgb), cfg)
                    rows.append((o.visibility, o.dist, abs(o.lat), hits[0], ious[0], o.box[3] - o.box[1]))
            if is_wreck(f): break
r = np.array(rows, dtype=float)
print("frames", len(r))
for lo, hi in [(0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
    m = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if m.any(): print(f"vis {lo:.1f}-{hi:.1f}: n={m.sum():3d} recall={r[m, 3].mean():.2f} mean IoU={r[m, 4].mean():.2f} |lat| {r[m, 2].mean():.1f} m dist {r[m, 1].mean():.0f} m")

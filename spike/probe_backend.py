import time, cv2, numpy as np
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig
out = "spike/out"
with MetaDriveBackend(MetaDriveConfig(traffic_density=0.3)) as sim:
    f = sim.reset(100)
    ts = []
    for i in range(150):
        t0 = time.perf_counter(); f = sim.step(); ts.append(time.perf_counter() - t0)
        if i in (60, 149):
            vis = f.rgb.copy()
            for o in f.objects:
                x1, y1, x2, y2 = map(int, o.amodal_box); cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 1)
                if o.box:
                    x1, y1, x2, y2 = map(int, o.box); cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    cv2.putText(vis, f"{o.kind[0]}{o.dist:.0f} v{o.visibility:.2f}", (x1, max(9, y1 - 2)), 0, 0.35, (0, 220, 0), 1)
            m = np.zeros_like(vis); m[f.instance >= 0] = (255, 255, 0)
            cv2.imwrite(f"{out}/backend_t{i}.jpg", np.vstack([vis, cv2.addWeighted(f.rgb, 0.5, m, 0.5, 0)]))
    print("step ms median", round(1000 * np.median(ts)), "speed m/s", round(f.ego.speed, 1), "route", round(f.ego.route_completion, 3))
    vis_objs = [o for o in f.objects if o.box]
    print("objects", len(f.objects), "with visible px", len(vis_objs), [(o.kind, round(o.dist), o.visible_px, round(o.visibility, 2)) for o in vis_objs][:10])

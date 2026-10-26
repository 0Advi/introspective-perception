import pickle, cv2, numpy as np
from introspect.labels.failure import LabelConfig, label_frame, detectable
from introspect.perception.detector import Detector
frames = pickle.load(open("data/calib/frames_900_903.pkl", "rb"))
det, cfg = Detector(), LabelConfig()
n = 0
for i, f in enumerate(frames):
    f.depth = f.depth.astype(np.float32); ds = det(f.rgb); lab = label_frame(f, ds, cfg)
    if not lab["missed"] or n >= 3 or i % 7: continue
    vis = f.rgb.copy()
    for o in f.objects:
        if o.box is None: continue
        col = (0, 0, 255) if o.obj_id in lab["missed"] else (0, 200, 0)
        x1,y1,x2,y2 = map(int, o.box); cv2.rectangle(vis,(x1,y1),(x2,y2),col,2)
        a = list(map(int, o.amodal_box)); cv2.rectangle(vis,(a[0],a[1]),(a[2],a[3]),(0,255,255),1)
        cv2.putText(vis, f"{o.obj_id[:4]} {o.dist:.1f}m v{o.visibility:.2f}", (x1, max(9,y1-2)), 0, 0.35, col, 1)
    for d in ds:
        x1,y1,x2,y2 = map(int, d.box); cv2.rectangle(vis,(x1,y1),(x2,y2),(255,120,0),1)
    cv2.imwrite(f"spike/out/diag_{i}.jpg", vis); print(i, f.info, "speed", round(f.ego.speed,1), "crashed", f.ego.crashed); n += 1

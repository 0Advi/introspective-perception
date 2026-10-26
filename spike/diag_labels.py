import pickle, collections, numpy as np
from introspect.labels.failure import LabelConfig, label_frame, detectable, in_zone
from introspect.labels.geometry import iou
from introspect.perception.detector import Detector
frames = pickle.load(open("data/calib/frames_900_903.pkl", "rb"))
det, cfg = Detector(), LabelConfig()
stats = collections.Counter(); miss_rows = []; ph_rows = []
for f in frames:
    f.depth = f.depth.astype(np.float32)
    ds = det(f.rgb); lab = label_frame(f, ds, cfg)
    stats["frames"] += 1; stats["fail"] += lab["failure"]; stats["miss_frames"] += bool(lab["missed"]); stats["ph_frames"] += bool(lab["phantoms"])
    byid = {o.obj_id: o for o in f.objects}
    for oid in lab["missed"]:
        o = byid[oid]; miss_rows.append((o.kind, round(o.dist,1), round(o.lat,1), round(lab["hits"][oid][1],2), round(o.visibility,2), int(o.box[3]-o.box[1]), round(f.ego.speed,1)))
    for j in lab["phantoms"]:
        d = ds[j]; ph_rows.append((d.kind, round(d.conf,2), tuple(int(v) for v in d.box)))
print(stats)
print("speeds", np.percentile([f.ego.speed for f in frames], [10,50,90]).round(1), "crashed frac", np.mean([f.ego.crashed for f in frames]))
print("missed (kind, dist, lat, bestIoU, vis, h_px, v):"); [print(" ", r) for r in miss_rows[:25]]
print("best IoU dist of misses:", np.histogram([r[3] for r in miss_rows], bins=[0,.1,.3,.5])[0])
print("phantoms:"); [print(" ", r) for r in ph_rows[:15]]

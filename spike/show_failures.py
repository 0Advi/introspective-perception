import sys, cv2, numpy as np
from introspect.data.episode_io import Episode, list_episodes, KINDS, HAZARDS
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
eps = [Episode.load(p) for p in list_episodes("data/pilot", sys.argv[1])]
cands = [(e, i) for e in eps for i in np.nonzero(e.frames["failure"])[0]]
for e, i in [cands[j] for j in rng.choice(len(cands), 4, replace=False)]:
    img = e.image(i); r = e.frames[i]
    for o in e.frame_objects(i):
        if np.isnan(o["box"]).any(): continue
        col = (0, 0, 255) if o["missed"] else (0, 200, 0) if o["hit"] else (160, 160, 160)
        x1, y1, x2, y2 = map(int, o["box"]); cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if o["missed"] else 1)
        tag = HAZARDS[o["hazard"]] or KINDS[o["kind"]]
        cv2.putText(img, f"{tag} {o['dist']:.0f}m", (x1, max(10, y1 - 3)), 0, 0.4, col, 1)
    for d in e.frame_dets(i):
        if d["conf"] < 0.25: continue
        x1, y1, x2, y2 = map(int, d["box"]); cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255) if d["phantom"] else (255, 140, 0), 1)
    lv = {k[3:]: round(float(r[k]), 2) for k in r.dtype.names if k.startswith("lv_") and r[k] > 0}
    cv2.putText(img, f"seed {e.meta['seed']} t={r['t']} v={r['speed']:.1f} zone={r['zone']:.0f}m {lv}", (5, 15), 0, 0.45, (255, 255, 255), 1)
    out = f"spike/out/fail_{e.meta['split']}_{e.meta['seed']}_{r['t']}.jpg"; cv2.imwrite(out, img); print(out)

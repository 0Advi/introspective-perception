"""Helpers shared by the live worker and the replay API: overlay payloads and hazard parameters.

Overlay payloads are plain JSON (pixel boxes + status); the browser draws them on a canvas so live
and replay look the same.
"""
import numpy as np

from introspect.labels.failure import LabelConfig, detectable
from introspect.sim.hazards import HazardConfig, HazardEvent

CAM_HEIGHT = 1.5  # m, MetaDrive's DEFAULT_SENSOR_OFFSET z (camera pitch is 0)
EFFECT_NAMES = ("fog", "rain", "night", "glare", "blur")
HAZARD_KINDS = ("ped_stepout", "occluded_stepout", "stalled_car")


def zone_polygon(route, zone, K, half_width=LabelConfig.lane_half_width, near=2.0):
    """Ego corridor of the braking zone projected onto the image (flat ground), as [[u, v], ...]."""
    if route is None or len(route) < 2 or zone <= near:
        return []
    route = np.asarray(route, np.float64)
    s = np.arange(near, zone + 1e-6, 1.0)
    s = np.append(s[s < zone], zone)
    if s[-1] > route[-1, 2]:
        s = s[s <= route[-1, 2]]
    if len(s) < 2:
        return []
    x, y = np.interp(s, route[:, 2], route[:, 0]), np.interp(s, route[:, 2], route[:, 1])
    tx, ty = np.gradient(x), np.gradient(y)
    n = np.hypot(tx, ty) + 1e-9
    nx, ny = -ty / n, tx / n  # left normal
    left = np.column_stack([x + nx * half_width, y + ny * half_width])
    right = np.column_stack([x - nx * half_width, y - ny * half_width])
    pts = np.vstack([left, right[::-1]])
    pts = pts[pts[:, 1] > 0.5]
    if len(pts) < 3:
        return []
    u = K.cx + K.fx * pts[:, 0] / pts[:, 1]
    v = K.cy + K.fy * CAM_HEIGHT / pts[:, 1]
    return np.column_stack([u, v]).round(1).tolist()


def _box(b):
    return [round(float(v), 1) for v in b]


def gt_entry(o, hit, missed, cfg=LabelConfig()):
    """status: hit (green) | missed (red: in braking zone) | other (orange: missed, not safety-relevant)."""
    return {"box": _box(o.box), "kind": o.kind, "dist": round(float(o.dist), 1), "hazard": o.hazard,
            "status": "hit" if hit else "missed" if missed else "other"}


def overlay_live(frame, dets, lab, cfg=LabelConfig()):
    gts = []
    missed = set(lab["missed"])
    for o in frame.objects:
        if detectable(o, cfg):
            gts.append(gt_entry(o, lab["hits"].get(o.obj_id, (False, 0.0))[0], o.obj_id in missed, cfg))
    phantoms = set(lab["phantoms"])
    ds = [{"box": _box(d.box), "kind": d.kind, "conf": round(d.conf, 3), "phantom": j in phantoms}
          for j, d in enumerate(dets)]
    return {"gt": gts, "dets": ds, "zone_poly": zone_polygon(frame.route, lab["zone"], frame.intrinsics)}


def overlay_episode(ep, i, cfg=LabelConfig()):
    """Overlay for frame i of a stored Episode, using the labels stored at collection time."""
    from introspect.data.episode_io import KINDS
    frame = ep.to_frame(i)
    rows = ep.frame_objects(i)
    gts = []
    for o, r in zip(frame.objects, rows):
        if detectable(o, cfg):
            gts.append(gt_entry(o, bool(r["hit"]), bool(r["missed"]), cfg))
    ds = [{"box": _box(d["box"]), "kind": KINDS[d["kind"]], "conf": round(float(d["conf"]), 3),
           "phantom": bool(d["phantom"])} for d in ep.frame_dets(i)]
    zone = float(ep.frames["zone"][i])
    return {"gt": gts, "dets": ds, "zone_poly": zone_polygon(frame.route, zone, frame.intrinsics)}


def hazard_event(kind, rng, cfg=HazardConfig()):
    """A HazardEvent of `kind` with parameters drawn like plan_hazards does."""
    u = lambda r: float(rng.uniform(*r))
    side = float(rng.choice([-1, 1]))
    if kind == "ped_stepout":
        params = {"lead_time": u(cfg.stepout_lead_time), "speed": u(cfg.stepout_speed),
                  "lateral": u(cfg.stepout_start_lateral) * side}
    elif kind == "occluded_stepout":
        params = {"car_ahead": u(cfg.occluded_car_ahead), "lateral": u(cfg.occluded_car_lateral) * side,
                  "trigger_time": u(cfg.occluded_trigger_time), "speed": u(cfg.occluded_speed),
                  "truck": bool(rng.random() < 0.4)}
    elif kind == "stalled_car":
        params = {"after_bend": u(cfg.stalled_after_bend)}
    else:
        raise ValueError(kind)
    return HazardEvent(kind, 0, params)

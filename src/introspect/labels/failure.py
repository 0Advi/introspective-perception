"""Safety-relevant perception-failure labels (proposal §2).

A frame fails if an object that matters for braking is missed, or the detector reports an object
inside the braking zone where there is none. Only objects visible enough to be fairly detectable
count, so occlusion does not masquerade as detector failure.

"Inside the braking zone" is measured along the ego's route (so a car ahead around a bend counts
and one in the next lane does not); without route geometry it falls back to the camera frame.
Pedestrians/cyclists about to step into the lane also count (path conflict).
"""
from dataclasses import dataclass, field

import numpy as np

from introspect.labels.geometry import iou, to_route_coords
from introspect.sim.backend import Frame, GTObject


@dataclass
class LabelConfig:
    t_react: float = 1.5  # s, design perception-reaction time (the proposal leaves the value open)
    decel: float = 4.0  # m/s^2, comfortable braking
    zone_floor: float = 10.0  # m, minimum zone length (stop-and-go traffic)
    lane_half_width: float = 2.0  # m, ego corridor half-width at the object
    entry_margin: float = 1.5  # m beyond the corridor where a vulnerable road user moving in counts
    entry_speed: float = 0.3  # m/s towards the lane centre needed for that
    min_visibility: float = 0.3  # modal/amodal box area
    min_fill: float = 0.3  # visible px / modal box area (rejects objects seen only through gaps)
    min_visible_px: int = 60
    min_box_h: float = 12.0  # px
    iou_match: float = 0.5
    det_conf: float = 0.25
    kind_aliases: dict = field(default_factory=lambda: {"cyclist": "person"})


@dataclass
class Detection:
    box: tuple
    kind: str
    conf: float


def braking_distance(v: float, cfg: LabelConfig) -> float:
    """d_brake = v t_r + v^2 / (2a), never shorter than `zone_floor`."""
    return max(v * cfg.t_react + v * v / (2 * cfg.decel), cfg.zone_floor)


def detectable(o: GTObject, cfg: LabelConfig) -> bool:
    return (o.box is not None and o.visibility >= cfg.min_visibility and o.fill >= cfg.min_fill
            and o.visible_px >= cfg.min_visible_px and o.box[3] - o.box[1] >= cfg.min_box_h)


def in_zone(dist: float, lat: float, zone: float, cfg: LabelConfig) -> bool:
    return dist <= zone and abs(lat) <= cfg.lane_half_width


def relevant(o: GTObject, zone: float, cfg: LabelConfig) -> bool:
    """In the ego's path within braking distance (route-relative when available)."""
    if o.route_s is None:
        return in_zone(o.dist, o.lat, zone, cfg)
    if o.route_s > zone or o.route_s < -2.0:
        return False
    if abs(o.lane_lat) <= cfg.lane_half_width:
        return True
    entering = (o.kind != "vehicle" and abs(o.lane_lat) <= cfg.lane_half_width + cfg.entry_margin
                and (o.lat_speed_in or 0.0) >= cfg.entry_speed)
    return entering


def point_in_zone(x: float, y: float, frame: Frame, zone: float, cfg: LabelConfig) -> bool:
    """Is the ground point (x right, y forward) in the ego's path within the zone?"""
    if frame.route is None or len(frame.route) < 2:
        return in_zone(y, x, zone, cfg)
    s, lat, _ = to_route_coords(np.array([[x, y]]), frame.route)
    return -2.0 <= s[0] <= zone and abs(lat[0]) <= cfg.lane_half_width


def match(gts: list[GTObject], dets: list[Detection], cfg: LabelConfig):
    """Greedy nearest-first IoU matching on modal boxes; kinds must agree.

    Returns (hit flags per gt, best IoU per gt, indices of unmatched detections).
    """
    kind = lambda k: cfg.kind_aliases.get(k, k)
    used, hits, ious = set(), [False] * len(gts), [0.0] * len(gts)
    for i in sorted(range(len(gts)), key=lambda i: gts[i].dist):
        best, best_j = 0.0, None
        for j, d in enumerate(dets):
            if j in used or kind(d.kind) != kind(gts[i].kind):
                continue
            o = iou(gts[i].box, d.box)
            if o > best:
                best, best_j = o, j
        ious[i] = best
        if best >= cfg.iou_match:
            hits[i] = True
            used.add(best_j)
    return hits, ious, [j for j in range(len(dets)) if j not in used]


def locate_detection(d: Detection, frame: Frame):
    """Ground-truth (forward dist, lateral x) of what a detection points at: depth under its bottom-centre."""
    K = frame.intrinsics
    u = int(np.clip((d.box[0] + d.box[2]) / 2, 0, K.width - 1))
    y2 = int(np.clip(d.box[3], 0, K.height - 1))
    y1 = int(np.clip(d.box[1] + 0.6 * (d.box[3] - d.box[1]), 0, y2))
    dist = float(np.median(frame.depth[y1:y2 + 1, max(0, u - 2):u + 3]))
    return dist, (u - K.cx) * dist / K.fx


def label_frame(frame: Frame, dets: list[Detection], cfg: LabelConfig = LabelConfig()) -> dict:
    """Labels for one frame. `phantoms` are indices into the `dets` passed in (all confidences)."""
    keep = [j for j, d in enumerate(dets) if d.conf >= cfg.det_conf]
    all_dets, dets = dets, [dets[j] for j in keep]
    zone = braking_distance(frame.ego.speed, cfg)
    gts = [o for o in frame.objects if detectable(o, cfg)]
    hits, ious, unmatched = match(gts, dets, cfg)
    is_rel = [relevant(g, zone, cfg) for g in gts]
    missed = [g.obj_id for g, h, r in zip(gts, hits, is_rel) if r and not h]
    phantoms = []
    for j in unmatched:
        dist, x = locate_detection(dets[j], frame)
        # a detection that lies on a partly-visible real object is not a phantom
        on_object = any(iou(o.box, dets[j].box) >= 0.3 for o in frame.objects if o.box)
        if not on_object and point_in_zone(x, dist, frame, zone, cfg):
            phantoms.append(keep[j])
    return dict(
        zone=zone, n_gt=len(gts), n_relevant=int(sum(is_rel)), n_det=len(dets),
        n_hit=int(sum(hits)), missed=missed, phantoms=phantoms,
        failure=bool(missed or phantoms),
        hits={g.obj_id: (h, float(i)) for g, h, i in zip(gts, hits, ious)},
    )


def forecast_labels(failures, k: int) -> np.ndarray:
    """y_t = 1 if any frame in [t, t+k] fails (episode end truncates the window)."""
    f = np.asarray(failures, dtype=bool)
    y = np.zeros_like(f)
    for t in range(len(f)):
        y[t] = f[t:t + k + 1].any()
    return y

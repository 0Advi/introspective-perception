import numpy as np
import pytest

from introspect.labels.failure import (Detection, LabelConfig, braking_distance, forecast_labels, label_frame,
                                       match)
from introspect.labels.geometry import amodal_box, colour_key, decode_instances, iou, modal_boxes
from introspect.sim.backend import EgoState, Frame, GTObject, Intrinsics

K = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=180.0, width=640, height=360)


def gt(oid, box, dist, lat=0.0, kind="vehicle", vis=1.0, px=2000):
    return GTObject(obj_id=oid, kind=kind, dist=dist, lat=lat, amodal_box=box, box=box,
                    visible_px=px, visibility=vis)


def frame(objects, speed=10.0, depth=100.0):
    return Frame(t=0, rgb=np.zeros((360, 640, 3), np.uint8), depth=np.full((360, 640), depth, np.float32),
                 instance=np.full((360, 640), -1, np.int32), objects=objects,
                 ego=EgoState(speed=speed, position=(0, 0), heading=0.0), intrinsics=K)


# ---------- geometry ----------
def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_amodal_box_projects_centred_cube():
    # 2 m cube centred 20 m straight ahead -> symmetric box around the principal point
    c = np.array([(x, y, z) for x in (-1, 1) for y in (19, 21) for z in (-1, 1)], float)
    x1, y1, x2, y2 = amodal_box(c, K)
    assert (x1 + x2) / 2 == pytest.approx(K.cx)
    assert (y1 + y2) / 2 == pytest.approx(K.cy)
    assert x2 - x1 == pytest.approx(2 * 500 * 1 / 19)  # nearest face sets the extent


def test_amodal_box_behind_camera_is_none():
    c = np.array([(x, y, z) for x in (-1, 1) for y in (-5, -3) for z in (-1, 1)], float)
    assert amodal_box(c, K) is None


def test_decode_instances_snaps_grid_and_rejects_blends():
    img = np.zeros((4, 4, 3), np.uint8)
    a, b = (16, 30, 240), (240, 16, 16)  # RGB grid colours: int(linspace(16, 240, 16)) = 16, 30, 45, ...
    img[0, :2] = a[::-1]  # stored BGR
    img[1, :2] = (a[2] + 1, a[1] - 1, a[0])  # within tolerance -> still a
    img[2, :2] = b[::-1]
    img[3, 0] = (128, 24, 128)  # anti-aliased blend between a and b -> background
    idx = decode_instances(img, {colour_key(a): 0, colour_key(b): 1})
    assert (idx[0, :2] == 0).all() and (idx[1, :2] == 0).all() and (idx[2, :2] == 1).all()
    assert idx[3, 0] == -1 and idx[0, 3] == -1


def test_modal_boxes():
    inst = np.full((10, 10), -1, np.int32)
    inst[2:5, 3:7] = 0
    boxes, counts = modal_boxes(inst, 2)
    assert boxes[0] == (3.0, 2.0, 7.0, 5.0) and counts[0] == 12
    assert boxes[1] is None and counts[1] == 0


# ---------- failure labels ----------
def test_braking_distance():
    cfg = LabelConfig()
    assert braking_distance(0.0, cfg) == cfg.zone_floor
    assert braking_distance(20.0, cfg) == pytest.approx(20 * cfg.t_react + 400 / (2 * cfg.decel))


def test_forecast_labels_window():
    y = forecast_labels([0, 0, 0, 1, 0, 0, 0], k=2)
    assert y.tolist() == [0, 1, 1, 1, 0, 0, 0]


def test_match_nearest_first_and_kind_alias():
    cfg = LabelConfig()
    near, far = gt("near", (100, 100, 200, 200), 10), gt("far", (110, 100, 210, 200), 40)
    hits, _, unmatched = match([far, near], [Detection((100, 100, 200, 200), "vehicle", 0.9)], cfg)
    assert hits == [False, True] and unmatched == []
    cyc = gt("c", (0, 0, 50, 100), 10, kind="cyclist")
    hits, _, _ = match([cyc], [Detection((0, 0, 50, 100), "person", 0.9)], cfg)
    assert hits == [True]


def test_missed_object_in_zone_is_failure_but_outside_is_not():
    in_zone = gt("a", (300, 150, 340, 200), dist=15.0, lat=0.5)
    side = gt("b", (500, 150, 560, 200), dist=15.0, lat=6.0)  # other lane
    lab = label_frame(frame([in_zone, side], speed=10.0), [])
    assert lab["failure"] and lab["missed"] == ["a"]
    lab = label_frame(frame([side], speed=10.0), [])
    assert not lab["failure"]


def test_poorly_visible_object_is_not_counted():
    occluded = gt("a", (300, 150, 340, 200), dist=15.0, vis=0.1)
    assert not label_frame(frame([occluded]), [])["failure"]


def test_object_seen_through_gaps_is_not_counted():
    through_rack = gt("a", (300, 150, 340, 200), dist=15.0)
    through_rack.fill = 0.1  # full-size modal box, but sparse pixels inside it
    assert not label_frame(frame([through_rack]), [])["failure"]


def test_phantom_located_by_depth():
    det = Detection((300, 200, 340, 260), "vehicle", 0.8)  # bottom-centre near the principal column
    assert label_frame(frame([], speed=10.0, depth=12.0), [det])["phantoms"] == [0]
    assert label_frame(frame([], speed=10.0, depth=80.0), [det])["phantoms"] == []  # beyond the zone


def test_detection_on_partly_visible_object_is_not_phantom():
    hidden = gt("a", (300, 200, 340, 260), dist=12.0, vis=0.1)  # not detectable, but real
    det = Detection((300, 200, 340, 260), "vehicle", 0.8)
    assert label_frame(frame([hidden], depth=12.0), [det])["phantoms"] == []


def test_low_confidence_detections_ignored():
    obj = gt("a", (300, 150, 340, 200), dist=15.0)
    lab = label_frame(frame([obj]), [Detection((300, 150, 340, 200), "vehicle", 0.1)])
    assert lab["missed"] == ["a"]

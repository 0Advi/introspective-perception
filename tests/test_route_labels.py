import numpy as np
import pytest

from introspect.data.episode_io import ROUTE_S, Episode, EpisodeWriter, jpeg_roundtrip, resample_route
from introspect.labels.failure import Detection, LabelConfig, label_frame, relevant
from introspect.labels.geometry import to_route_coords
from introspect.sim.backend import EgoState, Frame, GTObject, Intrinsics

K = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=180.0, width=640, height=360)


def straight_route(length=150.0):
    y = np.arange(0, length + 1e-6, 2.0)
    return np.column_stack([np.zeros_like(y), y, y])


def left_bend_route(radius=40.0, length=150.0):
    """Arc turning left from the origin: centre at (-R, 0) in an x-right/y-forward frame."""
    s = np.arange(0, length + 1e-6, 2.0)
    th = s / radius
    return np.column_stack([-radius + radius * np.cos(th), radius * np.sin(th), s])


def test_route_coords_straight():
    s, lat, _ = to_route_coords(np.array([[1.0, 30.0], [-2.5, 10.0]]), straight_route())
    assert s == pytest.approx([30.0, 10.0])
    assert lat == pytest.approx([-1.0, 2.5])  # positive = left


def test_route_coords_on_bend_are_lane_relative():
    route = left_bend_route()
    # a point on the centreline 50 m along the arc is far to the side in camera x, yet in-lane
    th = 50.0 / 40.0
    p = np.array([[-40 + 40 * np.cos(th), 40 * np.sin(th)]])
    s, lat, _ = to_route_coords(p, route)
    assert abs(p[0, 0]) > 20  # camera-frame lateral would wrongly say "other lane"
    assert s[0] == pytest.approx(50.0, abs=0.5) and abs(lat[0]) < 0.1


def test_route_coords_single_segment_extrapolates():
    route = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 10.0]])
    s, lat, _ = to_route_coords(np.array([[0.0, 25.0]]), route)
    assert s[0] == pytest.approx(25.0) and lat[0] == pytest.approx(0.0)


def obj(kind="person", route_s=15.0, lane_lat=0.0, v_in=0.0):
    return GTObject("o", kind, route_s, 0.0, (300, 150, 340, 230), (300, 150, 340, 230), 2000, 0.9,
                    route_s=route_s, lane_lat=lane_lat, lat_speed_in=v_in)


def test_relevance_uses_route_and_path_conflict():
    cfg = LabelConfig()
    assert relevant(obj(lane_lat=1.0), 30, cfg)
    assert not relevant(obj(lane_lat=3.0), 30, cfg)  # beside the lane, standing
    assert relevant(obj(lane_lat=3.0, v_in=1.5), 30, cfg)  # stepping in
    assert not relevant(obj(lane_lat=3.0, v_in=-1.5), 30, cfg)  # walking away
    assert not relevant(obj("vehicle", lane_lat=3.0, v_in=1.5), 30, cfg)  # rule is for people only
    assert not relevant(obj(route_s=40.0), 30, cfg)  # beyond braking distance


def frame_with(objects, route, depth=12.0):
    return Frame(0, np.zeros((360, 640, 3), np.uint8), np.full((360, 640), depth, np.float32),
                 np.full((360, 640), -1, np.int32), objects, EgoState(10.0, (0, 0), 0.0), K, route=route)


def test_phantom_uses_route_geometry():
    det = Detection((300, 200, 340, 260), "vehicle", 0.8)  # straight ahead at 12 m (camera frame)
    assert label_frame(frame_with([], straight_route()), [det])["phantoms"] == [0]
    # on a sharp right-hand route the point straight ahead is off the lane -> not a phantom in the path
    right_bend = left_bend_route(radius=10.0) * np.array([-1, 1, 1])
    assert label_frame(frame_with([], right_bend), [det])["phantoms"] == []


def test_resample_route_and_roundtrip(tmp_path):
    route = left_bend_route(length=60.0)
    r = resample_route(route)
    assert r.shape == (len(ROUTE_S), 2) and np.isnan(r[ROUTE_S > 60, 0]).all() and not np.isnan(r[ROUTE_S <= 60]).any()
    o = obj(lane_lat=2.8, v_in=1.2)
    f = frame_with([o], route)
    _, jpeg = jpeg_roundtrip(f.rgb)
    w = EpisodeWriter(tmp_path / "e.h5", {"seed": 1})
    w.add(f, {}, jpeg, [], label_frame(f, []))
    w.close("horizon")
    ep = Episode.load(tmp_path / "e.h5")
    f2 = ep.to_frame(0)
    assert f2.objects[0].lane_lat == pytest.approx(2.8) and f2.objects[0].lat_speed_in == pytest.approx(1.2)
    assert f2.route is not None and f2.route[-1, 2] == pytest.approx(60.0)
    assert label_frame(f2, [])["missed"] == ["o"]  # path-conflict pedestrian, nothing detected

import numpy as np
import pytest

from introspect.data.episode_io import Episode, EpisodeWriter, jpeg_roundtrip
from introspect.labels.failure import Detection, LabelConfig, label_frame
from introspect.sim.backend import EgoState, Frame, GTObject, Intrinsics
from introspect.sim.hazards import STEP, HazardConfig, find_bend_exit, heading_change, plan_hazards

K = Intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=180.0, width=640, height=360)


# ---------- hazards ----------
def route_with_bend(straight_m=80, bend_m=40, bend_deg=60, after_m=100):
    """Straight, then a constant-curvature bend, then straight again, sampled every STEP m."""
    n1, n2, n3 = int(straight_m / STEP), int(bend_m / STEP), int(after_m / STEP)
    h = np.concatenate([np.zeros(n1), np.linspace(0, np.deg2rad(bend_deg), n2), np.full(n3, np.deg2rad(bend_deg))])
    return np.arange(len(h)) * STEP, h


def test_heading_change_handles_wraparound():
    h = np.array([3.1, -3.1, -3.0])  # crossing +-pi is a small turn, not a 360 deg one
    assert heading_change(h, 1)[1] < 5


def test_bend_exit_found_after_bend():
    dist, h = route_with_bend()
    d = find_bend_exit(dist, h, min_ahead=30, max_ahead=220, bend_deg=20)
    assert d is not None and 120 <= d <= 170  # bend spans 80-120 m; exit within a window after it


def test_no_bend_on_straight_route():
    dist = np.arange(0, 200, STEP)
    assert find_bend_exit(dist, np.zeros_like(dist), 30, 220, 20) is None


def test_bend_beyond_range_ignored():
    dist, h = route_with_bend(straight_m=200)
    assert find_bend_exit(dist, h, 30, 150, 20) is None


def test_plan_hazards_rates():
    rng = np.random.default_rng(0)
    cfg = HazardConfig(p_stalled_car=0.5, stepouts_per_minute=4.0)
    plans = [plan_hazards(rng, 600, cfg) for _ in range(400)]  # 60 s episodes
    stalled = np.mean([any(e.kind == "stalled_car" for e in p) for p in plans])
    stepouts = np.mean([sum(e.kind == "ped_stepout" for e in p) for p in plans])
    assert 0.4 < stalled < 0.6 and 3.4 < stepouts < 4.6
    assert all(p == sorted(p, key=lambda e: e.t) for p in plans)


def test_plan_occluded_stepouts():
    rng = np.random.default_rng(1)
    cfg = HazardConfig(occluded_per_minute=2.0)
    plans = [plan_hazards(rng, 600, cfg) for _ in range(400)]
    occ = [e for p in plans for e in p if e.kind == "occluded_stepout"]
    assert 1.7 < len(occ) / len(plans) < 2.3
    lat = np.array([abs(e.params["lateral"]) for e in occ])
    assert lat.min() >= 3.2 and lat.max() <= 3.8  # beside the ego lane, never in it
    assert {e.params["truck"] for e in occ} == {True, False}


# ---------- labels: phantom indices ----------
def test_phantom_indices_refer_to_unfiltered_detections():
    f = Frame(0, np.zeros((360, 640, 3), np.uint8), np.full((360, 640), 12.0, np.float32),
              np.full((360, 640), -1, np.int32), [], EgoState(10.0, (0, 0), 0.0), K)
    dets = [Detection((0, 0, 5, 5), "vehicle", 0.12), Detection((300, 200, 340, 260), "vehicle", 0.8)]
    assert label_frame(f, dets)["phantoms"] == [1]


# ---------- episode file round trip ----------
def synthetic_frame(t, rng):
    objs = [GTObject("car-1", "vehicle", 15.0, 0.3, (290, 150, 350, 210), (295, 155, 345, 205), 1800, 0.8,
                     speed=5.0, fill=0.7),
            GTObject("ped-9", "person", 30.0, -4.0, (100, 160, 110, 190), None, 0, 0.0, hazard="ped_stepout")]
    depth = rng.uniform(5, 80, (360, 640)).astype(np.float32)
    return Frame(t, rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), depth, np.full((360, 640), -1, np.int32),
                 objs, EgoState(9.0, (1.0, 2.0), 0.1, route_completion=0.2), K)


def test_episode_roundtrip_and_relabel(tmp_path):
    rng = np.random.default_rng(0)
    cfg = LabelConfig()
    w = EpisodeWriter(tmp_path / "ep.h5", {"seed": 7, "split": "unit"})
    stored = []
    for t in range(3):
        f = synthetic_frame(t, rng)
        img, jpeg = jpeg_roundtrip(f.rgb)
        dets = [Detection((296, 154, 344, 206), "vehicle", 0.9), Detection((10, 10, 20, 20), "person", 0.15)]
        lab = label_frame(f, dets, cfg)
        w.add(f, {"fog": 0.4}, jpeg, dets, lab)
        stored.append((img, lab))
    w.close("horizon")
    assert not (tmp_path / "ep.tmp").exists()

    ep = Episode.load(tmp_path / "ep.h5")
    assert len(ep) == 3 and ep.meta["end_reason"] == "horizon" and ep.meta["seed"] == 7
    assert ep.frames["lv_fog"][0] == pytest.approx(0.4) and ep.frames["lv_rain"][0] == 0
    assert np.array_equal(ep.image(1), stored[1][0])  # exactly what the detector saw
    assert len(ep.frame_objects(2)) == 2 and len(ep.frame_dets(2)) == 2
    f2 = ep.to_frame(2)
    assert [o.hazard for o in f2.objects] == [None, "ped_stepout"] and f2.objects[1].box is None
    assert f2.depth.shape == (360, 640)
    relabel = label_frame(f2, ep.detections(2), cfg)
    assert relabel["failure"] == stored[2][1]["failure"] and relabel["n_hit"] == stored[2][1]["n_hit"]
    assert relabel["zone"] == pytest.approx(ep.frames["zone"][2])

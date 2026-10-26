from pathlib import Path

import numpy as np
import pytest
import torch

from introspect.perception.introspection import (SIGNALS, Mahalanobis, box_iou, letterbox_targets, mc_spread,
                                                  set_mismatch, spread)

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "yolov8n.pt"
PILOT = ROOT / "data" / "pilot2"


def dets(*rows):
    return np.array(rows, np.float32).reshape(-1, 6)


def test_box_iou_and_set_mismatch():
    a = dets([0, 0, 10, 10, 0.9, 2])
    assert box_iou(a[:, :4], a[:, :4])[0, 0] == pytest.approx(1.0)
    assert box_iou(a[:, :4], [[5, 0, 15, 10]])[0, 0] == pytest.approx(50 / 150)
    assert set_mismatch(a, a) == pytest.approx(0.0, abs=1e-6)
    assert set_mismatch(dets(), dets()) == 0.0 and set_mismatch(a, dets()) == 1.0
    assert set_mismatch(a, dets([0, 0, 10, 10, 0.9, 0])) == 1.0  # same box, different class


def test_spread_statistics():
    same = [dets([0, 0, 10, 10, 0.8, 2])] * 4
    s = spread(same, "ens")
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in s.values())
    varied = [dets([0, 0, 10, 10, 0.8, 2]), dets(), dets([0, 0, 10, 10, 0.3, 2], [20, 20, 30, 30, 0.6, 0])]
    s = spread(varied, "ens")
    assert s["ens_count_std"] > 0 and s["ens_box_disagree"] > 0.3 and s["ens_maxconf_std"] > 0
    m = mc_spread(varied[0], varied)
    assert set(m) == {"mc_count_std", "mc_meanconf_std", "mc_maxconf_std", "mc_box_disagree"}


def test_mahalanobis_grows_away_from_training_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 16))
    m = Mahalanobis.fit(X)
    typical = np.median([m(x) for x in X[:200]])
    assert typical == pytest.approx(np.sqrt(16), rel=0.15)  # chi distribution with 16 dof
    assert m(X.mean(0)) < 0.5 and m(X.mean(0) + 6) > 3 * typical


def test_letterbox_targets_inverts_scale_boxes():
    from ultralytics.utils.ops import scale_boxes
    boxes = np.array([[10, 20, 110, 220], [300, 100, 640, 360]], np.float32)
    xywh = letterbox_targets(boxes, (360, 640), (384, 640))
    xyxy = np.column_stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                            xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2]) * [640, 384, 640, 384]
    back = scale_boxes((384, 640), torch.tensor(xyxy), (360, 640)).numpy()
    np.testing.assert_allclose(back, boxes, atol=0.5)


@pytest.fixture(scope="module")
def frame_with_objects():
    if not WEIGHTS.exists() or not (PILOT / "test_held_out").exists():
        pytest.skip("needs YOLO weights and pilot data")
    from introspect.data.episode_io import Episode, list_episodes
    ep = Episode.load(list_episodes(PILOT, "test_held_out")[0])
    i = int(np.argmax([len(ep.frame_dets(k)) for k in range(len(ep))]))
    return ep, i


def test_hooks_leave_detections_unchanged_and_head_rerun_matches(frame_with_objects):
    from introspect.perception.detector import Detector
    from introspect.perception.introspection import IntrospectiveDetector
    ep, i = frame_with_objects
    img = ep.image(i)
    plain = Detector()(img)
    det = IntrospectiveDetector(introspection=None)
    dets_, sig = det.introspect(img)
    assert [(d.kind, round(d.conf, 4)) for d in dets_] == [(d.kind, round(d.conf, 4)) for d in plain]
    assert set(sig) == set(SIGNALS) and all(np.isfinite(v) for v in sig.values())
    # re-running the full 80-class head on the hooked features reproduces the detector's own output
    feats = det._feats
    a, c = det.penultimate(feats)
    full = det.detections_from(feats, a, c)[0]
    assert len(full) == len(plain)
    np.testing.assert_allclose(np.sort(full[:, 4]), np.sort([d.conf for d in plain]), atol=1e-3)
    # the captured penultimate activations equal a recomputation from the head inputs
    for j in range(det.detect.nl):
        torch.testing.assert_close(det._pen[("box", j)], a[j])
    # the batched reference pass (6-class layout) finds the same strong detections
    ref = det._last["ref"]
    strong = lambda x: np.sort(x[x[:, 4] >= 0.25][:, 4])
    np.testing.assert_allclose(strong(ref), strong(full), atol=1e-3)


def test_mc_dropout_without_dropout_has_no_spread(frame_with_objects):
    from introspect.perception.introspection import IntrospectiveDetector
    ep, i = frame_with_objects
    det = IntrospectiveDetector(introspection=None, mc_p=0.0)
    _, sig = det.introspect(ep.image(i))
    assert all(sig[k] == pytest.approx(0.0, abs=1e-6) for k in SIGNALS if k.startswith("mc_"))
    det.mc_p = 0.3
    _, sig = det.introspect(ep.image(i))
    assert sig["mc_meanconf_std"] > 0

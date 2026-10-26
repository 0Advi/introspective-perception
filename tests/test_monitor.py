from pathlib import Path

import numpy as np
import pytest
import torch

from introspect.labels.failure import Detection
from introspect.monitor.model import Fallback, GRUMonitor, OnlineMonitor, load_monitor, save_monitor
from introspect.monitor.signals import DETECTOR_ONLY, FEATURES, detection_signals, frame_signals

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "data" / "pilot2"


def test_signals_without_detections():
    img = np.full((360, 640, 3), 128, np.uint8)
    s = dict(zip(FEATURES, frame_signals(np.zeros((0, 4)), np.zeros(0), img, 7.5)))
    assert s["n_det"] == 0 and s["max_conf"] == 0 and s["conf_entropy"] == 0 and s["centre_max_conf"] == 0
    assert s["brightness"] == pytest.approx(128 / 255, abs=1e-3) and s["contrast"] == 0
    assert s["speed"] == 7.5


def test_signals_counts_and_centre():
    img = np.zeros((360, 640, 3), np.uint8)
    dets = [Detection((300, 150, 340, 250), "vehicle", 0.9),  # centre, low in the image
            Detection((0, 0, 40, 40), "vehicle", 0.5),  # corner
            Detection((500, 200, 540, 260), "person", 0.15)]  # uncertain
    s = dict(zip(FEATURES, detection_signals(dets, img, 0.0)))
    assert s["n_det"] == 2 and s["n_uncertain"] == 1
    assert s["max_conf"] == pytest.approx(0.9) and s["centre_max_conf"] == pytest.approx(0.9)
    assert s["top3_conf"] == pytest.approx((0.9 + 0.5 + 0.15) / 3)
    assert s["dark_frac"] == 1.0


@pytest.mark.skipif(not (PILOT / "preliminary_monitor" / "signals" / "train.npz").exists(), reason="no pilot data")
def test_episode_signals_match_training_cache():
    from introspect.data.episode_io import Episode, list_episodes
    from introspect.monitor.signals import episode_signals
    cached = np.load(PILOT / "preliminary_monitor" / "signals" / "train.npz", allow_pickle=True)["X"][0]
    ep = Episode.load(list_episodes(PILOT, "train")[0])
    for i in (0, 50, 150):
        np.testing.assert_allclose(episode_signals(ep, i, ep.image(i)), cached[i], rtol=1e-5, atol=1e-6)


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = GRUMonitor(len(DETECTOR_ONLY))
    rng = np.random.default_rng(0)
    path = tmp_path / "m.pt"
    save_monitor(path, model, DETECTOR_ONLY, rng.normal(size=len(DETECTOR_ONLY)), rng.uniform(0.5, 2, len(DETECTOR_ONLY)),
                 window=8, feature_set="detector signals only")
    return path


def test_online_monitor_matches_batch_prediction(checkpoint):
    mon = load_monitor(checkpoint)
    assert mon.cols == DETECTOR_ONLY and mon.window == 8
    X = np.random.default_rng(1).normal(size=(30, len(FEATURES))).astype(np.float32)
    batch = mon.predict_sequence(X)
    online = OnlineMonitor(mon)
    live = [online.update(x) for x in X]
    np.testing.assert_allclose(live, batch, atol=1e-5)
    online.reset()
    assert online.update(X[5]) == pytest.approx(float(mon.predict_sequence(X[5:6])[0]), abs=1e-5)


def test_fallback_hysteresis():
    fb = Fallback()
    assert fb.update(0.2) == "normal"
    assert fb.update(0.8) == "critical"  # escalate immediately
    assert fb.update(0.65) == "critical"  # above critical's exit threshold
    for _ in range(Fallback.HOLD - 1):
        assert fb.update(0.4) == "critical"
    assert fb.update(0.4) == "caution"  # one level down after HOLD calm frames
    for _ in range(Fallback.HOLD + 3):
        fb.update(0.45)  # between caution's exit and enter: stays
    assert fb.name == "caution"
    for _ in range(Fallback.HOLD):
        fb.update(0.1)
    assert fb.name == "normal" and fb.speed_factor == 1.0


def test_alarm_thresholds_hit_false_alarm_rates():
    from introspect.monitor.model import alarm_thresholds
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.2
    p = np.clip(rng.normal(0.3 + 0.3 * y, 0.15), 0, 1)
    caution, critical = alarm_thresholds(p, y)
    assert critical > caution
    assert np.mean(p[~y] >= caution) == pytest.approx(0.20, abs=0.02)
    assert np.mean(p[~y] >= critical) == pytest.approx(0.05, abs=0.01)


def test_fallback_uses_calibrated_thresholds():
    fb = Fallback([0.8, 0.95])
    assert fb.update(0.7) == "normal" and fb.update(0.85) == "caution" and fb.update(0.96) == "critical"
    assert fb.EXIT[1] == pytest.approx(0.64) and Fallback().ENTER == (None, 0.5, 0.75)  # class defaults untouched

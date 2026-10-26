import numpy as np

from introspect.monitor.evaluation import OnsetTracker, fallback_levels, onset_leads, onsets, summary
from introspect.monitor.model import Fallback


def test_onsets_need_clean_gap():
    fail = [0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    assert onsets(fail, gap=5) == [2, 13]  # t=6 is within 5 frames of the previous failure


def test_lead_counts_warning_run_before_onset():
    fail = [0] * 10 + [1, 1]
    warn = [0] * 6 + [1] * 4 + [1, 1]
    assert onset_leads(fail, warn) == [(10, 4)]
    assert onset_leads(fail, [0] * 12) == [(10, 0)]


def test_online_tracker_matches_batch():
    rng = np.random.default_rng(0)
    fail = rng.random(400) < 0.08
    warn = rng.random(400) < 0.3
    tr = OnsetTracker()
    live = [(t, lead) for t, (f, w) in enumerate(zip(fail, warn)) if (lead := tr.update(bool(f), bool(w))) is not None]
    assert live == onset_leads(fail, warn)
    assert tr.stats() == summary(fail, warn)


def test_fallback_levels_replays_state_machine():
    risk = [0.1, 0.8, 0.5] + [0.1] * (2 * Fallback.HOLD + 1)
    lv = fallback_levels(risk)
    assert lv[:3] == [0, 2, 2] and lv[-1] == 0 and 1 in lv


def test_scenarios_are_consistent():
    from app.common import HAZARD_KINDS
    from app.scenarios import SCENARIOS
    for s in SCENARIOS:
        assert all(kind in HAZARD_KINDS and 0 <= t < s.duration for t, kind in s.hazards)
        assert all(0 <= v <= 1 for t in range(0, s.duration, 10) for v in s.levels(t).values())
        assert s.caption(0)
    fog = next(s for s in SCENARIOS if s.id == "fog_pedestrian")
    assert fog.levels(0)["fog"] == 0 and fog.levels(100)["fog"] == fog.levels(100)["fog"] > 0
    assert fog.levels(200)["fog"] == 0.85 and fog.hazards_at(165) == ["ped_stepout"]

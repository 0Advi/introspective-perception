import numpy as np
import pytest

from introspect.corrupt import EFFECTS, Corruptor, Schedule, Segment, sample_schedule


@pytest.fixture
def scene():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    depth = np.tile(np.linspace(2, 300, 160, dtype=np.float32), (90, 1))
    return img, depth


def contrast(img):
    return float(img.astype(np.float32).std())


@pytest.mark.parametrize("name", list(EFFECTS))
def test_zero_severity_is_identity(scene, name):
    img, depth = scene
    assert np.array_equal(EFFECTS[name](img, depth, 0.0), img)


@pytest.mark.parametrize("name", list(EFFECTS))
def test_output_shape_dtype_and_determinism(scene, name):
    img, depth = scene
    a = EFFECTS[name](img, depth, 0.6, rng=np.random.default_rng(3))
    b = EFFECTS[name](img, depth, 0.6, rng=np.random.default_rng(3))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["fog", "rain", "glare", "blur"])
def test_contrast_drops_with_severity(scene, name):
    img, depth = scene
    c = [contrast(EFFECTS[name](img, depth, s, rng=np.random.default_rng(0))) for s in (0.0, 0.5, 1.0)]
    assert c[0] > c[1] > c[2]


def test_night_darkens_with_severity(scene):
    img, depth = scene
    m = [EFFECTS["night"](img, depth, s, rng=np.random.default_rng(0)).mean() for s in (0.0, 0.5, 1.0)]
    assert m[0] > m[1] > m[2]


def test_fog_is_depth_dependent(scene):
    img, depth = scene
    out = EFFECTS["fog"](img, depth, 0.5).astype(float)  # ~120 m visibility
    change = np.abs(out - img).mean(axis=(0, 2))
    assert change[-10:].mean() > 3 * change[:3].mean()  # ~300 m columns change far more than ~2-7 m ones


def test_corruptor_uses_calibration_table(scene):
    table = {"effects": {"fog": {"level": [0.0, 1.0], "severity": [0.0, 0.5]}}}
    c = Corruptor(table)
    assert c.severity("fog", 1.0) == pytest.approx(0.5)
    assert c.severity("rain", 0.3) == pytest.approx(0.3)  # uncalibrated -> identity map
    img, depth = scene
    assert np.array_equal(c(img, depth, {"fog": 1.0}), EFFECTS["fog"](img, depth, 0.5))


def test_corruptor_rejects_unknown_effect(scene):
    with pytest.raises(KeyError):
        Corruptor(None)(*scene, {"snow": 0.5})


def test_segment_ramp_and_pulse():
    ramp = Segment("fog", t0=10, t1=20, level=0.8)
    assert ramp(0) == 0 and ramp(15) == pytest.approx(0.4) and ramp(100) == pytest.approx(0.8)
    pulse = Segment("glare", t0=0, t1=10, level=1.0, t2=20, t3=30)
    assert pulse(5) == pytest.approx(0.5) and pulse(15) == 1.0 and pulse(25) == pytest.approx(0.5) and pulse(40) == 0


def test_schedule_levels_and_constant():
    s = Schedule.constant({"night": 0.6, "rain": 0.3})
    assert s.levels(0) == {"night": 0.6, "rain": 0.3} and s.name == "night+rain"


def test_sample_schedule_respects_allowed_effects():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        sch = sample_schedule(rng, ["rain", "night"], horizon=300)
        for t in range(0, 300, 25):
            seen |= set(sch.levels(t))
    assert seen <= {"rain", "night"} and seen == {"rain", "night"}


def test_forbidden_pair_never_co_occurs_and_combo_does():
    rng = np.random.default_rng(0)
    for _ in range(300):
        sch = sample_schedule(rng, ["rain", "night", "blur"], 300, forbidden_pairs=[["rain", "night"]])
        assert not {"rain", "night"} <= {s.effect for s in sch.segments}
    names = {sample_schedule(rng, ["fog"], 300, p_clear=0.0, combos=[["rain", "night"]]).name for _ in range(100)}
    assert names == {"fog", "rain+night"}

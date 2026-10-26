"""Time-varying condition levels within an episode (fog rolling in, sun glare after a bend, ...).

Gradual onsets matter: they give the temporal monitor precursors to forecast from, whereas a
constant condition only tests single-frame detection.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Segment:
    effect: str
    t0: int  # start step of the rise
    t1: int  # step at which `level` is reached
    level: float
    t2: int | None = None  # start of the decay (None = hold to the end)
    t3: int | None = None  # back to `base` at t3
    base: float = 0.0

    def __call__(self, t: int) -> float:
        if t < self.t0:
            return self.base
        if t < self.t1:
            return self.base + (self.level - self.base) * (t - self.t0) / max(1, self.t1 - self.t0)
        if self.t2 is None or t < self.t2:
            return self.level
        if t < self.t3:
            return self.level + (self.base - self.level) * (t - self.t2) / max(1, self.t3 - self.t2)
        return self.base


@dataclass
class Schedule:
    segments: list[Segment] = field(default_factory=list)
    ctx: dict = field(default_factory=dict)  # per-episode effect context (sun position, blur angle)
    name: str = "clear"

    def levels(self, t: int) -> dict:
        out = {}
        for seg in self.segments:
            out[seg.effect] = max(out.get(seg.effect, 0.0), seg(t))
        return {k: round(v, 4) for k, v in out.items() if v > 0}

    @staticmethod
    def constant(levels: dict, name=None, **ctx):
        return Schedule([Segment(e, 0, 0, lv) for e, lv in levels.items()], ctx, name or "+".join(levels))


def sample_schedule(rng: np.random.Generator, effects: list[str], horizon: int,
                    p_clear: float = 0.15, level_range=(0.3, 1.0), forbidden_pairs=(),
                    combos: list[list[str]] | None = None) -> Schedule:
    """Random episode schedule over `effects` (a split's allowed conditions).

    With prob `p_clear` the episode stays clear (clear-weather failures: occlusion, distance).
    Otherwise one or two effects are active, each as a constant, a ramp-in, or a transient pulse.
    `forbidden_pairs` keeps combinations out of a split (e.g. rain+night held out for testing);
    `combos` lists extra effect combinations that may be drawn as a whole.
    """
    ctx = {"sun_uv": (float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.38, 0.5))),  # low sun, near horizon
           "angle_deg": float(rng.normal(0, 10))}
    options = [[e] for e in effects] + [list(c) for c in (combos or [])]
    if not options or rng.random() < p_clear:
        return Schedule([], ctx, "clear")
    forbidden = {frozenset(p) for p in forbidden_pairs}
    if len(effects) > 1 and rng.random() < 0.3:  # two independent effects at once
        pairs = [[a, b] for i, a in enumerate(effects) for b in effects[i + 1:] if frozenset((a, b)) not in forbidden]
        if pairs:
            options = pairs
    chosen = options[int(rng.integers(len(options)))]
    segs = []
    for e in chosen:
        lv = float(rng.uniform(*level_range))
        kind = rng.choice(["constant", "ramp", "pulse"], p=[0.3, 0.4, 0.3])
        if kind == "constant":
            segs.append(Segment(e, 0, 0, lv))
        elif kind == "ramp":
            t0 = int(rng.uniform(0.05, 0.35) * horizon)
            segs.append(Segment(e, t0, t0 + int(rng.uniform(30, 120)), lv))
        else:
            t0 = int(rng.uniform(0.05, 0.6) * horizon)
            t1 = t0 + int(rng.uniform(5, 40))
            t2 = t1 + int(rng.uniform(60, 150))
            segs.append(Segment(e, t0, t1, lv, t2, t2 + int(rng.uniform(5, 40))))
    return Schedule(segs, ctx, "+".join(chosen))

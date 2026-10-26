"""Apply conditions by calibrated *level* (0 = clear, 1 = worst) instead of raw effect severity.

The calibration table (configs/corruption_calibration.json, produced by
scripts/calibrate_corruptions.py) maps level -> raw severity per effect, chosen so that the same
level costs the frozen detector the same fraction of recall whatever the condition. Without a
table, level == raw severity.
"""
import json
from pathlib import Path

import numpy as np

from introspect.corrupt.effects import EFFECTS, ORDER

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
DEFAULT_CALIBRATION = CONFIGS / "corruption_calibration.json"


class Corruptor:
    def __init__(self, calibration: str | Path | dict | None = DEFAULT_CALIBRATION):
        if isinstance(calibration, (str, Path)):
            p = Path(calibration)
            calibration = json.loads(p.read_text()) if p.exists() else None
        self.table = (calibration or {}).get("effects", {})

    def severity(self, effect: str, level: float) -> float:
        level = float(np.clip(level, 0.0, 1.0))
        t = self.table.get(effect)
        if not t:
            return level
        return float(np.interp(level, t["level"], t["severity"]))

    def __call__(self, img, depth, levels: dict, rng=None, **ctx):
        """`levels` maps effect name -> level; effects are applied in physical order."""
        unknown = set(levels) - set(EFFECTS)
        if unknown:
            raise KeyError(f"unknown effects: {sorted(unknown)}")
        out = img
        for name in ORDER:
            lv = levels.get(name, 0.0)
            if lv > 0:
                out = EFFECTS[name](out, depth, self.severity(name, lv), rng=rng, **ctx)
        return out

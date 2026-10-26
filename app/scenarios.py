"""Guided demo scenarios: a map, a cruise speed, and a timeline of weather keyframes, hazards and
captions. Weather is interpolated linearly between keyframes; `t` is in sim steps (0.1 s) from the
scenario start. Maps come from the held-out test range (700-799), which the monitor never trained on.
"""
from dataclasses import dataclass, field

import numpy as np

from app.common import EFFECT_NAMES


@dataclass
class Scenario:
    id: str
    title: str
    blurb: str
    seed: int
    speed: float
    duration: int
    weather: list = field(default_factory=list)  # [(t, {effect: level})], levels held after the last key
    hazards: list = field(default_factory=list)  # [(t, kind)]
    captions: list = field(default_factory=list)  # [(t, text)], each shown until the next
    # captions shown when a backend event actually happens (its timing depends on the traffic)
    event_captions: dict = field(default_factory=lambda: {
        "occluded_go": "The hidden pedestrian dashes out: close, late and only partly visible.",
        "ped_stepout": "A pedestrian starts crossing into the lane."})

    def levels(self, t):
        out = {e: 0.0 for e in EFFECT_NAMES}
        if not self.weather:
            return out
        ts = [k for k, _ in self.weather]
        for e in EFFECT_NAMES:
            vals = [lv.get(e, 0.0) for _, lv in self.weather]
            out[e] = round(float(np.interp(t, ts, vals)), 3)
        return out

    def caption(self, t):
        text = ""
        for k, c in self.captions:
            if t >= k:
                text = c
        return text

    def hazards_at(self, t):
        return [kind for k, kind in self.hazards if k == t]

    def to_dict(self):
        return {"id": self.id, "title": self.title, "blurb": self.blurb, "seed": self.seed, "speed": self.speed,
                "duration": self.duration}


SCENARIOS = [
    Scenario(
        "fog_pedestrian", "Fog bank + pedestrian",
        "Clear road, then fog rolls in and a pedestrian steps out inside it.",
        seed=712, speed=45, duration=330,
        weather=[(0, {}), (50, {}), (150, {"fog": 0.85}), (270, {"fog": 0.85}), (320, {})],
        hazards=[(165, "ped_stepout")],
        captions=[(0, "Clear weather: the frozen detector sees the scene well; risk stays low."),
                  (50, "Fog rolls in (held-out condition: the monitor never saw fog in training)."),
                  (110, "Watch confidences drop and boxes turn orange/red as objects are missed."),
                  (165, "A pedestrian steps out inside the fog bank."),
                  (270, "Fog lifts; the fallback steps down after 1 s of low risk (hysteresis).")]),
    Scenario(
        "glare_stalled", "Low sun + stalled car",
        "The sun drops into view and a broken-down car waits around a bend.",
        seed=704, speed=45, duration=360,
        weather=[(0, {}), (30, {}), (100, {"glare": 0.85}), (360, {"glare": 0.85})],
        hazards=[(110, "stalled_car")],
        captions=[(0, "Clear road at 45 km/h."),
                  (30, "Low sun comes into view: veiling glare washes out contrast (held-out condition)."),
                  (110, "A stalled car is placed just past the next bend, so it is seen late."),
                  (220, "Is the risk up before the car is missed? Compare the blue line with the red blocks.")]),
    Scenario(
        "night_rain_hidden", "Night rain + hidden pedestrian",
        "Rain and darkness together (a held-out combination), then a pedestrian dashes out from behind a van.",
        seed=705, speed=40, duration=330,
        weather=[(0, {}), (20, {}), (90, {"night": 0.6, "rain": 0.5}), (330, {"night": 0.6, "rain": 0.5})],
        hazards=[(100, "occluded_stepout")],
        captions=[(0, "Dusk on an unseen map."),
                  (20, "Night and rain arrive together: each was in training, the combination was not."),
                  (100, "A van parks beside the lane ahead with a pedestrian hidden in front of it.")]),
    Scenario(
        "clear_hidden", "Clear day, hidden pedestrian",
        "No weather at all: the classic occlusion failure that confidence alone cannot predict.",
        seed=710, speed=45, duration=380,
        weather=[],
        hazards=[(30, "occluded_stepout"), (290, "ped_stepout")],
        captions=[(0, "Perfect weather. Failures can still happen."),
                  (30, "A van parks beside the lane ahead with a pedestrian hidden in front of it."),
                  (290, "A second pedestrian steps out in the open: seen early, normally no failure.")]),
]
BY_ID = {s.id: s for s in SCENARIOS}

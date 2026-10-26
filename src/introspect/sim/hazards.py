"""Scripted hazards: the safety-relevant moments that random traffic rarely produces.

- `ped_stepout`: a pedestrian steps into the ego's lane a few seconds ahead of the ego and keeps
  walking (does not wait for the car).
- `stalled_car`: a broken-down vehicle in the ego's lane, placed just past a bend so it is hidden
  until the ego is close (falls back to a straight stretch when the route has no bend ahead).
- `occluded_stepout`: a van/SUV parked next to the ego's lane with a pedestrian waiting, fully hidden,
  just beyond its front bumper; the pedestrian dashes out when the ego is a couple of seconds away.
  This is the classic clear-weather failure: the person appears late and only partly visible.

Geometry helpers are pure NumPy so they can be unit-tested without the simulator.
"""
from dataclasses import asdict, dataclass

import numpy as np

STEP = 2.0  # m, route sampling resolution


@dataclass
class HazardEvent:
    kind: str  # "ped_stepout" | "stalled_car" | "occluded_stepout"
    t: int  # trigger step
    params: dict

    def to_dict(self):
        return asdict(self)


@dataclass
class HazardConfig:
    p_stalled_car: float = 0.5  # per episode
    stepouts_per_minute: float = 4.0
    stepout_lead_time: tuple = (2.5, 4.5)  # s until the ego would reach the crossing point
    stepout_speed: tuple = (1.2, 2.0)  # m/s walking speed
    stepout_start_lateral: tuple = (4.0, 6.5)  # m from the ego-lane centre, either side
    stalled_bend_deg: float = 20.0  # heading change that counts as a bend
    stalled_after_bend: tuple = (5.0, 25.0)  # m past the end of the bend
    stalled_min_ahead: float = 60.0  # m; spawn out of immediate reach
    stalled_max_ahead: float = 220.0
    occluded_per_minute: float = 2.0
    occluded_car_ahead: tuple = (45.0, 80.0)  # m, where the parked car is placed
    occluded_car_lateral: tuple = (3.2, 3.8)  # m from the ego-lane centre (adjacent lane / shoulder)
    occluded_trigger_time: tuple = (2.0, 3.2)  # s, ego time-to-reach when the pedestrian starts
    occluded_speed: tuple = (1.5, 2.5)  # m/s, a dash rather than a stroll


def plan_hazards(rng: np.random.Generator, horizon: int, cfg: HazardConfig = HazardConfig(), dt: float = 0.1):
    """Random hazard timeline for one episode."""
    events = []
    if rng.random() < cfg.p_stalled_car:
        events.append(HazardEvent("stalled_car", int(rng.uniform(0.05, 0.5) * horizon),
                                  {"after_bend": float(rng.uniform(*cfg.stalled_after_bend))}))
    n = rng.poisson(cfg.stepouts_per_minute * horizon * dt / 60.0)
    for t in sorted(rng.uniform(0.05, 0.9, n) * horizon):
        events.append(HazardEvent("ped_stepout", int(t), {
            "lead_time": float(rng.uniform(*cfg.stepout_lead_time)),
            "speed": float(rng.uniform(*cfg.stepout_speed)),
            "lateral": float(rng.uniform(*cfg.stepout_start_lateral)) * float(rng.choice([-1, 1])),
        }))
    n = rng.poisson(cfg.occluded_per_minute * horizon * dt / 60.0)
    for t in sorted(rng.uniform(0.02, 0.8, n) * horizon):
        events.append(HazardEvent("occluded_stepout", int(t), {
            "car_ahead": float(rng.uniform(*cfg.occluded_car_ahead)),
            "lateral": float(rng.uniform(*cfg.occluded_car_lateral)) * float(rng.choice([-1, 1])),
            "trigger_time": float(rng.uniform(*cfg.occluded_trigger_time)),
            "speed": float(rng.uniform(*cfg.occluded_speed)),
            "truck": bool(rng.random() < 0.4),
        }))
    return sorted(events, key=lambda e: e.t)


# ---------- route geometry ----------
def heading_change(headings: np.ndarray, window: int) -> np.ndarray:
    """|heading[i] - heading[i - window]| in degrees (0 for the first `window` samples)."""
    h = np.unwrap(headings)
    out = np.zeros_like(h)
    out[window:] = np.abs(h[window:] - h[:-window])
    return np.degrees(out)


def find_bend_exit(dist: np.ndarray, headings: np.ndarray, min_ahead: float, max_ahead: float,
                   bend_deg: float, window_m: float = 40.0):
    """Distance along the route where the first bend beyond `min_ahead` ends, or None.

    A sample is "in a bend" when the heading changed by >= bend_deg over the preceding window_m.
    The exit is the first sample after a run of in-bend samples where that stops being true.
    """
    w = max(1, int(round(window_m / STEP)))
    bending = heading_change(headings, w) >= bend_deg
    seen_bend = False
    for i in range(len(dist)):
        if dist[i] > max_ahead:
            break
        if bending[i]:
            seen_bend = True
        elif seen_bend and dist[i] >= min_ahead:
            return float(dist[i])
    return None


def route_polyline(nav, ego_lane, ego_long: float, length: float = 260.0):
    """Sample the ego's route ahead along its current lane index.

    Returns (dist, xy, heading, lanes, longs) arrays, dist measured from the ego's position.
    """
    network = nav.map.road_network
    cps = list(nav.checkpoints)
    start, end, idx = ego_lane.index
    try:
        k = next(i for i in range(len(cps) - 1) if cps[i] == start and cps[i + 1] == end)
    except StopIteration:
        k, cps = 0, [start, end]
    dist, xy, hdg, lanes, longs = [], [], [], [], []
    travelled, s0 = 0.0, ego_long
    for a, b in zip(cps[k:-1], cps[k + 1:]):
        lane_list = network.graph[a][b]
        lane = lane_list[min(idx, len(lane_list) - 1)]
        s = s0
        while s < lane.length and travelled + (s - s0) <= length:
            dist.append(travelled + (s - s0))
            xy.append(lane.position(s, 0))
            hdg.append(lane.heading_theta_at(s))
            lanes.append(lane)
            longs.append(s)
            s += STEP
        travelled += max(0.0, lane.length - s0)
        s0 = 0.0
        if travelled > length:
            break
    return np.array(dist), np.array(xy), np.array(hdg), lanes, np.array(longs)

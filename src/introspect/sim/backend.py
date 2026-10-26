"""Simulator-agnostic interface. Everything downstream (corruptions, labels, monitor, planner)
only sees `Frame`, so swapping MetaDrive for CARLA means writing one new backend."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class GTObject:
    """One traffic participant, in camera coordinates (x right, y forward, z up; metres).

    `box` is the modal box (tight around visible instance pixels), `amodal_box` the projected
    3-D extent. Both are (x1, y1, x2, y2) pixels clipped to the image; `box` is None if no pixel is visible.
    """
    obj_id: str
    kind: str  # "vehicle" | "person" | "cyclist"
    dist: float  # nearest forward distance of the 3-D box
    lat: float  # lateral offset of the box centre
    amodal_box: tuple
    box: tuple | None
    visible_px: int
    visibility: float  # modal / amodal box area, in [0, 1]
    speed: float = 0.0
    fill: float = 1.0  # visible pixels / modal box area; low when seen only through gaps (roof racks, fences)
    hazard: str | None = None  # set for scripted hazards ("ped_stepout", "stalled_car", ...)
    # Route-relative geometry (None when the backend has no route): distance along the ego's route to
    # the object's near end, signed offset from the ego-lane centreline (+ left), and lateral speed
    # towards that centreline (> 0 means moving into the ego's path).
    route_s: float | None = None
    lane_lat: float | None = None
    lat_speed_in: float | None = None


@dataclass
class EgoState:
    speed: float  # m/s
    position: tuple
    heading: float  # rad
    crashed: bool = False
    collision: str | None = None  # "vehicle" | "object" | "human" when crashed
    route_completion: float = 0.0


@dataclass
class Frame:
    t: int
    rgb: np.ndarray  # (H, W, 3) uint8, BGR
    depth: np.ndarray  # (H, W) float32 metres along the optical axis
    instance: np.ndarray  # (H, W) int32 index into `objects`, -1 for background
    objects: list[GTObject]
    ego: EgoState
    intrinsics: Intrinsics
    info: dict = field(default_factory=dict)
    route: np.ndarray | None = None  # (M, 3): ego-lane centreline ahead, ground frame (x right, y fwd, s)


class SimBackend(ABC):
    @abstractmethod
    def reset(self, seed: int) -> Frame:
        """Start a new episode on the map/traffic defined by `seed`."""

    @abstractmethod
    def step(self, action=None) -> Frame:
        """Advance one tick. `action=None` lets the built-in autopilot drive;
        otherwise (steering, acceleration) in [-1, 1]."""

    @abstractmethod
    def close(self) -> None:
        ...

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

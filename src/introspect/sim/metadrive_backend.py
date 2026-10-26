"""MetaDrive implementation of SimBackend (Track A, runs on Apple Silicon)."""
import math
from dataclasses import dataclass, field

import introspect.sim.macos_compat  # noqa: F401  (must precede MetaDriveEnv creation)
import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.instance_camera import InstanceCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.traffic_participants.cyclist import Cyclist
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.component.vehicle.vehicle_type import LVehicle, XLVehicle
from metadrive.policy.idm_policy import IDMPolicy
from panda3d.core import Point3

from introspect.labels.geometry import amodal_box, box_area, colour_key, decode_instances, modal_boxes, to_route_coords
from introspect.sim.backend import EgoState, Frame, GTObject, Intrinsics, SimBackend
from introspect.sim.hazards import HazardConfig, HazardEvent, find_bend_exit, heading_change, route_polyline
from introspect.sim.sensors import CpuDepthCamera


@dataclass
class MetaDriveConfig:
    width: int = 640
    height: int = 360
    map_blocks: int = 5  # procedural map size; the map itself is determined by the seed
    traffic_density: float = 0.2
    accident_prob: float = 0.0  # chance per block of a stalled-car / cone obstacle
    ego_speed_kmh: float = 50.0  # IDM cruise speed of the ego (traffic keeps MetaDrive's default)
    autopilot: bool = True  # False -> step(action) drives the ego
    pedestrians_on_reset: int = 4
    pedestrian_respawn_every: int = 60  # steps; 0 disables
    pedestrians_per_respawn: int = 2
    pedestrian_range: tuple = (15.0, 70.0)  # metres ahead of the ego
    pedestrian_cross_prob: float = 0.2  # the rest stand at the roadside; step-out hazards do the crossing
    max_pedestrians: int = 10  # older ones are removed beyond this, to keep the sim fast
    safety_brake: bool = True  # autopilot brakes for anything in its corridor (uses ground truth)
    ego_time_headway: float = 1.0  # s, IDM desired time gap (MetaDrive default 1.5)
    ego_min_gap: float = 5.0  # m, IDM standstill gap (MetaDrive default 10)
    ego_accel: float = 2.5  # m/s^2-ish IDM acceleration factor (MetaDrive default 1.0 takes ~14 s to 50 km/h)
    hazards: HazardConfig = field(default_factory=HazardConfig)
    horizon: int = 2000


class EgoIDMPolicy(IDMPolicy):
    """Data-collection driver: MetaDrive IDM plus a ground-truth corridor brake.

    MetaDrive's IDM ignores pedestrians and still rear-ends traffic now and then, which would end
    collection episodes in wrecks. This driver is an oracle and is only used to *collect* data;
    closed-loop evaluation drives from the detector instead.
    """
    NORMAL_SPEED = 50.0  # km/h, overridden per backend
    SAFETY_BRAKE = True
    HALF_WIDTH = 1.0  # m, half the ego width
    MARGIN = 0.5  # m, lateral clearance
    BRAKE_DECEL = 7.0  # m/s^2 assumed for the last-moment brake (full brake in MetaDrive is stronger)

    def act(self, *args, **kwargs):
        steering, acc = super().act(*args, **kwargs)
        if self.SAFETY_BRAKE:
            # Brake late, like a driver who trusts their eyes: the hazard gets well inside the
            # braking zone before the oracle intervenes, which is where perception failures matter.
            gap = self._corridor_gap()
            v = self.control_object.speed
            stop = v * 0.3 + v * v / (2 * self.BRAKE_DECEL) + 3.0
            if gap < stop:
                acc = -1.0
            elif gap < 1.25 * stop:
                acc = min(acc, 0.0)
        action = [steering, acc]
        self.action_info["action"] = action
        return action

    def _corridor_gap(self):
        """Distance to the nearest object in (or, for pedestrians, about to enter) the ego corridor."""
        ego = self.control_object
        fwd = np.array(ego.heading)
        left = np.array([-fwd[1], fwd[0]])
        p0 = np.array(ego.position)
        gap = np.inf
        for obj in self.engine.get_objects().values():
            kind = _kind(obj)
            if obj is ego or kind is None:
                continue
            pos = np.array(obj.position)
            # pedestrians step out sideways: also check where they will be shortly
            future = (0.0, 0.75, 1.5) if kind != "vehicle" else (0.0,)
            vel = np.array(obj.velocity[:2]) if kind != "vehicle" else np.zeros(2)
            half = max(getattr(obj, "WIDTH", 1.0), 0.6) / 2
            for tau in future:
                rel = pos + vel * tau - p0
                lon, lat = rel @ fwd, rel @ left
                if 0 < lon < gap + ego.LENGTH and abs(lat) < self.HALF_WIDTH + half + self.MARGIN:
                    gap = min(gap, lon - getattr(obj, "LENGTH", 1.0) / 2 - ego.LENGTH / 2)
        return gap


def _ego_policy(cfg):
    return type("EgoIDMPolicy", (EgoIDMPolicy,), {
        "NORMAL_SPEED": cfg.ego_speed_kmh, "SAFETY_BRAKE": cfg.safety_brake,
        "TIME_WANTED": cfg.ego_time_headway, "DISTANCE_WANTED": cfg.ego_min_gap, "ACC_FACTOR": cfg.ego_accel})


def is_wreck(frame) -> bool:
    """Collisions that leave the scene unusable; a pedestrian nudging a crawling car is not one."""
    return frame.ego.collision in ("vehicle", "object") or (frame.ego.collision == "human" and frame.ego.speed > 2.0)


def body_bounds(obj):
    """Oriented bounds in the object's own frame (body model only), or None.

    Wheel nodes are skipped: on some MetaDrive models (LVehicle) they report bounds ~2 m wide.
    """
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for child in obj.origin.getChildren():
        if child.getName() == "wheel":
            continue
        b = child.getTightBounds(obj.origin)
        if b:
            lo, hi = np.minimum(lo, tuple(b[0])), np.maximum(hi, tuple(b[1]))
    return (lo, hi) if np.isfinite(lo).all() else None


def _kind(obj):
    if isinstance(obj, BaseVehicle):
        return "vehicle"
    if isinstance(obj, Pedestrian):
        return "person"
    if isinstance(obj, Cyclist):
        return "cyclist"
    return None


class MetaDriveBackend(SimBackend):
    def __init__(self, cfg: MetaDriveConfig = MetaDriveConfig(), rng_seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)
        W, H = cfg.width, cfg.height
        env_cfg = dict(
            num_scenarios=1, start_seed=0, map=cfg.map_blocks, store_map=False,
            traffic_density=cfg.traffic_density, accident_prob=cfg.accident_prob,
            image_observation=True, use_render=False,
            vehicle_config=dict(image_source="rgb_camera"),
            sensors={"rgb_camera": (RGBCamera, W, H), "depth_camera": (CpuDepthCamera, W, H),
                     "instance_camera": (InstanceCamera, W, H)},
            crash_vehicle_done=False, crash_object_done=False, crash_human_done=False,
            out_of_road_done=False, horizon=cfg.horizon,
            show_interface=False, show_logo=False, show_fps=False, log_level=50,
        )
        if cfg.autopilot:
            env_cfg["agent_policy"] = _ego_policy(cfg)
        self._seed_window = None
        self._env_cfg = env_cfg
        self.env = None
        self.t = 0
        self._peds = []  # ambient pedestrian ids, oldest first
        self._walkers = {}  # pedestrian id -> (world velocity, yields); re-applied each step (friction stops them)
        self._hazard_ids = {}  # object id -> hazard kind
        self._events = []  # pending HazardEvents, sorted by t
        self._blocked_steps = 0  # consecutive steps the ego has waited behind a stalled car
        self._ambush = {}  # hidden pedestrian id -> (velocity once triggered, trigger time-to-reach in s)
        self._info = {}
        self._bounds = {}  # object id -> body bounds; getTightBounds walks every vertex, so cache it

    # ---------- episode control ----------
    def reset(self, seed: int, hazards: list[HazardEvent] | None = None, ego_speed_kmh: float | None = None) -> Frame:
        """Start episode `seed`; `hazards` (see hazards.plan_hazards) are injected at their steps.
        `ego_speed_kmh` overrides the autopilot cruise speed for this episode."""
        if self.env is None or not (self._seed_window[0] <= seed < self._seed_window[1]):
            self._open(seed)
        else:
            self._clear_spawned()
        self.env.reset(seed=seed)
        # macOS forces MetaDrive on-screen, which makes it render every physics substep and sleep to
        # real time. We only read the last frame, so run unthrottled (~2.5x faster).
        self.env.engine.force_fps.disable()
        if self.cfg.autopilot:
            policy = self.env.engine.get_policy(self.env.agent.id)
            policy.NORMAL_SPEED = policy.target_speed = ego_speed_kmh or self.cfg.ego_speed_kmh
        self._bounds = {}
        self.t = 0
        self._events = sorted(hazards or [], key=lambda e: e.t)
        self._blocked_steps = 0
        self._spawn_pedestrians(self.cfg.pedestrians_on_reset)
        *_, self._info = self.env.step([0.0, 0.0])  # one tick so the new pedestrians are rendered and tagged
        return self._frame()

    def step(self, action=None) -> Frame:
        if action is None and not self.cfg.autopilot:
            raise ValueError("autopilot is off: step() needs (steering, acceleration)")
        triggered = []
        while self._events and self._events[0].t <= self.t:
            event = self._events.pop(0)
            triggered.append({**event.to_dict(), **self._inject(event)})
        towed = self._tow_stalled_cars()
        if towed:
            triggered.append({"kind": "tow", "t": self.t, "params": {}, "obj_id": towed})
        for pid in self._trigger_ambush():
            triggered.append({"kind": "occluded_go", "t": self.t, "params": {}, "obj_id": pid})
        self._remove_passed_hazards()
        self._walk()
        *_, self._info = self.env.step(action if action is not None else [0.0, 0.0])
        self.t += 1
        every = self.cfg.pedestrian_respawn_every
        if every and self.t % every == 0:
            self._spawn_pedestrians(self.cfg.pedestrians_per_respawn)
        frame = self._frame()
        frame.info["hazards"] = triggered
        return frame

    def queue_hazard(self, event: HazardEvent):
        """Inject `event` at the next step(), whatever its `t` (interactive use; reset() clears it)."""
        self._events.insert(0, HazardEvent(event.kind, self.t, event.params))

    def close(self):
        if self.env is not None:
            self._clear_spawned()
            self.env.close()
            self.env = None

    def _open(self, seed):
        # MetaDrive fixes the seed range at construction; reopen in blocks of 1000 maps.
        if self.env is not None:
            self.close()
        base = (seed // 1000) * 1000
        self._seed_window = (base, base + 1000)
        self.env = MetaDriveEnv({**self._env_cfg, "start_seed": base, "num_scenarios": 1000})

    # ---------- pedestrians ----------
    def _spawn_pedestrians(self, n):
        """Pedestrians ahead of the ego: some cross the road, the rest stand at the roadside."""
        ego = self.env.agent
        fwd = np.array(ego.heading)
        left = np.array([-fwd[1], fwd[0]])
        lo, hi = self.cfg.pedestrian_range
        for _ in range(n):
            side = self.rng.choice([-1, 1])
            crossing = self.rng.random() < self.cfg.pedestrian_cross_prob
            lateral = self.rng.uniform(3.0, 7.0) if crossing else self.rng.uniform(4.0, 8.0)
            pos = np.array(ego.position) + fwd * self.rng.uniform(lo, hi) + left * side * lateral
            direction = -side * left if crossing else fwd * self.rng.choice([-1, 1])
            ped = self.env.engine.spawn_object(
                Pedestrian, position=pos.tolist(), heading_theta=float(np.arctan2(direction[1], direction[0])),
                random_seed=int(self.rng.integers(1 << 30)))
            self._peds.append(ped.id)
            if crossing:
                self._walkers[ped.id] = (direction * self.rng.uniform(0.8, 1.8), True)
        excess = len(self._peds) - self.cfg.max_pedestrians
        if excess > 0:
            for pid in self._peds[:excess]:
                self._walkers.pop(pid, None)
            self.env.engine.clear_objects(self._peds[:excess], force_destroy=True)
            self._peds = self._peds[excess:]

    def _walk(self):
        """Keep crossing pedestrians walking.

        Ambient walkers wait at the kerb while the ego is about to pass, but never stop once they are
        in the ego's corridor (that would block the car forever). Step-out hazards never wait.
        """
        objects = self.env.engine.get_objects()
        ego = self.env.agent
        ego_now = np.array(ego.position)
        fwd = np.array(ego.heading)
        left = np.array([-fwd[1], fwd[0]])
        ego_soon = ego_now + fwd * ego.speed * 1.5
        for pid, (vel, yields) in self._walkers.items():
            if pid not in objects:
                continue
            ped = objects[pid]
            pos = np.array(ped.position)
            in_corridor = abs((pos - ego_now) @ left) < 2.5
            ahead = pos + vel * 1.5  # where it would be in 1.5 s
            blocked = yields and not in_corridor and \
                min(np.linalg.norm(ahead - ego_now), np.linalg.norm(ahead - ego_soon)) < 5.0
            ped.set_velocity(vel.tolist(), value=0.0 if blocked else float(np.linalg.norm(vel)))

    # ---------- hazards ----------
    def _inject(self, event: HazardEvent) -> dict:
        ego = self.env.agent
        lane = ego.navigation.current_lane or ego.lane
        long, _ = lane.local_coordinates(ego.position)
        dist, xy, hdg, lanes, longs = route_polyline(ego.navigation, lane, long)
        if len(dist) == 0:
            return {"placed": False}
        if event.kind == "ped_stepout":
            return self._inject_stepout(event.params, dist, xy, hdg)
        if event.kind == "stalled_car":
            return self._inject_stalled(event.params, dist, hdg, lanes, longs)
        if event.kind == "occluded_stepout":
            return self._inject_occluded(event.params, dist, xy, hdg, lanes, longs)
        raise ValueError(event.kind)

    def _inject_stepout(self, p, dist, xy, hdg):
        v = max(self.env.agent.speed, 0.6 * self.cfg.ego_speed_kmh / 3.6)
        d = float(np.clip(v * p["lead_time"], 12.0, 60.0))
        if d > dist[-1]:
            return {"placed": False}
        i = int(np.searchsorted(dist, d))
        normal = np.array([-np.sin(hdg[i]), np.cos(hdg[i])])
        start = xy[i] + normal * p["lateral"]
        direction = -np.sign(p["lateral"]) * normal
        ped = self.env.engine.spawn_object(
            Pedestrian, position=start.tolist(), heading_theta=float(np.arctan2(direction[1], direction[0])),
            random_seed=int(self.rng.integers(1 << 30)))
        self._walkers[ped.id] = (direction * p["speed"], False)
        self._hazard_ids[ped.id] = "ped_stepout"
        return {"placed": True, "obj_id": ped.id, "ahead_m": round(d, 1)}

    def _inject_stalled(self, p, dist, hdg, lanes, longs):
        h = self.cfg.hazards
        exit_d = find_bend_exit(dist, hdg, h.stalled_min_ahead, h.stalled_max_ahead, h.stalled_bend_deg)
        after_bend = exit_d is not None
        d = exit_d + p["after_bend"] if after_bend else float(self.rng.uniform(h.stalled_min_ahead,
                                                                              h.stalled_min_ahead + 40))
        others = [np.array(o.position) for o in self.env.engine.get_objects().values() if _kind(o)]
        for _ in range(5):  # don't drop it onto another car
            if d > dist[-1]:
                return {"placed": False}
            i = int(np.searchsorted(dist, d))
            pos = np.array(lanes[i].position(longs[i], 0))
            if all(np.linalg.norm(pos - q) > 10.0 for q in others):
                break
            d += 12.0
        else:
            return {"placed": False}
        vtype = self.env.engine.traffic_manager.random_vehicle_type()
        car = self.env.engine.spawn_object(
            vtype, vehicle_config={"spawn_lane_index": lanes[i].index, "spawn_longitude": float(longs[i])})
        car.set_break_down()
        self._hazard_ids[car.id] = "stalled_car"
        return {"placed": True, "obj_id": car.id, "ahead_m": round(float(d), 1), "after_bend": after_bend}

    def _inject_occluded(self, p, dist, xy, hdg, lanes, longs):
        """Park a tall vehicle beside the ego lane and hide a pedestrian just beyond its front bumper."""
        cls = XLVehicle if p["truck"] else LVehicle
        car_len = cls.DEFAULT_LENGTH
        # The car only hides the pedestrian on a straight approach; on a bend the camera sees round it.
        turn = heading_change(hdg, max(1, int(30.0 / 2.0)))  # over the 30 m before each sample
        d_car = p["car_ahead"]
        while d_car + car_len < dist[-1] and turn[int(np.searchsorted(dist, d_car + car_len))] > 8.0:
            d_car += 10.0
            if d_car > p["car_ahead"] + 40.0:
                return {"placed": False, "reason": "no straight stretch"}
        d_ped = d_car + car_len / 2 + 0.8
        if d_ped > dist[-1]:
            return {"placed": False}
        i, j = int(np.searchsorted(dist, d_car)), int(np.searchsorted(dist, d_ped))
        side = np.sign(p["lateral"])
        normal = lambda k: np.array([-np.sin(hdg[k]), np.cos(hdg[k])])
        car_pos = xy[i] + normal(i) * p["lateral"]
        ped_pos = xy[j] + normal(j) * (p["lateral"] + 0.2 * side)
        others = [np.array(o.position) for o in self.env.engine.get_objects().values() if _kind(o)]
        if any(np.linalg.norm(car_pos - q) < 8.0 or np.linalg.norm(ped_pos - q) < 3.0 for q in others):
            return {"placed": False}
        car = self.env.engine.spawn_object(
            cls, vehicle_config={"spawn_lane_index": lanes[i].index, "spawn_longitude": float(longs[i])})
        car.set_position(car_pos.tolist())
        car.set_heading_theta(float(hdg[i]))
        car.set_break_down()
        direction = -side * normal(j)
        ped = self.env.engine.spawn_object(
            Pedestrian, position=ped_pos.tolist(), heading_theta=float(np.arctan2(direction[1], direction[0])),
            random_seed=int(self.rng.integers(1 << 30)))
        self._hazard_ids[car.id] = "parked_car"
        self._hazard_ids[ped.id] = "occluded_stepout"
        self._ambush[ped.id] = (direction * p["speed"], p["trigger_time"])
        return {"placed": True, "obj_id": ped.id, "car_id": car.id, "ahead_m": round(float(d_car), 1)}

    def _trigger_ambush(self):
        """Release hidden pedestrians once the ego is `trigger_time` seconds away."""
        ego = self.env.agent
        objects = self.env.engine.get_objects()
        fwd = np.array(ego.heading)
        released = []
        for pid, (vel, trigger_time) in list(self._ambush.items()):
            if pid not in objects:
                self._ambush.pop(pid)
                continue
            lon = (np.array(objects[pid].position) - np.array(ego.position)) @ fwd
            if lon <= max(ego.speed, 4.0) * trigger_time:
                self._walkers[pid] = (vel, False)
                self._ambush.pop(pid)
                released.append(pid)
        return released

    def _remove_passed_hazards(self, behind_m: float = 30.0):
        """Hazard objects the ego has driven past only cost sim time (and parked cars jam traffic)."""
        ego = self.env.agent
        objects = self.env.engine.get_objects()
        fwd = np.array(ego.heading)
        gone = [oid for oid in self._hazard_ids if oid in objects
                and (np.array(objects[oid].position) - np.array(ego.position)) @ fwd < -behind_m]
        if gone:
            self.env.engine.clear_objects(gone, force_destroy=True)
            for oid in gone:
                self._hazard_ids.pop(oid)
                self._walkers.pop(oid, None)
                self._ambush.pop(oid, None)

    def _tow_stalled_cars(self, wait_steps: int = 30, near_m: float = 25.0):
        """MetaDrive's IDM will not drive around a broken-down car; once the ego has waited behind
        one for `wait_steps`, remove it so the episode keeps producing moving traffic."""
        ego = self.env.agent
        objects = self.env.engine.get_objects()
        fwd = np.array(ego.heading)
        stalled = [oid for oid, k in self._hazard_ids.items() if k == "stalled_car" and oid in objects]
        close = [oid for oid in stalled
                 if 0 < (np.array(objects[oid].position) - np.array(ego.position)) @ fwd < near_m]
        self._blocked_steps = self._blocked_steps + 1 if close and ego.speed < 0.5 else 0
        if self._blocked_steps < wait_steps:
            return None
        self.env.engine.clear_objects(close, force_destroy=True)
        for oid in close:
            self._hazard_ids.pop(oid)
        self._blocked_steps = 0
        return close

    def _clear_spawned(self):
        """Remove our pedestrians and hazard vehicles; MetaDrive refuses to reset while they exist."""
        engine = self.env.engine if self.env is not None else None
        if engine is not None:
            ids = set(self._hazard_ids)
            engine.clear_objects(lambda o: isinstance(o, Pedestrian) or o.id in ids, force_destroy=True)
        self._peds = []
        self._walkers = {}
        self._hazard_ids = {}
        self._ambush = {}

    # ---------- observation ----------
    CAMERA_FORWARD = 0.8  # m, MetaDrive's DEFAULT_SENSOR_OFFSET ahead of the vehicle origin

    def _ground_frame(self):
        """Origin and axes of the ego ground frame (x right, y forward) at the camera."""
        ego = self.env.agent
        fwd = np.array(ego.heading, dtype=np.float64)
        right = np.array([fwd[1], -fwd[0]])
        return np.array(ego.position) + fwd * self.CAMERA_FORWARD, right, fwd

    def _route(self, origin, right, fwd, length=160.0):
        ego = self.env.agent
        lane = ego.navigation.current_lane or ego.lane
        long, _ = lane.local_coordinates(ego.position)
        dist, xy, *_ = route_polyline(ego.navigation, lane, long, length=length)
        if len(dist) < 2:
            return None
        rel = xy - origin
        return np.column_stack([rel @ right, rel @ fwd, dist - self.CAMERA_FORWARD]).astype(np.float32)

    def _intrinsics(self, lens):
        W, H = self.cfg.width, self.cfg.height
        hfov, vfov = lens.getFov()
        return Intrinsics(fx=W / 2 / math.tan(math.radians(hfov) / 2), fy=H / 2 / math.tan(math.radians(vfov) / 2),
                          cx=W / 2, cy=H / 2, width=W, height=H)

    def _frame(self) -> Frame:
        engine, ego = self.env.engine, self.env.agent
        rgb_cam = engine.get_sensor("rgb_camera")
        K = self._intrinsics(rgb_cam.lens)
        rgb = rgb_cam.perceive(to_float=False)[..., :3].copy()
        depth = engine.get_sensor("depth_camera").perceive()[..., 0]
        inst_img = engine.get_sensor("instance_camera").perceive(to_float=False)[..., :3]

        origin, right, fwd = self._ground_frame()
        route = self._route(origin, right, fwd)
        objs, keys, centres, vels, depth_extent = [], {}, [], [], []
        for oid, obj in engine.get_objects().items():
            kind = _kind(obj)
            if kind is None or obj is ego:
                continue
            if oid not in self._bounds:
                self._bounds[oid] = body_bounds(obj)
            if self._bounds[oid] is None:
                continue
            lo, hi = self._bounds[oid]
            lo = (lo[0], lo[1], min(lo[2], -obj.origin.getZ()))  # extend down to the ground (world z=0)
            corners = np.array([tuple(rgb_cam.cam.getRelativePoint(obj.origin, Point3(x, y, z)))
                                for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            amodal = amodal_box(corners, K)
            if amodal is None:
                continue
            if oid in engine.id_c:
                keys[colour_key(np.array(engine.id_c[oid]) * 255)] = len(objs)
            centre = corners.mean(axis=0)
            rel = np.array(obj.position) - origin
            centres.append((rel @ right, rel @ fwd))
            v = np.array(obj.velocity[:2], dtype=np.float64)
            vels.append((v @ right, v @ fwd))
            depth_extent.append(centre[1] - corners[:, 1].min())
            objs.append(GTObject(obj_id=oid, kind=kind, dist=float(max(corners[:, 1].min(), 0.0)),
                                 lat=float(centre[0]), amodal_box=amodal, box=None, visible_px=0,
                                 visibility=0.0, speed=float(getattr(obj, "speed", 0.0)),
                                 hazard=self._hazard_ids.get(oid)))

        if route is not None and objs:
            s_c, lat, k = to_route_coords(np.array(centres), route)
            seg = np.diff(route[:, :2], axis=0)
            tan = seg / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
            left = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
            v_lat = np.einsum("nk,nk->n", np.array(vels), left[k])
            for o, sc, la, vl, ext in zip(objs, s_c, lat, v_lat, depth_extent):
                o.route_s = float(sc - ext)
                o.lane_lat = float(la)
                o.lat_speed_in = float(-np.sign(la) * vl)

        instance = decode_instances(inst_img, keys)
        boxes, counts = modal_boxes(instance, len(objs))
        for o, b, c in zip(objs, boxes, counts):
            o.box, o.visible_px = b, c
            o.visibility = min(1.0, box_area(b) / max(box_area(o.amodal_box), 1.0)) if b else 0.0
            o.fill = c / max(box_area(b), 1.0) if b else 0.0

        collision = ("vehicle" if ego.crash_vehicle else "object" if ego.crash_object
                     else "human" if ego.crash_human else None)
        state = EgoState(speed=float(ego.speed), position=tuple(ego.position), heading=float(ego.heading_theta),
                         crashed=collision is not None, collision=collision,
                         route_completion=float(self._info.get("route_completion", 0.0)))
        return Frame(t=self.t, rgb=rgb, depth=depth, instance=instance, objects=objs, ego=state, intrinsics=K,
                     info={"seed": self.env.current_seed}, route=route)

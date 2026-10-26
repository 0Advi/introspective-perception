"""The live pipeline in its own process: MetaDrive -> weather effects -> frozen YOLOv8n -> labels ->
monitor -> fallback. MetaDrive opens a real window on macOS and wants the main thread, so it runs
here (spawned process) instead of inside the web server.

Protocol: the server puts command dicts on `cmd_q`; the worker puts ("frame", state, jpeg) or
("status", dict) tuples on `out_q` (dropping stale frames if the server falls behind).
"""
import queue
import time
import traceback

import numpy as np

DEFAULTS = {"seed": 905, "speed": 45.0, "levels": {e: 0.0 for e in ("fog", "rain", "night", "glare", "blur")},
            "apply_fallback": True, "auto_hazards": False, "max_fps": 10.0}
SUN_UV = (0.6, 0.42)  # low sun just above the horizon, right of centre (glare effect context)
AUTO_HAZARD_HORIZON = 600  # steps planned per episode when auto hazards are on
EVENT_CAPTION_STEPS = 40  # an event-driven scenario caption stays up for 4 s
HAZARD_RETRIES, HAZARD_RETRY_EVERY = 12, 5  # a requested hazard that can't be placed is retried for ~6 s


def monitor_choices():
    """Saved monitor checkpoints by id -> {path, label}."""
    import torch
    from introspect.monitor.model import MODELS
    files = {"detector": "monitor_prelim.pt", "all": "monitor_prelim_all.pt",
             "detector_pilot2": "monitor_prelim_pilot2.pt", "all_pilot2": "monitor_prelim_all_pilot2.pt"}
    out = {}
    for k, name in files.items():
        p = MODELS / name
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            fs = "detector signals only" if ck.get("feature_set") == "detector signals only" else "all 13 signals"
            root = str(ck.get("root", "?")).rstrip("/").split("/")[-1]
            out[k] = {"path": p, "label": f"GRU · {fs} · trained on {root} ({ck.get('train_maps', '?')} maps)"}
    return out


def _put(out_q, item):
    try:
        out_q.put_nowait(item)
    except queue.Full:
        try:
            out_q.get_nowait()
        except queue.Empty:
            pass
        try:
            out_q.put_nowait(item)
        except queue.Full:
            pass


class LivePipeline:
    def __init__(self, out_q):
        self.out_q = out_q
        status = lambda msg: _put(out_q, ("status", {"phase": "loading", "msg": msg}))
        status("loading YOLOv8n")
        from introspect.corrupt import Corruptor
        from introspect.labels.failure import LabelConfig
        from introspect.perception.detector import Detector
        self.det, self.cor, self.label_cfg = Detector(), Corruptor(), LabelConfig()
        status("loading monitor")
        self.load_monitor()
        status("starting MetaDrive (a simulator window will open)")
        from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig
        self.sim = MetaDriveBackend(MetaDriveConfig(horizon=1_000_000), rng_seed=0)
        self.opts = {**DEFAULTS, "levels": dict(DEFAULTS["levels"])}
        self.playing = False
        self.events = []  # recent hazard/episode events for the UI
        self.frame_times = []
        self.dirty = False
        self.reset(self.opts["seed"], self.opts["speed"])

    def load_monitor(self, which="detector"):
        """`which` is a checkpoint id from monitor_choices(): "detector" (GRU on detector signals only,
        the default), "all" (all 13 signals), or their "_pilot2" variants when kept."""
        from introspect.monitor.evaluation import OnsetTracker
        from introspect.monitor.model import Fallback, OnlineMonitor, load_monitor
        choices = monitor_choices()
        if which not in choices:
            which = "detector"
        mon = load_monitor(choices[which]["path"])
        self.monitor_which = which
        self.monitor_meta = {k: v for k, v in mon.meta.items() if not hasattr(v, "tolist")}
        self.monitor_meta["which"] = which
        self.monitor_meta["choices"] = [{"id": k, "label": v["label"]} for k, v in choices.items()]
        self.online, self.fallback = OnlineMonitor(mon), Fallback(mon.meta.get("thresholds"))
        self.tracker = OnsetTracker()

    # ---------- commands ----------
    def reset(self, seed, speed):
        from introspect.sim.hazards import plan_hazards
        self.opts["seed"], self.opts["speed"] = int(seed), float(speed)
        self.sim.rng = np.random.default_rng(seed)  # ambient pedestrians follow the seed
        self.rng = np.random.default_rng([seed, 1])
        hazards = plan_hazards(self.rng, AUTO_HAZARD_HORIZON, self.sim.cfg.hazards) if self.opts["auto_hazards"] else None
        self.sim.reset(int(seed), hazards=hazards, ego_speed_kmh=float(speed))
        self.online.reset()
        self.fallback.reset()
        self.events = [{"t": 0, "kind": "reset", "text": f"map seed {seed}, cruise {speed:.0f} km/h"
                        + (f", {len(hazards)} hazards planned" if hazards else "")}]
        self.crashed = None
        self.pending, self.retry_at = {}, None  # user-requested hazards awaiting placement
        self.tracker.reset()
        self.scenario, self.scn_t0, self.caption, self.caption_until = None, 0, "", None
        self.step()  # show the first frame straight away

    def start_scenario(self, sid):
        from app.scenarios import BY_ID
        scn = BY_ID[sid]
        self.opts["levels"] = scn.levels(0)
        self.reset(scn.seed, scn.speed)
        self.scenario, self.scn_t0 = scn, self.sim.t
        self.caption = scn.caption(0)
        self.events.append({"t": self.sim.t, "kind": "info", "text": f"scenario: {scn.title}"})
        self.playing = True

    def stop_scenario(self, why):
        if self.scenario:
            self.events.append({"t": self.sim.t, "kind": "info", "text": f"scenario {why}"})
        self.scenario, self.caption = None, "" if why != "complete" else self.caption

    def handle(self, c):
        cmd = c.get("cmd")
        if cmd == "reset":
            if "auto_hazards" in c:
                self.opts["auto_hazards"] = bool(c["auto_hazards"])
            self.reset(c.get("seed", self.opts["seed"]), c.get("speed", self.opts["speed"]))
        elif cmd == "play":
            self.playing = self.crashed is None
        elif cmd == "pause":
            self.playing = False
            self.dirty = True  # publish the paused state
        elif cmd == "step":
            self.playing = False
            if self.crashed is None:
                self.step()
        elif cmd == "scenario":
            self.start_scenario(c["id"])
        elif cmd == "stop_scenario":
            self.stop_scenario("stopped")
            self.dirty = True
        elif cmd == "levels":
            self.stop_scenario("stopped (manual weather)")
            self.opts["levels"].update({k: float(np.clip(v, 0, 1)) for k, v in c["levels"].items()})
            self.dirty = True  # paused: re-render the current frame with the new weather (once per batch)
        elif cmd == "speed":
            self.opts["speed"] = float(c["speed"])
            self.dirty = True
        elif cmd == "fallback":
            self.opts["apply_fallback"] = bool(c["on"])
            self.dirty = True
        elif cmd == "auto_hazards":
            self.opts["auto_hazards"] = bool(c["on"])
            self.dirty = True
        elif cmd == "hazard":
            self.request_hazard(c["kind"], HAZARD_RETRIES)
            self.events.append({"t": self.sim.t, "kind": "request", "text": f"{c['kind']} requested"})
            self.dirty = True  # placed on the next step
        elif cmd == "reload_monitor":
            self.load_monitor(self.monitor_which)
            self.events.append({"t": self.sim.t, "kind": "info", "text": "monitor reloaded"})
        elif cmd == "monitor":
            self.load_monitor(c["which"])
            self.events.append({"t": self.sim.t, "kind": "info", "text": f"monitor: {self.monitor_meta['feature_set']}"})
            self.dirty = True

    def request_hazard(self, kind, retries):
        from app.common import hazard_event
        self.sim.queue_hazard(hazard_event(kind, self.rng, self.sim.cfg.hazards))
        self.pending[kind] = retries

    def _retry_unplaced(self, h):
        """User-requested hazards often can't be placed at once (no straight stretch, traffic in the
        way): try again every few steps for a while instead of giving up."""
        left = self.pending.pop(h["kind"], None)
        if h.get("placed", True) or left is None:
            return False
        if left > 0:
            self.retry_at = (self.sim.t + HAZARD_RETRY_EVERY, h["kind"], left - 1)
            return True
        return False

    def _unblock(self, frame, wait_steps=40):
        """Ambient (non-hazard) pedestrians sometimes stand in the lane on a bend and the autopilot
        waits forever; after `wait_steps` stuck behind one, move it to the roadside (demo only)."""
        if frame.ego.speed > 0.3:
            self.blocked = 0
            return
        self.blocked = getattr(self, "blocked", 0) + 1
        if self.blocked < wait_steps:
            return
        self.blocked = 0
        objects = self.sim.env.engine.get_objects()
        h = frame.ego.heading
        left = np.array([-np.sin(h), np.cos(h)])
        for o in frame.objects:
            if (o.kind == "person" and o.hazard is None and o.route_s is not None and o.route_s < 12
                    and abs(o.lane_lat or 9.0) < 2.5 and o.obj_id in objects):
                side = np.sign(o.lane_lat) or 1.0
                objects[o.obj_id].set_position((np.array(objects[o.obj_id].position) + left * side * 7.0).tolist())
                self.events.append({"t": frame.t, "kind": "info", "text": "a pedestrian standing in the lane stepped aside"})

    # ---------- one tick ----------
    def step(self, advance=True):
        from app.common import overlay_live
        from introspect.data.episode_io import jpeg_roundtrip
        from introspect.labels.failure import label_frame
        from introspect.monitor.signals import detection_signals
        from introspect.sim.metadrive_backend import is_wreck
        t0 = time.perf_counter()
        if advance or not hasattr(self, "frame"):
            self.frame = self.sim.step()
            if self.scenario:
                rel = self.frame.t - self.scn_t0
                self.opts["levels"] = self.scenario.levels(rel)
                self.caption = self.scenario.caption(rel)
                for h in self.frame.info.get("hazards", []):
                    if h.get("placed", True) and h["kind"] in self.scenario.event_captions:
                        self.caption_until = (self.frame.t + EVENT_CAPTION_STEPS, self.scenario.event_captions[h["kind"]])
                if self.caption_until and self.frame.t < self.caption_until[0]:
                    self.caption = self.caption_until[1]
                for kind in self.scenario.hazards_at(rel):
                    self.request_hazard(kind, HAZARD_RETRIES)
                if rel >= self.scenario.duration:
                    self.playing = False
                    self.stop_scenario("complete")
            self._unblock(self.frame)
            if self.retry_at and self.sim.t >= self.retry_at[0]:
                _, kind, left = self.retry_at
                self.retry_at = None
                self.request_hazard(kind, left)
            for h in self.frame.info.get("hazards", []):
                if self._retry_unplaced(h):
                    continue  # silent retry
                placed = h.get("placed", True)
                where = f" {h['ahead_m']:.0f} m ahead" if h.get("ahead_m") is not None else ""
                text = {"occluded_go": "hidden pedestrian starts running", "tow": "stalled car towed away"}.get(
                    h["kind"], f"{h['kind']} {'placed' + where if placed else 'could not be placed here'}")
                self.events.append({"t": self.frame.t, "kind": h["kind"], "text": text})
        frame = self.frame
        levels = {k: v for k, v in self.opts["levels"].items() if v > 0}
        img = self.cor(frame.rgb, frame.depth, levels, rng=np.random.default_rng(frame.t), sun_uv=SUN_UV, angle_deg=0.0)
        img, jpeg = jpeg_roundtrip(img)  # exactly what the collection pipeline feeds the detector
        dets = self.det(img)
        lab = label_frame(frame, dets, self.label_cfg)
        from introspect.monitor.signals import FEATURES
        self.signals = dict(zip(FEATURES, detection_signals(dets, img, frame.ego.speed)))
        if advance or not hasattr(self, "risk"):
            self.risk = self.online.update(list(self.signals.values()))
            self.level = self.fallback.update(self.risk)
            lead = self.tracker.update(lab["failure"], self.level != "normal")
            if lead is not None:
                self.events.append({"t": frame.t, "kind": "onset_warned" if lead else "onset_missed",
                                    "text": f"failure onset — warned {lead / 10:.1f} s ahead" if lead
                                    else "failure onset — no advance warning"})
        target = self.opts["speed"] * (self.fallback.speed_factor if self.opts["apply_fallback"] else 1.0)
        policy = self.sim.env.engine.get_policy(self.sim.env.agent.id)
        policy.NORMAL_SPEED = policy.target_speed = target
        if is_wreck(frame) and self.crashed is None:
            self.crashed = frame.ego.collision
            self.playing = False
            self.events.append({"t": frame.t, "kind": "crash", "text": f"collision with {frame.ego.collision}"})
        route_done = frame.ego.route_completion > 0.97
        now = time.perf_counter()
        self.frame_times = [x for x in self.frame_times if now - x < 2.0] + [now]
        self.events = self.events[-12:]
        state = {
            "t": frame.t, "seed": self.opts["seed"], "speed_ms": round(frame.ego.speed, 2),
            "cruise_kmh": self.opts["speed"], "target_kmh": round(target, 1),
            "levels": self.opts["levels"], "apply_fallback": self.opts["apply_fallback"],
            "auto_hazards": self.opts["auto_hazards"],
            "zone": round(lab["zone"], 1), "failure": lab["failure"], "missed": len(lab["missed"]),
            "phantoms": len(lab["phantoms"]), "n_relevant": lab["n_relevant"], "n_gt": lab["n_gt"],
            "n_det": lab["n_det"], "risk": round(self.risk, 4), "fallback": self.level,
            "thresholds": {"enter": self.fallback.ENTER[1:], "exit": self.fallback.EXIT[1:]},
            "speed_factor": self.fallback.SPEED_FACTOR, "playing": self.playing, "crashed": self.crashed,
            "route_completion": round(frame.ego.route_completion, 3), "route_done": route_done,
            "fps": round(len(self.frame_times) / 2.0, 1), "step_ms": round((now - t0) * 1000),
            "advanced": advance, "events": self.events, "monitor": self.monitor_meta,
            "overlay": overlay_live(frame, dets, lab, self.label_cfg),
            "signals": {k: round(float(v), 4) for k, v in self.signals.items()},
            "warning_stats": self.tracker.stats(), "caption": self.caption,
            "scenario": None if not self.scenario else {**self.scenario.to_dict(),
                                                        "progress": round(min(1.0, (frame.t - self.scn_t0) / self.scenario.duration), 3)},
        }
        _put(self.out_q, ("frame", state, jpeg.tobytes()))
        if route_done and self.playing and not self.scenario:
            self.reset(self.opts["seed"] + 1, self.opts["speed"])
            self.playing = True


def run(cmd_q, out_q):
    """Process entry point."""
    try:
        pipe = LivePipeline(out_q)
    except Exception:
        _put(out_q, ("status", {"phase": "error", "msg": traceback.format_exc()}))
        return
    _put(out_q, ("status", {"phase": "ready", "msg": "simulator ready"}))
    next_t = time.perf_counter()
    while True:
        try:
            timeout = max(0.0, next_t - time.perf_counter()) if pipe.playing else 0.2
            try:
                c = cmd_q.get(timeout=timeout)
                if c.get("cmd") == "quit":
                    break
                pipe.handle(c)
                while True:  # drain the rest without waiting
                    c = cmd_q.get_nowait()
                    if c.get("cmd") == "quit":
                        raise SystemExit
                    pipe.handle(c)
            except queue.Empty:
                pass
            if pipe.dirty and not pipe.playing:
                pipe.step(advance=False)
            pipe.dirty = False
            if pipe.playing and time.perf_counter() >= next_t:
                next_t = time.perf_counter() + 1.0 / pipe.opts["max_fps"]
                pipe.step()
        except SystemExit:
            break
        except Exception:
            pipe.playing = False
            _put(out_q, ("status", {"phase": "warning", "msg": traceback.format_exc(limit=4)}))
    pipe.sim.close()

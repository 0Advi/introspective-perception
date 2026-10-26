"""FastAPI server: static frontend, live WebSocket (bridged to the sim worker process), replay and
results APIs, and a retrain job runner."""
import asyncio
import collections
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATIC = Path(__file__).resolve().parent / "static"
MEDIA = {"contact_sheet.jpg": DATA / "calib" / "contact_sheet.jpg",
         "roc_held_out.png": ROOT / "docs" / "figures" / "roc_held_out.png",
         "timeline_702.png": ROOT / "docs" / "figures" / "timeline_702.png"}


# ---------- live: bridge between the worker process and WebSocket clients ----------
class LiveBridge:
    def __init__(self):
        self.ctx = mp.get_context("spawn")
        self.cmd_q, self.out_q, self.proc = None, None, None
        self.clients: set[WebSocket] = set()
        self.last_frame = None  # (state json, jpeg bytes)
        self.status = {"phase": "stopped", "msg": "simulator not started"}

    def start(self):
        if self.proc is not None and self.proc.is_alive():
            return
        from app import sim_worker
        self.cmd_q, self.out_q = self.ctx.Queue(), self.ctx.Queue(maxsize=3)
        self.status = {"phase": "loading", "msg": "starting simulator process"}
        self.proc = self.ctx.Process(target=sim_worker.run, args=(self.cmd_q, self.out_q), daemon=True)
        self.proc.start()

    def stop(self):
        if self.proc is not None and self.proc.is_alive():
            self.cmd_q.put({"cmd": "quit"})
            self.proc.join(timeout=5)
            if self.proc.is_alive():
                self.proc.terminate()
        self.proc = None
        self.status = {"phase": "stopped", "msg": "simulator stopped"}

    def send(self, cmd: dict):
        if self.proc is not None and self.proc.is_alive():
            self.cmd_q.put(cmd)

    async def pump(self):
        """Forward worker output to every client; runs for the server's lifetime."""
        loop = asyncio.get_running_loop()
        while True:
            if self.out_q is None:
                await asyncio.sleep(0.2)
                continue
            if self.proc is not None and not self.proc.is_alive() and self.status["phase"] not in ("stopped", "error"):
                self.status = {"phase": "error", "msg": f"simulator process exited (code {self.proc.exitcode})"}
                await self.broadcast_status()
            try:
                item = await loop.run_in_executor(None, self._get)
            except Exception:
                await asyncio.sleep(0.2)
                continue
            if item is None:
                continue
            if item[0] == "status":
                self.status = item[1]
                await self.broadcast_status()
            else:
                _, state, jpeg = item
                self.last_frame = (json.dumps({"type": "frame", **state}), jpeg)
                await self.broadcast(*self.last_frame)

    def _get(self):
        try:
            return self.out_q.get(timeout=0.5)
        except queue.Empty:
            return None

    async def broadcast_status(self):
        await self.broadcast(json.dumps({"type": "status", **self.status}), None)

    async def broadcast(self, text, binary):
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
                if binary is not None:
                    await ws.send_bytes(binary)
            except Exception:
                self.clients.discard(ws)


live = LiveBridge()


# ---------- retrain job ----------
class RetrainJob:
    def __init__(self):
        self.proc, self.root, self.log = None, None, collections.deque(maxlen=60)
        self.started = self.finished = None
        self.returncode = None

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, root: Path):
        cmd = [sys.executable, str(ROOT / "scripts" / "train_preliminary_monitor.py"), "--root", str(root)]
        self.log.clear()
        self.root, self.started, self.finished, self.returncode = root.name, time.time(), None, None
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.log.append(line.rstrip())
        self.returncode = self.proc.wait()
        self.finished = time.time()
        if self.returncode == 0:
            RISK_CACHE.clear()
            live.send({"cmd": "reload_monitor"})

    def info(self):
        return {"running": self.running, "root": self.root, "returncode": self.returncode,
                "started": self.started, "finished": self.finished, "log": list(self.log)}


retrain = RetrainJob()


# ---------- data roots / episodes ----------
def data_roots():
    """Folders under data/ that hold <split>/ep_*.h5 episodes."""
    return {p.name: p for p in sorted(DATA.iterdir()) if p.is_dir() and any(p.glob("*/ep_*.h5"))}


def root_path(name):
    roots = data_roots()
    if name not in roots:
        raise HTTPException(404, f"unknown data root {name}")
    return roots[name]


def collection_running():
    r = subprocess.run(["pgrep", "-f", "scripts/collect.py"], capture_output=True, text=True)
    return r.returncode == 0


EP_CACHE: dict = {}
RISK_CACHE: dict = {}
_risk_lock = threading.Lock()


def load_episode(path: Path):
    from introspect.data.episode_io import Episode
    key = (str(path), path.stat().st_mtime)
    if key not in EP_CACHE:
        if len(EP_CACHE) > 8:
            EP_CACHE.pop(next(iter(EP_CACHE)))
        EP_CACHE[key] = Episode.load(path)
    return EP_CACHE[key]


def episode_path(root, split, name):
    rp = root_path(root)
    p = rp / split / name
    if p.parent.parent != rp or p.suffix != ".h5" or not p.exists():
        raise HTTPException(404, "episode not found")
    return p


SUMMARY_CACHE: dict = {}


def episode_summary(p: Path):
    import h5py
    key = (str(p), p.stat().st_mtime)
    if key not in SUMMARY_CACHE:
        with h5py.File(p, "r") as f:
            meta = json.loads(f.attrs["meta"])
            fail = f["frames"]["failure"]
        SUMMARY_CACHE[key] = {"split": p.parent.name, "name": p.name, "seed": meta["seed"],
                              "schedule": meta.get("schedule", "?"), "frames": int(len(fail)),
                              "failure_rate": round(float(np.mean(fail)) if len(fail) else 0.0, 3),
                              "end": meta.get("end_reason", "?"), "speed_kmh": round(meta.get("ego_speed_kmh", 0), 1)}
    return SUMMARY_CACHE[key]


_seeds_cache: dict = {}


def monitor_training_seeds():
    """Map seeds the saved monitor was trained on (its checkpoint records root + number of train maps)."""
    import torch
    from introspect.data.episode_io import list_episodes
    from introspect.monitor.model import DEFAULT_CHECKPOINT
    if not DEFAULT_CHECKPOINT.exists():
        return None, set()
    key = DEFAULT_CHECKPOINT.stat().st_mtime
    if key not in _seeds_cache:
        ck = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=False)
        root = Path(ck.get("root", ""))
        eps = list_episodes(root, "train")[: ck.get("train_maps", 0)] if root.exists() else []
        _seeds_cache.clear()
        _seeds_cache[key] = ck, {int(p.stem.split("_")[1]) for p in eps}
    return _seeds_cache[key]


def episode_risk(p: Path, ep):
    key = (str(p), p.stat().st_mtime)
    with _risk_lock:
        if key in RISK_CACHE:
            return RISK_CACHE[key]
    import cv2
    import h5py
    from introspect.monitor.model import load_monitor
    from introspect.monitor.signals import episode_signals
    mon = load_monitor()
    with h5py.File(p, "r") as f:
        imgs = f["images"][:]
    X = np.array([episode_signals(ep, i, cv2.imdecode(imgs[i], cv2.IMREAD_COLOR)) for i in range(len(ep))], np.float32)
    risk = mon.predict_sequence(X).round(4).tolist()
    with _risk_lock:
        RISK_CACHE[key] = risk
    return risk


# ---------- app ----------
@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(live.pump())
    if os.environ.get("INTROSPECT_AUTOSTART", "1") == "1":
        live.start()
    yield
    task.cancel()
    live.stop()


app = FastAPI(title="Introspective Perception demo", lifespan=lifespan)


@app.get("/")
def index():
    """index.html with asset URLs versioned by mtime, so a browser never runs a stale script."""
    html = (STATIC / "index.html").read_text()
    for name in ("app.js", "charts.js", "style.css"):
        html = html.replace(f"/static/{name}", f"/static/{name}?v={int((STATIC / name).stat().st_mtime)}")
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.get("/media/{name}")
def media(name: str):
    if name not in MEDIA or not MEDIA[name].exists():
        raise HTTPException(404)
    return FileResponse(MEDIA[name])


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    live.clients.add(ws)
    await ws.send_text(json.dumps({"type": "status", **live.status}))
    if live.last_frame:
        await ws.send_text(live.last_frame[0])
        await ws.send_bytes(live.last_frame[1])
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            if msg.get("cmd") == "start":
                live.start()
            elif msg.get("cmd") == "stop":
                live.stop()
                await live.broadcast_status()
            else:
                live.send(msg)
    except WebSocketDisconnect:
        pass
    finally:
        live.clients.discard(ws)


@app.get("/api/roots")
def api_roots():
    out = []
    for name, p in data_roots().items():
        splits = sorted({q.parent.name for q in p.glob("*/ep_*.h5")})
        out.append({"name": name, "splits": splits, "episodes": len(list(p.glob("*/ep_*.h5"))),
                    "has_stats": (p / "stats.json").exists(),
                    "has_report": (p / "preliminary_monitor" / "report.json").exists(),
                    "trainable": "train" in splits and "test_held_out" in splits})
    return out


@app.get("/api/episodes/{root}")
def api_episodes(root: str):
    rp = root_path(root)
    _, seen = monitor_training_seeds()
    out = []
    for p in sorted(rp.glob("*/ep_*.h5")):
        try:
            s = episode_summary(p)
        except Exception:
            continue  # file being written / unreadable
        s["monitor_trained_on_map"] = s["split"] == "train" and s["seed"] in seen
        out.append(s)
    return out


@app.get("/api/episode/{root}/{split}/{name}")
def api_episode(root: str, split: str, name: str):
    from introspect.corrupt import ORDER
    p = episode_path(root, split, name)
    ep = load_episode(p)
    f = ep.frames
    _, seen = monitor_training_seeds()
    from introspect.monitor.evaluation import fallback_levels, onset_leads, summary
    meta = {k: v for k, v in ep.meta.items() if k not in ("label_config",)}
    risk = episode_risk(p, ep)
    ck, _ = monitor_training_seeds()
    fb = fallback_levels(risk, ck.get("thresholds") if ck else None)  # what the live fallback would have done
    fail, warn = f["failure"].astype(bool), np.array(fb) > 0
    return {
        "meta": meta, "n": len(ep),
        "failure": f["failure"].astype(int).tolist(), "speed": f["speed"].round(2).tolist(),
        "zone": f["zone"].round(1).tolist(), "n_missed": f["n_missed"].tolist(), "n_phantom": f["n_phantom"].tolist(),
        "levels": {e: f[f"lv_{e}"].round(3).tolist() for e in ORDER},
        "risk": risk, "fallback": fb, "onsets": [{"t": t, "lead": lead} for t, lead in onset_leads(fail, warn)],
        "warning_stats": summary(fail, warn), "thresholds": (ck or {}).get("thresholds") or [0.5, 0.75],
        "monitor_trained_on_map": split == "train" and ep.meta["seed"] in seen,
    }


@app.get("/api/episode/{root}/{split}/{name}/frame/{i}")
def api_frame(root: str, split: str, name: str, i: int):
    from app.common import overlay_episode
    from introspect.corrupt import ORDER
    ep = load_episode(episode_path(root, split, name))
    if not 0 <= i < len(ep):
        raise HTTPException(404)
    row = ep.frames[i]
    return {"i": i, "t": int(row["t"]), "speed_ms": float(row["speed"]), "zone": float(row["zone"]),
            "failure": bool(row["failure"]), "missed": int(row["n_missed"]), "phantoms": int(row["n_phantom"]),
            "n_relevant": int(row["n_relevant"]), "levels": {e: float(row[f"lv_{e}"]) for e in ORDER},
            "crashed": bool(row["crashed"]), "overlay": overlay_episode(ep, i)}


@app.get("/api/episode/{root}/{split}/{name}/image/{i}.jpg")
def api_image(root: str, split: str, name: str, i: int):
    import h5py
    p = episode_path(root, split, name)
    with h5py.File(p, "r") as f:
        if not 0 <= i < len(f["images"]):
            raise HTTPException(404)
        data = f["images"][i].tobytes()
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/results/{root}")
def api_results(root: str):
    rp = root_path(root)
    read = lambda q: json.loads(q.read_text()) if q.exists() else None
    ck, seen = monitor_training_seeds()
    return {"root": root, "stats": read(rp / "stats.json"),
            "report": read(rp / "preliminary_monitor" / "report.json"),
            "curves": read(rp / "preliminary_monitor" / "curves.json"),
            "live_monitor": None if ck is None else {
                "feature_set": ck.get("feature_set"), "features": ck.get("features"), "window": ck.get("window"),
                "root": Path(ck.get("root", "")).name, "train_maps": ck.get("train_maps"), "auroc": ck.get("auroc"),
                "thresholds": ck.get("thresholds")}}


@app.get("/api/scenarios")
def api_scenarios():
    from app.scenarios import SCENARIOS
    return [s.to_dict() for s in SCENARIOS]


@app.get("/api/rq1/{root}")
def api_rq1(root: str):
    """RQ1 signal comparison (scripts/rq1_signals.py) and the introspection latency benchmark."""
    rp = root_path(root)
    read = lambda q: json.loads(q.read_text()) if q.exists() else None
    return {"report": read(rp / "rq1" / "report.json"),
            "latency": read(ROOT / "models" / "introspection_latency.json")}


@app.get("/api/calibration")
def api_calibration():
    p = ROOT / "configs" / "corruption_calibration.json"
    c = json.loads(p.read_text())
    return {k: c.get(k) for k in ("description", "drop", "range_m", "effects", "validation")}


@app.post("/api/retrain/{root}")
def api_retrain(root: str):
    rp = root_path(root)
    if retrain.running:
        raise HTTPException(409, "a retrain job is already running")
    if not ((rp / "train").is_dir() and (rp / "test_held_out").is_dir()):
        raise HTTPException(400, f"{root} needs both train/ and test_held_out/ episodes")
    if root == "dataset" and collection_running():
        raise HTTPException(409, "data collection is still writing into data/dataset; retrain after it finishes")
    retrain.start(rp)
    return retrain.info()


@app.get("/api/retrain")
def api_retrain_status():
    return retrain.info()


@app.get("/api/live/status")
def api_live_status():
    return {"status": live.status, "alive": live.proc is not None and live.proc.is_alive(),
            "clients": len(live.clients)}


class NoCacheStatic(StaticFiles):
    """Always revalidate, so an edited frontend is picked up on reload."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", NoCacheStatic(directory=STATIC), name="static")

"""Latency of the monitor's added work per frame (proposal objective 7: < 10 ms on one consumer GPU).

    uv run python scripts/benchmark_introspection.py [--frames 150]

Times the detector pass alone, then the introspection extras (hooks + last-layer MC dropout + head
ensemble + Mahalanobis + signal statistics) and the cheap-signal GRU monitor, for several settings, on
real held-out frames. Writes models/introspection_latency.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from introspect.data.episode_io import Episode, list_episodes
from introspect.monitor.model import OnlineMonitor, load_monitor
from introspect.monitor.signals import episode_signals
from introspect.perception.detector import Detector
from introspect.perception.introspection import IntrospectiveDetector

ROOT = Path(__file__).resolve().parent.parent


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def per_frame_ms(fn, imgs, warmup=10):
    for img in imgs[:warmup]:
        fn(img)
    out = []
    for img in imgs:
        sync()
        t = time.perf_counter()
        fn(img)
        sync()
        out.append((time.perf_counter() - t) * 1e3)
    return out


def summary(ms):
    return {"median_ms": round(float(np.median(ms)), 2), "p90_ms": round(float(np.percentile(ms, 90)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()
    eps = list_episodes(Path(args.root), "test_held_out")
    imgs, cheap = [], []
    for p in eps[:5]:
        ep = Episode.load(p)
        for i in range(0, len(ep), max(1, len(ep) // (args.frames // 5))):
            img = ep.image(i)
            imgs.append(img)
            cheap.append((ep, i, img))
    imgs = imgs[:args.frames]

    res = {"device": "mps" if torch.backends.mps.is_available() else "cpu", "frames": len(imgs)}
    res["detector_only"] = summary(per_frame_ms(Detector(), imgs))
    for T, use_members in ((8, True), (4, True), (8, False)):
        det = IntrospectiveDetector(mc_passes=T)
        det.introspect(imgs[0])
        if not use_members:
            det.members = []
        det.mc_passes = T
        rows = []
        for img in imgs:
            sync()
            det.introspect(img, timing=True)
            rows.append(det.timing)
        rows = rows[10:]
        key = f"T{T}_K{len(det.members)}"
        res[key] = {k: round(float(np.median([r[k] for r in rows])), 2) for k in rows[0]}
        res[key]["added_p90_ms"] = round(float(np.percentile([r["added_ms"] for r in rows], 90)), 2)
    mon = OnlineMonitor(load_monitor())
    t0 = time.perf_counter()
    sig = [episode_signals(ep, i, img) for ep, i, img in cheap[:100]]
    t1 = time.perf_counter()
    for s in sig:
        mon.update(s)
    t2 = time.perf_counter()
    res["cheap_signals_ms"] = round((t1 - t0) * 10, 2)
    res["gru_update_ms"] = round((t2 - t1) * 10, 2)
    out = ROOT / "models" / "introspection_latency.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

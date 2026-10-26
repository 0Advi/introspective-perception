"""Collect labelled episodes for one split.

    uv run python scripts/collect.py --split train --episodes 120
    uv run python scripts/collect.py --split test_held_out --episodes 30 --steps 300

Each episode: map seed from the split's range, a random condition schedule over the split's effects,
random hazards, a random cruise speed. Episodes already on disk are skipped, so the command can be
re-run after an interruption. Episodes end early on a wreck (see is_wreck).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from introspect.corrupt import Corruptor, sample_schedule
from introspect.data.episode_io import EpisodeWriter, jpeg_roundtrip
from introspect.labels.failure import LabelConfig, label_frame
from introspect.perception.detector import Detector
from introspect.sim.hazards import HazardConfig, plan_hazards
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig, is_wreck

ROOT = Path(__file__).resolve().parent.parent
SPLITS = json.loads((ROOT / "configs" / "splits.json").read_text())
SPEEDS_KMH = (35.0, 60.0)


def episode_rng(split, seed):
    h = int(hashlib.sha256(f"{split}/{seed}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([h, seed])


def run_episode(sim, det, cor, split, seed, steps, out, label_cfg):
    spec = SPLITS[split]
    rng = episode_rng(split, seed)
    schedule = sample_schedule(rng, spec["effects"], steps, p_clear=spec.get("p_clear", 0.25),
                               forbidden_pairs=spec.get("forbidden_pairs", ()), combos=spec.get("combos"))
    hazards = plan_hazards(rng, steps, sim.cfg.hazards)
    speed = float(rng.uniform(*SPEEDS_KMH))
    sim.rng = np.random.default_rng(rng.integers(1 << 31))  # ambient pedestrians follow the episode seed
    meta = {"split": split, "seed": seed, "steps": steps, "ego_speed_kmh": speed, "schedule": schedule.name,
            "segments": [vars(s) for s in schedule.segments], "ctx": schedule.ctx,
            "hazards_planned": [e.to_dict() for e in hazards], "label_config": vars(label_cfg),
            "detector": "yolov8n.pt"}
    writer = EpisodeWriter(out, meta)
    placed, end = [], "horizon"
    sim.reset(seed, hazards=hazards, ego_speed_kmh=speed)
    for t in range(steps):
        frame = sim.step()
        placed += frame.info.get("hazards", [])
        levels = schedule.levels(t)
        img = cor(frame.rgb, frame.depth, levels, rng=np.random.default_rng([seed, t]), **schedule.ctx)
        img, jpeg = jpeg_roundtrip(img)
        dets = det(img)
        writer.add(frame, levels, jpeg, dets, label_frame(frame, dets, label_cfg))
        if is_wreck(frame):
            end = f"wreck:{frame.ego.collision}@{t}"
            break
    writer.meta["hazards_placed"] = placed
    writer.close(end)
    return len(writer.frames), end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=[k for k in SPLITS if "effects" in SPLITS[k] or "combos" in SPLITS[k]])
    ap.add_argument("--episodes", type=int, required=True, help="number of maps to use from the split's range")
    ap.add_argument("--first", type=int, default=0, help="offset into the split's seed range")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "data" / "dataset"))
    args = ap.parse_args()

    lo, hi = SPLITS[args.split]["seeds"]
    seeds = list(range(lo + args.first, min(hi, lo + args.first + args.episodes)))
    out_dir = Path(args.out) / args.split
    todo = [s for s in seeds if not (out_dir / f"ep_{s:04d}.h5").exists()]
    print(f"{args.split}: {len(seeds)} episodes requested, {len(seeds) - len(todo)} already on disk", flush=True)
    if not todo:
        return

    det, cor, label_cfg = Detector(), Corruptor(), LabelConfig()
    t0, n_total = time.time(), 0
    with MetaDriveBackend(MetaDriveConfig(hazards=HazardConfig())) as sim:
        for k, seed in enumerate(todo):
            n, end = run_episode(sim, det, cor, args.split, seed, args.steps, out_dir / f"ep_{seed:04d}.h5", label_cfg)
            n_total += n
            rate = n_total / (time.time() - t0)
            eta = (len(todo) - k - 1) * args.steps / max(rate, 1e-6) / 60
            print(f"  [{k + 1}/{len(todo)}] seed {seed}: {n} frames, {end}  ({rate:.1f} fps, ~{eta:.0f} min left)",
                  flush=True)


if __name__ == "__main__":
    main()

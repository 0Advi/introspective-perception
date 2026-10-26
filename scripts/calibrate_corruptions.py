"""Calibrate corruption severities so that one *level* means the same detector harm for every effect.

level l in [0, 1]  ->  target relative recall  r*(l) = 1 - DROP * l
(relative recall = recall under the effect / clear recall on the same frames, for detectable
objects within RANGE_M). For each effect we sweep raw severity, measure r(s), and invert it.
Calibration and validation use disjoint maps, none of which are used for training or testing.

    uv run python scripts/calibrate_corruptions.py            # collect (cached) + calibrate + validate
    uv run python scripts/calibrate_corruptions.py --recollect
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

from introspect.corrupt import EFFECTS, Corruptor
from introspect.corrupt.corruptor import DEFAULT_CALIBRATION
from introspect.labels.failure import LabelConfig, label_frame
from introspect.perception.detector import Detector

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "calib"
CALIB_SEEDS, VALID_SEEDS = list(range(900, 908)), list(range(908, 912))
DROP, RANGE_M = 0.7, 50.0
SEVERITIES = np.round(np.linspace(0, 1, 11), 2)
LEVELS = np.round(np.linspace(0, 1, 11), 2)
VALID_LEVELS = [0.25, 0.5, 0.75, 1.0]
CONTEXT = {"sun_uv": (0.55, 0.45), "angle_deg": 0.0}  # fixed glare/blur geometry for calibration


def collect(seeds, steps=300, every=5, warmup=20):
    """Episodes end at the first ego collision: wreck frames are not perception failures."""
    from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig, is_wreck
    frames = []
    with MetaDriveBackend(MetaDriveConfig(ego_speed_kmh=50), rng_seed=7) as sim:
        for seed in seeds:
            sim.reset(seed)
            for t in range(1, steps + 1):
                f = sim.step()
                if is_wreck(f):
                    print(f"  seed {seed}: ego hit a {f.ego.collision} at t={t}, ending episode")
                    break
                if t >= warmup and t % every == 0:
                    f.depth = f.depth.astype(np.float16)
                    f.instance = None  # not needed here; saves ~1 MB/frame
                    frames.append(f)
            print(f"  seed {seed}: {len(frames)} frames", flush=True)
    return frames


def load_frames(seeds, recollect):
    path = CACHE / f"frames_{seeds[0]}_{seeds[-1]}.pkl"
    if path.exists() and not recollect:
        return pickle.loads(path.read_bytes())
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = collect(seeds)
    path.write_bytes(pickle.dumps(frames))
    return frames


def evaluate(frames, det, apply, cfg=LabelConfig()):
    """Recall on detectable objects within RANGE_M, and braking-zone frame failure rate."""
    hit = n = fails = 0
    for i, f in enumerate(frames):
        img = apply(f.rgb, f.depth.astype(np.float32), np.random.default_rng(i))
        lab = label_frame(f, det(img), cfg)
        near = {o.obj_id for o in f.objects if o.dist < RANGE_M}
        for oid, (h, _) in lab["hits"].items():
            if oid in near:
                hit += h
                n += 1
        fails += lab["failure"]
    return hit / max(n, 1), fails / max(len(frames), 1), n


def zone_occupancy(frames, cfg=LabelConfig()):
    """Fraction of frames with at least one detectable object in the braking zone."""
    from introspect.labels.failure import braking_distance, detectable, relevant
    return float(np.mean([any(detectable(o, cfg) and relevant(o, braking_distance(f.ego.speed, cfg), cfg)
                              for o in f.objects) for f in frames]))


def invert(severities, rel_recall):
    """Severity reaching each level's target; monotone envelope so the map is invertible."""
    r = np.minimum.accumulate(np.asarray(rel_recall))
    sev, reached = [], []
    for lv in LEVELS:
        target = 1 - DROP * lv
        if r[-1] > target:  # effect cannot get this bad
            sev.append(1.0)
            reached.append(False)
            continue
        j = int(np.argmax(r <= target))
        if j == 0:
            sev.append(0.0)
        else:  # linear interpolation between severities[j-1] and severities[j]
            r0, r1 = r[j - 1], r[j]
            w = 0.0 if r0 == r1 else (r0 - target) / (r0 - r1)
            sev.append(float(severities[j - 1] + w * (severities[j] - severities[j - 1])))
        reached.append(True)
    sev = np.maximum.accumulate(sev)
    return [round(float(s), 4) for s in sev], reached


def contact_sheet(frame, corruptor, path):
    rows = []
    depth = frame.depth.astype(np.float32)
    for name in EFFECTS:
        tiles = []
        for lv in (0.0, *VALID_LEVELS):
            img = corruptor(frame.rgb, depth, {name: lv}, rng=np.random.default_rng(0), **CONTEXT)
            img = cv2.resize(img, (320, 180))
            cv2.putText(img, f"{name} l={lv:.2f}", (6, 16), 0, 0.45, (0, 0, 0), 3)
            cv2.putText(img, f"{name} l={lv:.2f}", (6, 16), 0, 0.45, (255, 255, 255), 1)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recollect", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    print("collecting / loading frames")
    calib = load_frames(CALIB_SEEDS, args.recollect)
    valid = load_frames(VALID_SEEDS, args.recollect)
    print(f"{len(calib)} calibration frames, {len(valid)} validation frames")

    det = Detector()
    raw = Corruptor(None)
    clear_recall, clear_fail, n_obj = evaluate(calib, det, lambda im, d, r: im)
    occ = zone_occupancy(calib)
    speeds = np.percentile([f.ego.speed for f in calib], [10, 50, 90]).round(1).tolist()
    print(f"clear: recall@{RANGE_M:.0f}m {clear_recall:.3f} over {n_obj} objects, failure rate {clear_fail:.3f}")
    print(f"frames with a detectable object in the braking zone: {occ:.2f}; ego speed p10/50/90 {speeds} m/s")

    effects, sweeps = {}, {}
    for name in EFFECTS:
        rec, fail = [clear_recall], [clear_fail]
        for s in SEVERITIES[1:]:
            r, fr, _ = evaluate(calib, det, lambda im, d, g: EFFECTS[name](im, d, float(s), rng=g, **CONTEXT))
            rec.append(r)
            fail.append(fr)
        rel = [x / clear_recall for x in rec]
        sev, reached = invert(SEVERITIES, rel)
        effects[name] = {"level": LEVELS.tolist(), "severity": sev, "target_reached": reached}
        sweeps[name] = {"severity": SEVERITIES.tolist(), "relative_recall": [round(x, 4) for x in rel],
                        "failure_rate": [round(x, 4) for x in fail]}
        print(f"{name:6s} rel.recall by severity: {' '.join(f'{x:.2f}' for x in rel)}")
        print(f"       level->severity: {sev}  (max level reached: "
              f"{max([lv for lv, ok in zip(LEVELS, reached) if ok], default=0):.1f})", flush=True)

    calibration = {
        "description": "level -> raw severity per effect; target relative recall = 1 - drop * level",
        "drop": DROP, "range_m": RANGE_M, "detector": "yolov8n.pt conf>=0.25, IoU>=0.5",
        "calibration_seeds": CALIB_SEEDS, "context": CONTEXT,
        "clear": {"recall": round(clear_recall, 4), "failure_rate": round(clear_fail, 4), "n_objects": n_obj,
                  "zone_occupancy": round(occ, 4), "ego_speed_p10_50_90": speeds},
        "effects": effects, "sweeps": sweeps,
    }

    # validation on unseen maps
    cor = Corruptor(calibration)
    v_recall, v_fail, v_n = evaluate(valid, det, lambda im, d, r: im)
    validation = {"clear": {"recall": round(v_recall, 4), "failure_rate": round(v_fail, 4), "n_objects": v_n}}
    print(f"\nvalidation (seeds {VALID_SEEDS}): clear recall {v_recall:.3f}, failure rate {v_fail:.3f}")
    for name in EFFECTS:
        row = {}
        for lv in VALID_LEVELS:
            r, fr, _ = evaluate(valid, det, lambda im, d, g: cor(im, d, {name: lv}, rng=g, **CONTEXT))
            row[str(lv)] = {"target_rel_recall": round(1 - DROP * lv, 3), "rel_recall": round(r / v_recall, 4),
                            "failure_rate": round(fr, 4)}
        validation[name] = row
        print(f"{name:6s} " + "  ".join(
            f"l={lv}: rel {row[str(lv)]['rel_recall']:.2f} (target {1 - DROP * lv:.2f}) fail {row[str(lv)]['failure_rate']:.2f}"
            for lv in VALID_LEVELS), flush=True)
    calibration["validation"] = {"seeds": VALID_SEEDS, **validation}

    DEFAULT_CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_CALIBRATION.write_text(json.dumps(calibration, indent=2))
    sheet = ROOT / "data" / "calib" / "contact_sheet.jpg"
    busiest = max(valid, key=lambda f: sum(o.box is not None and o.dist < 40 for o in f.objects))
    contact_sheet(busiest, cor, sheet)
    print(f"\nwrote {DEFAULT_CALIBRATION.relative_to(ROOT)} and {sheet.relative_to(ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

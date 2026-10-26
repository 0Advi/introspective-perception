"""Compute the introspection signals (MC dropout, head ensemble, Mahalanobis) for every stored frame.

    uv run python scripts/extract_introspection.py [--root data/dataset] [--splits train,val,...]

Re-runs the frozen detector on each stored image (the exact JPEG it saw at collection time) with the
hooks of IntrospectiveDetector. Writes <root>/introspection/<split>.npz with one (T, len(SIGNALS)) array
per episode, in list_episodes order (the same order as the monitor's signal cache), and checks that
the re-run detections match the stored ones. Each episode is also saved under <root>/introspection/parts/,
so an interrupted run resumes where it stopped; splits already assembled are skipped.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

from introspect.data.episode_io import Episode, list_episodes
from introspect.perception.introspection import SIGNALS, IntrospectiveDetector

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--splits", default="train,test_in_distribution,test_held_out,val")
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = root / "introspection"
    out_dir.mkdir(parents=True, exist_ok=True)
    det = IntrospectiveDetector()
    total_t, total_n = 0.0, 0
    for split in args.splits.split(","):
        path = out_dir / f"{split}.npz"
        if path.exists():
            print(f"{split}: already extracted", flush=True)
            continue
        X, names, same_count, frames, done = [], [], 0, 0, 0
        parts = out_dir / "parts" / split
        parts.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for k, p in enumerate(list_episodes(root, split)):
            part = parts / f"{p.stem}.npz"
            if part.exists():  # resumed run
                z = np.load(part)
                X.append(z["X"])
                same_count += int(z["same"])
                names.append(p.name)
                frames += len(z["X"])
                continue
            ep = Episode.load(p)
            with h5py.File(p, "r") as f:
                jpegs = f["images"][:]
            rows, same = [], 0
            for i in range(len(ep)):
                dets, sig = det.introspect(cv2.imdecode(jpegs[i], cv2.IMREAD_COLOR))
                rows.append([sig[s] for s in SIGNALS])
                same += len(dets) == len(ep.frame_dets(i))
            X.append(np.array(rows, np.float32))
            np.savez(part, X=X[-1], same=same)
            same_count += same
            names.append(p.name)
            frames += len(ep)
            done += len(ep)
            el = time.time() - t0
            print(f"  {split} {k + 1}: {p.name} {len(ep)} frames  ({done / el:.1f} fps)", flush=True)
        total_t += time.time() - t0
        total_n += done
        np.savez(path, X=np.array(X, dtype=object), names=np.array(names), signals=np.array(SIGNALS))
        meta = {"frames": frames, "detection_count_match": round(same_count / max(frames, 1), 4),
                "seconds": round(time.time() - t0, 1)}
        (out_dir / f"{split}.json").write_text(json.dumps(meta, indent=2))
        print(f"{split}: {meta}", flush=True)
    if total_n:
        print(f"done: {total_n} frames, {total_n / total_t:.1f} fps")


if __name__ == "__main__":
    main()

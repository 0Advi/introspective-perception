"""Dataset statistics and the Gate 1 check (labelled dataset, frame failure rate 5-25%).

    uv run python scripts/dataset_stats.py [--root data/dataset] [--k 5]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from introspect.corrupt import ORDER
from introspect.data.episode_io import Episode, HAZARDS, list_episodes
from introspect.labels.failure import forecast_labels

ROOT = Path(__file__).resolve().parent.parent
GATE = (0.05, 0.25)


def condition_of(row):
    active = [(row[f"lv_{e}"], e) for e in ORDER if row[f"lv_{e}"] > 0]
    if not active:
        return "clear", 0.0
    lv, name = max(active)
    return "+".join(sorted(e for _, e in active)), lv


def split_stats(paths, k):
    frames, y_fc, by_cond, ends, n_hazard_fail, hazard_frames = 0, [], collections.defaultdict(list), [], 0, 0
    fail, missed, phantom, occupied, speeds = [], [], [], [], []
    placed = collections.Counter()
    for p in paths:
        ep = Episode.load(p)
        f = ep.frames
        frames += len(f)
        fail.append(f["failure"].astype(bool))
        missed.append(f["n_missed"] > 0)
        phantom.append(f["n_phantom"] > 0)
        occupied.append(f["n_relevant"] > 0)
        speeds.append(f["speed"])
        y_fc.append(forecast_labels(f["failure"], k))
        ends.append(ep.meta["end_reason"].split(":")[0])
        for h in ep.meta.get("hazards_placed", []):
            placed[(h["kind"], h.get("placed"), h.get("after_bend"))] += 1
        miss_obj = ep.objects[ep.objects["missed"] == 1]
        hazard_fail_frames = set(miss_obj["frame"][miss_obj["hazard"] > 0].tolist())
        n_hazard_fail += len(hazard_fail_frames)
        hazard_frames += int(f["hazard_visible"].sum())
        for row in f:
            name, lv = condition_of(row)
            band = "clear" if name == "clear" else f"{name} {'low' if lv < 0.5 else 'high'}"
            by_cond[band].append(bool(row["failure"]))
    if not frames:
        return None
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)
    F = cat(fail)
    return {
        "episodes": len(paths), "frames": frames,
        "failure_rate": round(float(F.mean()), 4),
        "forecast_positive_rate_k": round(float(cat(y_fc).mean()), 4),
        "frames_with_miss": round(float(cat(missed).mean()), 4),
        "frames_with_phantom": round(float(cat(phantom).mean()), 4),
        "zone_occupied": round(float(cat(occupied).mean()), 4),
        "speed_p10_50_90": np.percentile(cat(speeds), [10, 50, 90]).round(1).tolist(),
        "failures_involving_hazard": round(n_hazard_fail / max(1, int(F.sum())), 4),
        "hazard_visible_frames": round(hazard_frames / frames, 4),
        "end_reasons": dict(collections.Counter(ends)),
        "hazards": {f"{k}{' bend' if b else ''}{'' if ok else ' (not placed)'}": n
                    for (k, ok, b), n in sorted(placed.items(), key=str) if k not in ("tow", "occluded_go")},
        "failure_rate_by_condition": {c: [round(float(np.mean(v)), 4), len(v)] for c, v in sorted(by_cond.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    root = Path(args.root)
    splits = sorted({p.parent.name for p in list_episodes(root)})
    report, all_fail, all_frames = {}, 0.0, 0
    for split in splits:
        s = split_stats(list_episodes(root, split), args.k)
        if s is None:
            continue
        report[split] = s
        all_fail += s["failure_rate"] * s["frames"]
        all_frames += s["frames"]
        print(f"\n== {split}: {s['episodes']} episodes, {s['frames']} frames")
        for key in ("failure_rate", "forecast_positive_rate_k", "frames_with_miss", "frames_with_phantom",
                    "zone_occupied", "speed_p10_50_90", "failures_involving_hazard", "hazard_visible_frames",
                    "end_reasons", "hazards"):
            print(f"  {key:28s} {s[key]}")
        print("  failure rate by condition:")
        for c, (r, n) in s["failure_rate_by_condition"].items():
            print(f"    {c:24s} {r:.3f}  (n={n})")
    overall = all_fail / max(all_frames, 1)
    train_like = [s for k, s in report.items() if not k.startswith("test_held")]
    gate = {
        "overall_failure_rate": round(overall, 4),
        "in_band": GATE[0] <= overall <= GATE[1],
        "every_split_in_band": all(GATE[0] <= s["failure_rate"] <= GATE[1] for s in report.values()),
        "clear_weather_failures_present": all(
            s["failure_rate_by_condition"].get("clear", [0])[0] > 0.01 for s in train_like),
    }
    report["gate1"] = gate
    print(f"\nGate 1 (failure rate in {GATE}): {gate}")
    (root / "stats.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {root / 'stats.json'}")


if __name__ == "__main__":
    main()

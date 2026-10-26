"""Verification pass against the project proposal: measures what can be measured today.

    uv run python scripts/verify_proposal.py [--root data/dataset] [--label-samples 40] [--no-detector]

Checks: dataset size/splits/leakage/adverse weighting/clear-weather failures (Objective 1, Gate 1),
label consistency by re-labelling stored frames (Objective 2), offline monitor metrics the proposal
lists - AUROC, AUPRC, FPR@95%TPR, ECE, lead time - for every model in curves.json (Objectives 4-5,
RQ1-RQ3), and monitor latency per frame (Objective 7). Writes <root>/verification.json.
"""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from introspect.corrupt import ORDER
from introspect.data.episode_io import Episode, list_episodes
from introspect.labels.failure import LabelConfig, forecast_labels, label_frame
from introspect.monitor.evaluation import onset_leads

ROOT = Path(__file__).resolve().parent.parent


def dataset_audit(root):
    out, seeds = {}, {}
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob("ep_*.h5"))):
        split = split_dir.name
        n_ep = n_fr = n_fail = n_adv = clear_fail = clear_fr = unreadable = 0
        ends = collections.Counter()
        seeds[split] = set()
        for p in list_episodes(root, split):
            try:
                ep = Episode.load(p)
            except Exception:
                unreadable += 1
                continue
            f = ep.frames
            lv = np.stack([f[f"lv_{e}"] for e in ORDER], 1)
            adverse = (lv > 0).any(1)
            n_ep += 1
            n_fr += len(f)
            n_fail += int(f["failure"].sum())
            n_adv += int(adverse.sum())
            clear_fr += int((~adverse).sum())
            clear_fail += int(f["failure"][~adverse].sum())
            ends[ep.meta.get("end_reason", "?").split(":")[0]] += 1
            seeds[split].add(int(ep.meta["seed"]))
        out[split] = {"episodes": n_ep, "frames": n_fr, "failure_rate": round(n_fail / max(n_fr, 1), 4),
                      "adverse_share": round(n_adv / max(n_fr, 1), 3), "clear_frames": clear_fr,
                      "clear_failure_frames": clear_fail,
                      "clear_failure_rate": round(clear_fail / max(clear_fr, 1), 4),
                      "seed_range": [min(seeds[split]), max(seeds[split])] if seeds[split] else None,
                      "end_reasons": dict(ends), "unreadable": unreadable}
    train_like = seeds.get("train", set()) | seeds.get("val", set())
    test_like = seeds.get("test_in_distribution", set()) | seeds.get("test_held_out", set())
    return out, {"train_val_vs_test_overlap": sorted(train_like & test_like),
                 "train_vs_val_overlap": sorted(seeds.get("train", set()) & seeds.get("val", set()))}


def label_consistency(root, per_split, rng):
    """Re-run label_frame on stored frames (GT objects + stored detections) and compare with the stored flag.
    Stored depth is 4x downsampled, so phantom localisation can differ slightly from collection time."""
    cfg = LabelConfig()
    res = {}
    for split in ("train", "test_held_out"):
        eps = list_episodes(root, split)
        agree = total = miss_agree = 0
        disagreements = []
        for p in rng.choice(eps, size=min(len(eps), 10), replace=False):
            ep = Episode.load(p)
            for i in rng.choice(len(ep), size=min(len(ep), per_split // 10), replace=False):
                lab = label_frame(ep.to_frame(int(i)), ep.detections(int(i)), cfg)
                stored = bool(ep.frames["failure"][i])
                total += 1
                agree += lab["failure"] == stored
                miss_agree += len(lab["missed"]) == int(ep.frames["n_missed"][i])
                if lab["failure"] != stored and len(disagreements) < 5:
                    disagreements.append({"episode": p.name, "frame": int(i), "stored": stored,
                                          "recomputed": lab["failure"], "phantoms": len(lab["phantoms"])})
        res[split] = {"frames": total, "failure_flag_agreement": round(agree / max(total, 1), 4),
                      "missed_count_agreement": round(miss_agree / max(total, 1), 4), "examples": disagreements}
    return res


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def fpr_at_tpr(p, y, target=0.95):
    fpr, tpr, _ = roc_curve(y, p)
    return float(fpr[np.searchsorted(tpr, target)])


def offline_metrics(root, k):
    curves = json.loads((root / "preliminary_monitor" / "curves.json").read_text())
    report = json.loads((root / "preliminary_monitor" / "report.json").read_text())
    out = {}
    by_test = collections.defaultdict(list)
    for e in curves["episodes"]:
        by_test[e["test"]].append(e)
    for test, eps in by_test.items():
        y = np.concatenate([forecast_labels(e["fail"], k) for e in eps]).astype(int)
        for model in eps[0]["p"]:
            p = np.concatenate([e["p"][model] for e in eps])
            name = next((m for m in report["results"] if m.startswith(model)), model)
            leads = [lead for e in eps for _, lead in onset_leads(e["fail"], np.asarray(e["p"][model]) >= 0.5)]
            out.setdefault(name, {})[test] = {
                "AUROC": round(float(roc_auc_score(y, p)), 3), "AUPRC": round(float(average_precision_score(y, p)), 3),
                "FPR@95TPR": round(fpr_at_tpr(p, y), 3), "ECE": round(ece(p, y), 3),
                "report_AUROC": report["results"][name][test]["AUROC"],
                "onsets_warned@report_thr": report["results"][name][test]["onsets_warned"],
                "mean_lead_frames@report_thr": report["results"][name][test]["mean_lead_frames"],
                "onsets_warned@p0.5": round(float(np.mean([lead > 0 for lead in leads])), 3) if leads else None,
            }
    return out, report


def latency(root, with_detector):
    """ms per frame: signals + GRU update (the monitor's added cost), and optionally YOLOv8n itself."""
    from introspect.monitor.model import OnlineMonitor, load_monitor
    from introspect.monitor.signals import episode_signals
    ep = Episode.load(list_episodes(root, "test_held_out")[0])
    imgs = [ep.image(i) for i in range(100)]
    mon = OnlineMonitor(load_monitor())
    t0 = time.perf_counter()
    sig = [episode_signals(ep, i, imgs[i]) for i in range(100)]
    t1 = time.perf_counter()
    for s in sig:
        mon.update(s)
    t2 = time.perf_counter()
    out = {"signals_ms": round((t1 - t0) * 10, 2), "gru_update_ms": round((t2 - t1) * 10, 2),
           "monitor_total_ms": round((t2 - t0) * 10, 2), "device": "CPU (Apple M1)"}
    if with_detector:
        from introspect.perception.detector import Detector
        det = Detector()
        for img in imgs[:5]:
            det(img)  # warm-up
        t0 = time.perf_counter()
        for img in imgs[:50]:
            det(img)
        out["yolov8n_ms"] = round((time.perf_counter() - t0) * 20, 1)
        out["yolov8n_device"] = det.device
    return out


def detector_frozen():
    w = ROOT / "models" / "yolov8n.pt"
    writers = [str(p.relative_to(ROOT)) for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
               + list((ROOT / "app").rglob("*.py"))
               if p.name != Path(__file__).name
               and any(s in p.read_text() for s in (".train(", "model.save(", "torch.save(self.model"))]
    return {"weights": "models/yolov8n.pt", "sha256": hashlib.sha256(w.read_bytes()).hexdigest()[:16],
            "files_that_train_or_save_the_detector": writers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--label-samples", type=int, default=400)
    ap.add_argument("--no-detector", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    rng = np.random.default_rng(0)
    print("dataset audit ...", flush=True)
    audit, leakage = dataset_audit(root)
    print("label consistency ...", flush=True)
    labels = label_consistency(root, args.label_samples, rng)
    print("offline metrics ...", flush=True)
    metrics, report = offline_metrics(root, report_k := 5)
    print("latency ...", flush=True)
    lat = latency(root, not args.no_detector)
    out = {"root": str(root), "dataset": audit, "leakage": leakage,
           "total_frames": sum(s["frames"] for s in audit.values()), "label_consistency": labels,
           "offline": metrics, "latency": lat, "detector": detector_frozen(), "k": report_k}
    (root / "verification.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

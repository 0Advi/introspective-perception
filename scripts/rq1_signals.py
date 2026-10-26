"""RQ1: which signals predict safety-relevant perception failure, alone and combined?

    uv run python scripts/rq1_signals.py [--root data/dataset] [--seeds 3]

Inputs: the cheap per-frame signals (<root>/preliminary_monitor/signals/*.npz, written by
train_preliminary_monitor.py) and the introspection signals (<root>/introspection/*.npz, written by
extract_introspection.py). Train on `train`, test on `test_in_distribution` (unseen maps, training
weather) and `test_held_out` (unseen weather). Target: failure within the next k frames.

1. Single signals as raw scores (no learning; sign fixed on the training split): the proposal's
   baselines - raw confidence, MC-dropout variance alone, ensemble disagreement alone, Mahalanobis alone.
2. Learned monitors on signal groups, alone, combined and leave-one-group-out: single-frame logistic
   regression and the temporal GRU (mean +- std over seeds).
Writes <root>/rq1/report.json and docs/RQ1_SIGNALS.md.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_preliminary_monitor import train_gru  # noqa: E402

from introspect.labels.failure import forecast_labels  # noqa: E402
from introspect.monitor.evaluation import onset_leads  # noqa: E402
from introspect.monitor.model import windows  # noqa: E402
from introspect.monitor.signals import FEATURES  # noqa: E402
from introspect.perception.introspection import SIGNALS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALL = FEATURES + SIGNALS
GROUPS = {
    "confidence": ["n_det", "n_uncertain", "max_conf", "mean_conf", "top3_conf", "conf_entropy", "centre_max_conf"],
    "mc_dropout": [s for s in SIGNALS if s.startswith("mc_")],
    "ensemble": [s for s in SIGNALS if s.startswith("ens_")],
    "mahalanobis": ["maha"],
    "image_stats": ["brightness", "contrast", "log_sharpness", "saturated_frac", "dark_frac"],
}
CONTEXT = ["speed"]  # ego speed sets the braking zone; included in every learned monitor
COMBOS = {
    "confidence": ["confidence"], "mc_dropout": ["mc_dropout"], "ensemble": ["ensemble"], "mahalanobis": ["mahalanobis"],
    "image_stats": ["image_stats"],
    "confidence + mc_dropout": ["confidence", "mc_dropout"], "confidence + ensemble": ["confidence", "ensemble"],
    "confidence + mahalanobis": ["confidence", "mahalanobis"],
    "uncertainty (conf + mc + ens + maha)": ["confidence", "mc_dropout", "ensemble", "mahalanobis"],
    "all (uncertainty + image_stats)": list(GROUPS),
}
for g in ("mc_dropout", "ensemble", "mahalanobis", "image_stats"):
    COMBOS[f"all minus {g}"] = [x for x in GROUPS if x != g]
SINGLE = {"1 - max confidence (raw confidence)": ("max_conf", -1), "confidence entropy": ("conf_entropy", None),
          "MC dropout: mean-confidence std": ("mc_meanconf_std", None), "MC dropout: box disagreement": ("mc_box_disagree", None),
          "ensemble: mean-confidence std": ("ens_meanconf_std", None), "ensemble: box disagreement": ("ens_box_disagree", None),
          "Mahalanobis distance": ("maha", None)}


def load(root, split, k):
    base = np.load(root / "preliminary_monitor" / "signals" / f"{split}.npz", allow_pickle=True)
    intro = np.load(root / "introspection" / f"{split}.npz", allow_pickle=True)
    seeds = [m["seed"] for m in base["meta"]]
    names = [int(n.split("_")[1].split(".")[0]) for n in intro["names"]]
    assert seeds == names, f"{split}: episode order differs between the two caches"
    X = [np.concatenate([a, b], 1).astype(np.float32) for a, b in zip(base["X"], intro["X"])]
    for x, a in zip(X, base["X"]):
        assert len(x) == len(a)
    F = [np.asarray(f, np.int8) for f in base["fail"]]
    return X, [forecast_labels(f, k).astype(np.int8) for f in F], F


def threshold_at(p_tr, y_tr, fpr_target=0.2):
    fpr, _, thr = roc_curve(y_tr, p_tr)
    return float(thr[min(np.searchsorted(fpr, fpr_target), len(thr) - 1)])


def metrics(P, Y, Fl, thr):
    p, y = np.concatenate(P), np.concatenate(Y)
    fpr, tpr, _ = roc_curve(y, p)
    leads = [lead for pp, f in zip(P, Fl) for _, lead in onset_leads(f, np.asarray(pp) >= thr)]
    warned = [lead for lead in leads if lead > 0]
    return {"AUROC": round(float(roc_auc_score(y, p)), 3), "AUPRC": round(float(average_precision_score(y, p)), 3),
            "FPR@95TPR": round(float(fpr[np.searchsorted(tpr, 0.95)]), 3),
            "onsets_warned": round(len(warned) / max(len(leads), 1), 3),
            "mean_lead_frames": round(float(np.mean(warned)), 2) if warned else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    root = Path(args.root)
    Xtr, ytr, ftr = load(root, "train", args.k)
    tests = {"in_distribution": load(root, "test_in_distribution", args.k), "held_out_weather": load(root, "test_held_out", args.k)}
    y_tr = np.concatenate(ytr)
    col = {c: i for i, c in enumerate(ALL)}
    report = {"k": args.k, "window": args.window, "seeds": args.seeds, "train_frames": int(len(y_tr)),
              "tests": {t: int(sum(map(len, v[1]))) for t, v in tests.items()}, "single": {}, "learned": {}}

    print("single signals (raw scores)")
    for name, (c, sign) in SINGLE.items():
        s_tr = np.concatenate([X[:, col[c]] for X in Xtr])
        if sign is None:  # orient on the training split only
            sign = 1 if roc_auc_score(y_tr, s_tr) >= 0.5 else -1
        score = lambda X: sign * X[:, col[c]]
        thr = threshold_at(sign * s_tr, y_tr)
        row = {"orientation": "+" if sign > 0 else "-"}
        for t, (Xte, yte, fte) in tests.items():
            row[t] = metrics([score(X) for X in Xte], yte, fte, thr)
        report["single"][name] = row
        print(f"  {name:42s} in-dist {row['in_distribution']['AUROC']:.3f}  held-out {row['held_out_weather']['AUROC']:.3f}", flush=True)

    print("learned monitors")
    for name, groups in COMBOS.items():
        cols = [c for g in groups for c in GROUPS[g]] + CONTEXT
        idx = [col[c] for c in cols]
        A = np.concatenate([X[:, idx] for X in Xtr])
        mu, sd = A.mean(0), A.std(0) + 1e-6
        norm = lambda X: (X[:, idx] - mu) / sd
        lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(norm(np.concatenate(Xtr)), y_tr)
        entry = {"features": cols, "logistic": {}, "gru": {}}
        thr = threshold_at(lr.predict_proba(norm(np.concatenate(Xtr)))[:, 1], y_tr)
        for t, (Xte, yte, fte) in tests.items():
            entry["logistic"][t] = metrics([lr.predict_proba(norm(X))[:, 1] for X in Xte], yte, fte, thr)
        W = np.concatenate([windows(norm(X), args.window) for X in Xtr]).astype(np.float32)
        runs = {t: [] for t in tests}
        for seed in range(args.seeds):
            gru, _ = train_gru(W, y_tr, seed=seed)
            gru.eval()
            with torch.no_grad():
                pred = lambda X: torch.sigmoid(gru(torch.tensor(windows(norm(X), args.window).astype(np.float32)))).numpy()
                thr = threshold_at(np.concatenate([pred(X) for X in Xtr]), y_tr)
                for t, (Xte, yte, fte) in tests.items():
                    runs[t].append(metrics([pred(X) for X in Xte], yte, fte, thr))
        for t, rs in runs.items():
            entry["gru"][t] = {m: {"mean": round(float(np.mean([r[m] for r in rs])), 3),
                                   "std": round(float(np.std([r[m] for r in rs])), 3)} for m in rs[0]}
        report["learned"][name] = entry
        g = entry["gru"]
        print(f"  {name:42s} LR {entry['logistic']['in_distribution']['AUROC']:.3f}/{entry['logistic']['held_out_weather']['AUROC']:.3f}"
              f"  GRU {g['in_distribution']['AUROC']['mean']:.3f}±{g['in_distribution']['AUROC']['std']:.3f}"
              f"/{g['held_out_weather']['AUROC']['mean']:.3f}±{g['held_out_weather']['AUROC']['std']:.3f}", flush=True)

    out = root / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    write_markdown(report, ROOT / "docs" / "RQ1_SIGNALS.md")
    print(f"wrote {out / 'report.json'} and docs/RQ1_SIGNALS.md")


def write_markdown(r, path):
    T = ("in_distribution", "held_out_weather")
    lines = ["# RQ1: which signals predict perception failure?", "",
             f"Generated by `scripts/rq1_signals.py`. Train: {r['train_frames']:,} frames (120 maps). Tests: in-distribution "
             f"{r['tests']['in_distribution']:,} frames (unseen maps, training weather), held-out weather "
             f"{r['tests']['held_out_weather']:,} frames (fog, glare, rain+night). Target: failure within {r['k']} frames. "
             "Onsets warned / lead: alarm threshold at 20% false alarms on training frames.", "",
             "## Single signals as raw scores (no learning)", "",
             "| signal | in-dist AUROC | AUPRC | held-out AUROC | AUPRC | held-out FPR@95TPR |", "|---|---|---|---|---|---|"]
    for n, row in r["single"].items():
        a, b = row["in_distribution"], row["held_out_weather"]
        lines.append(f"| {n} ({row['orientation']}) | {a['AUROC']:.3f} | {a['AUPRC']:.3f} | {b['AUROC']:.3f} | {b['AUPRC']:.3f} | {b['FPR@95TPR']:.2f} |")
    lines += ["", f"## Learned monitors (GRU: mean ± std over {r['seeds']} seeds; every set also gets ego speed)", "",
              "| signal set | LR in-dist | LR held-out | GRU in-dist AUROC | GRU held-out AUROC | GRU held-out AUPRC | GRU held-out onsets warned | lead (frames) |",
              "|---|---|---|---|---|---|---|---|"]
    for n, e in r["learned"].items():
        g = e["gru"]
        pm = lambda t, m: f"{g[t][m]['mean']:.3f} ± {g[t][m]['std']:.3f}"
        lines.append(f"| {n} | {e['logistic'][T[0]]['AUROC']:.3f} | {e['logistic'][T[1]]['AUROC']:.3f} | {pm(T[0], 'AUROC')} | "
                     f"{pm(T[1], 'AUROC')} | {pm(T[1], 'AUPRC')} | {g[T[1]]['onsets_warned']['mean']:.2f} | {g[T[1]]['mean_lead_frames']['mean']:.1f} |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

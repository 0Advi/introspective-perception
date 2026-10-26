"""PRELIMINARY failure monitor, trained on pilot data with the signals already stored.

This is a demonstration of the train -> predict loop, not the final monitor: the proposal's main
signals (MC-dropout variance, head-ensemble disagreement, Mahalanobis distance; weeks 6-7) are not in
yet. Here each frame is described by cheap signals that exist today:
  - detector output: number/confidence statistics of YOLO's detections
  - image statistics: brightness, contrast, sharpness, saturation (computed from the stored JPEG)
  - ego speed
Target: "a safety-relevant failure happens within the next K frames" (forecast label).
Models: raw-confidence baseline, single-frame logistic regression, temporal GRU over the last N frames.
The two GRUs are saved to models/monitor_prelim.pt (detector signals only; the live app's default)
and models/monitor_prelim_all.pt; signal code lives in introspect.monitor.signals.
Train on the `train` split (clear/rain/night/blur), test on `test_held_out` (fog/glare/rain+night).

    uv run python scripts/train_preliminary_monitor.py --root data/pilot2
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from introspect.data.episode_io import Episode, list_episodes
from introspect.labels.failure import forecast_labels
from introspect.monitor.model import GRUMonitor, alarm_thresholds, save_monitor, windows
from introspect.monitor.signals import DETECTOR_ONLY, FEATURES, episode_signals

ROOT = Path(__file__).resolve().parent.parent
MODEL_OUT = {"detector signals only": ROOT / "models" / "monitor_prelim.pt",  # default live monitor
             "all signals": ROOT / "models" / "monitor_prelim_all.pt"}


def load_split(root, split, k, cache):
    path = cache / f"{split}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return list(z["X"]), list(z["y"]), list(z["fail"]), list(z["meta"])
    X, Y, F, M = [], [], [], []
    for p in list_episodes(root, split):
        ep = Episode.load(p)
        with h5py.File(p, "r") as f:
            imgs = [cv2.imdecode(b, cv2.IMREAD_COLOR) for b in f["images"][:]]
        X.append(np.array([episode_signals(ep, i, imgs[i]) for i in range(len(ep))], np.float32))
        F.append(ep.frames["failure"].astype(np.int8))
        Y.append(forecast_labels(F[-1], k).astype(np.int8))
        lv = {e: ep.frames[f"lv_{e}"] for e in ("fog", "rain", "night", "glare", "blur")}
        M.append({"seed": ep.meta["seed"], "schedule": ep.meta["schedule"], "levels": lv})
        print(f"  {split} seed {ep.meta['seed']}: {len(ep)} frames, {int(F[-1].sum())} failures", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=np.array(X, dtype=object), y=np.array(Y, dtype=object), fail=np.array(F, dtype=object),
             meta=np.array(M, dtype=object))
    return X, Y, F, M


def train_gru(Xw, y, epochs=40, seed=0):
    torch.manual_seed(seed)
    model = GRUMonitor(Xw.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    pos_w = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(Xw), torch.tensor(y, dtype=torch.float32)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        total = 0.0
        for b in range(0, len(Xt), 256):
            idx = perm[b:b + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(Xt))
    return model, losses


def lead_times(p, fail, thr, horizon=20):
    """Frames of warning before each failure onset: how long p stayed above thr right before it."""
    out = []
    f = np.asarray(fail, bool)
    for t in range(1, len(f)):
        if f[t] and not f[max(0, t - 5):t].any():  # onset after >= 5 clean frames
            lead = 0
            while lead < horizon and t - lead - 1 >= 0 and p[t - lead - 1] >= thr:
                lead += 1
            out.append(lead)
    return out


def fit_and_score(Xtr, ytr, tests, cols, window, k_lead_fail):
    """Train LR + GRU on the chosen feature columns; score on each test set."""
    idx = [FEATURES.index(c) for c in cols]
    sel = lambda X: X[:, idx]
    A = np.concatenate([sel(X) for X in Xtr])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    norm = lambda X: (sel(X) - mu) / sd
    y_tr = np.concatenate(ytr)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(norm(np.concatenate(Xtr)), y_tr)
    W = np.concatenate([windows(norm(X), window) for X in Xtr]).astype(np.float32)
    gru, losses = train_gru(W, y_tr)
    gru.eval()

    def predict(X):
        with torch.no_grad():
            g = torch.sigmoid(gru(torch.tensor(windows(norm(X), window).astype(np.float32)))).numpy()
        return {"lr": lr.predict_proba(norm(X))[:, 1], "gru": g}
    p_tr = [predict(X) for X in Xtr]
    out = {}
    for tname, (Xte, yte, fte) in tests.items():
        P = [predict(X) for X in Xte]
        for m in ("lr", "gru"):
            out[(tname, m)] = score([q[m] for q in P], yte, fte, [q[m] for q in p_tr], ytr)
            out[(tname, m)]["_p"] = [q[m] for q in P]
    thresholds = alarm_thresholds(np.concatenate([q["gru"] for q in p_tr]), y_tr)
    return out, dict(zip(cols, lr.coef_[0].round(3).tolist())), losses, (gru, mu, sd, thresholds)


def score(p_te, y_te, f_te, p_tr, y_tr):
    pt, yt = np.concatenate(p_te), np.concatenate(y_te)
    fpr, tpr, thr = roc_curve(np.concatenate(y_tr), np.concatenate(p_tr))
    t_alarm = float(thr[min(np.searchsorted(fpr, 0.2), len(thr) - 1)])  # 20% false alarms on train
    leads = [lt for p, f in zip(p_te, f_te) for lt in lead_times(p, f, t_alarm)]
    f_te, t_te, _ = roc_curve(yt, pt)
    return {"AUROC": round(float(roc_auc_score(yt, pt)), 3), "AUPRC": round(float(average_precision_score(yt, pt)), 3),
            "positive_rate": round(float(yt.mean()), 3),
            "onsets_warned": round(float(np.mean([lt > 0 for lt in leads])), 3) if leads else None,
            "mean_lead_frames": round(float(np.mean(leads)), 2) if leads else None,
            "roc": (f_te.tolist(), t_te.tolist())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "pilot2"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--in-dist-test", type=int, default=5,
                    help="train-split maps held out as in-distribution test (only without a test_in_distribution split)")
    ap.add_argument("--no-save", action="store_true", help="don't write models/monitor_prelim*.pt")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "preliminary_monitor"
    cache = out / "signals"

    print("extracting signals")
    Xa, ya, fa, ma = load_split(root, "train", args.k, cache)
    Xh, yh, fh, mh = load_split(root, "test_held_out", args.k, cache)
    if list_episodes(root, "test_in_distribution"):
        # full dataset: dedicated in-distribution test split (unseen maps, training weather)
        Xi, yi, fi, mi = load_split(root, "test_in_distribution", args.k, cache)
        n = len(Xa)
        Xtr, ytr, ftr = Xa, ya, fa
        tests = {"in_distribution": (Xi, yi, fi), "held_out_weather": (Xh, yh, fh)}
        meta = {"in_distribution": mi, "held_out_weather": mh}
    else:
        n = len(Xa) - args.in_dist_test  # last maps of the train split -> in-distribution test (unseen maps)
        Xtr, ytr, ftr = Xa[:n], ya[:n], fa[:n]
        tests = {"in_distribution": (Xa[n:], ya[n:], fa[n:]), "held_out_weather": (Xh, yh, fh)}
        meta = {"in_distribution": ma[n:], "held_out_weather": mh}

    rows, coefs, keep_p = {}, {}, {}
    for t, (Xte, yte, fte) in tests.items():
        base_tr = [1 - X[:, FEATURES.index("max_conf")] for X in Xtr]
        base_te = [1 - X[:, FEATURES.index("max_conf")] for X in Xte]
        r = score(base_te, yte, fte, base_tr, ytr)
        rows[("baseline: 1 - max confidence", t)] = r
        keep_p[("baseline", t)] = base_te
    for fs_name, cols in (("all signals", FEATURES), ("detector signals only", DETECTOR_ONLY)):
        res, coef, losses, (gru, mu, sd, thresholds) = fit_and_score(Xtr, ytr, tests, cols, args.window, None)
        if not args.no_save:
            save_monitor(MODEL_OUT[fs_name], gru, cols, mu, sd, args.window, fs_name, k=args.k,
                         root=str(root), train_maps=n, thresholds=thresholds,
                         auroc={t: res[(t, "gru")]["AUROC"] for t in tests})
        coefs[fs_name] = coef
        for (t, m), r in res.items():
            label = f"{'single-frame (logistic)' if m == 'lr' else 'temporal (GRU, 8 frames)'}, {fs_name}"
            keep_p[(label, t)] = r.pop("_p")
            rows[(label, t)] = r

    table = {}
    for (model, t), r in rows.items():
        table.setdefault(model, {})[t] = {k: v for k, v in r.items() if k != "roc"}
    print(f"\ntrain: {n} maps, {sum(map(len, ytr))} frames, positive rate {np.concatenate(ytr).mean():.3f}")
    print(f"{'model':58s} {'in-dist AUROC/AUPRC':>22s} {'held-out AUROC/AUPRC':>22s}")
    for model, d in table.items():
        cells = [f"{d[t]['AUROC']:.3f} / {d[t]['AUPRC']:.3f}" for t in tests]
        print(f"{model:58s} {cells[0]:>22s} {cells[1]:>22s}")

    episodes = []
    for t in tests:
        for e, (M, F) in enumerate(zip(meta[t], tests[t][2])):
            episodes.append({"test": t, "seed": M["seed"], "schedule": M["schedule"], "fail": np.asarray(F).tolist(),
                             "levels": {k: np.asarray(v).round(3).tolist() for k, v in M["levels"].items()},
                             "p": {m: np.asarray(keep_p[(m, tt)][e]).round(4).tolist()
                                   for (m, tt) in keep_p if tt == t}})
    report = {
        "note": f"PRELIMINARY: {len(Xa)}+{len(Xh)}{'' if n < len(Xa) else '+' + str(len(tests['in_distribution'][0]))}"
                f" {'pilot ' if 'pilot' in root.name else ''}episodes, cheap signals only"
                " (no MC dropout / ensembles / Mahalanobis yet)",
        "k": args.k, "window": args.window, "features": FEATURES, "detector_only": DETECTOR_ONLY,
        "train": {"maps": n, "frames": int(sum(map(len, ytr))), "positive_rate": round(float(np.concatenate(ytr).mean()), 3)},
        "tests": {t: {"maps": len(v[0]), "frames": int(sum(map(len, v[1]))),
                      "positive_rate": round(float(np.concatenate(v[1]).mean()), 3)} for t, v in tests.items()},
        "results": table, "logistic_coefficients": coefs,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "curves.json").write_text(json.dumps({
        "roc": {f"{m} | {t}": r["roc"] for (m, t), r in rows.items()}, "episodes": episodes}))
    print(f"wrote {out / 'report.json'}")
    if not args.no_save:
        print(f"saved GRU monitors: {', '.join(str(p.relative_to(ROOT)) for p in MODEL_OUT.values())}")


if __name__ == "__main__":
    main()

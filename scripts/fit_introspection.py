"""Fit the introspection statistics on clear-weather TRAINING frames (proposal §3, weeks 6-7).

    uv run python scripts/fit_introspection.py [--root data/dataset] [--frames 1500] [--ens-frames 700]

- Mahalanobis: mean + Ledoit-Wolf precision of the mean-pooled SPPF feature over clear frames.
- Head ensemble: K copies of the detector's final 1x1 head convs (6 relevant classes), each initialised
  from the pretrained weights plus Gaussian noise and fine-tuned with YOLOv8's detection loss on a
  different bootstrap sample of clear frames (GT = fairly visible objects, the labeller's definition).
  The detector itself stays frozen; the members only produce the disagreement signal.
Writes models/yolov8n_introspection.pt (loaded automatically by IntrospectiveDetector).
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from introspect.corrupt import ORDER
from introspect.data.episode_io import KINDS, Episode, list_episodes
from introspect.labels.failure import LabelConfig
from introspect.perception.introspection import (INTROSPECTION_FILE, RELEVANT_CLASSES, IntrospectiveDetector,
                                                  Mahalanobis, detection_loss, letterbox_targets)

ROOT = Path(__file__).resolve().parent.parent
GT_CLASS = {"vehicle": RELEVANT_CLASSES.index(2), "person": RELEVANT_CLASSES.index(0),
            "cyclist": RELEVANT_CLASSES.index(0)}  # index in the 6-class layout (cyclist rider = person)


def clear_frames(root, n, rng):
    """(path, frame index) of up to n random clear-weather training frames."""
    out = []
    for p in list_episodes(root, "train"):
        f = Episode.load(p).frames
        clear = np.flatnonzero(np.all([f[f"lv_{e}"] == 0 for e in ORDER], axis=0))
        out += [(p, int(i)) for i in clear]
    idx = rng.choice(len(out), size=min(n, len(out)), replace=False)
    return [out[i] for i in sorted(idx)]


def gt_boxes(ep, i, cfg=LabelConfig()):
    """Detectable GT objects (same criteria as labels.failure.detectable) -> (boxes xyxy, 6-class ids)."""
    o = ep.frame_objects(i)
    ok = (~np.isnan(o["box"]).any(1)) & (o["visibility"] >= cfg.min_visibility) & (o["fill"] >= cfg.min_fill) \
        & (o["visible_px"] >= cfg.min_visible_px) & ((o["box"][:, 3] - o["box"][:, 1]) >= cfg.min_box_h)
    return o["box"][ok].astype(np.float32), np.array([GT_CLASS[KINDS[k]] for k in o["kind"][ok]], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "dataset"))
    ap.add_argument("--frames", type=int, default=1500, help="clear frames for the Mahalanobis statistics")
    ap.add_argument("--ens-frames", type=int, default=700, help="clear frames (a subset) for ensemble fine-tuning")
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.1, help="init noise, as a fraction of each weight's std")
    ap.add_argument("--out", default=str(INTROSPECTION_FILE))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    det = IntrospectiveDetector(introspection=None)
    frames = clear_frames(Path(args.root), args.frames, rng)
    ens_idx = set(rng.choice(len(frames), size=min(args.ens_frames, len(frames)), replace=False).tolist())
    print(f"{len(frames)} clear training frames ({len(ens_idx)} for the ensemble)", flush=True)

    pooled, cache, t0 = [], [], time.time()
    eps = {}
    for k, (p, i) in enumerate(frames):
        ep = eps.setdefault(p, Episode.load(p))
        img = ep.image(i)
        _, feats, sppf = det.features(img)
        pooled.append(sppf.float().cpu().numpy())
        if k in ens_idx:
            d = det.detect
            pen = [det._pen[("box", j)].half().cpu() for j in range(d.nl)] + \
                  [det._pen[("cls", j)].half().cpu() for j in range(d.nl)]
            boxes, cls = gt_boxes(ep, i)
            in_hw = (feats[0].shape[2] * int(d.stride[0]), feats[0].shape[3] * int(d.stride[0]))
            cache.append((pen, letterbox_targets(boxes, img.shape[:2], in_hw), cls))
        if (k + 1) % 250 == 0:
            print(f"  features {k + 1}/{len(frames)} ({time.time() - t0:.0f} s)", flush=True)
    feat_shapes = [tuple(f.shape) for f in feats]

    maha = Mahalanobis.fit(np.stack(pooled))
    dist = np.array([maha(x) for x in pooled])
    print(f"Mahalanobis on its own clear frames: median {np.median(dist):.1f}, p95 {np.percentile(dist, 95):.1f}")

    loss_fn = detection_loss(det.detect)
    dev = det.detect.stride.device
    dummy = [torch.zeros((1, 1, s[2], s[3]), device=dev) for s in feat_shapes]  # anchors / image size only
    d = det.detect
    members, report = [], []
    for m_i in range(args.members):
        member = copy.deepcopy(det._own).to(dev)
        with torch.no_grad():
            for prm in member.parameters():
                prm.add_(torch.randn_like(prm) * args.noise * prm.std())
        member.train()
        opt = torch.optim.Adam(member.parameters(), lr=1e-3)
        boot = rng.integers(0, len(cache), len(cache))  # bootstrap sample
        losses = []
        for epoch in range(args.epochs):
            order = rng.permutation(boot)
            for b in range(0, len(order), 16):
                batch = [cache[j] for j in order[b:b + 16]]
                pen = [torch.cat([x[0][li] for x in batch]).to(dev).float() for li in range(2 * d.nl)]
                B = len(batch)
                raw = {"boxes": torch.cat([member[li](pen[li]).view(B, 4 * d.reg_max, -1) for li in range(d.nl)], -1),
                       "scores": torch.cat([member[d.nl + li](pen[d.nl + li]).view(B, len(RELEVANT_CLASSES), -1)
                                            for li in range(d.nl)], -1),
                       "feats": [x.expand(B, -1, -1, -1) for x in dummy]}
                targets = {"batch_idx": torch.cat([torch.full((len(x[2]),), n, dtype=torch.float32) for n, x in enumerate(batch)]),
                           "cls": torch.from_numpy(np.concatenate([x[2] for x in batch])),
                           "bboxes": torch.from_numpy(np.concatenate([x[1] for x in batch]).reshape(-1, 4))}
                loss, _ = loss_fn.loss(raw, {k: v.to(dev) for k, v in targets.items()})
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
                losses.append(float(loss.detach().sum()) / B)
            print(f"  member {m_i}: epoch {epoch + 1} loss {np.mean(losses[-len(order) // 16:]):.3f}", flush=True)
        member.eval()
        members.append({k: v.detach().cpu() for k, v in member.state_dict().items()})
        report.append({"first_loss": round(float(np.mean(losses[:10])), 3), "last_loss": round(float(np.mean(losses[-10:])), 3)})

    out = Path(args.out)
    torch.save({"members": members, "maha": {"mean": maha.mean, "precision": maha.precision},
                "mc_passes": det.mc_passes, "mc_p": det.mc_p,
                "meta": {"root": str(args.root), "clear_frames": len(frames), "ensemble_frames": len(cache),
                         "epochs": args.epochs, "init_noise": args.noise, "members": report,
                         "maha_clear_median": float(np.median(dist)), "maha_clear_p95": float(np.percentile(dist, 95))}},
               out)
    print(f"wrote {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

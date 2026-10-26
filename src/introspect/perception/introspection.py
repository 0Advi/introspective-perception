"""Introspection signals from the frozen YOLOv8 via forward hooks (proposal §3, weeks 6-7).

One normal detector pass; hooks keep the Detect head's inputs (P3-P5 neck features) and the backbone's
SPPF output. From those, at head-only cost:
  - MC dropout: T passes of the head's final 1x1 convs on Dropout2d-perturbed inputs (one batched call)
  - head ensemble: K copies of the head's final 1x1 convs, fine-tuned on bootstrap samples of
    clear-weather frames from perturbed initialisations
  - Mahalanobis distance of the mean-pooled SPPF feature from clear-weather training statistics
The detector's own weights and outputs are unchanged: detections still come from the normal pass.

Box-based signals are computed in the letterboxed input frame (consistent across passes).
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils import nms as yolo_nms

from introspect.perception.detector import COCO_KIND, MODELS, Detector

INTROSPECTION_FILE = MODELS / "yolov8n_introspection.pt"
RELEVANT_CLASSES = sorted(COCO_KIND)  # COCO ids the project cares about (person, bicycle, car, motorcycle, bus, truck)
CONF_STRONG = 0.25
SIGNALS = ["mc_count_std", "mc_meanconf_std", "mc_maxconf_std", "mc_box_disagree",
           "ens_count_std", "ens_meanconf_std", "ens_maxconf_std", "ens_box_disagree", "maha"]
SPPF_LAYER = 9  # backbone output of YOLOv8 (SPPF)


# ---------- pure helpers (unit-tested) ----------
def box_iou(a, b):
    """(N,4) x (M,4) xyxy -> (N,M) IoU."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def set_mismatch(a, b):
    """1 - mean best-IoU between two detection sets (N,6 xyxy conf cls), same class only, symmetric.
    0 when both are empty, 1 when exactly one is."""
    if not len(a) and not len(b):
        return 0.0
    if not len(a) or not len(b):
        return 1.0
    iou = box_iou(a[:, :4], b[:, :4]) * (a[:, 5:6] == b[None, :, 5])
    return float(1.0 - 0.5 * (iou.max(1).mean() + iou.max(0).mean()))


def spread(sets, prefix):
    """Disagreement statistics over a list of detection sets (each (N,6) array)."""
    strong = [s[s[:, 4] >= CONF_STRONG] for s in sets]
    counts = [len(s) for s in strong]
    mean_conf = [float(s[:, 4].mean()) if len(s) else 0.0 for s in sets]
    max_conf = [float(s[:, 4].max()) if len(s) else 0.0 for s in sets]
    pairs = [(i, j) for i in range(len(strong)) for j in range(i + 1, len(strong))]
    mismatch = float(np.mean([set_mismatch(strong[i], strong[j]) for i, j in pairs])) if pairs else 0.0
    return {f"{prefix}_count_std": float(np.std(counts)), f"{prefix}_meanconf_std": float(np.std(mean_conf)),
            f"{prefix}_maxconf_std": float(np.std(max_conf)), f"{prefix}_box_disagree": mismatch}


def mc_spread(reference, passes):
    """MC dropout statistics: spread over the passes; box disagreement of each pass against the
    deterministic detections (pairwise among 8 passes would be 28 matchings per frame)."""
    out = spread(passes, "mc")
    ref = reference[reference[:, 4] >= CONF_STRONG]
    out["mc_box_disagree"] = float(np.mean([set_mismatch(ref, p[p[:, 4] >= CONF_STRONG]) for p in passes]))
    return out


class Mahalanobis:
    def __init__(self, mean, precision):
        self.mean, self.precision = np.asarray(mean, np.float64), np.asarray(precision, np.float64)

    @classmethod
    def fit(cls, X):
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(np.asarray(X, np.float64))
        return cls(lw.location_, lw.precision_)

    def __call__(self, x):
        d = np.asarray(x, np.float64) - self.mean
        return float(np.sqrt(max(d @ self.precision @ d, 0.0)))


# ---------- the detector with hooks ----------
class IntrospectiveDetector(Detector):
    """Last-layer variants (the proposal's mitigation for runtime cost): each Detect branch is
    conv-conv-1x1; the first two layers run once, then MC dropout perturbs the input of the final 1x1
    convs, and the ensemble members are K fine-tuned copies of those final 1x1 convs."""

    def __init__(self, *args, mc_passes=8, mc_p=0.1, introspection=INTROSPECTION_FILE, seed=0, **kw):
        super().__init__(*args, **kw)
        self.mc_passes, self.mc_p = mc_passes, mc_p
        torch.manual_seed(seed)  # MC-dropout masks are drawn on the device from the global generator
        self._feats = self._sppf = None
        self._pen = {}
        self._capture = False
        self._hooks = []
        self.members, self.maha = [], None
        self._introspection_file = Path(introspection) if introspection else None
        self.timing = {}

    # hooks go on the predictor's own (fused) copy of the network, which exists after the first predict
    def _ensure_ready(self, img):
        if self._hooks:
            return
        super().__call__(img)
        net = self.model.predictor.model.model.model
        self.detect = net[-1]
        d = self.detect
        self._hooks = [d.register_forward_pre_hook(self._grab_head_inputs),
                       net[SPPF_LAYER].register_forward_hook(self._grab_sppf)]
        # penultimate activations of every branch, captured during the normal pass (no recomputation)
        for name, branch in (("box", d.cv2), ("cls", d.cv3)):
            for i in range(d.nl):
                self._hooks.append(branch[i][-2].register_forward_hook(self._grab_pen(name, i)))
        self._own = self.slice_classes(self.final_layers())
        f = self._introspection_file
        if f is not None and f.exists():
            self.load_introspection(f)

    def _grab_head_inputs(self, module, args):
        if self._capture:
            self._feats = [t.detach() for t in args[0]]

    def _grab_pen(self, name, i):
        def hook(module, args, out):
            if self._capture:
                self._pen[(name, i)] = out.detach()
        return hook

    def _grab_sppf(self, module, args, out):
        if self._capture:
            self._sppf = out.detach().mean(dim=(2, 3))[0]

    def final_layers(self):
        """The Detect head's last 1x1 convs as one ModuleList: [box_0..box_{nl-1}, cls_0..cls_{nl-1}]."""
        d = self.detect
        return torch.nn.ModuleList([d.cv2[i][-1] for i in range(d.nl)] + [d.cv3[i][-1] for i in range(d.nl)])

    def slice_classes(self, layers):
        """Copy of final layers whose cls convs only output RELEVANT_CLASSES (6 of 80): cheaper to decode.
        Detections then pick the best *relevant* class per anchor, which can differ from the full
        detector when an anchor's top class is irrelevant; signals compare like with like."""
        d = self.detect
        out = copy.deepcopy(layers)
        idx = torch.tensor(RELEVANT_CLASSES, device=next(layers.parameters()).device)
        for i in range(d.nl):
            full = layers[d.nl + i]
            conv = torch.nn.Conv2d(full.in_channels, len(idx), 1).to(full.weight.device)
            conv.weight.data = full.weight.data[idx].clone()
            conv.bias.data = full.bias.data[idx].clone()
            out[d.nl + i] = conv
        return out.eval()

    def load_introspection(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.members = []
        for sd in ck.get("members", []):  # stored in the 6-class (sliced) layout
            m = copy.deepcopy(self._own)
            m.load_state_dict(sd)
            self.members.append(m.eval())
        if ck.get("maha"):
            self.maha = Mahalanobis(ck["maha"]["mean"], ck["maha"]["precision"])
        self.mc_passes, self.mc_p = ck.get("mc_passes", self.mc_passes), ck.get("mc_p", self.mc_p)

    def features(self, img):
        """Run the normal detector pass; returns (detections, head inputs, pooled SPPF feature)."""
        self._ensure_ready(img)
        self._capture = True
        try:
            dets = super().__call__(img)
        finally:
            self._capture = False
        return dets, self._feats, self._sppf

    def penultimate(self, feats):
        """Inputs of the final 1x1 convs: (box branch per level, cls branch per level)."""
        d = self.detect
        return ([d.cv2[i][:-1](feats[i]) for i in range(d.nl)], [d.cv3[i][:-1](feats[i]) for i in range(d.nl)])

    def raw_preds(self, feats, a, c, layers=None):
        """Raw head outputs from penultimate features through `layers` (default: the detector's own)."""
        d = self.detect
        layers = layers if layers is not None else self.final_layers()
        bs, nc = a[0].shape[0], layers[d.nl].out_channels
        boxes = torch.cat([layers[i](a[i]).view(bs, 4 * d.reg_max, -1) for i in range(d.nl)], dim=-1)
        scores = torch.cat([layers[d.nl + i](c[i]).view(bs, nc, -1) for i in range(d.nl)], dim=-1)
        return {"boxes": boxes, "scores": scores, "feats": feats}

    @torch.no_grad()
    def detections_from(self, feats, a, c, layers=None):
        """Decode + the predictor's NMS (on the CPU: much faster than on MPS) -> list (per batch item) of
        (N,6) arrays [x1, y1, x2, y2, conf, COCO class]. With full 80-class `layers` only relevant classes
        are kept; with sliced layers the class index is mapped back to COCO ids."""
        raw = self.raw_preds(feats, a, c, layers)
        sliced = raw["scores"].shape[1] == len(RELEVANT_CLASSES)
        y = (self._decode_candidates(raw) if sliced else self.detect._inference(raw)).cpu()
        out = yolo_nms.non_max_suppression(y, self.conf, 0.7, classes=None if sliced else RELEVANT_CLASSES, max_det=300)
        res = [o[:, :6].float().numpy() for o in out]
        if sliced:
            lut = np.array(RELEVANT_CLASSES, np.float32)
            for r in res:
                r[:, 5] = lut[r[:, 5].astype(int)]
        return res

    def _decode_candidates(self, raw):
        """Like Detect._inference, but only decodes anchors whose best score reaches the confidence
        threshold in at least one batch item; the rest could never survive NMS."""
        from ultralytics.utils.tal import dist2bbox, make_anchors
        d = self.detect
        feats = raw["feats"]
        key = tuple(f.shape[2:] for f in feats)
        if getattr(self, "_anchor_key", None) != key:
            anchors, strides = (t.transpose(0, 1) for t in make_anchors(feats, d.stride, 0.5))
            self._anchors, self._strides, self._anchor_key = anchors, strides, key
        probs = raw["scores"].sigmoid()  # (B, nc, A)
        keep = (probs.amax(dim=(0, 1)) >= self.conf).nonzero().squeeze(1)
        bs = probs.shape[0]
        if keep.numel() == 0:
            return torch.zeros((bs, 4 + probs.shape[1], 0), device=probs.device)
        dist = raw["boxes"][:, :, keep]  # (B, 4*reg_max, k)
        k = keep.numel()
        dist = dist.view(bs, 4, d.reg_max, k).softmax(2)
        dist = (dist * torch.arange(d.reg_max, device=dist.device, dtype=dist.dtype).view(1, 1, -1, 1)).sum(2)
        dbox = dist2bbox(dist, self._anchors[:, keep].unsqueeze(0), xywh=True, dim=1) * self._strides[:, keep]
        y = torch.cat((dbox, probs[:, :, keep]), 1)
        if y.shape[-1] == 6:  # ultralytics' NMS reads a last dim of 6 as end-to-end output: pad one empty anchor
            y = torch.cat((y, torch.zeros_like(y[..., :1])), -1)
        return y

    def _sync(self):
        if self.device == "mps":
            torch.mps.synchronize()

    @staticmethod
    def _weights(layers):
        """Final 1x1 convs -> [(W (O, C), b (O,)) per layer]."""
        return [(m.weight[:, :, 0, 0], m.bias) for m in layers]

    def _stack(self, T):
        """Weight stacks for one batched pass: [reference, T MC-dropout masks, K ensemble members].
        Dropping input channels of a 1x1 conv = zeroing the matching weight columns (Dropout2d)."""
        own = self._weights(self._own)
        members = [self._weights(m) for m in self.members]
        p, out = self.mc_p, []
        for li, (W, b) in enumerate(own):
            mask = (torch.rand((T, 1, W.shape[1]), device=W.device) >= p).to(W.dtype) / (1 - p)
            Ws = [W[None], W[None] * mask] + [m[li][0][None] for m in members]
            bs = [b[None].expand(1 + T, -1)] + [m[li][1][None] for m in members]
            out.append((torch.cat(Ws), torch.cat(bs)))
        return out

    @torch.no_grad()
    def introspect(self, img, timing=False):
        """Detections (unchanged) + a dict of SIGNALS."""
        t0 = time.perf_counter()
        dets, feats, sppf = self.features(img)
        d = self.detect
        pen = [self._pen[("box", i)] for i in range(d.nl)] + [self._pen[("cls", i)] for i in range(d.nl)]
        self._sync()
        t1 = time.perf_counter()
        T, K = self.mc_passes, len(self.members)
        stacks = self._stack(T)
        B = 1 + T + K
        # all B weight sets in one conv: (B*O) output channels on the single feature map, then split by B
        outs = [torch.nn.functional.conv2d(x, W.reshape(-1, W.shape[2], 1, 1), b.reshape(-1)).view(B, W.shape[1], *x.shape[2:])
                for (W, b), x in zip(stacks, pen)]
        raw = {"boxes": torch.cat([outs[i].view(B, 4 * d.reg_max, -1) for i in range(d.nl)], -1),
               "scores": torch.cat([outs[d.nl + i].view(B, len(RELEVANT_CLASSES), -1) for i in range(d.nl)], -1),
               "feats": feats}
        y = self._decode_candidates(raw).cpu()
        res = yolo_nms.non_max_suppression(y, self.conf, 0.7, max_det=300)
        lut = np.array(RELEVANT_CLASSES, np.float32)
        res = [o[:, :6].float().numpy() for o in res]
        for r in res:
            r[:, 5] = lut[r[:, 5].astype(int)]
        t2 = time.perf_counter()
        sig = mc_spread(res[0], res[1:1 + T])
        if K:
            sig.update(spread(res[1 + T:], "ens"))
        else:
            sig.update({k: 0.0 for k in SIGNALS if k.startswith("ens_")})
        sig["maha"] = self.maha(sppf.float().cpu().numpy()) if self.maha is not None else 0.0
        t3 = time.perf_counter()
        if timing:
            self.timing = {"detector_ms": (t1 - t0) * 1e3, "heads_ms": (t2 - t1) * 1e3, "signals_ms": (t3 - t2) * 1e3,
                           "added_ms": (t3 - t1) * 1e3}
        self._last = {"ref": res[0], "mc": res[1:1 + T], "members": res[1 + T:]}
        return dets, sig


def letterbox_targets(boxes_xyxy, img_hw, input_hw):
    """Original-image xyxy boxes -> normalised xywh in the letterboxed input (inverse of scale_boxes)."""
    H, W = img_hw
    Hi, Wi = input_hw
    gain = min(Hi / H, Wi / W)
    nh, nw = max(round(H * gain), 1), max(round(W * gain), 1)
    px, py = round((Wi - nw) / 2 - 0.1), round((Hi - nh) / 2 - 0.1)
    b = np.asarray(boxes_xyxy, np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * (nw / W) + px
    b[:, [1, 3]] = b[:, [1, 3]] * (nh / H) + py
    xywh = np.column_stack([(b[:, 0] + b[:, 2]) / 2 / Wi, (b[:, 1] + b[:, 3]) / 2 / Hi,
                            (b[:, 2] - b[:, 0]) / Wi, (b[:, 3] - b[:, 1]) / Hi])
    return xywh.astype(np.float32)


def detection_loss(detect, nc=len(RELEVANT_CLASSES)):
    """YOLOv8's own detection loss (default hyperparameters) for `nc` classes on this head's geometry."""
    from types import SimpleNamespace
    from ultralytics.utils.loss import v8DetectionLoss

    class _Shim(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._device_anchor = torch.nn.Parameter(torch.zeros(1, device=detect.stride.device))
            self.model = [SimpleNamespace(stride=detect.stride, nc=nc, reg_max=detect.reg_max)]
            self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)

    return v8DetectionLoss(_Shim())

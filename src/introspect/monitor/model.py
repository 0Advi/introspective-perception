"""Temporal monitor (GRU over the last N frames of signals), its checkpoint format, an online
predictor for live use, and the fallback state machine driven by its risk output."""
from collections import deque
from pathlib import Path

import numpy as np
import torch

from introspect.monitor.signals import FEATURES

MODELS = Path(__file__).resolve().parents[3] / "models"
DEFAULT_CHECKPOINT = MODELS / "monitor_prelim.pt"


def windows(X, n):
    """(T, D) -> (T, n, D): the last n frames for every t, padded with the first frame."""
    pad = np.concatenate([np.repeat(X[:1], n - 1, axis=0), X], axis=0)
    return np.stack([pad[t:t + n] for t in range(len(X))])


class GRUMonitor(torch.nn.Module):
    def __init__(self, d, h=32):
        super().__init__()
        self.gru = torch.nn.GRU(d, h, batch_first=True)
        self.head = torch.nn.Linear(h, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


def save_monitor(path, model: GRUMonitor, cols, mu, sd, window: int, feature_set: str, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "features": list(cols), "mean": np.asarray(mu, np.float32),
                "std": np.asarray(sd, np.float32), "window": int(window), "feature_set": feature_set,
                "hidden": model.gru.hidden_size, **extra}, path)


class LoadedMonitor:
    """A checkpoint ready to score: takes rows of all FEATURES, selects and normalises its own columns."""

    def __init__(self, ckpt: dict):
        self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        self.cols = ckpt["features"]
        self.idx = [FEATURES.index(c) for c in self.cols]
        self.mu, self.sd = np.asarray(ckpt["mean"], np.float32), np.asarray(ckpt["std"], np.float32)
        self.window = int(ckpt["window"])
        self.model = GRUMonitor(len(self.cols), ckpt.get("hidden", 32))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def normalise(self, X):
        return ((np.asarray(X, np.float32)[:, self.idx] - self.mu) / self.sd).astype(np.float32)

    def predict_sequence(self, X) -> np.ndarray:
        """(T, len(FEATURES)) signals of a whole episode -> (T,) risk, causal (frame t sees t-window+1..t)."""
        if len(X) == 0:
            return np.zeros(0, np.float32)
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.tensor(windows(self.normalise(X), self.window)))).numpy()


def load_monitor(path=DEFAULT_CHECKPOINT) -> LoadedMonitor:
    return LoadedMonitor(torch.load(path, map_location="cpu", weights_only=False))


class OnlineMonitor:
    """Feeds one frame of signals at a time; keeps the last `window` frames (padded with the first,
    exactly as in training) and returns the current risk."""

    def __init__(self, monitor: LoadedMonitor):
        self.monitor = monitor
        self.buf = deque(maxlen=monitor.window)

    def reset(self):
        self.buf.clear()

    def update(self, signals) -> float:
        row = self.monitor.normalise(np.asarray(signals, np.float32)[None])[0]
        if not self.buf:
            self.buf.extend([row] * (self.monitor.window - 1))
        self.buf.append(row)
        with torch.no_grad():
            logit = self.monitor.model(torch.tensor(np.stack(self.buf))[None])
        return float(torch.sigmoid(logit)[0])


def alarm_thresholds(p_train, y_train, fprs=(0.20, 0.05)):
    """Risk thresholds giving the requested false-alarm rates on training data (Caution, Critical)."""
    from sklearn.metrics import roc_curve
    fpr, _, thr = roc_curve(np.asarray(y_train), np.asarray(p_train))
    return [round(float(min(thr[min(np.searchsorted(fpr, f), len(thr) - 1)], 1.0)), 4) for f in fprs]


class Fallback:
    """Normal / Caution / Critical with hysteresis: escalate as soon as risk crosses an `enter`
    threshold, de-escalate only after risk stayed below the `exit` threshold for `hold` frames.
    Pass a checkpoint's calibrated `enter` thresholds; exits are then EXIT_RATIO of them."""
    LEVELS = ("normal", "caution", "critical")
    ENTER = (None, 0.50, 0.75)  # default risk to enter caution / critical (uncalibrated checkpoints)
    EXIT = (None, 0.35, 0.60)  # risk to leave them
    EXIT_RATIO = 0.8
    HOLD = 10  # frames (1 s) below EXIT before stepping down one level
    SPEED_FACTOR = (1.0, 0.7, 0.4)  # cruise speed multiplier per level

    def __init__(self, enter=None):
        if enter is not None:
            self.ENTER = (None, *map(float, enter))
            self.EXIT = (None, *(round(e * self.EXIT_RATIO, 4) for e in self.ENTER[1:]))
        self.level, self._calm = 0, 0

    def reset(self):
        self.level, self._calm = 0, 0

    def update(self, risk: float) -> str:
        target = 2 if risk >= self.ENTER[2] else 1 if risk >= self.ENTER[1] else 0
        if target > self.level:
            self.level, self._calm = target, 0
        elif self.level > 0 and risk < self.EXIT[self.level]:
            self._calm += 1
            if self._calm >= self.HOLD:
                self.level, self._calm = self.level - 1, 0
        else:
            self._calm = 0
        return self.LEVELS[self.level]

    @property
    def name(self):
        return self.LEVELS[self.level]

    @property
    def speed_factor(self):
        return self.SPEED_FACTOR[self.level]

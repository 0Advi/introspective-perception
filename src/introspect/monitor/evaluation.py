"""How useful is a warning? Onset lead times and the safety / availability trade-off of a fallback.

A failure *onset* is a failure frame preceded by >= `gap` clean frames. Its *lead* is how many frames
the warning (fallback level >= caution, or risk >= threshold) was already on right before it, capped
at `horizon`. Safety = share of onsets warned in advance; availability cost = share of time in fallback.
"""
from collections import deque

import numpy as np

from introspect.monitor.model import Fallback

GAP, HORIZON = 5, 20  # frames (0.5 s clean before an onset; leads counted up to 2 s)


def onsets(fail, gap=GAP):
    f = np.asarray(fail, bool)
    return [t for t in range(len(f)) if f[t] and not f[max(0, t - gap):t].any() and t > 0]


def onset_leads(fail, warn, gap=GAP, horizon=HORIZON):
    """[(onset frame, lead frames)] given per-frame failure flags and warning flags."""
    w = np.asarray(warn, bool)
    out = []
    for t in onsets(fail, gap):
        lead = 0
        while lead < horizon and t - lead - 1 >= 0 and w[t - lead - 1]:
            lead += 1
        out.append((t, lead))
    return out


def fallback_levels(risk, enter=None):
    """Replay the Fallback state machine over a risk sequence -> level codes (0/1/2)."""
    fb = Fallback(enter)
    return [Fallback.LEVELS.index(fb.update(float(r))) for r in risk]


def summary(fail, warn, gap=GAP, horizon=HORIZON):
    f, w = np.asarray(fail, bool), np.asarray(warn, bool)
    leads = [lead for _, lead in onset_leads(f, w, gap, horizon)]
    return {"onsets": len(leads), "warned": int(sum(lead > 0 for lead in leads)),
            "mean_lead_s": round(float(np.mean([lead for lead in leads if lead > 0])) / 10, 2)
            if any(leads) else None,
            "fallback_time": round(float(w.mean()), 3) if len(w) else 0.0,
            "failure_frames_covered": round(float(w[f].mean()), 3) if f.any() else None}


class OnsetTracker:
    """Online version for the live app: feed (failure, warning) per frame, get onset events."""

    def __init__(self, gap=GAP, horizon=HORIZON):
        self.gap, self.horizon = gap, horizon
        self.reset()

    def reset(self):
        self.fail_hist = deque(maxlen=self.gap)
        self.warn_hist = deque(maxlen=self.horizon)
        self.leads = []
        self.frames = self.warn_frames = self.fail_frames = self.fail_warned = 0

    def update(self, failure: bool, warning: bool):
        """Returns the lead (frames) if this frame is a failure onset, else None."""
        event = None
        if failure and self.frames > 0 and not any(self.fail_hist):
            lead = 0
            for w in reversed(self.warn_hist):
                if not w:
                    break
                lead += 1
            self.leads.append(lead)
            event = lead
        self.frames += 1
        self.warn_frames += warning
        self.fail_frames += failure
        self.fail_warned += failure and warning
        self.fail_hist.append(failure)
        self.warn_hist.append(warning)
        return event

    def stats(self):
        warned = [lead for lead in self.leads if lead > 0]
        return {"onsets": len(self.leads), "warned": len(warned),
                "mean_lead_s": round(float(np.mean(warned)) / 10, 2) if warned else None,
                "fallback_time": round(self.warn_frames / self.frames, 3) if self.frames else 0.0,
                "failure_frames_covered": round(self.fail_warned / self.fail_frames, 3) if self.fail_frames else None}

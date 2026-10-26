"""Figures for the project walkthrough deck (from the preliminary monitor's saved results).

    uv run python scripts/make_deck_figures.py --root data/pilot2 --episode 702
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
# reference categorical palette (light): blue, orange, aqua; neutral inks
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#1f2a33", "#52514e", "#e4e3df", "#fbfbf8"
GRU_DET = "temporal (GRU, 8 frames), detector signals only"
GRU_ALL = "temporal (GRU, 8 frames), all signals"
BASE = "baseline: 1 - max confidence"


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b8b3")
    ax.tick_params(colors=INK2, labelsize=20)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def roc_figure(curves, report):
    fig, ax = plt.subplots(figsize=(9, 8), dpi=100, facecolor=SURFACE)
    style(ax)
    ax.plot([0, 1], [0, 1], color="#b9b8b3", linestyle="--", linewidth=2)
    res = report["results"]
    for name, colour, short in ((BASE, ORANGE, "Raw confidence"), (GRU_ALL, AQUA, "GRU, all signals"),
                                (GRU_DET, BLUE, "GRU, detector signals")):
        fpr, tpr = curves["roc"][f"{name} | held_out_weather"]
        auc = res[name]["held_out_weather"]["AUROC"]
        ax.plot(fpr, tpr, color=colour, linewidth=3, label=f"{short} (AUROC {auc:.2f})")
    ax.set_xlabel("False-alarm rate", fontsize=22, color=INK)
    ax.set_ylabel("Failures caught", fontsize=22, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    leg = ax.legend(loc="lower right", fontsize=19, frameon=False)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(OUT / "roc_held_out.png", facecolor=SURFACE)
    plt.close(fig)


def timeline_figure(curves, seed):
    ep = next(e for e in curves["episodes"] if e["seed"] == seed)
    fail = np.array(ep["fail"], bool)
    t = np.arange(len(fail)) / 10.0  # 10 Hz
    fig, (top, ax) = plt.subplots(2, 1, figsize=(16, 7.8), dpi=100, facecolor=SURFACE, sharex=True,
                                  gridspec_kw={"height_ratios": [1, 3.2], "hspace": 0.12})
    style(top)
    style(ax)
    active = [(n, np.array(ep["levels"][n])) for n in ("fog", "rain", "night", "glare", "blur")
              if max(ep["levels"][n]) > 0.05]
    for n, lv in active:
        top.plot(t, lv, color="#c98500", linewidth=3)
    if active:  # effects at the same level overlap, so label them together
        top.text(0.3, max(lv.max() for _, lv in active) + 0.12,
                 " + ".join(n for n, _ in active) + " level (weather effect strength, 0-1)", fontsize=18, color=INK)
    top.set_ylim(0, 1.05)
    top.set_yticks([0, 1])
    # shade failure frames
    on = False
    for k, f in enumerate(np.append(fail, False)):
        if f and not on:
            start, on = k, True
        elif not f and on:
            ax.axvspan(start / 10.0, k / 10.0, color="#f3c9b8", linewidth=0)
            on = False
    ax.plot(t, ep["p"]["baseline"], color=ORANGE, linewidth=2, alpha=0.9, label="Raw confidence (1 − max conf)")
    ax.plot(t, ep["p"][GRU_DET], color=BLUE, linewidth=3, label="GRU monitor: P(failure in next 0.5 s)")
    ax.fill_between([], [], color="#f3c9b8", label="Actual failure frames")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time (s)", fontsize=22, color=INK)
    ax.set_ylabel("Predicted risk", fontsize=22, color=INK)
    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", fontsize=18, frameon=False, ncol=3)
    for x in leg.get_texts():
        x.set_color(INK)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.2)
    fig.savefig(OUT / f"timeline_{seed}.png", facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "pilot2"))
    ap.add_argument("--episode", type=int, default=702)
    args = ap.parse_args()
    base = Path(args.root) / "preliminary_monitor"
    curves = json.loads((base / "curves.json").read_text())
    report = json.loads((base / "report.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    roc_figure(curves, report)
    timeline_figure(curves, args.episode)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

# Introspective Perception for Autonomous Vehicles

The project predicts, a few frames ahead, when a frozen camera object detector (YOLOv8n) is about to
miss something that matters for braking. The car can then fall back to cautious driving. The full
proposal is `Introspective Perception for Autonomous Vehicles — Project Proposal.pdf`, and the
plan for this Apple-M1 build is in `IMPLEMENTATION_PLAN.md`.

The pipeline:
1. **Camera:** a MetaDrive simulator frame.
2. **Weather:** calibrated effects (fog, rain, night, glare, blur).
3. **Detector:** the frozen YOLOv8n.
4. **Signals:** confidence statistics, plus three signals read through forward hooks on the detector: MC dropout, head-ensemble disagreement and Mahalanobis distance.
5. **Monitor:** a GRU that outputs the risk of a failure within the next 0.5 s.
6. **Fallback:** Normal / Caution / Critical.

## Run

```bash
uv sync
uv run python -m app        # interactive demo at http://localhost:8765 (see app/README.md)
uv run pytest -q
```

## Layout

| Path | Contents |
|---|---|
| `src/introspect/sim/` | Simulator interface and the MetaDrive backend; scripted hazards |
| `src/introspect/corrupt/` | Calibrated weather and lighting effects |
| `src/introspect/labels/` | Braking-zone failure labels |
| `src/introspect/perception/` | Frozen detector wrapper; `introspection.py` holds the forward-hook signals (MC dropout, head ensemble, Mahalanobis) |
| `src/introspect/monitor/` | Per-frame signals, GRU monitor, fallback, warning / lead-time evaluation |
| `src/introspect/data/` | HDF5 episode storage |
| `scripts/` | Data collection, dataset stats, monitor training, introspection fit / extract / benchmark, RQ1 comparison, proposal verification |
| `app/` | FastAPI + WebSocket demo app (Live, Replay, How it works, Results) |
| `docs/` | Progress notes (`WEEKS_*.md`) and the check against the proposal (`VERIFICATION.md`) |
| `models/` | YOLOv8n weights, the trained monitors, the introspection heads, latency numbers |
| `data/` | Small results only: stats, monitor reports and curves, extracted signals, previews |

## Data that isn't in the repo

The raw episodes (`data/**/*.h5`, 3.8 GB) and the calibration frames (`data/calib/*.pkl`) are too
large for git. They are attached to the [`data-v1` release](https://github.com/0Advi/introspective-perception/releases/tag/data-v1).
This downloads, checks (SHA-256) and unpacks them into `data/`:

```bash
bash scripts/download_data.sh             # all of it, or name parts: dataset pilot pilot2 calib
```

Or regenerate them from scratch:

```bash
uv run python scripts/collect.py --split train --episodes 120          # likewise val 25, test_in_distribution 20, test_held_out 30
uv run python scripts/dataset_stats.py
uv run python scripts/train_preliminary_monitor.py --root data/dataset
uv run python scripts/fit_introspection.py && uv run python scripts/extract_introspection.py
uv run python scripts/rq1_signals.py
```

## Status (end of week 5 of 16)

`docs/VERIFICATION.md` checks the project against the proposal.

Done:
- the 51.7k-frame labelled dataset;
- the temporal monitor: held-out-weather AUROC 0.73 vs 0.67 for the confidence baseline;
- the uncertainty signals, implemented and extracted for every frame.

Not done yet:
- the RQ1 comparison run;
- the closed-loop evaluation (RQ4).

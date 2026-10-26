# Introspective Perception: interactive demo app

A local web app that runs the whole system live: MetaDrive, then calibrated weather effects, then the
frozen YOLOv8n, then failure labels, then the temporal monitor, then the fallback level. It also has
pages for replaying recorded episodes, an explanation of the pipeline, and the training results.

## Run

```bash
uv run python -m app
```

Then open <http://localhost:8765>. The simulator starts automatically. A small MetaDrive window opens
on macOS; leave it alone, the browser shows the frames. Loading YOLO and MetaDrive takes about 20 s.

- `--no-sim` starts only the web server. Press **Start simulator** on the Live page to start the simulator later. Replay, How it works and Results work without it.
- `--port 9000` picks another port.
- Run it from a normal terminal, not from a sandbox. MetaDrive needs window-server access.
- `.claude/launch.json` has two entries. `introspect-app` starts the server. `introspect-app-attach` points the Claude browser pane at a server that is already running.

Architecture: FastAPI (`app/server.py`) serves a plain HTML/JS frontend (`app/static/`; the charts are
hand-drawn on canvas, so the app needs no internet). One spawned worker process (`app/sim_worker.py`)
owns the only MetaDrive env, the detector and the monitor. It streams one JPEG plus one JSON state per
step over a WebSocket (`/ws/live`). Expect about 6–10 fps on the M1. It runs slower while a data
collection is running.

The monitor lives in `src/introspect/monitor/`:
- `signals.py`: the 13 per-frame signals, computed the same way live and from episodes.
- `model.py`: the GRU, the checkpoint format, `OnlineMonitor` (keeps the last 8 frames), `Fallback` (hysteresis) and `alarm_thresholds`.
- `evaluation.py`: failure onsets, warning lead times, and the safety / availability summary. Live, Replay and Results all use it.

`scripts/train_preliminary_monitor.py --root data/dataset` trains on all 120 train maps and tests on two splits:
- `test_in_distribution` (20 unseen maps, training weather);
- `test_held_out` (30 maps, unseen weather).

It saves two models:
- `models/monitor_prelim.pt`: the detector-signals-only GRU, which the live app uses by default.
- `models/monitor_prelim_all.pt`: the GRU on all 13 signals.

Each checkpoint stores its calibrated fallback thresholds:
- Caution at a 20% false-alarm rate on training frames;
- Critical at a 5% false-alarm rate.

The pilot-trained models are kept as `models/monitor_prelim*_pilot2.pt` for comparison, and can be picked from the Live model menu.

Uncertainty signals (proposal weeks 6–7) are in `src/introspect/perception/introspection.py`:
- `IntrospectiveDetector` puts forward hooks on the frozen YOLOv8n. They capture the Detect head's inputs, each branch's penultimate activations and the backbone's SPPF output; the detector's own output is unchanged.
- From those it computes:
  - **last-layer MC dropout** (8 passes, p = 0.1);
  - a **3-member last-layer head ensemble** (`models/yolov8n_introspection.pt`, fine-tuned by `scripts/fit_introspection.py` on bootstrap samples of clear training frames);
  - the **Mahalanobis distance** of pooled SPPF features from clear-weather statistics.
- All passes are batched into one conv, one decode and one NMS.

Pipeline:
1. `scripts/extract_introspection.py` computes the signals for every stored frame. It is resumable and writes `data/dataset/introspection/`.
2. `scripts/rq1_signals.py` runs the RQ1 comparison: single signals, learned groups and leave-one-out, with 3 GRU seeds. It writes `data/dataset/rq1/report.json` and `docs/RQ1_SIGNALS.md`.
3. `scripts/benchmark_introspection.py` measures latency and writes `models/introspection_latency.json`.

The live monitor still runs on the cheap signals.

Guided scenarios are plain data in `app/scenarios.py`: a map, a speed, weather keyframes, hazards and captions. Add one there and it appears in the UI.

## Pages

| Tab | What it shows |
|---|---|
| **Live** | The camera frame after the weather effects, with overlays: green = detected ground truth (GT), red = GT missed inside the braking zone, orange = GT missed elsewhere, dashed blue = detection, magenta = phantom, blue corridor = braking zone. **Guided scenarios** play a scripted story on an unseen map (weather keyframes, hazards, on-screen captions, progress bar); captions for the hidden pedestrian and step-outs appear when the event actually happens. Manual controls: map seed, cruise speed, play / pause / step, a slider per weather effect, a **fog rolls in** ramp, hazard buttons, and the monitor model (full-dataset or pilot, detector-only or all signals). Monitor panel: risk gauge, Normal / Caution / Critical fallback and the cruise speed it sets. **Warning scorecard**: failure onsets, how many were warned in advance, mean lead time, and time spent in fallback. Timeline: risk vs GT failures with fallback bands; a green bracket marks a warned onset (its length is the lead) and a red triangle an unwarned one. **What the monitor sees**: sparklines of the detector signals the GRU reads. |
| **Replay** | Every `data/<root>/<split>/ep_*.h5` (opens on the full `dataset`). Scrub the frames (arrow keys, space to play). Shows the stored image with GT / detection / braking-zone overlays, the labels, the condition levels, and the live monitor re-run over the whole episode, with the fallback it would have triggered and the warned / unwarned onset markers. It also gives a per-episode warning summary. ★ marks maps the monitor was trained on. |
| **How it works** | The pipeline, the braking-zone definition with a worked table, what counts as a failure, the hazards, the fallback rules, the contact sheet of the five weather effects, and the train/test design. |
| **Training & results** | Gate 1 statistics per split, failure rate by condition, the AUROC/AUPRC table (in-distribution vs held-out weather), a **pilot → full dataset** comparison, and the **operating-point explorer**. The explorer has a threshold slider showing onsets warned, lead time, time in alarm, TPR/FPR/precision and the failure rate of the frames perception is still trusted on. It also draws a *safety vs availability* curve and a *risk–coverage* curve for every model. **RQ1** shows each uncertainty signal alone and the learned monitors on signal groups (GRU mean ± std over 3 seeds vs single-frame logistic). **Runtime cost** compares the measured per-frame overhead with the 10 ms budget. Below that: ROC curves, logistic coefficients, per-episode test timelines, and a **Retrain** button (the live monitor reloads afterwards). |

Honesty notes the UI also states:
- The monitor is **preliminary**: cheap detector signals only (no MC dropout, ensembles or Mahalanobis yet).
- Full-dataset results for the GRU on detector signals only:
  - in-distribution AUROC 0.78 (pilot: 0.49);
  - held-out weather AUROC 0.73 / AUPRC 0.45, against 0.67 / 0.32 for the 1 − max-confidence baseline.
- Risk is a class-reweighted score, not a calibrated probability.
- At its Caution threshold (0.54) on held-out weather:
  - it warns 38% of failure onsets in advance (0.8 s mean lead);
  - it spends 28% of the time in alarm;
  - it halves the failure rate of the frames still trusted (12.3% → 6.1%).
- The autopilot is the data-collection IDM, and it still has a **ground-truth safety brake**.
  - The fallback only lowers its cruise speed: Normal 100%, Caution 70%, Critical 40%.
  - Closed-loop driving without the oracle brake is future work.
- Demo-only helpers in the worker, which do not change the data or the labels:
  - a requested hazard that can't be placed yet is retried for about 6 s;
  - an ambient pedestrian standing in the lane on a bend is moved to the roadside after 4 s of blocking.

How the results are framed (from related work):
- Failure-prediction studies report how many failures are warned, and how early, at a fixed false-alarm rate. The TUM study reaches 85% accuracy 7 s ahead at 20% FPR ([TUM](https://portal.fis.tum.de/en/publications/introspective-failure-prediction-for-autonomous-driving-using-lat/)). That is the "onsets warned" / lead-time view here.
- Safety monitors are judged on a safety vs mission-availability trade-off ([Guerin et al.](https://arxiv.org/pdf/2208.14660)).
- A monitor can act as a selective-prediction gate: how many accepted frames still fail ([KGFP](https://arxiv.org/abs/2603.25499)).
- Survey of the field: [Rahman et al.](https://arxiv.org/pdf/2101.01364).

## Demo script (about 5 minutes)

1. **How it works (30 s).** Walk through the pipeline: the detector is frozen, and we only watch its outputs. Point at the braking-zone formula: "we only count failures that matter for braking". Show the contact sheet: five effects, calibrated so that the same level costs the same recall.
2. **Live → Night rain + hidden pedestrian (60 s).** Click the scenario and let the captions narrate.
   - Night and rain arrive together; that combination was never seen in training.
   - Watch the risk gauge and the fallback go to CAUTION, and the cruise speed drop.
   - When a failure starts, the scorecard records whether it was warned, and the timeline draws a green lead bracket or a red triangle.
   - In our test run both onsets were warned, 2.0 s and 0.8 s ahead.
3. **Live → Low sun + stalled car (45 s).** The glare washes out contrast, and a stalled car waits past a bend. Point at **What the monitor sees**: confidences and entropy move before the miss.
4. **Live → Fog bank + pedestrian (45 s).** Be honest here. Fog removes detections entirely, so the detector-only monitor can stay calm on an empty foggy road, and a step-out in fog can go unwarned. This is the motivation for the next signals (MC dropout, feature-space distance).
5. **Replay (40 s).** Open dataset → test_held_out → seed 702 · fog+glare. The bands show what the fallback would have done. Green brackets are failures warned in advance; the summary line gives warned / total and the lead.
6. **Results (60 s).**
   - The **pilot → full dataset** table shows what 8× more data bought.
   - Then the **operating-point explorer**: slide the threshold, and point at the safety–availability curve ("more warnings cost more slow driving") and the risk–coverage curve ("trusting perception only while the monitor is calm halves the failure rate").
   - Close with next steps: richer uncertainty signals, a calibrated fallback, and closed-loop evaluation without the oracle brake.

Tips:
- If the Live view freezes, press **Stop simulator** then **Start simulator** (about 20 s).
- MetaDrive traffic occasionally causes a collision; the episode stops, and you click the scenario again.
- **New episode** applies the seed and cruise speed.
- "Random scripted hazards" plans hazards the way the data collection does.

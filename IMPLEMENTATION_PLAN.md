# Introspective Perception — Implementation Plan for This Laptop

Source: *Introspective Perception for Autonomous Vehicles — Project Proposal* (Oct 7, 2026).

## 1. The constraint that shapes everything

| Laptop | Proposal assumes |
|---|---|
| Apple M1, 8 CPU cores, **8 GB unified RAM**, Metal (MPS) GPU | One NVIDIA GPU with 8 GB+ VRAM |
| macOS 27, PyTorch 2.13 with MPS working | CARLA + ScenarioRunner |
| **~26 GB free disk** | ~100k frames, CARLA install (~20 GB) |

**CARLA cannot run on this machine.** It only ships for Linux/Windows with NVIDIA/Vulkan GPUs, there is no Apple Silicon build, and even if there were, 8 GB RAM and 26 GB of free disk aren't enough for it.

So the plan keeps the research design from the proposal (frozen YOLOv8 → signals → temporal monitor → fallback → closed-loop evaluation) and swaps the simulator behind a thin interface:

- **Track A, laptop-native (what you show on this laptop):** **MetaDrive** (a lightweight Panda3D driving simulator with pip wheels for macOS arm64) gives an RGB camera, a depth camera, exact object poses and traffic. Adverse conditions are added as **parametric, depth-aware image corruptions** (fog, night, rain, glare, blur) applied to each rendered frame before YOLO sees it. Everything runs live on the M1.
- **Track B, faithful CARLA path (optional, for the paper):** the same code runs against a `CarlaBackend` on a rented Linux GPU or a lab machine. All CARLA-specific code lives behind one `SimBackend` interface, so it's a port rather than a rewrite.

Track A alone answers RQ1–RQ4 and makes a live demo. Track B is there if the paper needs "real CARLA weather" numbers.

> **Week-1 spike, the go/no-go check:** confirm that (1) MetaDrive installs and renders RGB and depth on this Mac under Python 3.11, and (2) YOLOv8n detects MetaDrive cars and pedestrians reasonably well in clear conditions (≥0.5 recall in the braking zone). If (2) fails, the fallback is to fine-tune YOLOv8n briefly on clear-weather MetaDrive frames with GT boxes and then freeze it. That still counts as "a frozen pretrained detector" for the monitor.

> **Weeks 4–5 (2026-10-25): Gate 1 passed on the pilot** (frame failure rate 6.1% train, 16.4% held-out). Hazards, the collection pipeline and stats are in place. Before the full run, add occluded step-outs: clear-weather failures are only 0.3%. Details: `docs/WEEKS_4_5.md`.

> **Weeks 2–3 (2026-10-25): done.** SimBackend, instance-mask labels and calibrated corruptions are in place. Gate 1 risk: braking-zone failures are rare with the current driving setup, so scripted hazards are needed. Details: `docs/WEEKS_2_3.md`.

> **Spike result (2026-10-25): GO.** Braking-zone recall in clear conditions is 0.85 for vehicles and 0.88 for pedestrians with stock YOLOv8n (no fine-tune). Fog and night reduce mid-range recall a lot. Needed macOS fixes: the `introspect.sim.macos_compat` shim and a CPU depth camera. The sim runs at ~4 Hz. Details are in `spike/RESULTS.md`.

## 2. Architecture

```
            ┌────────────── runtime path (every frame) ─────────────────────┐
 SimBackend ─► RGB ─► Corruptor(cond_t) ─► YOLOv8n (frozen, MPS) ─► detections ─► Planner ─► control
   │  (MetaDrive│CARLA)                        │ forward hooks                             ▲
   │                                           ▼                                           │
   │                       SignalExtractor (conf stats, MC-dropout on head,                │
   │                       head-ensemble disagreement, Mahalanobis, image stats)           │
   │                                           ▼                                           │
   │                       TemporalMonitor (GRU over last N=8) ─► p_fail ─► FallbackPolicy ┘
   │                                                                        (Normal/Caution/Critical + hysteresis)
   └─► GT objects + depth + ego speed ─► FailureLabeler (offline only) ─► labels for training
```

## 3. Repository layout

```
PE3/
  pyproject.toml              # uv-managed, Python 3.11
  configs/                    # YAML: conditions, splits, thresholds, scenarios
  introspect/
    sim/backend.py            # SimBackend ABC: reset(seed,cfg), step(ctrl) -> Frame(rgb, depth, gt_objects, ego_state)
    sim/metadrive_backend.py
    sim/carla_backend.py      # Track B stub
    corrupt/                  # fog.py (depth-aware), night.py, rain.py, glare.py, blur.py, schedule.py
    perception/detector.py    # YOLOv8 wrapper + hooks, cached neck features
    perception/signals.py     # signal vector per frame
    labels/braking_zone.py    # d_brake = v*t_r + v^2/(2a), lane corridor, IoU matching
    monitor/models.py         # MLP, GRU, TCN; focal loss; temperature scaling
    control/planner.py        # perception-driven ACC/emergency braking
    control/fallback.py       # 3-level policy + hysteresis
    eval/offline.py           # AUROC, AUPRC, FPR@95TPR, lead time, ECE, latency
    eval/closed_loop.py       # collisions/km, near-misses (TTC<1.5s), route completion, time
  scripts/                    # collect.py, extract.py, train.py, evaluate.py, run_closed_loop.py
  demo/app.py                 # live / replay dashboard
  data/                       # HDF5 shards (git-ignored)
```

## 4. Component design (laptop-specific choices)

### 4.1 Data generation (Objective 1)
- MetaDrive in synchronous stepping, ego on its built-in IDM autopilot for collection. Camera 640×360 RGB plus a depth camera at the same pose.
- **Conditions are corruption parameters, not presets:** fog (β, from depth: `I' = I·e^{-βd} + A(1−e^{-βd})`), night (exposure, gamma, sensor noise, a headlight cone mask), rain (streak density, blur, droplets), glare (sun position on screen, bloom radius), motion blur. Parameters can **ramp within an episode** (fog rolling in, entering a tunnel, sunset), which gives the temporal monitor real precursors to forecast from.
- "Towns" become MetaDrive procedural maps with fixed seeds. Split by map seed ranges: train/val seeds versus held-out test seeds.
- **Budget:** 40–60k frames instead of 100k (adverse-weighted, about 60% adverse). Store signals plus labels in HDF5 (a few hundred MB) and keep **only 1 in 10 raw frames** as JPEG for debugging and the demo, so total disk use stays under ~5 GB. Run collection overnight in batches with `caffeinate`.

### 4.2 Failure labelling (Objective 2)
- Project GT 3D boxes (vehicles, pedestrians, cyclists) into the image with the camera intrinsics, keeping those that are visible and unoccluded (checked against the depth buffer).
- Relevant zone: ego lane corridor (lateral offset < lane_width/2 + margin) and longitudinal distance < `d_brake = v·t_r + v²/(2a)` (t_r = 1.0 s, a = 4 m/s²) plus a floor of ~10 m.
- Failure at frame t: a relevant GT object with no detection at IoU ≥ 0.5 (a miss), or a detection in the zone that matches no GT (a phantom). Forecast label `y_t = 1` if any failure occurs in frames `[t, t+k]`, with k = 5 (~0.5 s at 10 Hz).
- Unit-test this with hand-built frames. It is the part most likely to hide bugs.

### 4.3 Signal extraction (Objective 3)
YOLOv8n (or s) on **MPS**. Run the backbone and neck once, cache the P3/P4/P5 features, then run only the `Detect` head several times:
- **Confidence stats:** max, mean, entropy and count of detections inside the zone versus the whole image.
- **MC dropout (head only):** insert `Dropout2d(p=0.1)` on the P3–P5 inputs to the head and run T = 8 passes; record the variance of box count, mean confidence and box coordinates.
- **Head ensemble:** K = 3 copies of the Detect head, each fine-tuned for a few epochs on a different bootstrap of clear-weather frames. The signal is the disagreement between them (mean pairwise IoU mismatch, confidence variance).
- **Mahalanobis:** global-avg-pool P5 → mean and covariance (Ledoit-Wolf shrinkage) from clear-weather training frames, giving a distance per frame.
- **Image stats:** brightness, contrast, Laplacian-variance blur, saturated-pixel fraction.
- Measure the head-only overhead. The target is under 10 ms on M1 MPS. If it misses, drop to T = 4 or distil the signals into a single head.

### 4.4 Monitors (Objective 4)
- Normalised signal vector (~30–40 dims).
- **Single-frame:** MLP 64-32. **Temporal:** 1-layer GRU (hidden 64) or a 3-layer dilated 1D TCN over N = 8 frames. Both are tiny and train in minutes on CPU or MPS.
- Focal loss (γ = 2) with temperature scaling on the validation split.
- **Baselines:** raw max confidence, max-softmax, MC variance alone, Mahalanobis alone, the single-frame MLP, plus logistic regression on all signals as a sanity check.

### 4.5 Fallback and closed loop (Objective 6)
- **Key design point:** in the closed loop the ego must drive **from YOLO's detections, not from GT**. Otherwise perception failures can't cause collisions. The planner works like ACC: estimate the distance to the nearest in-lane detection (depth at the box bottom-centre, or the ground-plane geometry), then follow a target headway and emergency-brake below the TTC threshold.
- Fallback: Normal (p < τ1); Caution (τ1–τ2: 0.6× target speed, 2× headway); Critical (> τ2: controlled stop). Hysteresis: enter after 2 consecutive frames, exit after 10. Tune τ on validation for a target false-alarm rate.
- **Scenarios** (fixed seeds, with GT used only for scoring): pedestrian crossing in fog, a stalled car after a bend at night, sudden glare with a slowing lead car, and rain at night with a cut-in. Run each one under three configurations: no monitor, threshold baseline, proposed monitor.
- **Metrics:** collisions/km, near-misses (TTC < 1.5 s), route completion, mean route time, fallback activation rate.
- If MetaDrive's built-in pedestrians and obstacles are limited, spawn static objects or scripted agents directly. This still needs checking in the spike.

### 4.6 Generalisation (RQ3)
Train on {clear, rain, night}. Test on held-out {dense fog, low-sun glare, rain+night}, on held-out map seeds. Also report a "weather-only" classifier (it predicts p_fail from the condition parameters alone) to show that the monitor learns failure rather than weather. That addresses the proposal's "it just flags fog" risk.

## 5. Showcase deliverable: the demo app
`demo/app.py` (OpenCV window or Streamlit) with:
1. **Live mode:** the MetaDrive drive with a corruption slider panel (fog/night/rain/glare intensity), YOLO boxes plus a GT overlay (missed objects outlined in red), a **reliability gauge** (1 − p_fail), sparklines of each signal, the current fallback level and speed. Toggle "monitor on/off" to show the difference live.
2. **Replay mode:** recorded scenario pairs side by side (monitor off: collision; monitor on: slows and stops), for a reliable presentation that doesn't depend on live timing.
3. **Results page:** ROC/PR curves, lead-time histogram, reliability diagram, the RQ1 signal-ablation table, the RQ3 held-out table, the RQ4 closed-loop table.

Expected live performance on M1: YOLOv8n at 640 on MPS is about 20–35 ms per frame, plus MetaDrive rendering. That's roughly 8–15 FPS, which is fine for a demo. Run at a sim rate of 10 Hz.

## 6. Timeline (16 weeks, keeping the proposal's gates)

| Weeks | Phase | Output | Gate |
|---|---|---|---|
| 1 | Env and spike | uv env (Py 3.11, torch MPS, ultralytics, metadrive); YOLO on MetaDrive frames | **Go/no-go on MetaDrive + YOLO** |
| 2–3 | Sim + corruptions | `SimBackend`, depth-aware corruptors, condition schedules, GT projection | Visual check of all 5 conditions |
| 4–5 | Labelling + collection | Braking-zone labeller with tests; 40–60k frames in HDF5 | **Gate 1: labelled dataset, failure rate 5–25%** |
| 6–7 | Signals | Hooks, head-only MC dropout, head ensemble, Mahalanobis, latency benchmark | <10 ms overhead |
| 8–10 | Monitors + offline eval | MLP/GRU/TCN, baselines, RQ1–RQ3 tables and plots | **Gate 2: temporal monitor beats the best single signal on AUPRC** |
| 11–13 | Closed loop | Perception-driven planner, fallback, 4 scenarios × 3 configs × ≥20 seeds | **Gate 3: RQ4 table** |
| 14 | Demo app | Live, replay and results modes | — |
| 15–16 | Write-up (+ optional Track B) | Paper draft; optionally a CARLA port on a rented GPU for a subset of the experiments | — |

Fallback from the proposal still applies: if Gate 1 slips past week 5, cut to fewer maps and conditions so the closed-loop phase keeps its 3 weeks.

## 7. Laptop-specific risks

| Risk | Mitigation |
|---|---|
| MetaDrive doesn't build or render on macOS 27 / Python 3.11 | Spike in week 1; fall back to Py 3.10, or run MetaDrive headless with offscreen rendering; last resort is Track B only |
| 8 GB RAM pressure (sim + YOLO + training) | Never run collection and training at the same time; stream HDF5 in chunks; 640×360 frames; YOLOv8n |
| Disk (26 GB free) | Store signals, not frames; JPEG subsample; clear `~/Library/Caches` and old conda envs first |
| Corruptions are "synthetic weather" (reviewer critique) | Depth-aware physical fog model; cite the ImageNet-C / Foggy Cityscapes methodology; optional real-data check on BDD100K night/fog clips (offline only, already in the proposal) |
| YOLO is weak on MetaDrive renders | Short fine-tune on clear frames, then freeze (see spike) |
| MPS op gaps in ultralytics | Set `PYTORCH_ENABLE_MPS_FALLBACK=1`; the monitor itself is tiny and runs on CPU if needed |

## 8. First concrete steps
1. `uv init` with Python 3.11; `uv add torch ultralytics metadrive-simulator opencv-python h5py pandas scikit-learn tensorboard streamlit`.
2. Spike script: start MetaDrive with RGB and depth sensors, run 200 steps, save frames, run YOLOv8n, overlay the projected GT boxes, and compute braking-zone recall.
3. Decide go/no-go on Track A, then build `SimBackend` and the corruptors.

# Verification against the project proposal (2026-10-26)

What the proposal (Oct 7, 2026) promised, against what the code, data and results show today. The project is at the
end of **week 5 of 16**: per the plan, the uncertainty signals (weeks 6–7), monitor ablations (8–10) and closed loop (11–13)
come later, so "not yet" below is often on schedule, not a failure.

Re-run the measurable checks with `uv run python scripts/verify_proposal.py` (writes `data/dataset/verification.json`).
Measured on `data/dataset` (full collection) and the monitor trained on it.

Legend: ✅ done · 🟡 done with a deviation / partly · ⏳ not yet (scheduled later) · ⚠️ not yet and at risk

## Objectives

| # | Proposal | Status | Evidence |
|---|---|---|---|
| 1 | CARLA data pipeline: camera, detector outputs, GT across weather, lighting, towns | 🟡 | MetaDrive instead of CARLA (CARLA can't run on the M1; see `IMPLEMENTATION_PLAN.md`). Weather and lighting are calibrated, depth-aware image effects, not simulator weather. 195 episodes, **51,738 frames** (proposal ~100k; re-planned 40–60k). 0 unreadable files. Map seeds stand in for towns: train 0–119, val 600–624, tests 700–729, **no map overlap** between train/val and test. Adverse share 69% (train). 35 of 120 train episodes end early in a traffic wreck. |
| 2 | Auto-label missed / phantom objects in the braking zone | ✅ | IoU ≥ 0.5, `d = v·1.5 + v²/8` (≥ 10 m) along the route corridor, phantoms, forecast label over t…t+5. Re-labelling 800 stored frames reproduces **100%** of stored failure flags and missed counts (consistency, not a check against human labels). Phantoms are rare (0.1–0.4% of frames). |
| 3 | Uncertainty and feature signals from frozen YOLOv8 at low cost | ⏳ | Detector is frozen (no code trains or re-saves `models/yolov8n.pt`). Signals today: output-confidence statistics, image statistics, speed. **No forward hooks, MC dropout, head ensemble or Mahalanobis distance yet** (weeks 6–7). |
| 4 | Single-frame vs temporal monitor: accuracy and lead time | 🟡 | GRU over N = 8 ✅. Single-frame is logistic regression, not an MLP. Class-weighted BCE instead of focal loss. **No temperature scaling**: expected calibration error (ECE) is 0.16. |
| 5 | Generalisation to held-out conditions | ✅ | Train on rain/night/blur (+15% clear), test on fog, glare and rain+night on unseen maps (see RQ3). |
| 6 | Fallback controller + closed-loop collisions, near-misses, route time | ⚠️ | Three levels with hysteresis exist and lower the cruise speed live. Not met: the ego still drives with a **ground-truth safety brake**, Caution doesn't double the following gap, Critical doesn't stop or hand over, and **no closed-loop measurement exists** (no collision rate, time-to-collision near-misses, route time, monitor on/off comparison). Thresholds come from training-set false-alarm rates, not a validation split. |
| 7 | Monitor latency < 10 ms / frame | ✅ (for today's monitor) | **4.4 ms/frame on the M1 CPU** (signals 3.4 ms + GRU 1.0 ms). YOLOv8n itself takes 45 ms on MPS (not part of the budget). MC dropout and ensembles will add cost, so measure again in weeks 6–7. |

## Research questions

| RQ | Status | Answer so far (held-out weather, GRU on detector signals unless stated) |
|---|---|---|
| RQ1 Which signals predict failure | ⏳ | Only feature-set level so far: detector-only vs all 13 signals, plus logistic coefficients. The four named signals (confidence, MC dropout, ensemble, Mahalanobis) can't be compared yet. |
| RQ2 Temporal beats single-frame? | 🟡 mostly yes | Held-out AUROC: GRU 0.725 vs logistic 0.695 (detector signals); 0.729 vs 0.551 (all signals). Mean lead 2.85 vs 2.24 frames held-out, 4.44 vs 3.15 in-distribution. One exception: in-distribution, detector signals, logistic 0.788 vs GRU 0.779. |
| RQ3 Generalises to unseen conditions? | ✅ preliminary yes | AUROC 0.725 / AUPRC 0.449 vs 0.668 / 0.316 for the 1 − max-confidence baseline. Image statistics hurt transfer: logistic on all signals falls from 0.829 in-distribution to 0.551 held-out. The proposal's "monitor learns weather" risk is real, and holding conditions out exposes it as intended. |
| RQ4 Closed-loop collision reduction and cost | ⚠️ not started | See objective 6. |

## Baselines and metrics

| Proposal item | Status | Value |
|---|---|---|
| Raw confidence baseline | ✅ | 1 − max confidence: held-out AUROC 0.668 |
| Max-softmax baseline | ⏳ | Not separate; YOLO gives per-class sigmoid scores, which the raw-confidence baseline already uses |
| MC dropout alone, Mahalanobis alone | ⏳ | Signals not implemented |
| Single-frame ablation | ✅ | Logistic regression (proposal: MLP) |
| AUROC, AUPRC | ✅ | See above |
| FPR at 95% TPR | ✅ measured now | **0.75** held-out (0.70 in-distribution). Catching 95% of failures costs many false alarms. |
| Mean lead time | ✅ | 2.85 frames ≈ 0.29 s at the 20%-FPR threshold. Live Caution threshold: 38% of onsets warned, 0.8 s mean lead. |
| Expected calibration error | ✅ measured now | **0.16**: the score is not a probability (no temperature scaling) |
| Latency | ✅ measured now | 4.4 ms/frame |
| Gate 1 (5–25% failure frames) | 🟡 | Overall 10.7%. Train 11.2%, in-distribution test 11.8%, held-out test 12.3%, **val 4.9%** (just below the band) |

## Expected outcomes

| Proposal | Status |
|---|---|
| "Flags most safety-relevant failures several frames early" | ⚠️ **Not met yet**: about 36% of failure onsets warned, about 3 frames ahead on held-out weather |
| "Measurable drop in simulated collisions with small route-time cost" | ⚠️ Not measured (RQ4) |
| Labelled perception-failure dataset, releasable | 🟡 HDF5 with frames, GT, detections, labels and condition levels. No datasheet or release yet. |
| Temporal monitor, detector-agnostic, low cost | ✅ GRU on detector outputs; 4.4 ms |
| Comparison of uncertainty signals (RQ1) | ⏳ |
| Closed-loop safety evaluation (RQ4) | ⚠️ |
| Open-source code incl. scenarios | 🟡 Code and tests (62 passing). `app/scenarios.py` holds demo scenarios, not ScenarioRunner-style seeded evaluation runs. No experiment tracking (W&B/TensorBoard); results are JSON reports. |

## What to do next, by impact on the proposal's claims

1. **Closed loop (RQ4, the stated main contribution):**
   - a perception-driven planner (ACC on YOLO detections) with the oracle brake off;
   - Caution doubles the following gap, and Critical makes a controlled stop;
   - no monitor / confidence threshold / monitor, run on the same seeded scenarios;
   - report collisions per km, TTC < 1.5 s near-misses, route completion and route time.
2. **Uncertainty signals (RQ1):**
   - forward hooks, head-only MC dropout, a 3-head ensemble, and Mahalanobis distance on pooled P5;
   - measure latency again against the 10 ms budget.
3. **Monitor training per the proposal:**
   - focal loss and temperature scaling (ECE is 0.16 now);
   - an MLP single-frame model;
   - set τ1 / τ2 on the **val** split (collected but unused by training today).
4. **Data:**
   - a few more val episodes to lift it into the Gate 1 band;
   - note the 29% traffic-wreck early terminations in train.

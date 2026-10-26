# Weeks 2–3: simulator backend, corruptions, visibility labels (2026-10-25)

**Status: built and calibrated.** 36 unit tests pass. The visual check of all five conditions is done
(`data/calib/contact_sheet.jpg`, `data/previews/*.mp4`).
**Open item for Gate 1:** braking-zone failures are too rare with the current driving setup (see the last section).

## What exists now

| Module | What it does |
|---|---|
| `sim/backend.py` | `SimBackend` ABC plus `Frame` / `GTObject` / `EgoState` / `Intrinsics`. Everything downstream only sees these, so a CARLA port is one new class |
| `sim/metadrive_backend.py` | MetaDrive backend: RGB, metric depth and instance masks per step; safe autopilot; crossing and roadside pedestrians; reports collisions by type |
| `sim/macos_compat.py`, `sim/sensors.py` | Apple Silicon render fixes and a CPU depth camera (from the spike) |
| `labels/geometry.py` | Projection, IoU, instance-colour decoding, modal boxes |
| `labels/failure.py` | Braking zone, detectability, matching, phantom localisation through depth, `label_frame`, `forecast_labels` |
| `perception/detector.py` | Frozen YOLOv8n wrapper (MPS). Signal hooks get added here in weeks 6–7 |
| `corrupt/effects.py` | fog, rain, night, glare, blur: physically motivated, depth-aware where relevant |
| `corrupt/corruptor.py` | Applies effects by calibrated **level**, in physical order |
| `corrupt/schedule.py` | Time-varying levels (constant, ramp-in, pulse) and a per-split random sampler |
| `configs/splits.json` | Map-seed splits plus the held-out conditions for RQ3 (fog, glare, rain+night) |
| `configs/corruption_calibration.json` | Level → severity tables, sweep curves and validation results |
| `scripts/calibrate_corruptions.py` | Re-runs calibration (≈18 min; frames cached in `data/calib/`) |
| `scripts/preview_episode.py` | Annotated video of one episode under any schedule |

## Labels: instance-mask visibility
- The **modal box** is the tight box around an object's decoded instance pixels. These are exact, unlike the
  spike's depth heuristic, which mislabelled cars in queues.
- An object is **detectable** only if all of these hold: modal/amodal area ≥ 0.3, pixel fill of its modal box ≥ 0.3 (rules out
  cars seen through roof racks), ≥ 60 visible px, and ≥ 12 px tall.
- **Failure** means a detectable object in the braking zone is missed, or a phantom is found there. A phantom's location
  comes from depth under its box. A detection lying on a real but poorly visible object doesn't count as a phantom.
- Result: the clear-weather frame failure rate fell from 71% (spike-style labels, wrecked scenes) to **0.2–0.5%**.

## Calibration (8 maps calibrate, 4 unseen maps validate)
Level ℓ is defined so that relative recall (detectable objects < 50 m, vs clear on the same frames) = 1 − 0.7ℓ.

| Effect | Severity at ℓ = 0.2 / 0.6 / 1.0 | Validation relative recall at ℓ = 0.25 / 0.5 / 0.75 / 1.0 (target 0.82 / 0.65 / 0.48 / 0.30) |
|---|---|---|
| fog | 0.50 / 0.71 / 0.90 | 0.82 / 0.60 / 0.37 / 0.20 |
| rain | 0.25 / 0.56 / 0.83 | 0.81 / 0.60 / 0.37 / 0.22 |
| night | 0.40 / 0.54 / 0.75 | 0.79 / 0.56 / 0.25 / 0.10 |
| glare | 0.52 / 0.80 / 1.00 | 0.81 / 0.60 / 0.46 / 0.34 (tops out at ℓ ≈ 0.9) |
| blur | 0.25 / 0.48 / 0.94 | 0.66 / 0.48 / 0.33 / 0.20 |

- Up to ℓ = 0.5 the levels transfer to unseen maps within about 0.05. At high levels the validation maps come out about 0.1 harsher,
  because recall depends on how far objects are, and that varies by map. Pooling more calibration maps would tighten this.
- Glare only causes failures with the sun near the horizon behind the traffic. Above the horizon, YOLO is barely affected,
  so the sampler now places the sun low.

## Fixes made on the way
- **3.8× faster sim:** on macOS MetaDrive rendered every physics substep and slept to real time. That's now off
  (307 → 81 ms per step), and body bounds are cached.
- **Safe autopilot:** MetaDrive's IDM ignores pedestrians and sometimes rear-ends traffic. The collection driver adds a
  ground-truth corridor brake; it's an oracle and is not used in closed-loop evaluation. Episodes end on vehicle/object
  collisions, or pedestrian collisions above 2 m/s.
- **Pedestrians:** 60% cross the road at 0.8–1.8 m/s and wait if the ego is about to reach them; the rest stand at the roadside.

## Open item: failures in the braking zone are rare
With the current driving setup, even level 1 only gives 3–17% failing frames (Gate 1 wants 5–25% over the
whole dataset, which is mostly milder conditions). There are two reasons:
1. Only 34% of frames have any detectable object in the braking zone. The safe autopilot keeps its distance, and the
   ego's median speed is 6 m/s, so the zone is usually the 10–20 m floor.
2. The calibrated effects mostly cost recall beyond 25 m (see `data/previews/preview_s909_fog1.0_t200.jpg`:
   cars missed at 28 m, zone 19.6 m).

Options for weeks 4–5, best first:
1. **Scripted hazard injections during collection:** a pedestrian stepping out 20–40 m ahead, a stalled car after a bend.
   This is what the closed-loop scenarios need anyway.
2. Have the autopilot keep closer to its cruise speed (brake later), and use a longer reaction time `t_react` (e.g. 1.5 s)
   so the zone reaches about 35–45 m at 50 km/h.
3. Report forecasting at two zone definitions (braking zone, and ego lane < 40 m) so RQ1–RQ2 don't hinge on one threshold.

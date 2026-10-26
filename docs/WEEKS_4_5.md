# Weeks 4–5: hazards, autopilot, collection pipeline, Gate 1 (2026-10-25)

**Gate 1: PASSED on the pilot.** The frame failure rate is in the 5–25% band on every split: train 6.1%,
held-out test 16.4%, overall 9.7%, over 6,244 frames.
**Caveat:** clear-weather failures are almost absent (0.3%), so a monitor could get away with flagging weather.
Fix that before the full collection (see the last section).

## What was added

| Piece | Where |
|---|---|
| Hazards: pedestrian step-out (walks into the ego lane 2.5–4.5 s ahead of the car and does not wait); stalled car placed 5–25 m past the first bend ≥ 60 m ahead (or on a straight if there is none) | `sim/hazards.py`, `MetaDriveBackend._inject*` |
| Hazard timeline per episode (stalled car p = 0.5; ~4 step-outs per minute) | `hazards.plan_hazards` |
| Hazard objects tagged in GT (`GTObject.hazard`); per-step `frame.info["hazards"]` | backend |
| Stalled car towed away after the ego waits 3 s behind it (MetaDrive's IDM will not drive around it) | `_tow_stalled_cars` |
| Less conservative autopilot: IDM time gap 1.5 → 1.0 s, standstill gap 10 → 5 m; oracle brake later (0.3 s + v²/14 + 3 m); oracle predicts pedestrian motion 1.5 s ahead | `EgoIDMPolicy` |
| Ambient pedestrians mostly stand at the roadside (cross prob 0.6 → 0.2); walkers never freeze inside the ego corridor (that deadlocked the car) | `_spawn_pedestrians`, `_walk` |
| Cruise speed sampled per episode, 35–60 km/h | `reset(ego_speed_kmh=…)` |
| Braking-zone reaction time 1.0 → **1.5 s** (design perception-reaction time; the proposal leaves the value open) | `LabelConfig.t_react` |
| Episode files (HDF5): the exact JPEG the detector saw, ¼-res depth, frame table, all GT objects, all detections at conf ≥ 0.1, default labels, metadata | `data/episode_io.py` |
| Resumable, deterministic collection per (split, map seed) | `scripts/collect.py` |
| Dataset statistics and the Gate 1 check | `scripts/dataset_stats.py` → `data/<root>/stats.json` |
| Train-like splits: fewer clear episodes (p_clear 0.25 → 0.15), earlier ramps, longer pulses, levels 0.3–1.0 | `corrupt/schedule.py`, `configs/splits.json` |

43 unit tests pass (bend detection, hazard rates, phantom indexing, episode write/read/relabel round-trip).

## Pilot results (`data/pilot`, 255 MB)

| | train (15 ep) | test_held_out (8 ep) |
|---|---|---|
| frames | 4,072 | 2,172 |
| frame failure rate | **6.1%** | **16.4%** |
| forecast positives (k = 5) | 12.1% | 30.3% |
| frames with miss / phantom | 5.9% / 0.15% | 16.0% / 0.55% |
| braking zone occupied | 40% | 49% |
| ego speed p10/50/90 (m/s) | 0.2 / 6.4 / 11.8 | 0.2 / 6.8 / 14.0 |
| failures involving a hazard object | 11% | 29% |
| episodes ending in a wreck | 2 / 15 | 2 / 8 |
| clear-weather failure rate | **0.3%** (n = 1,642) | 5.2% (n = 420) |

Failure rate by condition (train): rain high 14.6%, blur+night high 25.2%, blur+rain high 10.6%,
night 4.6–6.5%, blur high 1.6%. Held-out: glare high 27.7%, fog+glare high 36.7%, fog high 12.3%.

Spot checks of stored failure frames (`spike/show_failures.py`) show genuine misses: a pedestrian at
12 m lost in low-sun glare, a car at 13 m vanishing in fog plus glare, a pedestrian at 24 m in moderate fog.

Throughput is **~10.5 frames/s**, so a 50k-frame dataset takes about 80 minutes and 2 GB.

## Issues and next steps
1. **Clear-weather failures are too rare (0.3%)** — the "monitor learns weather" risk from the proposal.
   YOLO reliably sees pedestrians in plain view. Clear-weather failures need occlusion, so add an
   *occluded step-out*: a pedestrian emerging from behind a parked/stalled car in the adjacent lane. Do this
   before the full collection; otherwise the dataset has to be re-collected.
2. **Blur rarely causes zone failures** (1.6% even at high levels). Its recall loss is mostly beyond 25 m.
   That's acceptable as a "hard negative" condition: an effect that lowers confidence without causing many failures.
3. **Stalled car not placed** in 4 of 10 plans (route end or no clear spot). Placing it on the next road segment would fix this.
4. **Wrecks end 17% of episodes**, mostly low-speed contacts with traffic cars. Frames are lost, but labels stay clean.
5. `test_held_out` in the pilot used the pre-rebalance schedule parameters. The full collection regenerates it.

Full collection plan (~50k frames, ~80 min): train 120 episodes, val 25, test_in_distribution 20,
test_held_out 30, at 300 steps each.

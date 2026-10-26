# Week-1 spike: MetaDrive + YOLOv8n on Apple M1 — results (2026-10-25)

**Verdict: GO for Track A.** MetaDrive renders RGB, depth and instance masks on this Mac. A frozen,
off-the-shelf YOLOv8n reaches 0.85 (vehicles) and 0.88 (pedestrians) recall in the braking zone in
clear conditions, well above the 0.5 bar, so no fine-tuning is needed. Synthetic fog and night lower
recall a lot at mid-range, which is exactly the failure signal the monitor has to predict.

## Setup
- uv project, Python 3.11.17 (uv-managed), torch 2.14.1 (MPS), ultralytics 8.4.188, metadrive-simulator 0.4.3, panda3d 1.10.13
- 4 procedural maps (seeds 100–103, 5 blocks), traffic density 0.3, IDM ego, 4–12 spawned pedestrians per map
- 384 evaluated frames × 3 conditions; 640×360; YOLOv8n conf ≥ 0.25, IoU match ≥ 0.5
- GT: oriented body bounds projected through the camera intrinsics; occlusion filtered with the depth buffer
- Conditions: clear; depth-aware fog (β = 0.06, ≈ 50 m visibility); night (gain 0.35, γ 1.3, sensor noise)

## Recall (clear / fog / night)

| Subset | Vehicles | Pedestrians |
|---|---|---|
| Braking zone (v·1s + v²/8, ≥10 m; ego lane) | 0.85 / 0.90 / 0.79 (n=52) | 0.88 / 0.86 / 0.86 (n=189) |
| Ego lane < 40 m | 0.81 / 0.73 / 0.76 (n=341) | 0.91 / 0.84 / 0.88 (n=319) |
| 20–40 m, any lane | 0.83 / 0.58 / 0.77 | 0.84 / 0.67 / 0.82 |
| 40–60 m, any lane | 0.37 / 0.06 / 0.24 | 0.47 / 0.01 / 0.36 |

The braking zone is short because the IDM ego only drives at about 8 m/s (zone ≈ 17 m). At that range
fog hasn't taken effect yet, which is why fog recall there is no worse than clear. Collection needs
higher ego speeds (or longer reaction-time settings) so that failures happen *inside* the zone.

## Latency (M1, 8 GB)
- YOLOv8n on MPS: **25 ms median, 36 ms p95** per frame
- MetaDrive step (RGB + depth cameras, traffic, pedestrians): **~190–280 ms**, about 3.5–5 Hz. Fine for offline
  collection (50k frames ≈ 3–4 h overnight). For the live demo: fewer pedestrians, lower resolution, or replay mode.
- Instance camera: 7 ms per frame

## macOS fixes needed (all in `src/introspect/sim/`, no edits to site-packages)
1. `macos_compat.py`, imported before creating any `MetaDriveEnv`:
   - clamps MetaDrive's 8×/16× MSAA requests to 4× (no Apple pixel format, so window and buffer creation fail)
   - requests a GL 3.2 core profile (the GLSL 330 terrain shaders don't compile on the legacy 2.1 context, which gives white ground)
   - upgrades simplepbr and skybox GLSL 120 shaders and `texture2D` calls so the core profile accepts them
2. `sensors.CpuDepthCamera`: MetaDrive's DepthCamera uses a compute shader (macOS GL tops out at 4.1).
   This version reads the depth buffer and linearises it to metres in NumPy.
3. MetaDrive opens a real window on macOS, so scripts need window-server access (they can't run inside a
   sandboxed or SSH-only shell).

## Known issues and next steps
- **Label noise in dense traffic.** The depth-only occlusion test lets partly hidden cars in queues through,
  so overlapping GT boxes cause false "miss + phantom" pairs (about 120 near-road phantoms in *every* condition,
  so it's independent of weather). Fix: compute per-object visible-pixel fraction from `InstanceCamera`
  (verified working), and require ≥ 30% visible.
- The GT body box includes roof racks and similar parts, so it's a little looser than YOLO's boxes. IoU 0.5 still matches.
- The night effect is a placeholder. Calibrate the severities so each condition gives a 5–25% frame failure rate (Gate 1).
- Pedestrians spawned mid-episode must be cleared before `env.reset()`.

## Files
- `spike/spike_yolo.py`: the spike (run with `uv run python spike/spike_yolo.py --seeds 4 --steps 300`)
- `spike/out/spike_summary.json`, `spike/out/spike_records.jsonl`: metrics and per-object records
- `spike/out/frames/`: overlays (green = detected GT, red = missed GT, blue = detection, orange = phantom)
- `spike/probe_*.py`: render, depth, bounds, pedestrian and instance-camera probes

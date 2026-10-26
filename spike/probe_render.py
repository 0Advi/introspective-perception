"""Spike step 1: can MetaDrive render RGB (and depth) offscreen on this Mac?"""
import sys
import time
from pathlib import Path

import cv2
import introspect.sim.macos_compat  # noqa: F401  (must precede MetaDriveEnv creation)
import numpy as np
from metadrive import MetaDriveEnv
from introspect.sim.sensors import CpuDepthCamera as DepthCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.policy.idm_policy import IDMPolicy

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
W, H = 640, 360
use_depth = "--no-depth" not in sys.argv

sensors = {"rgb_camera": (RGBCamera, W, H)}
if use_depth:
    sensors["depth_camera"] = (DepthCamera, W, H)

env = MetaDriveEnv(dict(
    num_scenarios=1, start_seed=7, traffic_density=0.2,
    agent_policy=IDMPolicy, image_observation=True, use_render=False,
    vehicle_config=dict(image_source="rgb_camera"),
    sensors=sensors, show_interface=False, show_logo=False, show_fps=False,
    log_level=50,
))
try:
    env.reset()
    t0 = time.time()
    for i in range(60):
        env.step([0, 0])
    dt = (time.time() - t0) / 60
    rgb = env.engine.get_sensor("rgb_camera").perceive(to_float=False)
    print("rgb", rgb.shape, rgb.dtype, "mean", rgb.mean(), f"step {dt*1000:.1f} ms")
    cv2.imwrite(str(OUT / "probe_rgb.png"), rgb[..., :3])
    if use_depth:
        depth = env.engine.get_sensor("depth_camera").perceive()[..., 0]
        print("depth m", depth.shape, "min/median/max", depth.min(), np.median(depth), depth.max())
        print("depth bottom-centre (road ahead) m:", depth[-10, 320], depth[220, 320])
        vis = np.clip(np.log1p(depth) / np.log1p(200), 0, 1)
        cv2.imwrite(str(OUT / "probe_depth.png"), (255 * (1 - vis)).astype(np.uint8))
finally:
    env.close()

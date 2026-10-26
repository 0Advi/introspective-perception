import introspect.sim.macos_compat  # noqa
import time, cv2, numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.instance_camera import InstanceCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.policy.idm_policy import IDMPolicy
env = MetaDriveEnv(dict(num_scenarios=1, start_seed=100, traffic_density=0.3, map=5, agent_policy=IDMPolicy,
    image_observation=True, vehicle_config=dict(image_source="rgb_camera"),
    sensors={"rgb_camera": (RGBCamera, 640, 360), "instance_camera": (InstanceCamera, 640, 360)},
    show_interface=False, show_logo=False, show_fps=False, log_level=50, use_render=False))
env.reset(seed=100)
for _ in range(180): env.step([0, 0])
t0 = time.perf_counter(); inst = env.engine.get_sensor("instance_camera").perceive(to_float=False); dt = time.perf_counter() - t0
cols = {tuple(c) for c in inst[..., :3].reshape(-1, 3)[::7]}
print("instance", inst.shape, "distinct colours", len(cols), f"perceive {dt*1000:.0f} ms")
cv2.imwrite("spike/out/probe_instance.png", inst[..., :3])
env.close()

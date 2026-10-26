import introspect.sim.macos_compat  # noqa
import cv2
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.policy.idm_policy import IDMPolicy
env = MetaDriveEnv(dict(num_scenarios=1, start_seed=100, traffic_density=0.0, map=5, agent_policy=IDMPolicy,
    image_observation=True, vehicle_config=dict(image_source="rgb_camera"), sensors={"rgb_camera": (RGBCamera, 640, 360)},
    show_interface=False, show_logo=False, show_fps=False, log_level=50, use_render=False))
env.reset(seed=100)
ego = env.agent; lane = ego.lane; s0, _ = lane.local_coordinates(ego.position)
print("ego speed", ego.speed, "lane len", lane.length, "s0", s0)
for i, (ds, lat) in enumerate([(15, 0), (20, 2.5), (25, -3)]):
    p = lane.position(s0 + ds, lat)
    ped = env.engine.spawn_object(Pedestrian, position=[p[0], p[1]], heading_theta=0.0)
    print("spawned", ped, ped.origin.getPos(), [c.getName() for c in ped.origin.getChildren()], ped.origin.getTightBounds(ped.origin))
env.step([0, 0])
print({type(o).__name__ for o in env.engine.get_objects().values()})
cv2.imwrite("spike/out/probe_ped.png", env.engine.get_sensor("rgb_camera").perceive(to_float=False)[..., :3])
env.close()

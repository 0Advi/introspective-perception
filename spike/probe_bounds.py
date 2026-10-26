import introspect.sim.macos_compat  # noqa
from metadrive import MetaDriveEnv
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.policy.idm_policy import IDMPolicy
from metadrive.component.sensors.rgb_camera import RGBCamera
env = MetaDriveEnv(dict(num_scenarios=1, start_seed=100, traffic_density=0.3, map=5, agent_policy=IDMPolicy,
                        show_interface=False, show_logo=False, show_fps=False, log_level=50, use_render=False,
                        image_observation=True, vehicle_config=dict(image_source="rgb_camera"),
                        sensors={"rgb_camera": (RGBCamera, 320, 180)}))
env.reset(seed=100)
for _ in range(5): env.step([0, 0])
seen = set()
for o in env.engine.get_objects().values():
    if not isinstance(o, BaseVehicle) or type(o).__name__ in seen: continue
    seen.add(type(o).__name__)
    b = o.origin.getTightBounds(o.origin)
    if not b: continue
    lo, hi = b
    print(type(o).__name__, "LWH", o.LENGTH, o.WIDTH, o.HEIGHT, "bounds", tuple(round(v,2) for v in lo), tuple(round(v,2) for v in hi), "z_world", round(o.origin.getZ(),2))
    for ch in o.origin.getChildren():
        b = ch.getTightBounds(o.origin)
        print("   ", ch.getName()[:40], ch.isHidden(), None if not b else (tuple(round(v,1) for v in b[0]), tuple(round(v,1) for v in b[1])))
env.close()

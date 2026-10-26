import introspect.sim.macos_compat  # noqa
import metadrive.engine.core.engine_core as ec
ec._suppress_warning = lambda: None  # keep GL errors visible
from panda3d.core import loadPrcFileData
loadPrcFileData("", "notify-level-glgsg warning\nnotify-level-gobj warning")
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
env = MetaDriveEnv(dict(num_scenarios=1, start_seed=7, image_observation=True, use_render=False,
    vehicle_config=dict(image_source="rgb_camera"), sensors={"rgb_camera": (RGBCamera, 640, 360)},
    show_interface=False, show_logo=False, show_fps=False, log_level=50))
env.reset(); env.step([0, 0]); env.close()

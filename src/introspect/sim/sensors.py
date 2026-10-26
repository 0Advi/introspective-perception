"""Sensors that work on macOS, where MetaDrive's compute-shader depth path is unavailable."""
import numpy as np
from metadrive.component.sensors.depth_camera import DepthCamera


class CpuDepthCamera(DepthCamera):
    """DepthCamera that linearises the raw depth buffer in NumPy instead of a compute shader.

    `perceive()` returns metric depth (metres along the optical axis), shape (H, W, 1), float32.
    """

    def _setup_effect(self):
        cam = self.get_cam().node()
        from metadrive.constants import CameraTagStateKey, Semantics
        from metadrive.engine.core.terrain import Terrain
        cam.setTagStateKey(CameraTagStateKey.Depth)
        cam.setTagState(
            Semantics.TERRAIN.label,
            Terrain.make_render_state(self.engine, "terrain.vert.glsl", "terrain_depth.frag.glsl")
        )

    def _dispatch_compute(self, task):
        return task.cont

    def get_rgb_array_cpu(self):
        self.engine.graphicsEngine.extractTextureData(self.depth_tex, self.engine.win.get_gsg())
        tex = self.depth_tex
        d = np.frombuffer(tex.getRamImage().getData(), dtype=np.float32)
        d = d.reshape((tex.getYSize(), tex.getXSize()))[::-1]
        # perspective depth in [0, 1] -> eye-space distance
        far = self.lens.getFar()
        metres = self.far_near_mul / (far - d * self.far_near_minus)
        return metres[..., None].astype(np.float32)

    def perceive(self, to_float=True, *args, **kwargs):
        return self.get_rgb_array_cpu()

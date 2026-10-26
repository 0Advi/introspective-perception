"""Make MetaDrive 0.4.x render on Apple Silicon macOS.

Two problems, both fixed here. Import this module before creating a MetaDriveEnv.

1. MetaDrive asks for 8x MSAA on the window and 16x MSAA on its float16
   tone-mapping buffers. Apple's OpenGL driver has no pixel format for those, so
   window/buffer creation silently fails. Every request is clamped to MAX_SAMPLES.
2. macOS hands out a legacy GL 2.1 context by default, where the GLSL 330 terrain
   shaders fail (white ground). We request a 3.2 core profile, which in turn
   rejects simplepbr's GLSL 120 shaders, so those are switched to their 330 variant.
"""
import sys
from pathlib import Path

import metadrive.engine.core.engine_core as _engine_core  # its import sets "multisamples 8"; we override after
import metadrive.component.sensors.rgb_camera as _rgb_camera
import metadrive.engine.core.sky_box as _sky_box
import metadrive.engine.core.terrain as _terrain
import metadrive.third_party.simplepbr as _simplepbr
from direct.filter.FilterManager import FilterManager
from panda3d.core import Filename, FrameBufferProperties, Shader, loadPrcFileData

MAX_SAMPLES = 4

_render_scene_into = FilterManager.renderSceneInto


def _clamped_render_scene_into(self, *args, fbprops=None, **kwargs):
    if fbprops is not None and fbprops.get_multisamples() > MAX_SAMPLES:
        fbprops = FrameBufferProperties(fbprops)
        fbprops.set_multisamples(MAX_SAMPLES)
    return _render_scene_into(self, *args, fbprops=fbprops, **kwargs)


_load_shader_str = _simplepbr._load_shader_str
_pbr_init = _simplepbr.init


def _load_shader_str_330(shaderpath, defines=None):
    # simplepbr's 120->330 conversion misses texture2D, which Apple's core profile rejects.
    shaderstr = _load_shader_str(shaderpath, {**(defines or {}), "USE_330": ""})
    return shaderstr.replace("texture2D(", "texture(")


def _upgrade_glsl(src, is_vertex):
    """Rewrite a GLSL 120 (or sloppy 330) shader so Apple's core profile accepts it."""
    if src.lstrip().startswith("#version 120"):
        src = src.replace("#version 120", "#version 330", 1)
        if is_vertex:
            src = src.replace("attribute ", "in ").replace("varying ", "out ")
        else:
            src = src.replace("varying ", "in ").replace("gl_FragColor", "o_color")
            src = src.replace("#version 330", "#version 330\nout vec4 o_color;", 1)
    return src.replace("texture2D(", "texture(").replace("textureCube(", "texture(")


class _UpgradingShader:
    """Stand-in for panda3d's Shader in modules that Shader.load() raw GLSL files."""
    SL_GLSL = Shader.SL_GLSL

    @staticmethod
    def load(lang, vertex, fragment, *rest):
        read = lambda f: Path(Filename(f).to_os_specific()).read_text()
        return Shader.make(lang, _upgrade_glsl(read(vertex), True), _upgrade_glsl(read(fragment), False), *rest)

    def __getattr__(self, name):
        return getattr(Shader, name)


def apply():
    if sys.platform != "darwin":
        return
    loadPrcFileData("", f"multisamples {MAX_SAMPLES}")
    loadPrcFileData("", "gl-version 3 2")
    FilterManager.renderSceneInto = _clamped_render_scene_into
    FilterManager.render_scene_into = _clamped_render_scene_into
    _simplepbr._load_shader_str = _load_shader_str_330
    _rgb_camera._load_shader_str = _load_shader_str_330
    _engine_core.init = lambda **kw: _pbr_init(**{**kw, "use_330": True})
    _terrain.Shader = _UpgradingShader
    _sky_box.Shader = _UpgradingShader


apply()

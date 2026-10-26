"""Physically-motivated image corruptions on BGR uint8 frames with metric depth.

Every effect takes a raw severity s in [0, 1] (s = 0 is the identity). Raw severities are not
comparable across effects; `Corruptor` maps a shared, calibrated *level* to each effect's s.
"""
import cv2
import numpy as np

FAR = 1000.0  # m, depth cap (sky)


def _f(img):
    return img.astype(np.float32)


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _attenuate(x, depth, visibility_m, airlight):
    """Koschmieder: I = J t + A (1 - t), t = exp(-beta d), beta = 3.912 / V (2% contrast at V)."""
    t = np.exp(-(3.912 / visibility_m) * np.minimum(depth, FAR))[..., None]
    return x * t + np.asarray(airlight, np.float32) * (1 - t)


def fog(img, depth, s, rng=None, **_):
    if s <= 0:
        return img
    visibility = 1000.0 * (15.0 / 1000.0) ** s  # 1000 m -> 15 m, log-spaced
    return _u8(_attenuate(_f(img), depth, visibility, airlight=(205, 200, 195)))


def rain(img, depth, s, rng=None, **_):
    if s <= 0:
        return img
    rng = rng or np.random.default_rng()
    H, W = img.shape[:2]
    x = _attenuate(_f(img), depth, 1000.0 * (70.0 / 1000.0) ** s, airlight=(150, 150, 150))
    x *= 1.0 - 0.3 * s  # overcast
    # streaks: thin bright lines, drawn on a separate layer and motion-blurred along the fall direction
    layer = np.zeros((H, W), np.float32)
    n = int(4000 * s)
    angle = np.deg2rad(rng.normal(100, 4))
    xs, ys = rng.uniform(0, W, n), rng.uniform(0, H, n)
    lengths = rng.uniform(8, 25, n) * (0.6 + 0.4 * s)
    for x0, y0, ln in zip(xs, ys, lengths):
        x1, y1 = x0 + ln * np.cos(angle), y0 + ln * np.sin(angle)
        cv2.line(layer, (int(x0), int(y0)), (int(x1), int(y1)), float(rng.uniform(0.25, 0.6)), 1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    x = x * (1 - layer[..., None]) + 220 * layer[..., None]
    sigma = 2.5 * s  # water film on the lens
    if sigma > 0.3:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    return _u8(x)


def night(img, depth, s, rng=None, **_):
    """Low ambient light + headlights (inverse-square in depth) + sensor shot/read noise."""
    if s <= 0:
        return img
    rng = rng or np.random.default_rng()
    H, W = img.shape[:2]
    x = _f(img) / 255.0
    ambient = 0.02 ** s  # 1 -> 0.02 of daylight exposure
    gamma = 1.0 + 0.5 * s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cone = np.exp(-((xx - W / 2) / (0.35 * W)) ** 2 - np.maximum(0, (H * 0.55 - yy) / (0.25 * H)) ** 2)
    power = 1.4 * s * (1.0 - 0.5 * s)  # rises as it gets dark, dimmer at the extreme (dirty lamps, low beam)
    headlights = power * cone / (1.0 + (np.minimum(depth, FAR) / 18.0) ** 2)
    light = ambient + headlights[..., None]
    x = (x ** gamma) * light
    x *= np.array([1.05, 0.95, 0.85], np.float32) ** s  # BGR: cooler cast at night
    x *= 255.0
    shot = rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(np.maximum(x, 0) * 0.6 * s)
    read = rng.normal(0, 2.0 + 14.0 * s, x.shape).astype(np.float32)
    return _u8(x + shot + read)


def glare(img, depth, s, rng=None, sun_uv=(0.55, 0.45), **_):
    """Low sun in view: saturated core, veiling glare (contrast loss), auto-exposure darkening, ghosts.

    `sun_uv` is in image fractions; failures come from a sun near the horizon, behind traffic ahead.
    """
    if s <= 0:
        return img
    H, W = img.shape[:2]
    u0, v0 = sun_uv[0] * W, sun_uv[1] * H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot(xx - u0, yy - v0)
    core_r = 15 + 110 * s
    veil = 1.0 / (1.0 + (r / (core_r * 2.5)) ** 2)
    x = _f(img) * (1.0 - 0.6 * s)  # camera exposes for the sun
    x = x + (255 * (0.35 + 0.9 * s) * veil)[..., None] * np.array([0.85, 0.95, 1.0], np.float32)
    x = x * (1 - 0.3 * s) + 0.3 * s * 200  # global veiling (scatter in optics)
    # ghosts along the line through the image centre
    cx, cy = W / 2, H / 2
    ghosts = np.zeros((H, W), np.float32)
    for k, rad in ((0.6, 18), (1.2, 10), (1.6, 28)):
        gx, gy = cx + (cx - u0) * k, cy + (cy - v0) * k
        cv2.circle(ghosts, (int(gx), int(gy)), int(rad * (0.5 + s)), 0.25 * s, -1, cv2.LINE_AA)
    ghosts = cv2.GaussianBlur(ghosts, (0, 0), 4)
    x = x + 255 * ghosts[..., None] * np.array([1.0, 0.85, 0.6], np.float32)
    return _u8(x)


def blur(img, depth, s, rng=None, angle_deg=0.0, **_):
    """Linear motion blur (camera shake / ego motion), length up to 25 px."""
    length = int(round(1 + 24 * s))
    if length <= 1:
        return img
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


EFFECTS = {"fog": fog, "rain": rain, "night": night, "glare": glare, "blur": blur}
# Physical application order: atmosphere -> precipitation -> illumination -> optics -> camera motion
ORDER = ("fog", "rain", "night", "glare", "blur")

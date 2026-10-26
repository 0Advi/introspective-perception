"""Projection and instance-mask helpers (pure NumPy, simulator-independent)."""
import numpy as np

from introspect.sim.backend import Intrinsics


def project_points(cam_pts: np.ndarray, K: Intrinsics, min_fwd: float = 0.5):
    """Pinhole projection of camera-frame points (x right, y forward, z up) -> (u, v) pixels."""
    fwd = np.maximum(cam_pts[:, 1], min_fwd)
    u = K.cx + K.fx * cam_pts[:, 0] / fwd
    v = K.cy - K.fy * cam_pts[:, 2] / fwd
    return u, v


def amodal_box(corners_cam: np.ndarray, K: Intrinsics):
    """Clipped image box of a 3-D box given its 8 camera-frame corners, or None if not in view."""
    if corners_cam[:, 1].max() < 1.0:
        return None
    u, v = project_points(corners_cam, K)
    x1, x2 = np.clip([u.min(), u.max()], 0, K.width - 1)
    y1, y2 = np.clip([v.min(), v.max()], 0, K.height - 1)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return float(x1), float(y1), float(x2), float(y2)


def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (box_area(a) + box_area(b) - inter + 1e-9)


# ---------- instance masks ----------
# MetaDrive paints each object with a flat colour from a 16-level-per-channel grid.
_GRID = np.linspace(16, 240, 16).astype(int)


def colour_key(rgb255) -> int:
    r, g, b = (int(round(c)) for c in rgb255)
    return (r << 16) | (g << 8) | b


def decode_instances(img_bgr: np.ndarray, key_to_index: dict, tol: int = 5) -> np.ndarray:
    """Map an instance-camera image to per-pixel object indices (-1 = background / unknown).

    Pixels are snapped to the nearest grid colour; pixels further than `tol` from any grid level
    (anti-aliased edges) are treated as background.
    """
    rgb = img_bgr[..., ::-1].astype(np.int16)
    idx = np.clip(np.rint((rgb - 16) / ((240 - 16) / 15)), 0, 15).astype(np.int16)
    snapped = _GRID[idx]
    ok = (np.abs(snapped - rgb) <= tol).all(axis=-1)
    keys = (snapped[..., 0] << 16) | (snapped[..., 1] << 8) | snapped[..., 2]
    out = np.full(keys.shape, -1, dtype=np.int32)
    if key_to_index:
        lut_keys = np.fromiter(key_to_index.keys(), dtype=np.int64)
        lut_vals = np.fromiter(key_to_index.values(), dtype=np.int32)
        order = np.argsort(lut_keys)
        lut_keys, lut_vals = lut_keys[order], lut_vals[order]
        pos = np.clip(np.searchsorted(lut_keys, keys), 0, len(lut_keys) - 1)
        hit = ok & (lut_keys[pos] == keys)
        out[hit] = lut_vals[pos[hit]]
    return out


def modal_boxes(instance: np.ndarray, n: int):
    """Tight box and pixel count of each object index 0..n-1 in an index map."""
    boxes, counts = [None] * n, [0] * n
    ys, xs = np.nonzero(instance >= 0)
    if len(ys) == 0:
        return boxes, counts
    ids = instance[ys, xs]
    for i in np.unique(ids):
        sel = ids == i
        bx, by = xs[sel], ys[sel]
        boxes[i] = (float(bx.min()), float(by.min()), float(bx.max() + 1), float(by.max() + 1))
        counts[i] = int(sel.sum())
    return boxes, counts


# ---------- route coordinates ----------
def to_route_coords(points: np.ndarray, route: np.ndarray):
    """Project ground points onto the ego's route centreline.

    `points` (N, 2) and `route` (M, 3) rows (x, y, s) are in the ego ground frame (x right, y forward);
    s is distance along the route. Returns (s_along, lateral) arrays; lateral is positive to the left
    of the direction of travel. Points beyond the ends are extrapolated along the end segments.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    xy, s = route[:, :2].astype(np.float64), route[:, 2].astype(np.float64)
    a, b = xy[:-1], xy[1:]
    seg = b - a
    seg_len = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    tan = seg / seg_len[:, None]
    rel = pts[:, None, :] - a[None]  # (N, M-1, 2)
    u = np.einsum("nmk,mk->nm", rel, tan)
    u_clip = u.copy()
    if len(seg) > 1:  # interior segments clamp both ends; the end segments extrapolate outward
        u_clip[:, 1:-1] = np.clip(u[:, 1:-1], 0, seg_len[1:-1])
        u_clip[:, 0] = np.minimum(u[:, 0], seg_len[0])
        u_clip[:, -1] = np.maximum(u[:, -1], 0)
    foot = a[None] + u_clip[..., None] * tan[None]
    d2 = ((pts[:, None, :] - foot) ** 2).sum(-1)
    k = d2.argmin(axis=1)
    n = np.arange(len(pts))
    left = np.stack([-tan[:, 1], tan[:, 0]], axis=1)  # +90 deg from the tangent in an x-right/y-forward frame
    lateral = np.einsum("nk,nk->n", rel[n, k], left[k])
    return s[k] + u_clip[n, k], lateral, k

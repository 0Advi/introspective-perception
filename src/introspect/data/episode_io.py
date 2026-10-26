"""One episode = one HDF5 file. Everything needed to relabel or re-extract signals is kept.

Layout
  attrs["meta"]      JSON: seed, split, schedule, hazards (planned + placed), configs, end reason
  frames             structured array, one row per step (ego state, condition levels, default labels)
  objects            structured array, one row per GT object per frame (`frame` column = row in `frames`)
  dets               structured array, every detection with conf >= detector threshold
  images             JPEG bytes of exactly what the detector saw (corrupted, then JPEG round-tripped)
  depth              (N, H/4, W/4) float16 metres
  route              (N, len(ROUTE_S), 2) float16 ego-lane centreline (x right, y fwd) at ROUTE_S; NaN past its end

Files are written to `*.tmp` and renamed, so a crashed run never leaves a half-written episode.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np

from introspect.corrupt import ORDER
from introspect.sim.backend import EgoState, Frame, GTObject, Intrinsics

KINDS = ["vehicle", "person", "cyclist"]
HAZARDS = [None, "ped_stepout", "stalled_car", "occluded_stepout", "parked_car"]  # append only: codes are stored
COLLISIONS = [None, "vehicle", "object", "human"]
DEPTH_DOWNSAMPLE = 4
ROUTE_S = np.arange(0.0, 152.5, 2.5)  # m; route centreline stored on this fixed grid
JPEG_QUALITY = 90

FRAME_DTYPE = np.dtype([
    ("t", "i4"), ("speed", "f4"), ("zone", "f4"), ("crashed", "i1"), ("collision", "i1"), ("route", "f4"),
    *[(f"lv_{e}", "f4") for e in ORDER],
    ("failure", "i1"), ("n_missed", "i2"), ("n_phantom", "i2"), ("n_relevant", "i2"), ("n_gt", "i2"),
    ("n_det", "i2"), ("hazard_visible", "i1"),
])
OBJECT_DTYPE = np.dtype([
    ("frame", "i4"), ("obj_id", "S40"), ("kind", "i1"), ("hazard", "i1"), ("dist", "f4"), ("lat", "f4"),
    ("amodal", "f4", (4,)), ("box", "f4", (4,)), ("visible_px", "i4"), ("visibility", "f4"), ("fill", "f4"),
    ("speed", "f4"), ("hit", "i1"), ("iou", "f4"), ("missed", "i1"),
    ("route_s", "f4"), ("lane_lat", "f4"), ("lat_speed_in", "f4"),  # NaN without route geometry
])
DET_DTYPE = np.dtype([("frame", "i4"), ("box", "f4", (4,)), ("kind", "i1"), ("conf", "f4"), ("phantom", "i1")])


def jpeg_roundtrip(img_bgr):
    """Encode/decode once so the stored image is bit-identical to what the detector is given."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR), buf.reshape(-1)


def resample_route(route):
    """(M, 3) x, y, s polyline -> (len(ROUTE_S), 2) float16 on the fixed grid; NaN past the end."""
    out = np.full((len(ROUTE_S), 2), np.nan, np.float16)
    if route is None or len(route) < 2:
        return out
    ok = ROUTE_S <= route[-1, 2]
    out[ok, 0] = np.interp(ROUTE_S[ok], route[:, 2], route[:, 0])
    out[ok, 1] = np.interp(ROUTE_S[ok], route[:, 2], route[:, 1])
    return out


class EpisodeWriter:
    def __init__(self, path: Path, meta: dict):
        self.path, self.meta = Path(path), meta
        self.frames, self.objects, self.dets, self.images, self.depths, self.routes = [], [], [], [], [], []
        self.intrinsics = None

    def add(self, frame: Frame, levels: dict, jpeg: np.ndarray, dets, label: dict):
        """`dets` are Detection objects; `label` is label_frame() output for these detections."""
        i = len(self.frames)
        self.intrinsics = frame.intrinsics
        hits = label["hits"]
        missed = set(label["missed"])
        self.frames.append((
            frame.t, frame.ego.speed, label["zone"], frame.ego.crashed, COLLISIONS.index(frame.ego.collision),
            frame.ego.route_completion, *[levels.get(e, 0.0) for e in ORDER],
            label["failure"], len(label["missed"]), len(label["phantoms"]), label["n_relevant"], label["n_gt"],
            label["n_det"], any(o.hazard and o.box for o in frame.objects),
        ))
        nan4 = (np.nan,) * 4
        opt = lambda v: np.nan if v is None else v
        for o in frame.objects:
            hit, iou = hits.get(o.obj_id, (False, 0.0))
            self.objects.append((
                i, o.obj_id.encode()[:40], KINDS.index(o.kind), HAZARDS.index(o.hazard), o.dist, o.lat,
                o.amodal_box, o.box if o.box else nan4, o.visible_px, o.visibility, o.fill, o.speed,
                hit, iou, o.obj_id in missed, opt(o.route_s), opt(o.lane_lat), opt(o.lat_speed_in),
            ))
        self.routes.append(resample_route(frame.route))
        phantoms = set(label["phantoms"])
        for j, d in enumerate(dets):
            self.dets.append((i, d.box, KINDS.index(d.kind), d.conf, j in phantoms))
        self.images.append(jpeg)
        H, W = frame.depth.shape
        self.depths.append(cv2.resize(frame.depth, (W // DEPTH_DOWNSAMPLE, H // DEPTH_DOWNSAMPLE),
                                      interpolation=cv2.INTER_NEAREST).astype(np.float16))

    def close(self, end_reason: str):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        K = self.intrinsics
        meta = {**self.meta, "end_reason": end_reason, "n_frames": len(self.frames),
                "intrinsics": None if K is None else vars(K)}
        with h5py.File(tmp, "w") as f:
            f.attrs["meta"] = json.dumps(meta)
            f.create_dataset("frames", data=np.array(self.frames, dtype=FRAME_DTYPE))
            f.create_dataset("objects", data=np.array(self.objects, dtype=OBJECT_DTYPE), compression="gzip")
            f.create_dataset("dets", data=np.array(self.dets, dtype=DET_DTYPE), compression="gzip")
            img = f.create_dataset("images", (len(self.images),), dtype=h5py.vlen_dtype(np.uint8))
            for k, b in enumerate(self.images):
                img[k] = b
            if self.routes:
                f.create_dataset("route", data=np.stack(self.routes), compression="gzip")
            if self.depths:
                f.create_dataset("depth", data=np.stack(self.depths), compression="gzip", chunks=(1, *self.depths[0].shape))
        os.replace(tmp, self.path)


@dataclass
class Episode:
    path: Path
    meta: dict
    frames: np.ndarray
    objects: np.ndarray
    dets: np.ndarray

    @classmethod
    def load(cls, path):
        with h5py.File(path, "r") as f:
            return cls(Path(path), json.loads(f.attrs["meta"]), f["frames"][:], f["objects"][:], f["dets"][:])

    def __len__(self):
        return len(self.frames)

    def image(self, i) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            return cv2.imdecode(f["images"][i], cv2.IMREAD_COLOR)

    def depth(self, i, full_res=True) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            d = f["depth"][i].astype(np.float32)
        if full_res:
            K = self.meta["intrinsics"]
            d = cv2.resize(d, (K["width"], K["height"]), interpolation=cv2.INTER_NEAREST)
        return d

    def route(self, i):
        """(M, 3) route polyline (x, y, s) for frame i, or None."""
        with h5py.File(self.path, "r") as f:
            if "route" not in f:
                return None
            r = f["route"][i].astype(np.float32)
        ok = ~np.isnan(r[:, 0])
        return np.column_stack([r[ok], ROUTE_S[ok]]).astype(np.float32) if ok.sum() >= 2 else None

    def frame_objects(self, i):
        return self.objects[self.objects["frame"] == i]

    def frame_dets(self, i):
        return self.dets[self.dets["frame"] == i]

    def to_frame(self, i, with_image=False) -> Frame:
        """Rebuild a Frame (objects, ego, depth) so labels can be recomputed with another LabelConfig."""
        row = self.frames[i]
        objs = []
        unnan = lambda v: None if np.isnan(v) else float(v)
        for o in self.frame_objects(i):
            box = None if np.isnan(o["box"]).any() else tuple(float(v) for v in o["box"])
            objs.append(GTObject(obj_id=o["obj_id"].decode(), kind=KINDS[o["kind"]], dist=float(o["dist"]),
                                 lat=float(o["lat"]), amodal_box=tuple(float(v) for v in o["amodal"]), box=box,
                                 visible_px=int(o["visible_px"]), visibility=float(o["visibility"]),
                                 speed=float(o["speed"]), fill=float(o["fill"]), hazard=HAZARDS[o["hazard"]],
                                 route_s=unnan(o["route_s"]), lane_lat=unnan(o["lane_lat"]),
                                 lat_speed_in=unnan(o["lat_speed_in"])))
        K = Intrinsics(**self.meta["intrinsics"])
        ego = EgoState(speed=float(row["speed"]), position=(0.0, 0.0), heading=0.0, crashed=bool(row["crashed"]),
                       collision=COLLISIONS[row["collision"]], route_completion=float(row["route"]))
        rgb = self.image(i) if with_image else np.zeros((K.height, K.width, 3), np.uint8)
        return Frame(t=int(row["t"]), rgb=rgb, depth=self.depth(i), instance=np.full((K.height, K.width), -1, np.int32),
                     objects=objs, ego=ego, intrinsics=K, info={"seed": self.meta["seed"]}, route=self.route(i))

    def detections(self, i):
        from introspect.labels.failure import Detection
        return [Detection(tuple(float(v) for v in d["box"]), KINDS[d["kind"]], float(d["conf"])) for d in self.frame_dets(i)]


def list_episodes(root, split=None):
    root = Path(root)
    pattern = f"{split}/*.h5" if split else "*/*.h5"
    return sorted(root.glob(pattern))

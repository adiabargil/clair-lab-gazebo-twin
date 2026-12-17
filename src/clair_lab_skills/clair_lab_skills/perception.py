"""Helper perception for the skills (no ROS imports): cube centres and AprilTag reference points from one RGB-D frame,
mapped to world through the STORED chain (world <- helper_base_stored = D <- camera optical frame), and through the
true chain for diagnostics.

Frames: T_a_b is the 4x4 pose of frame b in frame a (maps b-coordinates to a-coordinates).
  stored chain: T_w_c_stored = T_w_stored @ T_hb_c     (T_w_stored = D, published by clair_lab_world)
  true chain:   T_w_c_true   = T_w_hb @ T_hb_c         (T_w_hb = identity in the twin: world = helper_base)
For any camera point P: stored = D @ inv(T_w_hb) @ true, i.e. D . p when world = helper_base.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class Frame:
    rgb: np.ndarray            # H x W x 3 uint8
    depth: np.ndarray          # H x W float32, metres along the optical axis
    k: Intrinsics
    t_hb_c: np.ndarray         # helper_base <- camera optical frame
    t_w_hb: np.ndarray         # world <- helper_base (true)
    t_w_stored: np.ndarray     # world <- helper_base_stored (= D)
    stamp_ns: int = 0

    @property
    def t_true(self) -> np.ndarray:
        return self.t_w_hb @ self.t_hb_c

    @property
    def t_stored(self) -> np.ndarray:
        return self.t_w_stored @ self.t_hb_c


def planar_matrix(dx: float, dy: float, dyaw: float) -> np.ndarray:
    c, s = math.cos(dyaw), math.sin(dyaw)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    m[0, 3], m[1, 3] = dx, dy
    return m


def back_project(us, vs, z, k: Intrinsics) -> np.ndarray:
    """4 x N homogeneous camera points from pixels and depth."""
    us, vs, z = (np.asarray(a, dtype=float) for a in (us, vs, z))
    return np.stack([(us - k.cx) * z / k.fx, (vs - k.cy) * z / k.fy, z, np.ones_like(z)])


def cube_mask(rgb: np.ndarray) -> np.ndarray:
    """Orange cube by chromaticity (independent of shading); the test of check_setup.cube_check."""
    c = rgb[:, :, :3].astype(int)
    r_, g_, b_ = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    return (r_ > 60) & (r_ >= g_) & (g_ > b_) & (r_ - b_ > 0.3 * r_)


@dataclass
class CubeMeasurement:
    stored_xy: tuple[float, float]
    true_xy: tuple[float, float]
    n_top_px: int
    n_blob_px: int


def detect_cubes(f: Frame, table_top_z: float, edge: float, min_top_px: int, top_band: float) -> list[CubeMeasurement]:
    """One measurement per visible top face. Colour pixels are back-projected; those within top_band below the top
    height (z is the same in both chains: D is planar) are the top faces, and their connected components in the image
    are the cubes. Segmenting the top faces, not the whole colour blob, keeps two cubes apart when their side faces
    touch in the image, and leaves the side faces out of the centre (they would bias it towards the camera)."""
    import cv2
    mask = cube_mask(f.rgb) & np.isfinite(f.depth) & (f.depth > 0)
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return []
    pc = back_project(us, vs, f.depth[vs, us], f.k)
    top = (f.t_stored @ pc)[2] > table_top_z + edge - top_band
    top_img = np.zeros(mask.shape, np.uint8)
    top_img[vs[top], us[top]] = 1
    nlab, lab = cv2.connectedComponents(top_img, connectivity=8)
    out = []
    for k in range(1, nlab):
        tv, tu = np.nonzero(lab == k)
        if len(tu) < min_top_px:
            continue
        pk = back_project(tu, tv, f.depth[tv, tu], f.k)
        ps, pt = f.t_stored @ pk, f.t_true @ pk
        out.append(CubeMeasurement(tuple(ps[:2].mean(axis=1)), tuple(pt[:2].mean(axis=1)), int(len(tu)),
                                   int(len(tu))))
    out.sort(key=lambda m: (m.stored_xy[0], m.stored_xy[1]))
    return out


def diag_intersection(cs: np.ndarray) -> tuple[float, float]:
    """Centre of a projected square = intersection of its diagonals (corners in order)."""
    p0, p1, p2, p3 = (np.append(c, 1.0) for c in cs)
    x = np.cross(np.cross(p0, p2), np.cross(p1, p3))
    return float(x[0] / x[2]), float(x[1] / x[2])


@dataclass
class TagMeasurement:
    tag_id: int
    found: bool
    stored_xy: tuple[float, float] = (math.nan, math.nan)
    true_xy: tuple[float, float] = (math.nan, math.nan)
    corners_px: list = field(default_factory=list)


def detect_tags(f: Frame, ids: list[int], dictionary: str, depth_window: int = 2,
                corner_refine: str = "CORNER_REFINE_NONE") -> list[TagMeasurement]:
    """AprilTags (OpenCV aruco, e.g. DICT_APRILTAG_36h11): centre pixel from the diagonals, depth = median of a
    (2w+1)^2 window there, back-projected and mapped through both chains. Not detected -> found = False."""
    import cv2
    gray = cv2.cvtColor(np.ascontiguousarray(f.rgb[:, :, :3]), cv2.COLOR_RGB2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    prm = cv2.aruco.DetectorParameters_create()
    prm.cornerRefinementMethod = getattr(cv2.aruco, corner_refine)
    corners, det_ids, _ = cv2.aruco.detectMarkers(gray, dic, parameters=prm)
    found = {} if det_ids is None else {int(i): c.reshape(4, 2) for i, c in zip(det_ids.ravel(), corners)}
    out = []
    h, w = f.depth.shape
    for tid in ids:
        if tid not in found:
            out.append(TagMeasurement(int(tid), False))
            continue
        cs = found[tid]
        u, v = diag_intersection(cs)
        ui, vi = int(round(u)), int(round(v))
        win = f.depth[max(0, vi - depth_window):min(h, vi + depth_window + 1),
                      max(0, ui - depth_window):min(w, ui + depth_window + 1)]
        win = win[np.isfinite(win) & (win > 0)]
        if win.size == 0:
            out.append(TagMeasurement(int(tid), False, corners_px=cs.tolist()))
            continue
        pc = back_project([u], [v], [float(np.median(win))], f.k)
        ps, pt = f.t_stored @ pc, f.t_true @ pc
        out.append(TagMeasurement(int(tid), True, (float(ps[0, 0]), float(ps[1, 0])),
                                  (float(pt[0, 0]), float(pt[1, 0])), cs.tolist()))
    return out


# ---------------------------------------------------------------- sensor noise and the lab's bounding-box detector


@dataclass
class SensorNoise:
    """Noise added to a rendered RGB-D frame (Gazebo renders it noise-free).
    rgb_std: Gaussian noise per colour channel and pixel (8-bit levels).
    depth_coeff: depth noise sd per pixel = depth_coeff * z^2 (stereo depth error grows with z^2:
    sd = z^2 * subpixel / (f_depth * baseline), the RealSense D400 RMS error model)."""
    rgb_std: float = 0.0
    depth_coeff: float = 0.0

    @staticmethod
    def d400(subpixel: float, f_depth_px: float, baseline_m: float, rgb_std: float) -> "SensorNoise":
        return SensorNoise(rgb_std, subpixel / (f_depth_px * baseline_m))


def add_sensor_noise(f: Frame, noise: SensorNoise, rng: np.random.Generator) -> Frame:
    """A copy of the frame with independent Gaussian noise on every colour channel and every valid depth pixel."""
    from dataclasses import replace
    rgb, depth = f.rgb, f.depth
    if noise.rgb_std > 0:
        rgb = np.clip(rgb.astype(np.float32) + rng.normal(0.0, noise.rgb_std, rgb.shape), 0, 255).astype(np.uint8)
    if noise.depth_coeff > 0:
        ok = np.isfinite(depth) & (depth > 0)
        z = np.where(ok, depth, 0.0).astype(np.float64)
        depth = np.where(ok, z + rng.standard_normal(depth.shape) * noise.depth_coeff * z * z, depth).astype(np.float32)
    return replace(f, rgb=rgb, depth=depth)


def depth_offset_lab(cam_xyz: np.ndarray, ws_center_xyz: np.ndarray, half: float, max_factor: float) -> float:
    """Offset from the visible face to the cube centre along the optical axis, as the lab's estimator defines it
    ([OL] CRS/vision/image_block_position_estimator.py get_z_offset_for_depth): half the edge, raised towards
    max_factor * half by sin(2 |horizontal angle|) * sin(2 |vertical angle|) of the camera-to-workspace-centre ray."""
    d = ws_center_xyz - cam_xyz
    h = math.atan2(d[1], d[0])
    v = math.atan2(d[2], math.hypot(d[0], d[1]))
    fac = abs(math.sin(2 * abs(h))) * abs(math.sin(2 * abs(v)))
    return half + fac * (max_factor * half - half)


def detect_cubes_bbox(f: Frame, table_top_z: float, edge: float, min_top_px: int, top_band: float, min_blob_px: int,
                      ws_center_xy, bbox_jitter_px: float, win_div: float, win_min: int, win_max: int,
                      max_offset_factor: float, rng: np.random.Generator | None) -> list[CubeMeasurement]:
    """The lab's estimator ([OL] CRS/vision/image_block_position_estimator.py get_block_positions_depth), with the
    colour segmentation standing in for the learned detector: per cube a bounding box (each edge displaced by
    N(0, bbox_jitter_px), the detector's box noise), its centre pixel, the mean valid depth in a window of half size
    clip(ceil(box size / win_div), win_min, win_max) around it, plus the face-to-centre offset of depth_offset_lab;
    back-projected and mapped through both chains. Instances: the colour blob pixels are assigned to the nearest
    top face (detect_cubes), so cubes whose side faces touch in the image are separated as a detector would."""
    tops = detect_cubes(f, table_top_z, edge, min_top_px, top_band)
    if not tops:
        return []
    import cv2
    # colour pixels, cleaned of isolated pixels that sensor noise pushes over the colour test (a learned detector is
    # not misled by them): a 3 x 3 opening, then connected blobs of at least min_blob_px pixels
    m = cv2.morphologyEx(cube_mask(f.rgb).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = stats[:, cv2.CC_STAT_AREA] >= min_blob_px
    big[0] = False
    vs, us = np.nonzero(big[lab])
    # top-face centroids in the image (project the stored-chain centres back through the stored camera)
    t_c_w = np.linalg.inv(f.t_stored)
    cen = []
    for m in tops:
        pc_ = t_c_w @ np.array([m.stored_xy[0], m.stored_xy[1], table_top_z + edge, 1.0])
        cen.append((f.k.fx * pc_[0] / pc_[2] + f.k.cx, f.k.fy * pc_[1] / pc_[2] + f.k.cy))
    cen = np.array(cen)
    owner = np.argmin((us[:, None] - cen[None, :, 0]) ** 2 + (vs[:, None] - cen[None, :, 1]) ** 2, axis=1)
    cam = f.t_stored[:3, 3]
    ws_c = np.array([ws_center_xy[0], ws_center_xy[1], table_top_z])
    off = depth_offset_lab(cam, ws_c, edge / 2, max_offset_factor)
    h, w = f.depth.shape
    out = []
    for i in range(len(tops)):
        sel = owner == i
        if sel.sum() < min_blob_px:
            continue
        u_i, v_i = us[sel], vs[sel]
        box = np.array([u_i.min() - 0.5, v_i.min() - 0.5, u_i.max() + 0.5, v_i.max() + 0.5])   # pixel edges
        if rng is not None and bbox_jitter_px > 0:
            box = box + rng.normal(0.0, bbox_jitter_px, 4)
        uc, vc = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        wx = int(np.clip(math.ceil((box[2] - box[0]) / win_div), win_min, win_max))
        wy = int(np.clip(math.ceil((box[3] - box[1]) / win_div), win_min, win_max))
        ui, vi = int(uc), int(vc)
        win = f.depth[max(0, vi - wy):min(h, vi + wy), max(0, ui - wx):min(w, ui + wx)]
        win = win[np.isfinite(win) & (win > 0)]
        if win.size == 0:
            continue
        pk = back_project([uc], [vc], [float(win.mean()) + off], f.k)
        ps, pt = f.t_stored @ pk, f.t_true @ pk
        out.append(CubeMeasurement((float(ps[0, 0]), float(ps[1, 0])), (float(pt[0, 0]), float(pt[1, 0])),
                                   tops[i].n_top_px, int(sel.sum())))
    out.sort(key=lambda m: (m.stored_xy[0], m.stored_xy[1]))
    return out

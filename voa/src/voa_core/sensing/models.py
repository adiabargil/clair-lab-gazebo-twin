"""Probe and grasp outcome models (spec 01, section 6). Object geometry is always a parameter (spec 13b)."""

from __future__ import annotations

import numpy as np


def _as_positions(object_positions) -> np.ndarray:
    p = np.asarray(object_positions, dtype=float).reshape(-1, 2)
    return p


def contact(object_positions, x: float, y: float, footprint_half) -> bool:
    """Noise-free contact: some object has |dx| < hx and |dy| < hy (strict, so the exact edge is a miss)."""
    p = _as_positions(object_positions)
    h = np.asarray(footprint_half, dtype=float)
    return bool(np.any((np.abs(p[:, 0] - x) < h[0]) & (np.abs(p[:, 1] - y) < h[1])))


def probe_outcome(
    object_positions, x: float, y: float, footprint_half, p_fp: float, p_fn: float, pos_std: float,
    rng: np.random.Generator,
) -> bool:
    """Touch probe at (x, y). Returns True if contact is reported.

    The probe lands at (x, y) + N(0, pos_std^2 I); the noise-free contact there is then flipped to
    a miss with probability p_fn or to a hit with probability p_fp. With all noise at 0 the result is
    deterministic. The draws (2 normals, 1 uniform) are consumed on every call, so the random stream
    is the same whatever the noise levels are.
    """
    dxy = rng.standard_normal(2)
    u = rng.uniform()
    hit = contact(object_positions, x + pos_std * dxy[0], y + pos_std * dxy[1], footprint_half)
    if hit:
        return not (u < p_fn)
    return bool(u < p_fp)


def grasp_outcome(object_positions, x: float, y: float, tol_half) -> tuple[bool, int | None]:
    """Grasp at (x, y) on the nearest remaining object (Euclidean; ties go to the lower index).

    Success iff that object has |dx| < tx and |dy| < ty. Returns (success, index of the grasped object
    or None on failure or when no object remains).
    """
    p = _as_positions(object_positions)
    if len(p) == 0:
        return False, None
    j = int(np.argmin(np.hypot(p[:, 0] - x, p[:, 1] - y)))
    t = np.asarray(tol_half, dtype=float)
    ok = abs(p[j, 0] - x) < t[0] and abs(p[j, 1] - y) < t[1]
    return (True, j) if ok else (False, None)

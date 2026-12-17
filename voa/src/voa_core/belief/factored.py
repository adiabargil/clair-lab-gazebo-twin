"""FactoredMaskedBelief: the reference belief, re-implemented from the description of the old lab belief
(the lab's earlier planning model, "Belief"). Written from the description; no old code was used.

One independent distribution per slot: a separable Gaussian N(mu_j, sigma^2 I), truncated to a rectangle
of `bounds` (initially the workspace) and with a list of rectangular `masks` where the density is 0.

All integrals are exact. The bounds and mask edges cut the plane into a grid of cells; every cell is either
fully masked or fully free, and the Gaussian mass of a free cell is a product of 1D normal CDF differences.
Normalizer, box mass, mean and sampling (pick a cell by mass, then inverse-CDF inside it) all use that grid.

Update rules (old lab model):
- Sense miss at q: mask the footprint around q, shrunk by `no_update_margin`, in every alive slot.
- Sense hit at q: hard association. Among alive slots whose density at q is > 0, the one with the highest
  normalized pdf(q) gets its bounds intersected with the footprint around q expanded by `no_update_margin`.
  The other slots are not changed. The association is never revisited (a known weakness, kept on purpose).
  If no slot has density > 0 at q (the belief was wrong), the slot with the highest unmasked Gaussian density
  is chosen and its bounds and masks are reset to the expanded footprint (documented fallback).
- Grasp success at q: the alive slot with the highest pdf(q) is removed; the footprint around q is masked
  in every other alive slot.
- Grasp failure at q: the grasp-tolerance box around q is masked in every alive slot.

No probe-noise model: this belief assumes deterministic sensing (as the old one did).
"""

from __future__ import annotations

import copy as _copy

import numpy as np
from scipy.special import ndtr, ndtri

from voa_core.belief.base import Belief
from voa_core.belief.model import BeliefModel
from voa_core.experiments.env import Action, GraspObs, Obs, PickAndPlace, Sense, SenseObs

_SQRT2PI = np.sqrt(2.0 * np.pi)


def _phi(z):
    return np.exp(-0.5 * z * z) / _SQRT2PI


def _cdf_diff(a, b):
    """Phi(b) - Phi(a) for standardized a <= b, accurate in both tails."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    upper = a > 0
    return np.where(upper, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))


class _Slot:
    """Masked truncated Gaussian for one object."""

    def __init__(self, mu, sigma, bounds):
        self.mu = np.array(mu, dtype=float)
        self.sigma = float(sigma)
        self.bounds = np.array(bounds, dtype=float)  # xmin, xmax, ymin, ymax
        self.masks: list[np.ndarray] = []
        self.alive = True
        self._cache = None

    def _grid(self, extra_x=(), extra_y=()):
        b = self.bounds
        xs = [b[0], b[1], *extra_x]
        ys = [b[2], b[3], *extra_y]
        for m in self.masks:
            xs += [m[0], m[1]]
            ys += [m[2], m[3]]
        xs = np.unique(np.clip(xs, b[0], b[1]))
        ys = np.unique(np.clip(ys, b[2], b[3]))
        cx = 0.5 * (xs[:-1] + xs[1:])
        cy = 0.5 * (ys[:-1] + ys[1:])
        free = np.ones((len(cx), len(cy)), dtype=bool)
        for m in self.masks:
            free &= ~(((cx > m[0]) & (cx < m[1]))[:, None] & ((cy > m[2]) & (cy < m[3]))[None, :])
        zx = (xs - self.mu[0]) / self.sigma
        zy = (ys - self.mu[1]) / self.sigma
        px = _cdf_diff(zx[:-1], zx[1:])
        py = _cdf_diff(zy[:-1], zy[1:])
        mass = np.outer(px, py) * free
        return xs, ys, cx, cy, mass, zx, zy

    def _base(self):
        if self._cache is None:
            self._cache = self._grid()
        return self._cache

    def invalidate(self):
        self._cache = None

    def normalizer(self) -> float:
        return float(self._base()[4].sum())

    def mass_in_box(self, xmin, xmax, ymin, ymax) -> float:
        z = self.normalizer()
        if not self.alive or z <= 0:
            return 0.0
        xs, ys, cx, cy, mass, _, _ = self._grid((xmin, xmax), (ymin, ymax))
        inside = ((cx > xmin) & (cx < xmax))[:, None] & ((cy > ymin) & (cy < ymax))[None, :]
        return float((mass * inside).sum() / z)

    def pdf(self, x, y) -> float:
        """Normalized density at (x, y); 0 outside the bounds or inside a mask."""
        b = self.bounds
        if not (b[0] <= x <= b[1] and b[2] <= y <= b[3]):
            return 0.0
        for m in self.masks:
            if m[0] < x < m[1] and m[2] < y < m[3]:
                return 0.0
        z = self.normalizer()
        if z <= 0:
            return 0.0
        return float(self.raw_density(x, y) / z)

    def raw_density(self, x, y) -> float:
        s = self.sigma
        return float(_phi((x - self.mu[0]) / s) * _phi((y - self.mu[1]) / s) / (s * s))

    def mean(self) -> np.ndarray:
        xs, ys, cx, cy, mass, zx, zy = self._base()
        z = mass.sum()
        if z <= 0:
            return np.full(2, np.nan)
        s = self.sigma
        px = _cdf_diff(zx[:-1], zx[1:])
        py = _cdf_diff(zy[:-1], zy[1:])
        # integral of x * N(x; mu, s) over [a, b] = mu * (Phi(b') - Phi(a')) + s * (phi(a') - phi(b'))
        ix = self.mu[0] * px + s * (_phi(zx[:-1]) - _phi(zx[1:]))
        iy = self.mu[1] * py + s * (_phi(zy[:-1]) - _phi(zy[1:]))
        free = mass > 0
        ex = (np.outer(ix, py) * free).sum() / z
        ey = (np.outer(px, iy) * free).sum() / z
        return np.array([ex, ey])

    def sample(self, n, rng) -> np.ndarray:
        xs, ys, cx, cy, mass, zx, zy = self._base()
        flat = mass.ravel()
        z = flat.sum()
        if z <= 0:
            raise ValueError("slot has zero mass")
        cells = rng.choice(len(flat), size=n, p=flat / z)
        ix, iy = np.unravel_index(cells, mass.shape)
        out = np.empty((n, 2))
        for d, (edges_z, i) in enumerate(((zx, ix), (zy, iy))):
            a, b = edges_z[i], edges_z[i + 1]
            u = rng.uniform(size=n)
            # inverse CDF inside [a, b], in the tail that keeps precision
            upper = a > 0
            fa, fb = np.where(upper, ndtr(-a), ndtr(a)), np.where(upper, ndtr(-b), ndtr(b))
            q = fa + u * (fb - fa)
            zq = np.where(upper, -ndtri(q), ndtri(q))
            zq = np.clip(zq, a, b)
            out[:, d] = self.mu[d] + self.sigma * zq
        return out

    def add_mask(self, rect):
        self.masks.append(np.array(rect, dtype=float))
        self.invalidate()

    def set_bounds(self, rect):
        self.bounds = np.array(rect, dtype=float)
        self.invalidate()


def _rect(x, y, hx, hy):
    return (x - hx, x + hx, y - hy, y + hy)


class FactoredMaskedBelief(Belief):
    def __init__(self, model: BeliefModel, drop_points: np.ndarray, sigma: float, no_update_margin: float):
        self.model = model
        self.drop_points = np.array(drop_points, dtype=float)
        self.sigma = float(sigma)
        self.n_objects = len(self.drop_points)
        self.margin = float(no_update_margin)
        ws = model.workspace
        self.slots = [_Slot(mu, sigma, (ws.x[0], ws.x[1], ws.y[0], ws.y[1])) for mu in self.drop_points]
        self.history: list[tuple[Action, Obs]] = []

    @property
    def n_remaining(self) -> int:
        return sum(s.alive for s in self.slots)

    def alive_prob(self, j: int) -> float:
        return 1.0 if self.slots[j].alive else 0.0

    def mass_in_box(self, j, xmin, xmax, ymin, ymax) -> float:
        return self.slots[j].mass_in_box(xmin, xmax, ymin, ymax)

    def mean(self, j) -> np.ndarray:
        s = self.slots[j]
        return s.mean() if s.alive else np.full(2, np.nan)

    def marginal_samples(self, j, n, rng) -> np.ndarray:
        if not self.slots[j].alive:
            raise ValueError(f"slot {j} is delivered")
        return self.slots[j].sample(n, rng)

    def sample(self, n, rng) -> np.ndarray:
        alive = [s for s in self.slots if s.alive]
        if not alive:
            return np.zeros((n, 0, 2))
        return np.stack([s.sample(n, rng) for s in alive], axis=1)

    def copy(self) -> "FactoredMaskedBelief":
        new = _copy.copy(self)
        new.slots = [_copy.deepcopy(s) for s in self.slots]
        new.history = list(self.history)
        return new

    def _best_slot(self, x, y) -> int | None:
        best, best_p = None, 0.0
        for j, s in enumerate(self.slots):
            if s.alive:
                p = s.pdf(x, y)
                if p > best_p:
                    best, best_p = j, p
        return best

    def update(self, action: Action, obs: Obs) -> None:
        self.history.append((action, obs))
        x, y = float(action.x), float(action.y)
        hx, hy = self.model.footprint_half
        m = self.margin
        alive = [s for s in self.slots if s.alive]
        if isinstance(action, Sense):
            if not isinstance(obs, SenseObs):
                raise TypeError(f"Sense needs a SenseObs, got {obs!r}")
            if not obs.occupied:
                for s in alive:
                    s.add_mask(_rect(x, y, hx - m, hy - m))
                return
            j = self._best_slot(x, y)
            square = np.array(_rect(x, y, hx + m, hy + m))
            if j is not None:
                s = self.slots[j]
                old = s.bounds.copy()
                nb = (max(old[0], square[0]), min(old[1], square[1]), max(old[2], square[2]), min(old[3], square[3]))
                if nb[0] < nb[1] and nb[2] < nb[3]:
                    s.set_bounds(nb)
                    if s.normalizer() > 0:
                        return
                    s.set_bounds(old)
            # fallback: the belief had no mass consistent with the hit
            cands = [jj for jj, s in enumerate(self.slots) if s.alive]
            j = max(cands, key=lambda jj: self.slots[jj].raw_density(x, y))
            ws = self.model.workspace
            s = self.slots[j]
            s.masks = []
            s.set_bounds((max(ws.x[0], square[0]), min(ws.x[1], square[1]),
                          max(ws.y[0], square[2]), min(ws.y[1], square[3])))
            return
        if isinstance(action, PickAndPlace):
            if not isinstance(obs, GraspObs):
                raise TypeError(f"PickAndPlace needs a GraspObs, got {obs!r}")
            if obs.success:
                j = self._best_slot(x, y)
                if j is None:  # no slot had density at q: take the highest unmasked Gaussian density
                    j = max((jj for jj, s in enumerate(self.slots) if s.alive),
                            key=lambda jj: self.slots[jj].raw_density(x, y))
                self.slots[j].alive = False
                for s in self.slots:
                    if s.alive:
                        s.add_mask(_rect(x, y, hx, hy))
            else:
                tx, ty = self.model.grasp_tol_half
                for s in alive:
                    s.add_mask(_rect(x, y, tx, ty))
            return
        raise TypeError(f"unknown action {action!r}")

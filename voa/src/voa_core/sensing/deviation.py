"""Deviation-aware assistance (spec 03): the D prior of E1, `check` (E3), `calib` (E4) and the D-only belief.

Planar D = (dx, dy, dpsi): a point x is reported as D . x = R(dpsi) x + (dx, dy), rotation about the world origin (the
Helper base, spec 02 T1). Arrays of deviations are (M, 3) = (dx, dy, dpsi) in m, m, rad.

The D-only belief (`DevBelief`) is the Gaussian prior N(0, diag(st^2, st^2, sy^2)) times the likelihoods of the checks
taken since the last reset (calib). A check observes z = D . p_ref + nu, nu ~ N(0, s_c^2 I).
Given dpsi the check model is linear in t, so (spec 03 section 6, D29):
- p(dpsi | checks) is 1-D: sampled by importance resampling of a pool of prior draws, weighted by the t-marginal
  N(rbar(dpsi); 0, (st^2 + s_c^2 / K) I), rbar = mean_k (z_k - R(dpsi) p_ref);
- t | dpsi, checks ~ N(m, v I), v = 1 / (1 / st^2 + K / s_c^2), m = v K rbar / s_c^2 (exact).
A zero prior std pins that coordinate at 0 (point mass), so sigma_D = 0 is exactly D = I.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

_LABEL = re.compile(r"^St(?P<t>[0-9.]+(?:e-?[0-9]+)?)y(?P<y>[0-9.]+(?:e-?[0-9]+)?)$")


# ---------------------------------------------------------------- actions and observations


@dataclass(frozen=True)
class Check:
    """The Helper observes a known reference point (a_check). Not an Actor motion.
    `index` k selects aware.check.ref_points[k] (spec 09 2b); 0 = p_ref (the legacy check)."""

    index: int = 0


@dataclass(frozen=True)
class CheckObs:
    point: tuple[float, float]  # reported position of p_ref (world frame)


@dataclass(frozen=True)
class Calib:
    """Re-measure the Actor-Helper transform from fiducials on the Actor base (a_calib). Not an Actor motion."""


@dataclass(frozen=True)
class CalibObs:
    """calib returns nothing the Actor uses beyond the reset itself."""


# ---------------------------------------------------------------- labels and the E1 prior


def sigma_label(sigma_t: float, sigma_yaw_deg: float) -> str:
    """Level label of spec 03 (D26): St<sigma_t in m>y<sigma_psi in deg>, e.g. St0.02y0."""
    return f"St{sigma_t:g}y{sigma_yaw_deg:g}"


def is_sigma_label(label: str) -> bool:
    return bool(_LABEL.match(label))


def parse_sigma_label(label: str) -> tuple[float, float]:
    """(sigma_t in m, sigma_psi in deg)."""
    m = _LABEL.match(label)
    if not m:
        raise ValueError(f"not a spec 03 sigma_D label: {label!r}")
    return float(m["t"]), float(m["y"])


def planar_matrix(d) -> np.ndarray:
    """4 x 4 homogeneous matrix of one planar deviation (dx, dy, dpsi)."""
    from voa_core.sensing.camera import planar_deviation
    return planar_deviation(float(d[0]), float(d[1]), float(d[2]))


def deviation_e1(label: str, seed: int) -> np.ndarray:
    """The true deviation of episode `seed` at level `label` (E1): dx, dy ~ N(0, st^2), dpsi ~ N(0, sy^2), from one
    standard normal triple of the episode's `deviation` stream (the same triple at every level)."""
    from voa_core.experiments.seeding import stream_rng
    st, sy = parse_sigma_label(label)
    xi = stream_rng(seed, "deviation").standard_normal(3)
    return planar_matrix((st * xi[0] + 0.0, st * xi[1] + 0.0, np.deg2rad(sy) * xi[2] + 0.0))  # + 0.0: no -0.0


def calib_residual(seed: int, sigma_t: float, sigma_yaw_rad: float) -> np.ndarray:
    """The true residual after calib (E4), from the episode's `calib` stream: delta ~ N(0, Sigma_calib)."""
    from voa_core.experiments.seeding import stream_rng
    xi = stream_rng(seed, "calib").standard_normal(3)
    return planar_matrix((sigma_t * xi[0] + 0.0, sigma_t * xi[1] + 0.0, sigma_yaw_rad * xi[2] + 0.0))


# ---------------------------------------------------------------- vectorized planar algebra


def rot(psi: np.ndarray) -> np.ndarray:
    """(..., 2, 2) rotation matrices."""
    c, s = np.cos(psi), np.sin(psi)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def dev_apply(dev: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """D_i . x for dev (M, 3) and pts (M, K, 2) or (K, 2) -> (M, K, 2)."""
    r = rot(dev[:, 2])  # (M, 2, 2)
    pts = np.broadcast_to(pts, (len(dev),) + pts.shape[-2:]) if pts.ndim == 2 else pts
    return np.einsum("mij,mkj->mki", r, pts) + dev[:, None, :2]


def dev_inverse_apply(dev: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """D_i^{-1} . z = R^T (z - t), for dev (M, 3) and pts (K, 2) or (M, K, 2) -> (M, K, 2)."""
    r = rot(dev[:, 2])
    pts = np.broadcast_to(pts, (len(dev),) + pts.shape[-2:]) if pts.ndim == 2 else pts
    return np.einsum("mji,mkj->mki", r, pts - dev[:, None, :2])


# ---------------------------------------------------------------- the D-only belief


@dataclass(frozen=True)
class DevBelief:
    """N(0, diag(st^2, st^2, sy^2)) x prod_k N(z_k; D . p_ref, s_c^2 I) (module docstring)."""

    sigma_t: float  # m
    sigma_yaw: float  # rad
    p_ref: tuple[float, float]
    check_std: float  # s_c, m
    checks: tuple[tuple[float, float], ...] = field(default=())
    pool: int = 20000  # 1-D importance pool for dpsi (implementation choice, config adaptive/aware.yaw_pool)
    # spec 09 2b: the reference point of each check (world frame, m). Empty = every check at p_ref (the legacy meaning).
    check_points: tuple[tuple[float, float], ...] = field(default=())

    @property
    def point_mass(self) -> bool:
        return self.sigma_t == 0.0 and self.sigma_yaw == 0.0

    def with_check(self, z, point=None) -> "DevBelief":
        """Add the measurement z of `point` (None = p_ref). The legacy path (all checks at p_ref) keeps
        `check_points` empty, so its arithmetic is unchanged."""
        zz = ((float(z[0]), float(z[1])),)
        pt = None if point is None else (float(point[0]), float(point[1]))
        if not self.check_points and (pt is None or pt == tuple(float(v) for v in self.p_ref)):
            return DevBelief(self.sigma_t, self.sigma_yaw, self.p_ref, self.check_std, self.checks + zz, self.pool)
        cp = self.check_points or tuple(tuple(float(v) for v in self.p_ref) for _ in self.checks)
        pt = tuple(float(v) for v in self.p_ref) if pt is None else pt
        return DevBelief(self.sigma_t, self.sigma_yaw, self.p_ref, self.check_std, self.checks + zz, self.pool, cp + (pt,))

    @property
    def coincident(self) -> bool:
        """True when every check measured the same point (then the legacy one-point formulas are exact)."""
        return len(set(self.check_points)) <= 1

    def _common_point(self):
        return self.check_points[0] if self.check_points else self.p_ref

    def _rbar(self, psi: np.ndarray) -> np.ndarray:
        """(M, 2) mean check residual given dpsi."""
        if not self.coincident:
            return self._residuals(psi).mean(axis=1)
        z = np.array(self.checks, float)
        p = np.array(self._common_point(), float)
        return z.mean(axis=0)[None, :] - np.einsum("mij,j->mi", rot(psi), p)

    def _residuals(self, psi: np.ndarray) -> np.ndarray:
        """(M, K, 2) residuals r_k(psi) = z_k - R(psi) p_k (spec 09 2b, distinct points)."""
        z = np.array(self.checks, float)
        p = np.array(self.check_points, float)
        return z[None, :, :] - np.einsum("mij,kj->mki", rot(psi), p)

    def psi_log_weights(self, psi: np.ndarray) -> np.ndarray:
        """Log weight of each dpsi in the importance pool: the exact marginal p(checks | dpsi) up to a constant."""
        k = len(self.checks)
        s2 = self.check_std ** 2
        if self.coincident:
            return -0.5 * np.sum(self._rbar(psi) ** 2, axis=1) / (self.sigma_t ** 2 + s2 / k)
        r = self._residuals(psi)
        if self.sigma_t == 0:
            return -0.5 * np.sum(r ** 2, axis=(1, 2)) / s2
        rb = r.mean(axis=1)
        return (-0.5 * np.sum(rb ** 2, axis=1) / (self.sigma_t ** 2 + s2 / k)
                - 0.5 * np.sum((r - rb[:, None, :]) ** 2, axis=(1, 2)) / s2)

    def psi_pool_ess(self, rng: np.random.Generator) -> float:
        """Diagnostic (spec 09 D4): effective sample size 1 / sum w^2 of the dpsi importance pool, on its own rng."""
        if self.sigma_yaw == 0 or not self.checks:
            return float("nan")
        pool = self.sigma_yaw * rng.standard_normal(self.pool)
        lw = self.psi_log_weights(pool)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        return float(1.0 / np.sum(w ** 2))

    def sample(self, m: int, rng: np.random.Generator) -> np.ndarray:
        """m exact draws (up to the 1-D pool) of (dx, dy, dpsi). Consumes no randomness for a point mass."""
        if self.point_mass:
            return np.zeros((m, 3))
        if not self.coincident:
            return self._sample_points(m, rng)
        k = len(self.checks)
        s2 = self.check_std ** 2
        if k == 0:
            out = np.zeros((m, 3))
            if self.sigma_yaw > 0:
                out[:, 2] = self.sigma_yaw * rng.standard_normal(m)
            if self.sigma_t > 0:
                out[:, :2] = self.sigma_t * rng.standard_normal((m, 2))
            return out
        if self.sigma_yaw > 0:
            pool = self.sigma_yaw * rng.standard_normal(max(self.pool, m))
            rb = self._rbar(pool)
            var = self.sigma_t ** 2 + s2 / k
            lw = -0.5 * np.sum(rb ** 2, axis=1) / var
            w = np.exp(lw - lw.max())
            psi = pool[rng.choice(len(pool), size=m, p=w / w.sum())]
        else:
            psi = np.zeros(m)
        out = np.zeros((m, 3))
        out[:, 2] = psi
        if self.sigma_t > 0:
            v = 1.0 / (1.0 / self.sigma_t ** 2 + k / s2)
            mean = v * k * self._rbar(psi) / s2
            out[:, :2] = mean + np.sqrt(v) * rng.standard_normal((m, 2))
        return out

    def _sample_points(self, m: int, rng: np.random.Generator) -> np.ndarray:
        """Spec 09 2b: the exact sampler for checks at distinct points. Same random draws, in the same order, as the
        one-point sampler: the dpsi pool, the resampling choice, then t | dpsi."""
        k = len(self.checks)
        s2 = self.check_std ** 2
        if self.sigma_yaw > 0:
            pool = self.sigma_yaw * rng.standard_normal(max(self.pool, m))
            lw = self.psi_log_weights(pool)
            w = np.exp(lw - lw.max())
            psi = pool[rng.choice(len(pool), size=m, p=w / w.sum())]
        else:
            psi = np.zeros(m)
        out = np.zeros((m, 3))
        out[:, 2] = psi
        if self.sigma_t > 0:
            v = 1.0 / (1.0 / self.sigma_t ** 2 + k / s2)
            mean = v * k * self._rbar(psi) / s2
            out[:, :2] = mean + np.sqrt(v) * rng.standard_normal((m, 2))
        return out

    def log_density(self, dev: np.ndarray) -> np.ndarray:
        """Unnormalized log density (M,) on the free coordinates (a coordinate with zero prior std must stay 0)."""
        lp = np.zeros(len(dev))
        if self.sigma_t > 0:
            lp -= 0.5 * np.sum(dev[:, :2] ** 2, axis=1) / self.sigma_t ** 2
        if self.sigma_yaw > 0:
            lp -= 0.5 * dev[:, 2] ** 2 / self.sigma_yaw ** 2
        if self.checks and not self.check_points:
            pred = dev_apply(dev, np.array([self.p_ref], float))[:, 0]  # (M, 2)
            for z in self.checks:
                lp -= 0.5 * np.sum((np.array(z) - pred) ** 2, axis=1) / self.check_std ** 2
        elif self.checks:  # spec 09 2b: predicted point D . p_k per check
            preds = dev_apply(dev, np.array(self.check_points, float))  # (M, K, 2)
            for i, z in enumerate(self.checks):
                lp -= 0.5 * np.sum((np.array(z) - preds[:, i]) ** 2, axis=1) / self.check_std ** 2
        return lp


def check_observation(deviation: np.ndarray, p_ref, check_std: float, rng: np.random.Generator) -> CheckObs:
    """z = D . p_ref + nu (E3), D a 4 x 4 matrix."""
    from voa_core.sensing.camera import apply_deviation
    z = apply_deviation(deviation, np.array([p_ref], float))[0] + check_std * rng.standard_normal(2)
    return CheckObs((float(z[0]), float(z[1])))


def displacement_std_at(dev: np.ndarray, point, weights: np.ndarray | None = None) -> float:
    """sqrt of the largest eigenvalue of the covariance of D . c - c over the deviation samples (spec 03 D33)."""
    c = np.array([point], float)
    d = dev_apply(dev, c)[:, 0] - c[0]
    w = np.full(len(d), 1.0 / len(d)) if weights is None else weights / weights.sum()
    mu = w @ d
    cov = (d - mu).T @ ((d - mu) * w[:, None])
    return float(np.sqrt(max(np.linalg.eigvalsh(cov).max(), 0.0)))


def dev_summary(dev: np.ndarray, centre, weights: np.ndarray | None = None) -> dict:
    """Posterior mean and std of (dx, dy, dpsi) and the displacement std at the workspace centre (logged, spec 03)."""
    w = np.full(len(dev), 1.0 / len(dev)) if weights is None else weights / weights.sum()
    mu = w @ dev
    sd = np.sqrt(np.maximum(w @ (dev - mu) ** 2, 0.0))
    return {"mean": [float(v) for v in mu], "std": [float(v) for v in sd],
            "centre_std": displacement_std_at(dev, centre, w)}


def dev_uncertainty(dev: np.ndarray, centre, weights: np.ndarray | None = None) -> dict:
    """Spec 09 2c (change C): uncertainty of the D belief represented by the samples `dev` (rows (dx [m], dy [m],
    dpsi [rad])) with `weights`. Pure, no RNG, no in-place change of the inputs.

    u: displacement std at the workspace centre [m], bit-identical to `dev_summary(...)["centre_std"]`;
    c: [cxx, cxy, cyy] [m^2], the weighted covariance of D . p_ctr - p_ctr;
    s: [sd_dx, sd_dy, sd_dpsi] [m, m, rad], bit-identical to `dev_summary(...)["std"]`."""
    w = np.full(len(dev), 1.0 / len(dev)) if weights is None else weights / weights.sum()
    mu = w @ dev
    sd = np.sqrt(np.maximum(w @ (dev - mu) ** 2, 0.0))
    c = np.array([centre], float)
    d = dev_apply(dev, c)[:, 0] - c[0]
    wn = w / w.sum()  # the same double normalisation as displacement_std_at
    dmu = wn @ d
    cov = (d - dmu).T @ ((d - dmu) * wn[:, None])
    return {"u": displacement_std_at(dev, centre, w), "c": [float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])],
            "s": [float(v) for v in sd]}


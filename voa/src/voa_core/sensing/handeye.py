"""Hand-eye deviation (spec 04, F4), the binary check (F1) and the hand-eye D-only belief.

Parameters per deviation (arrays (M, 6)): (dx, dy, dpsi, r_roll, r_tilt, r_pan), in m, m, rad, rad, rad, rad. The first three
are the spec 03 planar base part (rotation about the world origin = the Helper base, then translation); the last three are
a rotation of the camera about its centre c, expressed in the camera frame (roll about the optical axis c -> w, tilt about the
horizontal axis perpendicular to it, pan about the third axis). RGB-D projection: a table point p is reported as the (x, y)
of c + R_cam((R(dpsi) p + t, 0) - c). On the table (z = 0) this is exactly affine, z = A p + b (module function `affine`).

The 4 x 4 `deviation` matrix of the env holds A in [:2, :2] and b in [:2, 3], so the spec 02 camera code (apply_deviation,
np.linalg.inv) is unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.special import chndtr

_LABEL = re.compile(r"^He(?P<s>[0-9.]+(?:e-?[0-9]+)?)(?:p(?P<p>[0-9.]+(?:e-?[0-9]+)?)|j(?P<j>[0-9]+))?$")  # spec 05: p<p>;
# prompt 11 F1: j<j> = exactly j jumps since the last calibration (D57)


# ---------------------------------------------------------------- actions and observations


@dataclass(frozen=True)
class CheckTest:
    """Binary check (F1): the Helper measures p_ref and reports pass iff ||z - p_ref|| <= theta_check."""


@dataclass(frozen=True)
class CheckTestObs:
    passed: bool


# ---------------------------------------------------------------- labels


def he_label(s: float) -> str:
    return f"He{s:g}"


def is_he_label(label: str) -> bool:
    return bool(_LABEL.match(label))


def parse_he_label(label: str) -> float:
    """The scale s of He<s> (spec 04) or He<s>p<p> (spec 05 jump label)."""
    m = _LABEL.match(label)
    if not m:
        raise ValueError(f"not a spec 04 hand-eye label: {label!r}")
    return float(m["s"])


def parse_jump_p(label: str) -> float | None:
    """The jump probability p of a spec 05 label He<s>p<p>, None for a spec 04 label He<s>."""
    m = _LABEL.match(label)
    if not m:
        raise ValueError(f"not a spec 04 hand-eye label: {label!r}")
    return None if m["p"] is None else float(m["p"])


def parse_jump_j(label: str) -> int | None:
    """The jump count j of a prompt 11 label He<s>j<j> (D57), None otherwise."""
    m = _LABEL.match(label)
    if not m:
        raise ValueError(f"not a spec 04 hand-eye label: {label!r}")
    return None if m["j"] is None else int(m["j"])


# ---------------------------------------------------------------- geometry


@dataclass(frozen=True)
class HandEyeGeometry:
    centre: tuple[float, float, float]  # camera centre c (world frame, m)
    aim: tuple[float, float]  # the table point on the optical axis (the workspace centre)

    @property
    def axes(self) -> np.ndarray:
        """(3, 3) rows: e_roll (optical axis), e_tilt (horizontal, perpendicular to it), e_pan = e_tilt x e_roll."""
        c = np.array(self.centre, float)
        o = np.array([self.aim[0], self.aim[1], 0.0]) - c
        o /= np.linalg.norm(o)
        t = np.cross(o, [0.0, 0.0, 1.0])
        t /= np.linalg.norm(t)
        return np.stack([o, t, np.cross(t, o)])


def geometry_from_config(he, lab) -> HandEyeGeometry:
    ws = lab.workspace
    aim = (0.5 * (ws.x[0] + ws.x[1]), 0.5 * (ws.y[0] + ws.y[1]))
    return HandEyeGeometry(tuple(float(v) for v in he.camera_centre), aim)


def rodrigues(w: np.ndarray) -> np.ndarray:
    """(M, 3) rotation vectors -> (M, 3, 3) rotation matrices."""
    th = np.linalg.norm(w, axis=1)
    k = np.zeros_like(w)
    nz = th > 0
    k[nz] = w[nz] / th[nz, None]
    kx = np.zeros((len(w), 3, 3))
    kx[:, 0, 1], kx[:, 0, 2] = -k[:, 2], k[:, 1]
    kx[:, 1, 0], kx[:, 1, 2] = k[:, 2], -k[:, 0]
    kx[:, 2, 0], kx[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], (1.0 - np.cos(th))[:, None, None]
    return np.eye(3)[None] + s * kx + c * (kx @ kx)


def camera_rotation(geom: HandEyeGeometry, dev: np.ndarray) -> np.ndarray:
    """(M, 3, 3) R_cam of each deviation (camera-frame angles mapped to world axes)."""
    return rodrigues(dev[:, 3:6] @ geom.axes)


def affine(geom: HandEyeGeometry, dev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A (M, 2, 2), b (M, 2)) of z = A p + b for table points (exact)."""
    dev = np.atleast_2d(np.asarray(dev, float))
    rc = camera_rotation(geom, dev)
    m = rc[:, :2, :2]
    c, s = np.cos(dev[:, 2]), np.sin(dev[:, 2])
    rb = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    cc = np.array(geom.centre, float)
    a = m @ rb
    b = np.einsum("mij,mj->mi", m, dev[:, :2]) + cc[:2] - (rc @ cc)[:, :2]
    return a, b


def report_3d(geom: HandEyeGeometry, dev, p) -> np.ndarray:
    """The 3-D point c + R_cam((R p + t, 0) - c) for one deviation (6,) and table points (K, 2) (test reference)."""
    dev = np.asarray(dev, float)
    p = np.atleast_2d(np.asarray(p, float))
    c, s = np.cos(dev[2]), np.sin(dev[2])
    q = p @ np.array([[c, -s], [s, c]]).T + dev[:2]
    q3 = np.column_stack([q, np.zeros(len(q))])
    rc = camera_rotation(geom, dev[None])[0]
    cc = np.array(geom.centre, float)
    return cc + (q3 - cc) @ rc.T


def he_apply(geom, dev: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """D_i . x for dev (M, 6) and pts (K, 2) or (M, K, 2) -> (M, K, 2)."""
    a, b = affine(geom, dev)
    pts = np.broadcast_to(pts, (len(dev),) + pts.shape[-2:]) if pts.ndim == 2 else pts
    return np.einsum("mij,mkj->mki", a, pts) + b[:, None, :]


def he_inverse_apply(geom, dev: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """D_i^{-1} . z = A^{-1} (z - b) -> (M, K, 2)."""
    a, b = affine(geom, dev)
    ainv = np.linalg.inv(a)
    pts = np.broadcast_to(pts, (len(dev),) + pts.shape[-2:]) if pts.ndim == 2 else pts
    return np.einsum("mij,mkj->mki", ainv, pts - b[:, None, :])


def he_matrix(geom, d) -> np.ndarray:
    """4 x 4 table-plane matrix of one deviation (A in [:2, :2], b in [:2, 3])."""
    a, b = affine(geom, np.asarray(d, float)[None])
    out = np.eye(4)
    out[:2, :2] = a[0]
    out[:2, 3] = b[0]
    return out


class HandEyeMap:
    """The deviation map used by HandEyeParticleBelief (same interface as the planar functions of sensing/deviation.py)."""

    def __init__(self, geom: HandEyeGeometry):
        self.geom = geom
        self._last = (None, None, None)  # (dev bytes, A^-1, b): the MH moves re-evaluate the same D column many times

    def apply(self, dev, pts):
        return he_apply(self.geom, dev, pts)

    def inverse_apply(self, dev, pts):
        key = dev.tobytes()
        if key != self._last[0]:
            a, b = affine(self.geom, dev)
            self._last = (key, np.linalg.inv(a), b)
        _, ainv, b = self._last
        pts = np.broadcast_to(pts, (len(dev),) + pts.shape[-2:]) if pts.ndim == 2 else pts
        return np.einsum("mij,mkj->mki", ainv, pts - b[:, None, :])

    def matrix(self, d):
        return he_matrix(self.geom, d)


# ---------------------------------------------------------------- the prior (F5) and the true D


def unit_std(he) -> np.ndarray:
    """Per-component std at s = 1 (F5): (base t, base t, base yaw, cam, cam, cam)."""
    u = he.unit_sigma
    cam = 0.0 if he.base_only else np.deg2rad(u.cam_deg)  # spec 05: base-only, the camera part is exactly zero
    return np.array([u.base_t, u.base_t, np.deg2rad(u.base_yaw_deg)] + [cam] * 3)


def calib_std(exp) -> np.ndarray:
    """Residual std after calib (D40): spec 03 E4 on the base part, zero camera part."""
    c, he = exp.aware.calib, exp.handeye
    return np.array([c.sigma_t, c.sigma_t, np.deg2rad(c.sigma_yaw_deg)] + [np.deg2rad(he.calib_cam_deg)] * 3)


def deviation_he(exp, label: str, seed: int) -> np.ndarray:
    """True D params (6,) of episode `seed` at level `label`: one standard normal 6-vector of the `deviation` stream."""
    from voa_core.experiments.seeding import stream_rng
    s = parse_he_label(label)
    xi = stream_rng(seed, "deviation").standard_normal(6)
    if parse_jump_p(label) is not None:  # spec 05 section 3: residual + (jump with probability p)
        from voa_core.sensing.jump import jump_deviation
        return jump_deviation(exp, label, seed, s * unit_std(exp.handeye) * xi)
    if parse_jump_j(label) is not None:  # prompt 11 F1 (D57): residual + j jumps = residual + sqrt(j) x one draw
        from voa_core.sensing.jump import jump_count_deviation
        return jump_count_deviation(exp, label, seed, s * unit_std(exp.handeye) * xi)
    return s * unit_std(exp.handeye) * xi + 0.0


def calib_residual_he(exp, seed: int) -> np.ndarray:
    from voa_core.experiments.seeding import stream_rng
    xi = stream_rng(seed, "calib").standard_normal(6)
    return calib_std(exp) * xi + 0.0


# ---------------------------------------------------------------- the binary check


def p_pass(residual: np.ndarray, theta: float, s_c: float) -> np.ndarray:
    """P(||r + nu|| <= theta), nu ~ N(0, s_c^2 I_2), for residuals (M, 2): non-central chi-square with 2 dof."""
    lam = np.sum(np.asarray(residual, float) ** 2, axis=-1) / s_c ** 2
    return chndtr(theta ** 2 / s_c ** 2, 2.0, lam)


def check_test_observation(deviation: np.ndarray, p_ref, s_c: float, theta: float, rng) -> tuple[CheckTestObs, list]:
    """z = D . p_ref + nu; pass iff ||z - p_ref|| <= theta. Returns (obs, z) (z for the log only)."""
    from voa_core.sensing.camera import apply_deviation
    p = np.array([p_ref], float)
    z = apply_deviation(deviation, p)[0] + s_c * rng.standard_normal(2)
    return CheckTestObs(bool(np.linalg.norm(z - p[0]) <= theta)), [float(z[0]), float(z[1])]


# ---------------------------------------------------------------- the D-only belief


_POOL_CACHE: dict = {}
_POOL_CACHE_MAX = 64


@dataclass(frozen=True)
class HandEyeDevBelief:
    """Zero-mean Gaussian scale mixture over the 6 parameters x the likelihoods of the checks since the last reset.

    components: ((weight, std (6,)), ...); tests: pass/fail outcomes (binary check); estimates: measured z (estimator check).
    """

    geom: HandEyeGeometry
    components: tuple  # ((w, tuple std6), ...)
    p_ref: tuple[float, float]
    check_std: float
    theta: float
    pool: int
    tests: tuple[bool, ...] = field(default=())
    estimates: tuple[tuple[float, float], ...] = field(default=())

    @staticmethod
    def gaussian(geom, std, p_ref, check_std, theta, pool) -> "HandEyeDevBelief":
        return HandEyeDevBelief(geom, ((1.0, tuple(float(v) for v in std)),), tuple(p_ref), check_std, theta, pool)

    def _stds(self) -> np.ndarray:
        return np.array([c[1] for c in self.components], float)  # (C, 6)

    def _weights(self) -> np.ndarray:
        w = np.array([c[0] for c in self.components], float)
        return w / w.sum()

    @property
    def point_mass(self) -> bool:
        return bool(np.all(self._stds() == 0.0))

    @property
    def sigma_t(self) -> float:  # used by the ridge moves (shift iff the base translation is free)
        return float(self._stds()[:, 0].max())

    @property
    def sigma_yaw(self) -> float:
        return float(self._stds()[:, 2].max())

    @property
    def sigma_cam(self) -> float:
        return float(self._stds()[:, 3:].max())

    def with_test(self, passed: bool) -> "HandEyeDevBelief":
        return HandEyeDevBelief(self.geom, self.components, self.p_ref, self.check_std, self.theta, self.pool,
                                self.tests + (bool(passed),), self.estimates)

    def with_check(self, z) -> "HandEyeDevBelief":
        return HandEyeDevBelief(self.geom, self.components, self.p_ref, self.check_std, self.theta, self.pool,
                                self.tests, self.estimates + ((float(z[0]), float(z[1])),))

    def reset(self, std) -> "HandEyeDevBelief":
        return HandEyeDevBelief.gaussian(self.geom, std, self.p_ref, self.check_std, self.theta, self.pool)

    # -- likelihoods
    def residual(self, dev: np.ndarray) -> np.ndarray:
        p = np.array([self.p_ref], float)
        return he_apply(self.geom, dev, p)[:, 0] - p[0]

    def log_check_lik(self, dev: np.ndarray) -> np.ndarray:
        lp = np.zeros(len(dev))
        if not self.tests and not self.estimates:
            return lp
        r = self.residual(dev)
        if self.tests:
            pp = p_pass(r, self.theta, self.check_std)
            n_pass = sum(self.tests)
            n_fail = len(self.tests) - n_pass
            with np.errstate(divide="ignore"):
                if n_pass:
                    lp = lp + n_pass * np.log(pp)
                if n_fail:
                    lp = lp + n_fail * np.log1p(-pp)
        for z in self.estimates:
            lp = lp - 0.5 * np.sum((r + np.array(self.p_ref) - np.array(z)) ** 2, axis=1) / self.check_std ** 2
        return lp

    def log_prior(self, dev: np.ndarray) -> np.ndarray:
        """log of the mixture density on the free coordinates. A zero-std coordinate is a point mass at 0: components
        with more point-mass coordinates that hold dominate (exact for density ratios between points with the same
        zero pattern, which is all the MCMC moves need)."""
        stds, w = self._stds(), self._weights()
        dev = np.atleast_2d(dev)
        out = np.full(len(dev), -np.inf)
        best_pm = np.full(len(dev), -1)
        terms = []
        for k in range(len(stds)):
            free = stds[k] > 0
            ok = np.all(dev[:, ~free] == 0.0, axis=1)
            lp = (np.log(w[k]) - 0.5 * np.sum((dev[:, free] / stds[k][free]) ** 2, axis=1)
                  - np.sum(np.log(stds[k][free])))
            terms.append((int((~free).sum()), np.where(ok, lp, -np.inf), ok))
        for npm, lp, ok in terms:
            best_pm = np.where(ok, np.maximum(best_pm, npm), best_pm)
        for npm, lp, ok in terms:
            use = ok & (npm == best_pm)
            out = np.where(use, np.logaddexp(out, lp), out)
        return out

    def log_density(self, dev: np.ndarray) -> np.ndarray:
        return self.log_prior(dev) + self.log_check_lik(dev)

    # -- sampling
    def sample_prior(self, m: int, rng) -> np.ndarray:
        stds, w = self._stds(), self._weights()
        k = rng.choice(len(stds), size=m, p=w) if len(stds) > 1 else np.zeros(m, int)
        return stds[k] * rng.standard_normal((m, 6))

    def _proposal(self, m, rng):
        """Draws and log importance weights (target / proposal, up to a constant)."""
        if not self.estimates:  # prior draws, weights = binary check likelihoods
            d = self.sample_prior(m, rng)
            return d, self.log_check_lik(d)
        # D41: estimator check: linearized Gaussian posterior per component as the proposal (mixture), exact weights
        stds, w = self._stds(), self._weights()
        jac = _residual_jacobian(self)  # (2, 6)
        zbar = np.mean(np.array(self.estimates), axis=0) - np.array(self.p_ref)
        ne = len(self.estimates)
        mus, covs, logev = [], [], []
        for k in range(len(stds)):
            p0 = np.diag(stds[k] ** 2)
            s = jac @ p0 @ jac.T + (self.check_std ** 2 / ne) * np.eye(2)
            g = p0 @ jac.T @ np.linalg.inv(s)
            mus.append(g @ zbar)
            covs.append(p0 - g @ jac @ p0)
            logev.append(np.log(w[k]) - 0.5 * zbar @ np.linalg.solve(s, zbar) - 0.5 * np.log(np.linalg.det(s)))
        logev = np.array(logev)
        pw = np.exp(logev - logev.max())
        pw /= pw.sum()
        comp = rng.choice(len(stds), size=m, p=pw) if len(stds) > 1 else np.zeros(m, int)
        d = np.zeros((m, 6))
        lq = np.full(m, -np.inf)
        chol = []
        for k in range(len(stds)):
            free = stds[k] > 0
            c = np.zeros((6, 6))
            c[np.ix_(free, free)] = np.linalg.cholesky(covs[k][np.ix_(free, free)] + 1e-18 * np.eye(int(free.sum())))
            chol.append(c)
            rows = comp == k
            d[rows] = mus[k] + rng.standard_normal((int(rows.sum()), 6)) @ c.T
        for k in range(len(stds)):  # mixture proposal density (same zero pattern logic as the prior, single-pattern case)
            free = stds[k] > 0
            cf = covs[k][np.ix_(free, free)]
            diff = d[:, free] - mus[k][free]
            sol = np.linalg.solve(cf + 1e-18 * np.eye(int(free.sum())), diff.T).T
            lk = np.log(pw[k]) - 0.5 * np.sum(diff * sol, axis=1) - 0.5 * np.log(np.linalg.det(cf))
            lq = np.logaddexp(lq, lk)
        return d, self.log_density(d) - lq

    def _pool(self):
        """(draws, cumulative weights, ESS) of the importance pool of this belief state (D41): a deterministic function of
        the state (fixed seed 0), computed once per process and cached, kept only where the weight is non-negligible."""
        key = self
        hit = _POOL_CACHE.get(key)
        if hit is not None:
            return hit
        d, lw = self._proposal(self.pool, np.random.default_rng(0))
        ok = np.isfinite(lw)
        if not ok.any():
            raise ValueError("hand-eye D belief: every pool draw has zero check likelihood")
        w = np.exp(np.where(ok, lw - lw[ok].max(), -np.inf))
        w /= w.sum()
        ess = float(1.0 / np.sum(w ** 2))
        keep = w > 1e-12
        d, w = d[keep], w[keep] / w[keep].sum()
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        while len(_POOL_CACHE) >= _POOL_CACHE_MAX:
            _POOL_CACHE.pop(next(iter(_POOL_CACHE)))
        _POOL_CACHE[key] = (d, cdf, ess)
        return d, cdf, ess

    def sample(self, m: int, rng, return_ess: bool = False):
        """m draws of the D-only belief. No randomness for a point mass; exact for a mixture without checks; otherwise
        m draws (with `rng`) from the cached importance pool of this state."""
        if self.point_mass:
            out = np.zeros((m, 6))
            return (out, float(m)) if return_ess else out
        if not self.tests and not self.estimates:
            out = self.sample_prior(m, rng)
            return (out, float(m)) if return_ess else out
        d, cdf, ess = self._pool()
        out = d[cdf.searchsorted(rng.random(m), side="right").clip(0, len(d) - 1)]
        return (out, ess) if return_ess else out

    def p_pass_marginal(self, n: int, rng) -> float:
        """P(pass) under the current belief (Monte Carlo, n draws)."""
        d = self.sample(n, rng)
        return float(np.mean(p_pass(self.residual(d), self.theta, self.check_std)))


def _residual_jacobian(b: HandEyeDevBelief, eps: float = 1e-6) -> np.ndarray:
    """(2, 6) d r / d D at D = 0 (central differences)."""
    e = np.eye(6) * eps
    rp = b.residual(e)
    rm = b.residual(-e)
    return ((rp - rm) / (2 * eps)).T


def make_dev_prior(exp, lab, label: str) -> HandEyeDevBelief:
    """The Actor's D prior at level `label` (well specified, F5)."""
    he = exp.handeye
    s = parse_he_label(label)
    if parse_jump_p(label) is not None:  # spec 05: the matching mixture (1 - p) N(0, Sigma_c) + p N(0, Sigma_c + Sigma_L)
        from voa_core.sensing.jump import single_task_mixture
        return mixture_prior(exp, lab, single_task_mixture(exp, label))
    if parse_jump_j(label) is not None:  # prompt 11 F1 (D57): the j-th component of the sequence mixture
        from voa_core.sensing.jump import component_std
        return mixture_prior(exp, lab, ((1.0, tuple(component_std(exp, s, parse_jump_j(label)))),))
    return HandEyeDevBelief.gaussian(geometry_from_config(he, lab), s * unit_std(he), exp.aware.check.p_ref,
                                     exp.aware.check.pos_std, he.check_test.theta, he.belief.dev_pool)


def mixture_prior(exp, lab, components) -> HandEyeDevBelief:
    he = exp.handeye
    return HandEyeDevBelief(geometry_from_config(he, lab), tuple((float(w), tuple(float(v) for v in s))
                                                                 for w, s in components),
                            tuple(exp.aware.check.p_ref), exp.aware.check.pos_std, he.check_test.theta,
                            he.belief.dev_pool)

"""Helper camera model with an extrinsic deviation D (spec 02, section 6.2).

Convention (CLAUDE.md): a detection of an object at true position p (Actor/world frame) is reported as
z = D · p + nu, nu ~ N(0, s^2 I), where D is the true deviation of the Helper channel (a 4 x 4 homogeneous matrix,
`deviation`). The prototype uses planar deviations (dx, dy, dyaw), rotation about the world z axis through the world
origin (the Helper base). For an isotropic nu this is the same as generating in the Helper frame and mapping through the
true transform. A belief that assumes a deviation D_a (D_a = I for `trusting`, D_a = D for `oracle`) evaluates
g(z | x) = N(z; D_a · x, s^2 I) = N(D_a^{-1} z; x, s^2 I) (rigid D_a preserves the isotropic Gaussian).

Detections are an unordered set. `detection_likelihood` marginalizes over every association hypothesis (each detection
is one distinct object or a false positive; each detectable object that is not matched was missed), the standard
multi-object likelihood up to a state-independent constant:
    p(Z | X) ∝ sum_theta  prod_{j missed} p_miss  prod_{(k, j) matched} (1 - p_miss) g(z_k | x_j)  prod_{k false} lambda / A
with lambda = fp_rate and A the FOV area. `association="map"` keeps the best hypothesis only (a Hungarian-style hard
association). An object is detectable iff it is alive and inside the FOV.

`sample_query_posterior` draws exact samples of  trunc_prior(X) · 1[spacing] · p(Z | X)  for a query taken before any
other observation: hypotheses are drawn from their analytic marginal under the Gaussian prior truncated to the
workspace (`association_posterior`), then positions from the truncated Gaussian products (missed objects from the
truncated prior), then configurations violating the spacing are rejected (exact: spacing is an indicator factor).
Restriction: FOV must contain the workspace (then every object is detectable).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_ndtr, ndtr, ndtri

from voa_core.belief.model import pairwise_min_distance


@dataclass(frozen=True)
class CameraModel:
    fov: tuple[float, float, float, float]  # xmin, xmax, ymin, ymax in the world frame [verify]
    pos_std: float  # s, m [verify]
    p_miss: float  # per detectable object [verify]
    fp_rate: float  # expected false positives per image, uniform in the FOV (default 0)

    @property
    def fov_area(self) -> float:
        return (self.fov[1] - self.fov[0]) * (self.fov[3] - self.fov[2])

    def in_fov(self, pos: np.ndarray) -> np.ndarray:
        f = self.fov
        return (pos[..., 0] >= f[0]) & (pos[..., 0] <= f[1]) & (pos[..., 1] >= f[2]) & (pos[..., 1] <= f[3])


@dataclass(frozen=True)
class Query:
    """The Helper observation action (query). Not an Actor motion."""


@dataclass(frozen=True)
class DetectionObs:
    points: tuple[tuple[float, float], ...]  # reported detections (world frame), unordered

    def array(self) -> np.ndarray:
        return np.array(self.points, dtype=float).reshape(-1, 2)


# ---------------------------------------------------------------- deviations


def planar_deviation(dx: float, dy: float, dyaw: float) -> np.ndarray:
    """4 x 4 homogeneous transform: rotation dyaw about world z (through the origin), then translation (dx, dy)."""
    c, s = np.cos(dyaw), np.sin(dyaw)
    d = np.eye(4)
    d[:2, :2] = [[c, -s], [s, c]]
    d[0, 3], d[1, 3] = dx, dy
    return d


def apply_deviation(deviation: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply the planar part of a homogeneous transform to points (..., 2)."""
    return pts @ deviation[:2, :2].T + deviation[:2, 3]


def deviation_for_level(label: str, seed: int) -> np.ndarray:
    """The true deviation of episode `seed` at sweep level `label` (spec 02, section 4; T1, T5).

    The magnitude is the level; the direction comes from the episode's `deviation` stream: one angle ~ U(0, 2 pi) for a
    translation and one sign for a yaw. Both are drawn at every level, so a seed has the same direction at every
    magnitude, and the objects (stream `world`) never depend on the deviation."""
    from voa_core.config import parse_deviation_label
    from voa_core.experiments.seeding import stream_rng
    from voa_core.sensing.deviation import deviation_e1, is_sigma_label
    if is_sigma_label(label):  # spec 03 E1: D sampled from the Actor's prior at this sigma_D level
        return deviation_e1(label, seed)
    rng = stream_rng(seed, "deviation")
    phi = rng.uniform(0.0, 2 * np.pi)
    sign = 1.0 if rng.uniform() < 0.5 else -1.0
    kind, value = parse_deviation_label(label)
    if kind == "t":
        return planar_deviation(value * np.cos(phi), value * np.sin(phi), 0.0)
    return planar_deviation(0.0, 0.0, sign * np.deg2rad(value))


def deviation_params(deviation: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, dyaw) of a planar homogeneous transform."""
    return float(deviation[0, 3]), float(deviation[1, 3]), float(np.arctan2(deviation[1, 0], deviation[0, 0]))


def camera_model(cfg, workspace) -> CameraModel:
    """CameraModel from config (assist.camera); fov None = the workspace."""
    fov = cfg.fov if cfg.fov is not None else (workspace.x[0], workspace.x[1], workspace.y[0], workspace.y[1])
    return CameraModel(fov=tuple(float(v) for v in fov), pos_std=cfg.pos_std, p_miss=cfg.p_miss, fp_rate=cfg.fp_rate)


# ---------------------------------------------------------------- generation


def detect_with_truth(positions: np.ndarray, deviation: np.ndarray, cam: CameraModel,
                      rng: np.random.Generator) -> tuple[DetectionObs, tuple[int, ...]]:
    """One camera image of the objects at `positions` (n, 2), reported through the true deviation, and the true
    association: for each reported detection, the index of the object it came from (-1 = false positive). Ground
    truth for the log only."""
    p = np.asarray(positions, float).reshape(-1, 2)
    seen = cam.in_fov(p) & (rng.uniform(size=len(p)) >= cam.p_miss)
    z = apply_deviation(deviation, p[seen]) + cam.pos_std * rng.standard_normal((int(seen.sum()), 2))
    k = rng.poisson(cam.fp_rate) if cam.fp_rate > 0 else 0
    fp = np.column_stack([rng.uniform(cam.fov[0], cam.fov[1], k), rng.uniform(cam.fov[2], cam.fov[3], k)])
    perm = rng.permutation(len(z) + k)
    allz = np.concatenate([z, fp])[perm]
    src = np.concatenate([np.nonzero(seen)[0], np.full(k, -1)])[perm]
    return DetectionObs(tuple((float(a), float(b)) for a, b in allz)), tuple(int(v) for v in src)


def detect(positions: np.ndarray, deviation: np.ndarray, cam: CameraModel, rng: np.random.Generator) -> DetectionObs:
    """One camera image (see detect_with_truth), without the association."""
    return detect_with_truth(positions, deviation, cam, rng)[0]


# ---------------------------------------------------------------- likelihood


@lru_cache(maxsize=None)
def hypotheses(k: int, n: int, with_fp: bool) -> tuple[tuple[int, ...], ...]:
    """Association hypotheses for k detections and n objects: tuples h with h[i] in {-1 (false positive), 0..n-1},
    injective on the objects."""
    opts = range(-1, n) if with_fp else range(n)
    out = []
    for h in itertools.product(opts, repeat=k):
        m = [j for j in h if j >= 0]
        if len(m) == len(set(m)):
            out.append(h)
    return tuple(out)


def _gauss2(d2: np.ndarray, var: float) -> np.ndarray:
    return np.exp(-0.5 * d2 / var) / (2 * np.pi * var)


def detection_likelihood(pos: np.ndarray, alive: np.ndarray, obs: DetectionObs, cam: CameraModel,
                         assumed_deviation: np.ndarray, association: str = "marginal") -> np.ndarray:
    """(M,) likelihood of the detections for configurations pos (M, N, 2) with alive mask (M, N)."""
    z = obs.array()
    u = apply_deviation(np.linalg.inv(assumed_deviation), z)  # back-projected detections, (K, 2)
    m, n, _ = pos.shape
    k = len(u)
    det_ok = alive & cam.in_fov(pos)  # (M, N)
    n_ok = det_ok.sum(axis=1)
    g = _gauss2(np.sum((u[None, :, None, :] - pos[:, None, :, :]) ** 2, axis=-1), cam.pos_std ** 2)  # (M, K, N)
    g = g * det_ok[:, None, :] * (1.0 - cam.p_miss)
    fp = cam.fp_rate / cam.fov_area
    total = np.zeros(m)
    for h in hypotheses(k, n, cam.fp_rate > 0):
        w = np.ones(m)
        matched = 0
        for i, j in enumerate(h):
            if j < 0:
                w = w * fp
            else:
                w = w * g[:, i, j]
                matched += 1
        missed = n_ok - matched
        w = np.where(missed >= 0, w * np.power(cam.p_miss, np.maximum(missed, 0)), 0.0)
        total = total + w if association == "marginal" else np.maximum(total, w)
    if association not in ("marginal", "map"):
        raise ValueError(f"unknown association {association!r}")
    return total


# ---------------------------------------------------------------- exact posterior after a first query


def _std_bounds(m, sd, lo, hi):
    return (lo - m) / sd, (hi - m) / sd


def _box_mass_1d(m, sd, lo, hi):
    """P(lo <= X <= hi) for X ~ N(m, sd^2), elementwise, accurate in both tails."""
    a, b = _std_bounds(np.asarray(m, float), np.asarray(sd, float), lo, hi)
    upper = a > 0  # the interval is in the upper tail: use the survival function
    return np.where(upper, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))


def _trunc_normal_1d(m, sd, lo, hi, rng):
    """Exact inverse-CDF draws of N(m, sd^2) truncated to [lo, hi], elementwise, accurate in both tails."""
    m, sd = np.asarray(m, float), np.asarray(sd, float)
    a, b = _std_bounds(m, sd, lo, hi)
    u = rng.uniform(size=m.shape)
    upper = a > 0
    pa, pb = ndtr(np.where(upper, -b, a)), ndtr(np.where(upper, -a, b))
    z = ndtri(pa + u * (pb - pa))
    z = np.where(upper, -z, z)
    # D37: an interval beyond ~38 std (both CDF values underflow) gives z = +-inf; the exact limit is the near bound.
    # Only non-finite draws change, so every previously finite draw is byte-identical.
    z = np.where(np.isfinite(z), z, np.where(upper, a, b))
    return np.clip(m + sd * z, lo, hi)


def _log_box_mass_1d(m, sd, lo, hi):
    """log P(lo <= X <= hi) for X ~ N(m, sd^2), elementwise, without underflow in the far tails (D37)."""
    a, b = _std_bounds(np.asarray(m, float), np.asarray(sd, float), lo, hi)
    upper = a > 0
    la, lb = log_ndtr(np.where(upper, -a, b)), log_ndtr(np.where(upper, -b, a))
    with np.errstate(divide="ignore"):
        return la + np.log1p(-np.exp(lb - la))


def _hypothesis_moments(mu, sigma, u, cam, h):
    """Per-slot posterior mean (N, 2) and std (N,) under hypothesis h (matched slots: Gaussian product)."""
    s2, v0 = cam.pos_std ** 2, sigma ** 2
    mean = mu.copy()
    std = np.full(len(mu), sigma)
    for i, j in enumerate(h):
        if j >= 0:
            mean[j] = (s2 * mu[j] + v0 * u[i]) / (v0 + s2)
            std[j] = np.sqrt(v0 * s2 / (v0 + s2))
    return mean, std


def association_posterior(drop_points: np.ndarray, sigma: float, obs: DetectionObs, cam: CameraModel,
                          assumed_deviation: np.ndarray, workspace) -> tuple[tuple, np.ndarray]:
    """(hypotheses, probabilities) of the association of the detections with the slots, under the prior truncated to
    the workspace (spacing ignored; it is imposed by rejection in sample_query_posterior, which is exact).

    weight(h) = prod_{k false} lambda/A * prod_{(k, j) matched} (1 - p_miss) N(u_k; mu_j, sigma^2 + s^2) * P_post(j in ws)
                * prod_{j missed} p_miss * P_prior(j in ws), where P_post is the mass of the Gaussian product in the
    workspace and u_k the back-projected detection. FOV must contain the workspace (every object is detectable)."""
    ws = workspace
    mu = np.asarray(drop_points, float)
    n = len(mu)
    u = apply_deviation(np.linalg.inv(assumed_deviation), obs.array())
    s2, v0 = cam.pos_std ** 2, sigma ** 2
    ev = _gauss2(np.sum((u[:, None, :] - mu[None, :, :]) ** 2, axis=-1), v0 + s2) * (1 - cam.p_miss)  # (K, N)
    fp = cam.fp_rate / cam.fov_area
    hyps = hypotheses(len(u), n, cam.fp_rate > 0)
    wts = []
    for h in hyps:
        mean, std = _hypothesis_moments(mu, sigma, u, cam, h)
        box = _box_mass_1d(mean[:, 0], std, *ws.x) * _box_mass_1d(mean[:, 1], std, *ws.y)  # (N,)
        w = np.prod([fp if j < 0 else ev[i, j] for i, j in enumerate(h)]) if h else 1.0
        w = w * cam.p_miss ** (n - sum(1 for j in h if j >= 0)) * np.prod(box)
        wts.append(w)
    wts = np.array(wts, float)
    if not wts.sum() > 0:
        # D37: every weight underflowed (a detection tens of std outside the workspace under the assumed deviation,
        # e.g. trusting at a large D). Recompute the same weights in log space; only this branch is new, so every
        # case that did not raise before is byte-identical.
        wts = _log_association_weights(mu, sigma, u, cam, hyps, ws)
        if not np.isfinite(wts).any():
            raise ValueError("the detections have zero likelihood under the prior")
        wts = np.exp(wts - wts.max())
    return hyps, wts / wts.sum()


def _log_association_weights(mu, sigma, u, cam, hyps, ws) -> np.ndarray:
    """log of the association_posterior weights (same formula), for the underflow case (D37)."""
    n = len(mu)
    s2, v0 = cam.pos_std ** 2, sigma ** 2
    var = v0 + s2
    lev = (-0.5 * np.sum((u[:, None, :] - mu[None, :, :]) ** 2, axis=-1) / var - np.log(2 * np.pi * var)
           + np.log1p(-cam.p_miss))  # (K, N)
    with np.errstate(divide="ignore"):
        lfp = np.log(cam.fp_rate / cam.fov_area)
        lmiss = np.log(cam.p_miss)
    out = []
    for h in hyps:
        mean, std = _hypothesis_moments(mu, sigma, u, cam, h)
        lbox = _log_box_mass_1d(mean[:, 0], std, *ws.x) + _log_box_mass_1d(mean[:, 1], std, *ws.y)
        lw = sum(lfp if j < 0 else lev[i, j] for i, j in enumerate(h)) if h else 0.0
        out.append(lw + lmiss * (n - sum(1 for j in h if j >= 0)) + lbox.sum())
    return np.array(out, float)


def sample_query_posterior(drop_points: np.ndarray, sigma: float, obs: DetectionObs, cam: CameraModel,
                           assumed_deviation: np.ndarray, workspace, min_spacing: float, m: int,
                           rng: np.random.Generator, max_draws: int) -> np.ndarray:
    """Up to m exact draws (M, N, 2) of trunc_prior · 1[spacing] · p(Z | X, D = assumed_deviation).

    A hypothesis is drawn from association_posterior; each slot is then drawn from its Gaussian (product, if matched)
    truncated to the workspace, coordinate by coordinate (exact inverse CDF, accurate in the tails, so a detection
    reported just outside the workspace, e.g. under a large trusted deviation, is handled without rejection);
    configurations violating the spacing are rejected (exact, since the spacing is an indicator factor)."""
    ws = workspace
    if not (cam.fov[0] <= ws.x[0] and cam.fov[1] >= ws.x[1] and cam.fov[2] <= ws.y[0] and cam.fov[3] >= ws.y[1]):
        raise NotImplementedError("the FOV must contain the workspace")
    mu = np.asarray(drop_points, float)
    n = len(mu)
    u = apply_deviation(np.linalg.inv(assumed_deviation), obs.array())
    hyps, wts = association_posterior(drop_points, sigma, obs, cam, assumed_deviation, workspace)
    moments = [_hypothesis_moments(mu, sigma, u, cam, h) for h in hyps]
    got, n_got, draws = [], 0, 0
    while n_got < m and draws < max_draws:
        b = min(max(2 * m, 1000), max_draws - draws)
        draws += b
        hi = rng.choice(len(hyps), size=b, p=wts)
        mean = np.empty((b, n, 2))
        std = np.empty((b, n))
        for idx, (mh, sh) in enumerate(moments):
            rows = hi == idx
            mean[rows], std[rows] = mh, sh
        x = np.empty((b, n, 2))
        x[..., 0] = _trunc_normal_1d(mean[..., 0], std, *ws.x, rng)
        x[..., 1] = _trunc_normal_1d(mean[..., 1], std, *ws.y, rng)
        ok = pairwise_min_distance(x) >= min_spacing
        got.append(x[ok])
        n_got += int(ok.sum())
    return np.concatenate(got)[:m] if got else np.zeros((0, n, 2))


def _random_walk_mh(pos: np.ndarray, mu: np.ndarray, sigma: float, ws, min_spacing: float, lik, step: float,
                    sweeps: int, rng: np.random.Generator) -> np.ndarray:
    """Per-slot Gaussian random-walk MH (step std `step`) targeting trunc_prior(x) 1[spacing(x)] lik(x); pos (M, N, 2)."""
    pos = pos.copy()

    def log_target(x):
        inside = ((x[..., 0] >= ws.x[0]) & (x[..., 0] <= ws.x[1]) & (x[..., 1] >= ws.y[0]) & (x[..., 1] <= ws.y[1])).all(1)
        lp = -0.5 * np.sum((x - mu) ** 2, axis=(1, 2)) / sigma ** 2
        with np.errstate(divide="ignore"):
            lt = lp + np.log(lik(x))
        return np.where(inside & (pairwise_min_distance(x) >= min_spacing), lt, -np.inf)

    cur = log_target(pos)
    for _ in range(sweeps):
        for j in range(pos.shape[1]):
            cand = pos.copy()
            cand[:, j] += rng.normal(0.0, step, size=(len(pos), 2))
            new = log_target(cand)
            acc = np.log(rng.uniform(size=len(pos))) < new - cur
            pos[acc], cur[acc] = cand[acc], new[acc]
    return pos


def condition_particle_belief_on_query(belief, obs: DetectionObs, cam: CameraModel, assumed_deviation: np.ndarray,
                                       association: str = "marginal", max_draws: int = 2_000_000) -> None:
    """Condition a fresh ParticleBelief (no history yet) on one Helper image, exactly (module docstring).

    Later reinvigorations draw from the same post-query sampler and replay only the probe history, and the Gibbs/MH
    moves keep the camera likelihood in their target (`belief.base_sampler`, `belief.base_lik`).
    """
    if belief.history:
        raise ValueError("prototype: the query must be the first observation (Masarwy-style one-shot sensing)")
    if association != "marginal":
        raise NotImplementedError("the exact sampler is for the marginal likelihood; use map only for reweighting")
    model = belief.model

    def sampler(m, rng):
        return sample_query_posterior(belief.drop_points, belief.sigma, obs, cam, assumed_deviation, model.workspace,
                                      model.min_spacing, m, rng, max_draws)

    def base_lik(pos):
        return detection_likelihood(pos, np.ones(pos.shape[:2], bool), obs, cam, assumed_deviation, association)

    pos = sampler(belief.n_particles, belief.rng)
    if len(pos) == 0:
        # D24: no configuration of the trusted posterior within max_draws: the image contradicts the prior and spacing
        # under the assumed deviation. T4 contradiction fallback at step 0 (logged): keep the no_assist prior belief.
        belief.fallback_events.append({"step": 0, "n_remaining": belief.n_remaining, "n_objects": belief.n_objects})
        return
    if len(pos) < belief.n_particles:
        # D24: too few exact draws (the spacing rejects almost every joint draw, e.g. two detections pinned at the same
        # edge under a large trusted deviation). Pad by copies of the exact draws and mix them with per-slot random-walk
        # MH on trunc_prior x 1[spacing] x p(Z | X, D = assumed). Every exact draw is kept, so it stays a valid start.
        belief.stats["query_mcmc_fill"] = belief.stats.get("query_mcmc_fill", 0) + 1
        idx = belief.rng.choice(len(pos), size=belief.n_particles - len(pos))
        pos = _random_walk_mh(np.concatenate([pos, pos[idx]]), belief.drop_points, belief.sigma, model.workspace,
                              model.min_spacing, base_lik, cam.pos_std, belief.rejuv_sweeps * belief.rejuv_tries,
                              belief.rng)
    belief.pos = pos
    belief.alive = np.ones(pos.shape[:2], dtype=bool)
    belief.w = np.full(len(pos), 1.0 / len(pos))
    belief.base_sampler, belief.base_lik = sampler, base_lik


# ---------------------------------------------------------------- factored reference: hard association


def factored_query_update(belief, obs: DetectionObs, cam: CameraModel, assumed_deviation: np.ndarray) -> list:
    """Old lab rule (the lab's earlier planning model): Hungarian association of detections to alive slots on the negative log
    pdf, then a Gaussian product update of each matched slot (prior moments ignore the masks). Returns the pairs."""
    u = apply_deviation(np.linalg.inv(assumed_deviation), obs.array())
    slots = [j for j in range(belief.n_objects) if belief.slots[j].alive]
    if len(u) == 0 or not slots:
        return []
    s2 = cam.pos_std ** 2
    cost = np.empty((len(u), len(slots)))
    for c, j in enumerate(slots):
        sl = belief.slots[j]
        v = sl.sigma ** 2 + s2
        cost[:, c] = 0.5 * np.sum((u - sl.mu) ** 2, axis=1) / v + np.log(2 * np.pi * v)
    rows, cols = linear_sum_assignment(cost)
    pairs = []
    for r, c in zip(rows, cols):
        sl = belief.slots[slots[c]]
        v0 = sl.sigma ** 2
        sl.mu = (s2 * sl.mu + v0 * u[r]) / (v0 + s2)
        sl.sigma = float(np.sqrt(v0 * s2 / (v0 + s2)))
        sl.invalidate()
        pairs.append((int(r), slots[c]))
    return pairs

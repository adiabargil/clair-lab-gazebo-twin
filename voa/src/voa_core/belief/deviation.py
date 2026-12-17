"""DeviationParticleBelief: joint particles over (object positions X, deviation D) (spec 03, section 6; E6).

Extends ParticleBelief with `dev` (N_p, 3) = (dx, dy, dpsi) per particle and a D-only belief `dev_belief`
(sensing/deviation.py) that holds the prior (or the calib reset) and the checks.

Two modes after the `info` image:
- **fixed** (the D belief is a point mass: sigma_D = 0 and no calib): the image is absorbed exactly as spec 02 with that D,
  through `condition_particle_belief_on_query`, and the belief is then a ParticleBelief in every respect (same code, same
  random draws). This makes aware = trusting = oracle byte-identical at sigma_D = 0 (spec 03 acceptance test 1).
- **joint**: the image is explained by the objects and one shared D per particle. The "prior" of the later
  reinvigorations is the exact joint sampler p(D | Z) p(X | Z, D) (`_joint_sampler`), the history after the image is replayed
  on it, and MCMC moves (per-slot prior-proposal MH, common-shift and common-rotation moves along the ridge the image cannot
  resolve) keep the joint target  prior(X) dev_belief(D) p(Z | X, D) p(history | X).
Before the image, X and D are independent: check and calib redraw the D column from the updated D-only belief.
"""

from __future__ import annotations

import copy as _copy
import logging

import numpy as np

from voa_core.belief.base import BeliefDepletedError
from voa_core.belief.model import pairwise_min_distance, replay_history
from voa_core.belief.particle import ParticleBelief, systematic_resample
from voa_core.experiments.env import Sense
from voa_core.sensing.camera import (
    _box_mass_1d, _trunc_normal_1d, condition_particle_belief_on_query, hypotheses,
)
from voa_core.sensing.deviation import DevBelief, dev_apply, dev_inverse_apply, dev_summary, dev_uncertainty, planar_matrix, rot

log = logging.getLogger(__name__)


def _log_gauss2(d2, var):
    return -0.5 * d2 / var - np.log(2 * np.pi * var)


def image_log_evidence_and_hyps(drop_points, sigma, z, cam, dev, workspace, inv=dev_inverse_apply):
    """For each deviation (P, 3): log p(Z | D) under the workspace-truncated Gaussian prior (spacing ignored, D30), and
    the per-hypothesis log weights (P, H) of spec 02 `association_posterior`, vectorized over D."""
    ws = workspace
    mu = np.asarray(drop_points, float)
    n = len(mu)
    u = inv(dev, z)  # (P, K, 2)
    s2, v0 = cam.pos_std ** 2, sigma ** 2
    lev = _log_gauss2(np.sum((u[:, :, None, :] - mu[None, None, :, :]) ** 2, axis=-1), v0 + s2) + np.log1p(-cam.p_miss)
    hyps = hypotheses(u.shape[1], n, cam.fp_rate > 0)
    sd_post = np.sqrt(v0 * s2 / (v0 + s2))
    prior_box = np.log(_box_mass_1d(mu[:, 0], sigma, *ws.x) * _box_mass_1d(mu[:, 1], sigma, *ws.y))  # (N,)
    lfp = np.log(cam.fp_rate / cam.fov_area) if cam.fp_rate > 0 else -np.inf
    lw = np.empty((len(dev), len(hyps)))
    for hi, h in enumerate(hyps):
        acc = np.zeros(len(dev))
        matched = 0
        box = np.broadcast_to(prior_box, (len(dev), n)).copy()
        for k, j in enumerate(h):
            if j < 0:
                acc = acc + lfp
                continue
            matched += 1
            acc = acc + lev[:, k, j]
            m = (s2 * mu[j] + v0 * u[:, k]) / (v0 + s2)  # (P, 2)
            with np.errstate(divide="ignore"):
                box[:, j] = np.log(_box_mass_1d(m[:, 0], sd_post, *ws.x) * _box_mass_1d(m[:, 1], sd_post, *ws.y))
        if cam.p_miss > 0:
            acc = acc + (n - matched) * np.log(cam.p_miss)
        elif n - matched > 0:
            acc = acc - np.inf
        lw[:, hi] = acc + box.sum(axis=1)
    mx = lw.max(axis=1, keepdims=True)
    with np.errstate(invalid="ignore"):
        lev_tot = (mx[:, 0] + np.log(np.exp(lw - mx).sum(axis=1)))
    return lev_tot, lw, hyps, u


def detection_likelihood_dev(pos, alive, z, cam, dev, inv=dev_inverse_apply):
    """(M,) camera likelihood p(Z | X, D) with each particle's own D (spec 02 6.3, marginal association)."""
    u = inv(dev, z)  # (M, K, 2)
    m, n, _ = pos.shape
    det_ok = alive & cam.in_fov(pos)
    n_ok = det_ok.sum(axis=1)
    g = np.exp(-0.5 * np.sum((u[:, :, None, :] - pos[:, None, :, :]) ** 2, axis=-1) / cam.pos_std ** 2)
    g = g / (2 * np.pi * cam.pos_std ** 2) * det_ok[:, None, :] * (1.0 - cam.p_miss)
    fp = cam.fp_rate / cam.fov_area
    total = np.zeros(m)
    for h in hypotheses(u.shape[1], n, cam.fp_rate > 0):
        w = np.ones(m)
        matched = 0
        for i, j in enumerate(h):
            if j < 0:
                w = w * fp
            else:
                w = w * g[:, i, j]
                matched += 1
        missed = n_ok - matched
        total = total + np.where(missed >= 0, w * np.power(cam.p_miss, np.maximum(missed, 0)), 0.0)
    return total


class DeviationParticleBelief(ParticleBelief):
    _inv = staticmethod(dev_inverse_apply)  # the deviation map (planar here; HandEyeParticleBelief overrides)

    def __init__(self, model, drop_points, sigma, n_particles, ess_threshold_frac, reinvig_batch, reinvig_max_draws,
                 rejuv_sweeps, rejuv_tries, rng, dev_belief: DevBelief, aware_cfg, centre):
        super().__init__(model, drop_points, sigma, n_particles, ess_threshold_frac, reinvig_batch,
                         reinvig_max_draws, rejuv_sweeps, rejuv_tries, rng)
        self.dev_belief = dev_belief
        self.cfg = aware_cfg
        self.centre = tuple(float(v) for v in centre)
        self.joint = False
        self.dev = self._dev_columns()
        self.dev_log: list[dict] = []
        # spec 09 2c (change C): D uncertainty at creation and after every pre-task action (read-only, no RNG)
        self.d_unc_prior = self.d_uncertainty()
        self.d_unc_pre: list[dict] = []
        self._z = None
        self._cam = None
        self._pool = None

    # ------------------------------------------------------------ the pre-task assistance actions

    def _dev_columns(self) -> np.ndarray:
        """D column before the image: draws of the D-only belief from a fixed quadrature stream, so the belief's own
        stream is untouched until the image (calib_info is then identical at every sigma_D level, D35). Used only for
        the logged summary and the check_decide rule; the image update draws D from the D-only belief itself."""
        return self.dev_belief.sample(self.n_particles, np.random.default_rng(0))

    def summary(self) -> dict:
        return dev_summary(self.dev, self.centre, self.w)

    def d_uncertainty(self) -> dict:
        """Spec 09 2c: `dev_uncertainty` of the current D column (u, c, s); pure."""
        return dev_uncertainty(self.dev, self.centre, self.w)

    def _log_dev(self, entry: dict) -> None:
        """Append a dev_log entry and the matching d_unc_pre entry (same order, same state)."""
        self.dev_log.append(entry)
        self.d_unc_pre.append(self.d_uncertainty())

    def check_update(self, obs, point=None, ref: int = 0) -> None:
        """E3: update the D-only belief; X and D are still independent, so the D column is redrawn exactly.
        Spec 09 2b: `point` is the measured reference point (None = p_ref); `ref` = k > 0 is logged in dev_log."""
        if self._z is not None:
            raise ValueError("spec 03: check is a pre-task action, before the info image")
        self.dev_belief = self.dev_belief.with_check(obs.point, point)
        self.dev = self._dev_columns()
        entry = {"action": "check", **self.summary()}
        if ref > 0:
            entry["ref"] = int(ref)
        self._log_dev(entry)

    def calib_update(self, sigma_t: float, sigma_yaw: float) -> None:
        """E4: the D belief is reset to N(0, Sigma_calib); earlier checks are dropped."""
        if self._z is not None:
            raise ValueError("spec 03: calib is a pre-task action, before the info image")
        b = self.dev_belief
        self.dev_belief = DevBelief(sigma_t, sigma_yaw, b.p_ref, b.check_std, (), b.pool)
        self.dev = self._dev_columns()
        self._log_dev({"action": "calib", **self.summary()})

    def condition_on_query(self, obs, cam, assumed_deviation, association: str, max_draws: int) -> None:
        """E6. `assumed_deviation` is ignored: the D belief is used (a point mass gives the spec 02 update)."""
        if association != "marginal":
            raise NotImplementedError("spec 03 uses the exact marginal association")
        if self.dev_belief.point_mass:
            condition_particle_belief_on_query(self, obs, cam, planar_matrix(self.dev[0]), association, max_draws)
            self._log_dev({"action": "info", **self.summary()})
            return
        if self.history:
            raise ValueError("spec 03: info is a pre-task action")
        self._z, self._cam = obs.array(), cam
        pos, dev = self._joint_sampler(self.n_particles, self.rng)
        if len(pos) < self.n_particles:  # rows whose spacing failed every retry: pad with copies (logged)
            self.stats["joint_pad"] = self.stats.get("joint_pad", 0) + 1
            if len(pos) == 0:
                raise BeliefDepletedError("spec 03 info: no spaced configuration for any D draw")
            idx = self.rng.choice(len(pos), size=self.n_particles - len(pos))
            pos, dev = np.concatenate([pos, pos[idx]]), np.concatenate([dev, dev[idx]])
        self.pos, self.dev = pos, dev
        self.alive = np.ones(pos.shape[:2], dtype=bool)
        self.w = np.full(len(pos), 1.0 / len(pos))
        self.joint = True
        self.base_sampler = self._joint_sampler  # marks "camera evidence in the belief" for the parent's checks
        self.base_lik = self._cam_lik
        self._log_dev({"action": "info", **self.summary()})

    # ------------------------------------------------------------ joint sampler and likelihoods

    def _cam_lik(self, pos, dev=None):
        dev = self.dev if dev is None else dev
        return detection_likelihood_dev(pos, np.ones(pos.shape[:2], bool), self._z, self._cam, dev, self._inv)

    def _joint_sampler(self, m: int, rng: np.random.Generator):
        """Up to m draws of prior(X) 1[spacing] dev_belief(D) p(Z | X, D): D by importance resampling of a pool on the
        image evidence, X | Z, D exactly (hypothesis per particle, truncated Gaussian products, spacing by rejection)."""
        ws, cam = self.model.workspace, self._cam
        if self._pool is None:  # one importance pool per image, reused by every later call (D30)
            pool = self.dev_belief.sample(int(self.cfg.info_pool_factor * self.n_particles), rng)
            lev, lw, hyps, u = image_log_evidence_and_hyps(self.drop_points, self.sigma, self._z, cam, pool, ws,
                                                           self._inv)
            ok = np.isfinite(lev)
            p = np.exp(np.where(ok, lev - lev[ok].max(), -np.inf)) if ok.any() else np.zeros(len(pool))
            self._pool = (pool, lw, hyps, u, p / p.sum() if p.sum() > 0 else None)
            self.stats["info_pool_ess"] = float(1.0 / np.sum((p / p.sum()) ** 2)) if p.sum() > 0 else 0.0
        pool, lw_all, hyps, u_all, probs = self._pool
        if probs is None:
            return np.zeros((0, self.n_objects, 2)), np.zeros((0, pool.shape[1]))
        cdf_pool = np.cumsum(probs)
        cdf_pool /= cdf_pool[-1]
        pick = cdf_pool.searchsorted(rng.random(m), side="right").clip(0, len(pool) - 1)
        dev, lw, u = pool[pick], lw_all[pick], u_all[pick]
        mu = self.drop_points
        s2, v0 = cam.pos_std ** 2, self.sigma ** 2
        sd_post = np.sqrt(v0 * s2 / (v0 + s2))
        hp = np.exp(lw - lw.max(axis=1, keepdims=True))
        hp /= hp.sum(axis=1, keepdims=True)
        cdf = np.cumsum(hp, axis=1)
        out = np.full((m, self.n_objects, 2), np.nan)
        todo = np.arange(m)
        for _ in range(self.cfg.spacing_retries):
            k = len(todo)
            hi = (cdf[todo] < rng.uniform(size=(k, 1))).sum(axis=1).clip(0, len(hyps) - 1)
            mean = np.broadcast_to(mu, (k, self.n_objects, 2)).copy()
            std = np.full((k, self.n_objects), self.sigma)
            for idx, h in enumerate(hyps):
                rows = np.nonzero(hi == idx)[0]
                if len(rows) == 0:
                    continue
                for kk, j in enumerate(h):
                    if j >= 0:
                        mean[rows, j] = (s2 * mu[j] + v0 * u[todo[rows], kk]) / (v0 + s2)
                        std[rows, j] = sd_post
            x = np.empty((k, self.n_objects, 2))
            x[..., 0] = _trunc_normal_1d(mean[..., 0], std, *ws.x, rng)
            x[..., 1] = _trunc_normal_1d(mean[..., 1], std, *ws.y, rng)
            good = pairwise_min_distance(x) >= self.model.min_spacing
            out[todo[good]] = x[good]
            todo = todo[~good]
            if len(todo) == 0:
                break
        keep = np.isfinite(out[:, 0, 0])
        return out[keep], dev[keep]

    def _log_obj_prior(self, pos):
        ws = self.model.workspace
        inside = ((pos[..., 0] >= ws.x[0]) & (pos[..., 0] <= ws.x[1]) & (pos[..., 1] >= ws.y[0])
                  & (pos[..., 1] <= ws.y[1])).all(axis=1)
        lp = -0.5 * np.sum((pos - self.drop_points) ** 2, axis=(1, 2)) / self.sigma ** 2
        return np.where(inside, lp, -np.inf)

    # ------------------------------------------------------------ overrides (joint mode only)

    def copy(self):
        new = super().copy()
        new.dev = self.dev.copy()
        new.dev_log = list(self.dev_log)
        new.d_unc_pre = list(self.d_unc_pre)
        return new

    def _draw_consistent_joint(self, need: int):
        lmax = self._lmax()
        got = [], [], []
        n_got, draws = 0, 0
        while n_got < need and draws < self.reinvig_max_draws:
            m = min(self.reinvig_batch, self.reinvig_max_draws - draws)
            cand, cdev = self._joint_sampler(m, self.rng)
            draws += m
            if len(cand) == 0:
                continue
            alive, acc = self._consistent(cand, lmax)
            if acc.any():
                got[0].append(cand[acc])
                got[1].append(alive[acc])
                got[2].append(cdev[acc])
                n_got += int(acc.sum())
        self.stats["prior_draws"] += draws
        if n_got == 0:
            return np.zeros((0, self.n_objects, 2)), np.zeros((0, self.n_objects), bool), np.zeros((0, self.dev.shape[1]))
        return (np.concatenate(got[0])[:need], np.concatenate(got[1])[:need], np.concatenate(got[2])[:need])

    def _ridge_repair(self):
        """D32: common shifts that put a random slot of each particle on a random contact probe (footprint jitter).
        Configurations consistent with the history, inside the workspace and spaced are kept. A proposal only: the
        MCMC moves follow."""
        contacts = np.array([(a.x, a.y) for a, o in self.history if isinstance(a, Sense) and o.occupied], float)
        if len(contacts) == 0:
            return None
        lmax = self._lmax()
        hx, hy = self.model.footprint_half
        found = [], [], []
        for _t in range(self.rejuv_tries):
            c = contacts[self.rng.integers(0, len(contacts), size=self.n_particles)]
            j = self.rng.integers(0, self.n_objects, size=self.n_particles)
            target = c + self.rng.uniform(-1.0, 1.0, size=(self.n_particles, 2)) * (hx, hy)
            delta = target - self.pos[np.arange(self.n_particles), j]
            cand, cdev = self._shift(self.pos, self.dev, delta)
            alive, acc = self._consistent(cand, lmax)
            acc &= np.isfinite(self._log_obj_prior(cand))
            if acc.any():
                found[0].append(cand[acc])
                found[1].append(alive[acc])
                found[2].append(cdev[acc])
        if not found[0]:
            return None
        self.stats["ridge_repairs"] = self.stats.get("ridge_repairs", 0) + 1
        return tuple(np.concatenate(f)[: self.n_particles] for f in found)

    @staticmethod
    def _shift(pos, dev, delta):
        """All slots move by delta, t by -R(dpsi) delta: every D . x_j is unchanged."""
        cand = pos + delta[:, None, :]
        cdev = dev.copy()
        cdev[:, :2] -= np.einsum("mij,mj->mi", rot(dev[:, 2]), delta)
        return cand, cdev

    @staticmethod
    def _rotate(pos, dev, eps):
        """All slots rotate by eps about the pivot, dpsi by -eps: every D . x_j is unchanged."""
        cand = np.einsum("mij,mkj->mki", rot(eps), pos)
        cdev = dev.copy()
        cdev[:, 2] -= eps
        return cand, cdev

    def _reinvigorate(self, depleted: bool) -> None:
        if not self.joint:
            return super()._reinvigorate(depleted)
        self.stats["reinvigorations"] += 1
        if depleted:
            pos, alive, dev = self._draw_consistent_joint(self.n_particles)
            if len(pos) == 0:
                rep = self._ridge_repair()
                if rep is not None:
                    pos, alive, dev = rep
            if len(pos) == 0:
                # Last resort (logged, rate reported): drop the camera evidence as in spec 02 T4.
                self.joint = False
                self._drop_camera_evidence()
                return super()._reinvigorate(depleted=True)  # counted there
            self.event_counts["depleted_reinvigorations"] = self.event_counts.get("depleted_reinvigorations", 0) + 1
            if len(pos) < self.n_particles:
                self.stats["cap_hits"] += 1
                idx = self.rng.choice(len(pos), size=self.n_particles - len(pos))
                pos, alive, dev = (np.concatenate([a, a[idx]]) for a in (pos, alive, dev))
            self.stats["fresh_accepted"] += len(pos)
            self.pos, self.alive, self.dev = pos, alive, dev
        else:
            idx = systematic_resample(self.w, self.rng)
            self.pos, self.alive, self.dev = self.pos[idx], self.alive[idx], self.dev[idx]
            dup = np.zeros(self.n_particles, dtype=bool)
            dup[1:] = idx[1:] == idx[:-1]
            need = int(dup.sum())
            if need > 0:
                fp, fa, fd = self._draw_consistent_joint(need)
                k = len(fp)
                if k < need:
                    self.stats["cap_hits"] += 1
                slots = np.nonzero(dup)[0][:k]
                self.pos[slots], self.alive[slots], self.dev[slots] = fp, fa, fd
                self.stats["fresh_accepted"] += k
        self.w = np.full(self.n_particles, 1.0 / self.n_particles)
        self._gibbs_sweeps()

    def _mh_sweeps(self) -> None:
        if not self.joint:
            return super()._mh_sweeps()
        db = self.dev_belief

        def full(pos, dev):
            alive, lik = replay_history(self.model, pos, self.history)
            return alive, lik * self._cam_lik(pos, dev)

        _, cur = full(self.pos, self.dev)
        for _ in range(self.rejuv_sweeps):
            # (a) per-slot MH, slot prior as the proposal (spec 01 / spec 02)
            for j in range(self.n_objects):
                for _t in range(self.rejuv_tries):
                    cand = self._redraw_slot(self.pos, j)
                    ok = pairwise_min_distance(cand) >= self.model.min_spacing
                    alive, lik = full(cand, self.dev)
                    acc = ok & (self.rng.uniform(size=len(cand)) * cur < lik)
                    self.pos[acc], self.alive[acc], cur[acc] = cand[acc], alive[acc], lik[acc]
                    self.stats["gibbs_moves"] += int(acc.sum())
            # (b) common shift and (c) common rotation: symmetric random walks along the image ridge (D31)
            moves = []
            if db.sigma_t > 0:
                moves += [("shift", s) for s in self.cfg.shift_steps]
            if db.sigma_yaw > 0:
                moves += [("rotate", np.deg2rad(s)) for s in self.cfg.rotate_steps_deg]
            for kind, step in moves:
                for _t in range(self.cfg.ridge_tries):
                    if kind == "shift":
                        cand, cdev = self._shift(self.pos, self.dev, self.rng.normal(0.0, step, (self.n_particles, 2)))
                    else:
                        cand, cdev = self._rotate(self.pos, self.dev, self.rng.normal(0.0, step, self.n_particles))
                    alive, lik = full(cand, cdev)
                    with np.errstate(divide="ignore"):
                        log_r = (self._log_obj_prior(cand) - self._log_obj_prior(self.pos)
                                 + db.log_density(cdev) - db.log_density(self.dev))
                    ok = np.isfinite(log_r) & (pairwise_min_distance(cand) >= self.model.min_spacing)
                    # accept with probability min(1, r lik / cur); cur == 0 accepts any lik > 0
                    acc = ok & (np.log(self.rng.uniform(size=self.n_particles)) + np.log(np.maximum(cur, 1e-300))
                                < np.where(ok, log_r, 0.0) + np.log(np.maximum(lik, 1e-300))) & (lik > 0)
                    self.pos[acc], self.dev[acc], self.alive[acc], cur[acc] = cand[acc], cdev[acc], alive[acc], lik[acc]
                    self.stats["ridge_moves"] = self.stats.get("ridge_moves", 0) + int(acc.sum())


class HandEyeParticleBelief(DeviationParticleBelief):
    """Spec 04 section 5: DeviationParticleBelief with the hand-eye deviation (6 parameters, sensing/handeye.py).

    The image terms use the hand-eye map (`_inv`); the ridge moves act on the base part and stay exactly invariant; a
    camera random-walk MH move refreshes the camera part. The D-only belief is a HandEyeDevBelief (mixture prior x the
    binary tests or the estimator checks since the last reset)."""

    def __init__(self, model, drop_points, sigma, n_particles, ess_threshold_frac, reinvig_batch, reinvig_max_draws,
                 rejuv_sweeps, rejuv_tries, rng, dev_belief, aware_cfg, centre, he_belief_cfg, calib_std):
        from voa_core.sensing.handeye import HandEyeMap
        self.map = HandEyeMap(dev_belief.geom)
        self._inv = self.map.inverse_apply
        self.he_cfg = he_belief_cfg
        self.calib_std = np.asarray(calib_std, float)
        super().__init__(model, drop_points, sigma, n_particles, ess_threshold_frac, reinvig_batch, reinvig_max_draws,
                         rejuv_sweeps, rejuv_tries, rng, dev_belief, aware_cfg, centre)

    def d_uncertainty(self):
        """Spec 09 change C is defined for the planar D only; the legacy hand-eye belief records nothing."""
        return None

    def summary(self) -> dict:
        w = self.w / self.w.sum()
        mu = w @ self.dev
        sd = np.sqrt(np.maximum(w @ (self.dev - mu) ** 2, 0.0))
        c = np.array([self.centre], float)
        d = self.map.apply(self.dev, c)[:, 0] - c[0]
        m = w @ d
        cov = (d - m).T @ ((d - m) * w[:, None])
        return {"mean": [float(v) for v in mu], "std": [float(v) for v in sd],
                "centre_std": float(np.sqrt(max(np.linalg.eigvalsh(cov).max(), 0.0)))}

    def test_update(self, passed: bool) -> None:
        """F1: binary check; only pass/fail enters the D belief."""
        if self._z is not None:
            raise ValueError("spec 04: the check is a pre-task action, before the info image")
        self.dev_belief = self.dev_belief.with_test(passed)
        _, ess = self.dev_belief.sample(1, np.random.default_rng(0), return_ess=True)
        self.dev = self._dev_columns()
        self.dev_log.append({"action": "test", "passed": bool(passed), "pool_ess": ess, **self.summary()})

    def check_update(self, obs) -> None:
        """F3 (check_est): the estimator check, Gaussian likelihood of the measured point."""
        if self._z is not None:
            raise ValueError("spec 04: the check is a pre-task action, before the info image")
        self.dev_belief = self.dev_belief.with_check(obs.point)
        self.dev = self._dev_columns()
        self.dev_log.append({"action": "check", **self.summary()})

    def calib_update(self, sigma_t=None, sigma_yaw=None) -> None:
        """Spec 04 section 4: reset to the calib residual distribution (D40); arguments ignored."""
        if self._z is not None:
            raise ValueError("spec 04: calib is a pre-task action, before the info image")
        self.dev_belief = self.dev_belief.reset(self.calib_std)
        self.dev = self._dev_columns()
        self.dev_log.append({"action": "calib", **self.summary()})

    def condition_on_query(self, obs, cam, assumed_deviation, association: str, max_draws: int) -> None:
        if self.dev_belief.point_mass:
            if association != "marginal":
                raise NotImplementedError("spec 03 uses the exact marginal association")
            condition_particle_belief_on_query(self, obs, cam, self.map.matrix(self.dev[0]), association, max_draws)
            self.dev_log.append({"action": "info", **self.summary()})
            return
        super().condition_on_query(obs, cam, assumed_deviation, association, max_draws)

    def _mh_sweeps(self) -> None:
        super()._mh_sweeps()
        if not self.joint or self.dev_belief.sigma_cam == 0:
            return
        db = self.dev_belief
        # camera random walk within the particles whose camera part is free (non-zero); a particle with a pinned
        # (exactly zero) camera part keeps it (D43 mixture after calib: the zero pattern never changes in a move)
        free = np.all(self.dev[:, 3:] != 0.0, axis=1)
        if not free.any():
            return
        _, hist = replay_history(self.model, self.pos, self.history)  # X does not move: the history factor is fixed
        cur = hist * self._cam_lik(self.pos, self.dev)
        for step in self.he_cfg.cam_steps_deg:
            for _t in range(self.cfg.ridge_tries):
                cdev = self.dev.copy()
                cdev[free, 3:] += self.rng.normal(0.0, np.deg2rad(step), (int(free.sum()), 3))
                lik = np.zeros(self.n_particles)
                lik[free] = hist[free] * self._cam_lik(self.pos[free], cdev[free])
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_r = db.log_density(cdev) - db.log_density(self.dev)
                ok = free & np.isfinite(log_r)
                acc = ok & (np.log(self.rng.uniform(size=self.n_particles)) + np.log(np.maximum(cur, 1e-300))
                            < np.where(ok, log_r, 0.0) + np.log(np.maximum(lik, 1e-300))) & (lik > 0)
                self.dev[acc], cur[acc] = cdev[acc], lik[acc]
                self.stats["cam_moves"] = self.stats.get("cam_moves", 0) + int(acc.sum())

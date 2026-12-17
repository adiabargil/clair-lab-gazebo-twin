"""Prompt 15 Phase C (D67): the inflated-covariance trusting update, an ablation between trusting and aware.

The belief is the object-only particle belief of trusting (no D particles). The Helper observation is modelled by the
single-Gaussian marginal of the Method (eq. marginal_gaussian / effective_covariance): linearize h(x, D) around the mean
D_hat of the Actor's start-of-task deviation belief and marginalize D,

    z | x  ~  N(h(x, D_hat), Sigma_eff(x)),   Sigma_eff(x) = s_cam^2 I + J(x) Sigma_D J(x)^T,

where (D_hat, Sigma_D) are the moments of the D prior at the level (spec 05: the zero-mean mixture
(1 - p) N(0, Sigma_c) + p N(0, Sigma_c + Sigma_L), so D_hat = I and Sigma_D = Sigma_c + p Sigma_L) and J(x) = dz / dD at
D_hat for the object at x (2 x 6; table plane, so the nominal rotation of the Method is the identity here). Each detection
is scored with the Sigma_eff of the object it is associated with, so the objects are updated independently: the D error
they share is not modelled (that is what the joint belief adds). Association, missed detections and false positives as
the trusting likelihood (camera.detection_likelihood, marginal over hypotheses).

Sampling: importance resampling. The proposal is the exact trusting posterior (camera.sample_query_posterior at D = I)
with an isotropic camera std s_prop^2 = max over the workspace corners of lambda_max(Sigma_eff) (lambda_max is convex in
x since J is affine in x, so the corners bound it); it covers the target, the weights L_eff / L_prop are bounded. A pool
of info_pool_factor x n_particles draws (aware.belief.info_pool_factor, the importance pool size of the aware info
update) is resampled to n_particles. Reinvigorations use the same sampler, MH moves the inflated likelihood.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from voa_core.sensing.camera import detection_likelihood, hypotheses, sample_query_posterior

JAC_EPS = 1e-6  # central-difference step of dz / dD (as handeye._residual_jacobian)


def deviation_moments(exp, label: str) -> tuple[np.ndarray, np.ndarray]:
    """(mean (6,), Sigma_D (6, 6)) of the Actor's start-of-task D prior at a hand-eye level (zero-mean components)."""
    from voa_core.sensing.handeye import parse_he_label, parse_jump_p, unit_std
    if parse_jump_p(label) is not None:
        from voa_core.sensing.jump import single_task_mixture
        var = sum(w * np.asarray(sd, float) ** 2 for w, sd in single_task_mixture(exp, label))
    else:
        var = (parse_he_label(label) * unit_std(exp.handeye)) ** 2
    return np.zeros(6), np.diag(var)


@dataclasses.dataclass
class InflatedModel:
    """dz / dD at D = 0 for table points: J(x) = dA x + db with dA (6, 2, 2), db (6, 2) (z = A(D) x + b(D) is exact)."""

    d_a: np.ndarray
    d_b: np.ndarray
    cov_dev: np.ndarray  # Sigma_D (6, 6)
    cam_std: float

    @staticmethod
    def build(exp, lab, label: str, cam_std: float) -> "InflatedModel":
        from voa_core.sensing.handeye import affine, geometry_from_config
        geom = geometry_from_config(exp.handeye, lab)
        e = np.eye(6) * JAC_EPS
        ap, bp = affine(geom, e)
        am, bm = affine(geom, -e)
        mean, cov = deviation_moments(exp, label)
        if np.any(mean != 0):
            raise NotImplementedError("D_hat = I only (zero-mean D prior)")
        return InflatedModel((ap - am) / (2 * JAC_EPS), (bp - bm) / (2 * JAC_EPS), cov, float(cam_std))

    def jac(self, x: np.ndarray) -> np.ndarray:
        """(..., 2, 6) J(x) for points x (..., 2)."""
        return np.einsum("kij,...j->...ik", self.d_a, x) + self.d_b.T

    def cov(self, x: np.ndarray) -> np.ndarray:
        """(..., 2, 2) Sigma_eff(x)."""
        j = self.jac(x)
        return self.cam_std ** 2 * np.eye(2) + j @ self.cov_dev @ np.swapaxes(j, -1, -2)

    def proposal_std(self, workspace) -> float:
        corners = np.array([[x, y] for x in workspace.x for y in workspace.y], float)
        return float(np.sqrt(np.linalg.eigvalsh(self.cov(corners)).max()))


def _gauss2_full(d: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """N(d; 0, cov) for d (..., 2), cov (..., 2, 2)."""
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    det = a * c - b * b
    q = (c * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / det
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(det))


def inflated_likelihood(pos: np.ndarray, alive: np.ndarray, obs, cam, model: InflatedModel,
                        association: str = "marginal") -> np.ndarray:
    """(M,) likelihood of the detections for configurations pos (M, N, 2): camera.detection_likelihood with the
    per-object Gaussian N(z_k; x_j, Sigma_eff(x_j)) in place of N(z_k; x_j, s_cam^2 I)."""
    z = obs.array()
    m, n, _ = pos.shape
    k = len(z)
    det_ok = alive & cam.in_fov(pos)
    n_ok = det_ok.sum(axis=1)
    cov = model.cov(pos)  # (M, N, 2, 2)
    g = _gauss2_full(z[None, :, None, :] - pos[:, None, :, :], cov[:, None])  # (M, K, N)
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
    return total


def condition_inflated(belief, obs, cam, model: InflatedModel, association: str, max_draws: int,
                       pool_factor: float) -> None:
    """Condition a fresh ParticleBelief on one Helper image under the inflated marginal likelihood (module docstring)."""
    if belief.history:
        raise ValueError("the query must be the first observation")
    bm = belief.model
    cam_prop = dataclasses.replace(cam, pos_std=max(cam.pos_std, model.proposal_std(bm.workspace)))
    eye = np.eye(4)

    def base_lik(pos):
        return inflated_likelihood(pos, np.ones(pos.shape[:2], bool), obs, cam, model, association)

    def sampler(m, rng):
        pool = sample_query_posterior(belief.drop_points, belief.sigma, obs, cam_prop, eye, bm.workspace,
                                      bm.min_spacing, int(np.ceil(pool_factor * m)), rng, max_draws)
        if len(pool) == 0:
            return pool
        alive = np.ones(pool.shape[:2], bool)
        w = base_lik(pool) / detection_likelihood(pool, alive, obs, cam_prop, eye, association)
        if not w.sum() > 0:
            return pool[:0]
        return pool[rng.choice(len(pool), size=m, p=w / w.sum())]

    pos = sampler(belief.n_particles, belief.rng)
    if len(pos) == 0:  # as trusting (D24): no draw, keep the no_assist prior belief (logged)
        belief.fallback_events.append({"step": 0, "n_remaining": belief.n_remaining, "n_objects": belief.n_objects})
        return
    belief.pos = pos
    belief.alive = np.ones(pos.shape[:2], dtype=bool)
    belief.w = np.full(len(pos), 1.0 / len(pos))
    belief.base_sampler, belief.base_lik = sampler, base_lik

"""The observation model as the beliefs (and POMCP) see it, in vectorized form.

`BeliefModel` bundles the geometry and noise that every belief needs. `replay_step` applies one
(action, observation) pair to a batch of joint configurations and returns their likelihoods; it is the
single implementation of the Bayesian update used by ParticleBelief, its reinvigoration and POMCP's
node beliefs. Its rules match GeometricEnv exactly (strict inequalities, nearest-object grasp).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from voa_core.config import ExperimentConfig, LabConfig, Workspace, object_geometry
from voa_core.experiments.env import Action, GraspObs, Obs, PickAndPlace, Sense, SenseObs
from voa_core.world.episode import _truncated_normal


@dataclass(frozen=True)
class BeliefModel:
    workspace: Workspace
    footprint_half: tuple[float, float]
    grasp_tol_half: tuple[float, float]
    min_spacing: float
    p_fp: float
    p_fn: float
    probe_pos_std: float

    @property
    def deterministic(self) -> bool:
        return self.p_fp == 0.0 and self.p_fn == 0.0 and self.probe_pos_std == 0.0


def belief_model(lab: LabConfig, exp: ExperimentConfig) -> BeliefModel:
    g = object_geometry(lab, exp)
    o = exp.observation
    return BeliefModel(
        workspace=lab.workspace, footprint_half=tuple(g.footprint_half_extents), grasp_tol_half=tuple(g.grasp_tol_half),
        min_spacing=lab.min_object_spacing, p_fp=o.p_false_pos, p_fn=o.p_false_neg, probe_pos_std=o.probe_pos_std,
    )


def pairwise_min_distance(pos: np.ndarray) -> np.ndarray:
    """(M, N, 2) -> (M,) smallest pairwise distance per configuration (+inf for N < 2)."""
    m, n, _ = pos.shape
    if n < 2:
        return np.full(m, np.inf)
    d = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
    iu = np.triu_indices(n, k=1)
    return d[:, iu[0], iu[1]].min(axis=1)


def sample_prior(
    model: BeliefModel, drop_points: np.ndarray, sigma: float, m: int, rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Draw m prior configurations and keep those with valid spacing. Returns (accepted (K, N, 2), m)."""
    ws = model.workspace
    n = len(drop_points)
    mu = np.broadcast_to(drop_points, (m, n, 2))
    x = _truncated_normal(np.ascontiguousarray(mu[..., 0]), sigma, ws.x[0], ws.x[1], rng)
    y = _truncated_normal(np.ascontiguousarray(mu[..., 1]), sigma, ws.y[0], ws.y[1], rng)
    pos = np.stack([x, y], axis=-1)
    return pos[pairwise_min_distance(pos) >= model.min_spacing], m


def max_step_likelihood(model: BeliefModel, obs: Obs) -> float:
    """An upper bound on replay_step's likelihood for `obs` (used for exact rejection sampling)."""
    if isinstance(obs, SenseObs):
        return max(1.0 - model.p_fn, model.p_fp) if obs.occupied else max(model.p_fn, 1.0 - model.p_fp)
    return 1.0


def contact_prob(model: BeliefModel, pos: np.ndarray, alive: np.ndarray, x: float, y: float) -> np.ndarray:
    """(M,) probability that a probe aimed at (x, y) lands inside some alive object's footprint.

    Footprints of different objects cannot overlap (min_spacing >= footprint width, checked by the config),
    so the per-object probabilities add up exactly.
    """
    hx, hy = model.footprint_half
    dx = pos[..., 0] - x
    dy = pos[..., 1] - y
    if model.probe_pos_std == 0.0:
        per = (np.abs(dx) < hx) & (np.abs(dy) < hy)
        return np.any(per & alive, axis=1).astype(float)
    s = model.probe_pos_std
    px = ndtr((dx + hx) / s) - ndtr((dx - hx) / s)
    py = ndtr((dy + hy) / s) - ndtr((dy - hy) / s)
    return np.clip(np.sum(px * py * alive, axis=1), 0.0, 1.0)


def grasp_result(model: BeliefModel, pos: np.ndarray, alive: np.ndarray, x: float, y: float):
    """Nearest alive object per configuration and whether it is within the grasp tolerance.

    Returns (success (M,) bool, nearest index (M,) int). With no alive object, success is False.
    """
    d = np.hypot(pos[..., 0] - x, pos[..., 1] - y)
    d = np.where(alive, d, np.inf)
    k = np.argmin(d, axis=1)
    rows = np.arange(len(pos))
    tx, ty = model.grasp_tol_half
    near = pos[rows, k]
    success = np.isfinite(d[rows, k]) & (np.abs(near[:, 0] - x) < tx) & (np.abs(near[:, 1] - y) < ty)
    return success, k


def replay_step(
    model: BeliefModel, pos: np.ndarray, alive: np.ndarray, action: Action, obs: Obs,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one (action, obs) to configurations pos (M, N, 2) with alive mask (M, N).

    Returns (new alive mask, likelihood (M,)). The positions never change; a delivered object is
    marked dead. On a grasp success, every configuration removes its own nearest alive object
    (this is the "consistent removal" of spec 8: identity is carried by the slot, not by order).
    """
    x, y = float(action.x), float(action.y)
    if isinstance(action, Sense):
        if not isinstance(obs, SenseObs):
            raise TypeError(f"Sense needs a SenseObs, got {obs!r}")
        c = contact_prob(model, pos, alive, x, y)
        if obs.occupied:
            lik = c * (1.0 - model.p_fn) + (1.0 - c) * model.p_fp
        else:
            lik = c * model.p_fn + (1.0 - c) * (1.0 - model.p_fp)
        return alive, lik
    if isinstance(action, PickAndPlace):
        if not isinstance(obs, GraspObs):
            raise TypeError(f"PickAndPlace needs a GraspObs, got {obs!r}")
        success, k = grasp_result(model, pos, alive, x, y)
        if obs.success:
            new_alive = alive.copy()
            has_any = alive.any(axis=1)
            rows = np.nonzero(has_any)[0]
            new_alive[rows, k[rows]] = False
            return new_alive, success.astype(float)
        return alive, (~success).astype(float)
    raise TypeError(f"unknown action {action!r}")


def replay_history(
    model: BeliefModel, pos: np.ndarray, history: list[tuple[Action, Obs]],
) -> tuple[np.ndarray, np.ndarray]:
    """Replay a whole history from 'all alive'. Returns (alive mask, total likelihood (M,))."""
    alive = np.ones(pos.shape[:2], dtype=bool)
    lik = np.ones(len(pos))
    for a, o in history:
        alive, l_step = replay_step(model, pos, alive, a, o)
        lik = lik * l_step
        if not lik.any():
            break
    return alive, lik

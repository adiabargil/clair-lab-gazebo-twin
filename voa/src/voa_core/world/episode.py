"""Episode ground truth: drop points and true object positions (spec 01, section 4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from voa_core.config import LabConfig, PriorConfig, Workspace
from voa_core.experiments.seeding import stream_rng


class SamplingError(RuntimeError):
    """Raised when rejection sampling exceeds its retry cap."""


@dataclass(frozen=True)
class Episode:
    drop_points: np.ndarray  # (N, 2), known to the Actor
    true_positions: np.ndarray  # (N, 2), latent
    sigma: float  # prior std around each drop point
    seed: int  # episode seed; also seeds the sensing stream in GeometricEnv

    def __post_init__(self):
        for name in ("drop_points", "true_positions"):
            a = np.array(getattr(self, name), dtype=float)
            if a.ndim != 2 or a.shape[1] != 2:
                raise ValueError(f"{name} must have shape (N, 2), got {a.shape}")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.drop_points.shape != self.true_positions.shape:
            raise ValueError("drop_points and true_positions must have the same shape")

    @property
    def n_objects(self) -> int:
        return self.drop_points.shape[0]


def min_pairwise_distance(points: np.ndarray) -> float:
    """Smallest centre-to-centre distance; +inf for fewer than two points."""
    if len(points) < 2:
        return float("inf")
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return float(d[np.triu_indices(len(points), k=1)].min())


def _truncated_normal(mu: np.ndarray, sigma: float, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    """Exact inverse-CDF sample of N(mu, sigma^2) truncated to [lo, hi], elementwise."""
    a = ndtr((lo - mu) / sigma)
    b = ndtr((hi - mu) / sigma)
    u = a + rng.uniform(size=mu.shape) * (b - a)
    return np.clip(mu + sigma * ndtri(u), lo, hi)


def _check_stats(stats: dict | None, key: str, n: int) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + n


def sample_drop_points(
    ws: Workspace, n_objects: int, min_spacing: float, max_retries: int, rng: np.random.Generator,
    stats: dict | None = None,
) -> np.ndarray:
    """mu_j ~ Uniform(workspace), conditioned on pairwise spacing >= min_spacing (spec 13c.8, rejection).

    If `stats` is given, stats["drop_rejections"] is increased by the number of rejected draws.
    """
    for k in range(max_retries):
        mu = np.column_stack([rng.uniform(*ws.x, size=n_objects), rng.uniform(*ws.y, size=n_objects)])
        if min_pairwise_distance(mu) >= min_spacing:
            _check_stats(stats, "drop_rejections", k)
            return mu
    raise SamplingError(
        f"no drop points with spacing >= {min_spacing} m after {max_retries} draws (n_objects={n_objects}); "
        "raise prior.max_rejection_retries or relax the spacing"
    )


def sample_true_positions(
    drop_points: np.ndarray, sigma: float, ws: Workspace, min_spacing: float, max_retries: int,
    rng: np.random.Generator, stats: dict | None = None,
) -> np.ndarray:
    """p_j ~ N(mu_j, sigma^2 I) truncated to the workspace, conditioned on pairwise spacing >= min_spacing.

    Rejection sampling with the drop points held fixed, so the result is an exact draw from the
    Actor's prior given the drop points. If `stats` is given, stats["true_rejections"] is increased
    by the number of rejected draws.
    """
    for k in range(max_retries):
        p = np.column_stack([
            _truncated_normal(drop_points[:, 0], sigma, ws.x[0], ws.x[1], rng),
            _truncated_normal(drop_points[:, 1], sigma, ws.y[0], ws.y[1], rng),
        ])
        if min_pairwise_distance(p) >= min_spacing:
            _check_stats(stats, "true_rejections", k)
            return p
    raise SamplingError(
        f"no configuration with spacing >= {min_spacing} m after {max_retries} draws "
        f"(n_objects={len(drop_points)}, sigma={sigma}); raise prior.max_rejection_retries or relax the spacing"
    )


def sample_positions(
    lab: LabConfig, prior: PriorConfig, n_objects: int, sigma: float, rng: np.random.Generator,
    stats: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Spaced drop points ~ Uniform(workspace) (13c.8), then true positions given the drop points. Returns (drop, true)."""
    if n_objects < 1 or sigma <= 0:
        raise ValueError("n_objects must be >= 1 and sigma > 0")
    ws = lab.workspace
    drop = sample_drop_points(ws, n_objects, lab.min_object_spacing, prior.max_rejection_retries, rng, stats)
    true = sample_true_positions(drop, sigma, ws, lab.min_object_spacing, prior.max_rejection_retries, rng, stats)
    return drop, true


def sample_episode(
    lab: LabConfig, prior: PriorConfig, n_objects: int, sigma: float, seed: int, stats: dict | None = None,
) -> Episode:
    """The episode for `seed`. Uses the 'world' stream of the seed, so it is independent of sensing and policy."""
    drop, true = sample_positions(lab, prior, n_objects, sigma, stream_rng(seed, "world"), stats)
    return Episode(drop_points=drop, true_positions=true, sigma=sigma, seed=seed)

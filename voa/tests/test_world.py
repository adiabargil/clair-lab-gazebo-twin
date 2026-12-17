"""World sampling: spacing, truncation, determinism."""

import dataclasses

import numpy as np
import pytest

from voa_core.experiments.seeding import stream_rng
from voa_core.world import Episode, SamplingError, min_pairwise_distance, sample_episode, sample_true_positions


def _inside(points, ws):
    return np.all((points[:, 0] >= ws.x[0]) & (points[:, 0] <= ws.x[1])
                  & (points[:, 1] >= ws.y[0]) & (points[:, 1] <= ws.y[1]))


@pytest.mark.parametrize("sigma", [0.02, 0.05, 0.10])
def test_spacing_and_truncation_over_1000_episodes(lab, exp, sigma):
    n = exp.task.n_objects
    for seed in range(1000):
        ep = sample_episode(lab, exp.prior, n, sigma, seed)
        assert ep.drop_points.shape == ep.true_positions.shape == (n, 2)
        assert min_pairwise_distance(ep.true_positions) >= lab.min_object_spacing
        assert _inside(ep.true_positions, lab.workspace)
        assert _inside(ep.drop_points, lab.workspace)


def test_same_seed_same_episode(lab, exp):
    a = sample_episode(lab, exp.prior, 4, 0.05, seed=7)
    b = sample_episode(lab, exp.prior, 4, 0.05, seed=7)
    c = sample_episode(lab, exp.prior, 4, 0.05, seed=8)
    assert np.array_equal(a.drop_points, b.drop_points) and np.array_equal(a.true_positions, b.true_positions)
    assert not np.array_equal(a.true_positions, c.true_positions)


def test_episode_is_frozen(lab, exp):
    ep = sample_episode(lab, exp.prior, 2, 0.05, seed=0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ep.sigma = 1.0
    with pytest.raises(ValueError):
        ep.true_positions[0, 0] = 0.0  # arrays are read-only


def test_true_positions_centred_on_drop_point(lab, exp):
    # A drop point in the middle of the workspace with small sigma: truncation is negligible,
    # so the sample mean and std must match N(mu, sigma^2) (known answer, 4-sigma tolerance).
    ws = lab.workspace
    mu = np.array([[np.mean(ws.x), np.mean(ws.y)]])
    sigma, n = 0.02, 4000
    rng = stream_rng(0, "world")
    s = np.vstack([sample_true_positions(mu, sigma, ws, 0.0, 1, rng) for _ in range(n)])
    assert np.all(np.abs(s.mean(axis=0) - mu[0]) < 4 * sigma / np.sqrt(n))
    assert np.all(np.abs(s.std(axis=0) - sigma) < 0.05 * sigma)


def test_rejection_cap_raises(lab):
    # Two objects can never be 1 m apart in a 0.36 x 0.45 m workspace.
    mu = np.array([[-0.7, -0.8], [-0.7, -0.8]])
    with pytest.raises(SamplingError, match="spacing"):
        sample_true_positions(mu, 0.05, lab.workspace, 1.0, 50, stream_rng(0, "world"))


def test_episode_shape_validation():
    with pytest.raises(ValueError):
        Episode(drop_points=np.zeros((2, 2)), true_positions=np.zeros((3, 2)), sigma=0.1, seed=0)


def test_drop_points_spaced(lab, exp):
    # Spec 13c.8: drop points themselves respect min_object_spacing.
    for seed in range(500):
        ep = sample_episode(lab, exp.prior, 4, 0.05, seed)
        assert min_pairwise_distance(ep.drop_points) >= lab.min_object_spacing


def test_n4_tight_sigma_never_fails_over_2000_seeds(lab, exp):
    # Spec 13c.8 / prompt 05 phase 1: N=4, sigma=0.02 must never raise SamplingError.
    stats: dict = {}
    for seed in range(2000):
        sample_episode(lab, exp.prior, 4, 0.02, seed, stats=stats)  # raises on failure
    mean_drop = stats.get("drop_rejections", 0) / 2000
    mean_true = stats.get("true_rejections", 0) / 2000
    print(f"\nN=4 sigma=0.02 mean rejections per episode: drop={mean_drop:.2f}, true={mean_true:.2f}")
    assert mean_drop < exp.prior.max_rejection_retries and mean_true < exp.prior.max_rejection_retries

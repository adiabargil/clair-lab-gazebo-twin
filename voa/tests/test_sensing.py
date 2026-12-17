"""Probe and grasp models with known answers. Geometry comes from config (spec 13b)."""

import numpy as np
import pytest

from voa_core.config import object_geometry
from voa_core.sensing import grasp_outcome, probe_outcome

EPS = 1e-6
P = np.array([[-0.70, -0.80]])


@pytest.fixture
def geom(lab, exp):
    return object_geometry(lab, exp)


def _probe(positions, x, y, geom, rng, p_fp=0.0, p_fn=0.0, pos_std=0.0):
    return probe_outcome(positions, x, y, geom.footprint_half_extents, p_fp, p_fn, pos_std, rng)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("sign", [-1, 1])
def test_probe_footprint_edge(geom, axis, sign):
    rng = np.random.default_rng(0)
    h = geom.footprint_half_extents[axis]
    inside, outside = P[0].copy(), P[0].copy()
    inside[axis] += sign * (h - EPS)
    outside[axis] += sign * (h + EPS)
    assert _probe(P, *inside, geom, rng) is True
    assert _probe(P, *outside, geom, rng) is False


def test_probe_corner(geom):
    rng = np.random.default_rng(0)
    hx, hy = geom.footprint_half_extents
    assert _probe(P, P[0, 0] + hx - EPS, P[0, 1] + hy - EPS, geom, rng)
    assert not _probe(P, P[0, 0] + hx - EPS, P[0, 1] + hy + EPS, geom, rng)


def test_probe_no_objects(geom):
    assert not _probe(np.empty((0, 2)), -0.7, -0.8, geom, np.random.default_rng(0))


def test_probe_default_noise_is_deterministic(exp, geom):
    o = exp.observation
    assert (o.p_false_pos, o.p_false_neg, o.probe_pos_std) == (0.0, 0.0, 0.0)
    pts = [(-0.70, -0.80), (-0.70 + 0.019, -0.80), (-0.70 + 0.021, -0.80), (-0.60, -0.60)]
    for seed in range(20):
        rng = np.random.default_rng(seed)
        got = [probe_outcome(P, x, y, geom.footprint_half_extents, o.p_false_pos, o.p_false_neg,
                             o.probe_pos_std, rng) for x, y in pts]
        assert got == [True, True, False, False]


def test_probe_flip_rates(geom):
    # Known answer: hit rate at the centre is 1 - p_fn, false-hit rate far away is p_fp.
    rng = np.random.default_rng(1)
    n = 20000
    hits = np.mean([_probe(P, *P[0], geom, rng, p_fn=0.2) for _ in range(n)])
    false_hits = np.mean([_probe(P, -0.55, -0.56, geom, rng, p_fp=0.1) for _ in range(n)])
    assert abs(hits - 0.8) < 0.015
    assert abs(false_hits - 0.1) < 0.015


def test_probe_position_noise(geom):
    # With pos_std >> footprint, an aim at the centre hits with probability (2 Phi(h / std) - 1)^2.
    from scipy.stats import norm
    rng = np.random.default_rng(2)
    std, n = 0.02, 20000
    h = geom.footprint_half_extents[0]
    expected = (2 * norm.cdf(h / std) - 1) ** 2
    rate = np.mean([_probe(P, *P[0], geom, rng, pos_std=std) for _ in range(n)])
    assert abs(rate - expected) < 0.015


def test_probe_rng_consumption_independent_of_noise(geom):
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    _probe(P, *P[0], geom, a)
    _probe(P, *P[0], geom, b, p_fp=0.3, p_fn=0.3, pos_std=0.01)
    assert a.uniform() == b.uniform()


@pytest.mark.parametrize("axis", [0, 1])
def test_grasp_tolerance_edge(geom, axis):
    t = geom.grasp_tol_half[axis]
    ok, bad = P[0].copy(), P[0].copy()
    ok[axis] += t - EPS
    bad[axis] += t + EPS
    assert grasp_outcome(P, *ok, geom.grasp_tol_half) == (True, 0)
    assert grasp_outcome(P, *bad, geom.grasp_tol_half) == (False, None)


def test_grasp_picks_nearest(geom):
    two = np.array([[-0.70, -0.80], [-0.62, -0.80]])
    assert grasp_outcome(two, -0.705, -0.80, geom.grasp_tol_half) == (True, 0)
    assert grasp_outcome(two, -0.625, -0.80, geom.grasp_tol_half) == (True, 1)
    # Midpoint-ish: nearest is object 1 but it is out of tolerance -> failure, even though nothing else is closer.
    assert grasp_outcome(two, -0.655, -0.80, geom.grasp_tol_half) == (False, None)


def test_grasp_nearest_only(geom):
    # Object 0 is inside the tolerance box (dx = dy = 0.0145, dist 0.0205), object 1 is nearer (dist 0.016)
    # but out of tolerance in y. The grasp acts on the nearest object only, so it fails.
    x, y = -0.70, -0.80
    two = np.array([[x + 0.0145, y + 0.0145], [x, y + 0.016]])
    assert np.hypot(*(two[1] - (x, y))) < np.hypot(*(two[0] - (x, y)))
    assert grasp_outcome(two, x, y, geom.grasp_tol_half) == (False, None)


def test_grasp_no_objects(geom):
    assert grasp_outcome(np.empty((0, 2)), -0.7, -0.8, geom.grasp_tol_half) == (False, None)

"""ParticleBelief with noisy probe likelihoods against brute-force grid posteriors (spec 13d, D3), and the
pairwise spacing constraint in every move."""

import dataclasses
import time

import numpy as np
import pytest
from scipy.special import ndtr

from voa_core.belief import make_belief, replay_history
from voa_core.belief.model import belief_model, pairwise_min_distance
from voa_core.experiments.env import GraspObs, PickAndPlace, Sense, SenseObs

NOISE = dict(p_false_pos=0.05, p_false_neg=0.10, probe_pos_std=0.004)


def _noisy(exp, n_particles=5000, sweeps=1):
    return dataclasses.replace(
        exp, observation=dataclasses.replace(exp.observation, **NOISE),
        belief=dataclasses.replace(exp.belief, n_particles=n_particles, rejuv_sweeps=sweeps))


def _trunc_logpdf_1d(v, mu, s, lo, hi):
    z = (v - mu) / s
    return -0.5 * z * z - np.log(ndtr((hi - mu) / s) - ndtr((lo - mu) / s))


def _box_mass_particles(b, j, box):
    return b.mass_in_box(j, *box)


def _box_mass_grid(pts, w, box):
    inside = (pts[:, 0] >= box[0]) & (pts[:, 0] <= box[1]) & (pts[:, 1] >= box[2]) & (pts[:, 1] <= box[3])
    return float(w[inside].sum())


def _force_rejuvenation(b, times):
    """Resample to equal weights and run the rejuvenation kernel `times` more times (it must leave the posterior invariant)."""
    b._reinvigorate(depleted=False)
    for _ in range(times):
        b._gibbs_sweeps()


HIST_N1 = [
    (Sense(-0.72, -0.78), SenseObs(False)),
    (Sense(-0.70, -0.76), SenseObs(True)),
    (Sense(-0.69, -0.775), SenseObs(False)),
    (Sense(-0.705, -0.745), SenseObs(True)),
    (PickAndPlace(-0.73, -0.74), GraspObs(False)),
]


def test_noisy_n1_matches_grid_posterior(lab, exp):
    ex = _noisy(exp)
    mu = np.array([[-0.72, -0.78]])
    sigma = 0.03
    b = make_belief("particle", lab, ex, mu, sigma, np.random.default_rng(11))
    for a, o in HIST_N1:
        b.update(a, o)
    _force_rejuvenation(b, times=3)  # many MH steps: any bias in the kernel would show up here
    assert b.stats["gibbs_moves"] > 0

    # brute-force posterior on a 1 mm grid over the whole workspace
    ws = lab.workspace
    gx = np.arange(ws.x[0] + 0.0005, ws.x[1], 0.001)
    gy = np.arange(ws.y[0] + 0.0005, ws.y[1], 0.001)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    logp = _trunc_logpdf_1d(pts[:, 0], mu[0, 0], sigma, *ws.x) + _trunc_logpdf_1d(pts[:, 1], mu[0, 1], sigma, *ws.y)
    _, lik = replay_history(belief_model(lab, ex), pts[:, None, :], HIST_N1)
    w = np.exp(logp - logp.max()) * lik
    w /= w.sum()

    boxes = [(-0.725, -0.685, -0.765, -0.725), (-0.74, -0.70, -0.80, -0.76), (-0.73, -0.71, -0.76, -0.74),
             (-0.80, -0.72, -0.85, -0.78), (-0.70, -0.66, -0.75, -0.71)]
    for box in boxes:
        pm, gm = _box_mass_particles(b, 0, box), _box_mass_grid(pts, w, box)
        # MC error of a box mass with ~5000 (correlated) particles: 3 x sqrt(p(1-p)/1000) + grid error
        tol = 3 * np.sqrt(max(gm * (1 - gm), 1e-3) / 1000) + 0.005
        assert abs(pm - gm) < tol, (box, pm, gm, tol)
    m_grid = (w[:, None] * pts).sum(axis=0)
    assert np.allclose(b.mean(0), m_grid, atol=0.002)


HIST_N2 = [
    (Sense(-0.76, -0.80), SenseObs(True)),
    (Sense(-0.70, -0.78), SenseObs(False)),
    (Sense(-0.675, -0.765), SenseObs(True)),
    (Sense(-0.72, -0.79), SenseObs(False)),
]


def test_noisy_n2_matches_coarse_pair_grid(lab, exp):
    t0 = time.time()
    ex = _noisy(exp)
    model = belief_model(lab, ex)
    mu = np.array([[-0.76, -0.80], [-0.68, -0.77]])  # 8.5 cm apart: the 7 cm spacing constraint is active
    sigma = 0.02
    b = make_belief("particle", lab, ex, mu, sigma, np.random.default_rng(5))
    for a, o in HIST_N2:
        b.update(a, o)
    _force_rejuvenation(b, times=3)

    # brute force over pairs on a 2.5 mm grid, +-3 sigma around each drop point (truncation is negligible there)
    h = 0.0025
    g = np.arange(-3 * sigma + h / 2, 3 * sigma, h)
    G = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    p0, p1 = mu[0] + G, mu[1] + G
    logp0 = -0.5 * np.sum(G ** 2, axis=1) / sigma ** 2
    m0 = np.zeros(len(G))
    m1 = np.zeros(len(G))
    chunk = 200
    for s in range(0, len(G), chunk):
        a = p0[s:s + chunk]
        pos = np.stack([np.repeat(a, len(G), axis=0), np.tile(p1, (len(a), 1))], axis=1)  # (c*K, 2, 2)
        _, lik = replay_history(model, pos, HIST_N2)
        lik = lik * (pairwise_min_distance(pos) >= model.min_spacing)
        wp = (np.exp(np.repeat(logp0[s:s + chunk], len(G)) + np.tile(logp0, len(a))) * lik).reshape(len(a), len(G))
        m0[s:s + chunk] += wp.sum(axis=1)
        m1 += wp.sum(axis=0)
    z = m0.sum()
    m0, m1 = m0 / z, m1 / z

    boxes0 = [(-0.78, -0.74, -0.82, -0.78), (-0.77, -0.75, -0.81, -0.79), (-0.80, -0.76, -0.80, -0.76)]
    boxes1 = [(-0.695, -0.655, -0.785, -0.745), (-0.685, -0.665, -0.775, -0.755), (-0.70, -0.66, -0.80, -0.78)]
    for j, (pts, w, boxes) in enumerate([(p0, m0, boxes0), (p1, m1, boxes1)]):
        for box in boxes:
            pm, gm = _box_mass_particles(b, j, box), _box_mass_grid(pts, w, box)
            tol = 3 * np.sqrt(max(gm * (1 - gm), 1e-3) / 1000) + 0.02  # + coarse-grid discretization
            assert abs(pm - gm) < tol, (j, box, pm, gm, tol)
        m_grid = (w[:, None] * pts).sum(axis=0)
        assert np.allclose(b.mean(j), m_grid, atol=0.003), (j, b.mean(j), m_grid)
    assert time.time() - t0 < 30


@pytest.mark.parametrize("noisy", [False, True])
def test_spacing_holds_after_every_move(lab, exp, noisy):
    ex = _noisy(exp, n_particles=2000) if noisy else dataclasses.replace(
        exp, belief=dataclasses.replace(exp.belief, n_particles=2000))
    mu = np.array([[-0.80, -0.90], [-0.72, -0.88], [-0.62, -0.62]])  # first two 8.2 cm apart
    b = make_belief("particle", lab, ex, mu, 0.04, np.random.default_rng(2))
    sp = lab.min_object_spacing
    assert np.all(pairwise_min_distance(b.pos) >= sp)  # prior joint draws
    hist = [(Sense(-0.76, -0.89), SenseObs(True)), (Sense(-0.80, -0.90), SenseObs(False)),
            (Sense(-0.72, -0.88), SenseObs(False)), (Sense(-0.745, -0.885), SenseObs(True))]
    for a, o in hist:
        b.update(a, o)
        assert np.all(pairwise_min_distance(b.pos) >= sp)
    _force_rejuvenation(b, times=2)  # Gibbs / MH moves
    assert np.all(pairwise_min_distance(b.pos) >= sp)
    b._reinvigorate(depleted=True)  # fresh joint draws (+ repair path if needed)
    assert np.all(pairwise_min_distance(b.pos) >= sp)
    # POMCP root sampling draws whole particles, so it inherits the constraint
    pos, _ = b.sample_weighted_particles(500, np.random.default_rng(0))
    assert np.all(pairwise_min_distance(pos) >= sp)

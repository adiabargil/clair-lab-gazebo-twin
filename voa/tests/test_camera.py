"""DRAFT (spec 02): Helper camera model with a deviation D, the association likelihood, the exact query posterior,
and the `trusting` bias."""

import dataclasses

import numpy as np
import pytest

from voa_core.belief import FactoredMaskedBelief, belief_model, make_belief, replay_history
from voa_core.belief.model import pairwise_min_distance
from voa_core.experiments.env import Sense, SenseObs
from voa_core.sensing.camera import (
    CameraModel, DetectionObs, apply_deviation, condition_particle_belief_on_query, detect, detection_likelihood,
    factored_query_update, hypotheses, planar_deviation, sample_query_posterior,
)

I4 = np.eye(4)


def _cam(lab, s=0.005, p_miss=0.0, fp=0.0):
    ws = lab.workspace
    return CameraModel(fov=(ws.x[0], ws.x[1], ws.y[0], ws.y[1]), pos_std=s, p_miss=p_miss, fp_rate=fp)


def _g(d2, s):
    return np.exp(-0.5 * d2 / s ** 2) / (2 * np.pi * s ** 2)


def test_deviation_matrix():
    d = planar_deviation(0.02, -0.01, np.pi / 2)
    assert np.allclose(apply_deviation(d, np.array([[1.0, 0.0]])), [[0.02, 0.99]])
    assert np.allclose(apply_deviation(np.linalg.inv(d), apply_deviation(d, np.array([[0.3, -0.7]]))), [[0.3, -0.7]])


def test_detect_reports_through_true_deviation(lab):
    p = np.array([[-0.80, -0.90], [-0.62, -0.62]])
    cam = _cam(lab, s=0.0)
    z = detect(p, I4, cam, np.random.default_rng(0)).array()
    assert sorted(map(tuple, z)) == sorted(map(tuple, p))
    t = planar_deviation(0.02, -0.01, 0.0)
    z = detect(p, t, cam, np.random.default_rng(0)).array()
    assert sorted(map(tuple, np.round(z, 12))) == sorted(map(tuple, np.round(p + [0.02, -0.01], 12)))
    r = planar_deviation(0.0, 0.0, np.deg2rad(2))
    z = detect(p, r, cam, np.random.default_rng(0)).array()
    assert np.allclose(sorted(map(tuple, z)), sorted(map(tuple, apply_deviation(r, p))))
    # misses: empirical rate
    miss = _cam(lab, s=0.0, p_miss=0.3)
    rng = np.random.default_rng(1)
    counts = [len(detect(p, I4, miss, rng).points) for _ in range(4000)]
    assert np.mean(counts) == pytest.approx(2 * 0.7, abs=0.03)


def test_hypothesis_enumeration():
    assert len(hypotheses(2, 2, False)) == 2
    assert len(hypotheses(1, 3, True)) == 4
    assert len(hypotheses(4, 4, False)) == 24
    assert all(len(set(j for j in h if j >= 0)) == sum(j >= 0 for j in h) for h in hypotheses(3, 4, True))


def test_likelihood_known_answers(lab):
    s = 0.01
    cam = _cam(lab, s=s, p_miss=0.1)
    x = np.array([[[-0.70, -0.80]]])
    alive = np.ones((1, 1), bool)
    z = DetectionObs(((-0.705, -0.79),))
    d2 = 0.005 ** 2 + 0.01 ** 2
    assert detection_likelihood(x, alive, z, cam, I4)[0] == pytest.approx(0.9 * _g(d2, s))
    assert detection_likelihood(x, alive, DetectionObs(()), cam, I4)[0] == pytest.approx(0.1)  # a miss
    # two objects, two detections: sum of the two assignments
    x2 = np.array([[[-0.70, -0.80], [-0.66, -0.80]]])
    z2 = DetectionObs(((-0.69, -0.80), (-0.67, -0.80)))
    a = _g(0.01 ** 2, s) * _g(0.01 ** 2, s)  # (0->0, 1->1)
    b = _g(0.03 ** 2, s) * _g(0.03 ** 2, s)  # swapped
    lik = detection_likelihood(x2, np.ones((1, 2), bool), z2, cam, I4)[0]
    assert lik == pytest.approx(0.81 * (a + b))
    assert detection_likelihood(x2, np.ones((1, 2), bool), z2, cam, I4, association="map")[0] == pytest.approx(0.81 * a)
    # false positives: one detection, one object
    fp = _cam(lab, s=s, p_miss=0.1, fp=0.5)
    lam_a = 0.5 / fp.fov_area
    assert detection_likelihood(x, alive, z, fp, I4)[0] == pytest.approx(0.9 * _g(d2, s) + 0.1 * lam_a)
    # without false positives, more detections than objects is impossible
    assert detection_likelihood(x, alive, z2, cam, I4)[0] == 0.0
    # a dead slot is not detectable
    assert detection_likelihood(x2, np.array([[True, False]]), z, cam, I4)[0] == pytest.approx(
        0.9 * _g(np.sum((x2[0, 0] - z.array()[0]) ** 2), s))


def test_query_sampler_matches_importance_weighting(lab, exp):
    # Moderate camera noise, so prior particles reweighted by the likelihood are a valid reference.
    rng = np.random.default_rng(3)
    mu = np.array([[-0.78, -0.80], [-0.68, -0.78]])
    sigma, cam = 0.04, _cam(lab, s=0.02, p_miss=0.2)
    obs = DetectionObs(((-0.74, -0.79),))  # one detection between the two drop points: the association is ambiguous
    model = belief_model(lab, exp)
    xs = sample_query_posterior(mu, sigma, obs, cam, I4, lab.workspace, lab.min_object_spacing, 20000, rng, 10**7)
    assert len(xs) == 20000 and np.all(pairwise_min_distance(xs) >= lab.min_object_spacing)
    from voa_core.belief.model import sample_prior
    pr, _ = sample_prior(model, mu, sigma, 400000, rng)
    w = detection_likelihood(pr, np.ones(pr.shape[:2], bool), obs, cam, I4)
    w /= w.sum()
    for j in range(2):
        for box in [(-0.78, -0.72, -0.82, -0.76), (-0.70, -0.64, -0.80, -0.74), (-0.82, -0.76, -0.84, -0.78)]:
            ins = lambda p: (p[..., 0] >= box[0]) & (p[..., 0] <= box[1]) & (p[..., 1] >= box[2]) & (p[..., 1] <= box[3])
            a, b = ins(xs[:, j]).mean(), float(w @ ins(pr[:, j]))
            assert abs(a - b) < 0.015, (j, box, a, b)


def _true_and_belief(lab, exp, seed=0):
    mu = np.array([[-0.80, -0.90], [-0.64, -0.66]])
    truth = mu + [[0.03, 0.02], [-0.02, 0.04]]
    b = make_belief("particle", lab, exp, mu, 0.05, np.random.default_rng(seed))
    return mu, truth, b


def test_identity_small_noise_collapses_on_truth(lab, exp):
    _, truth, b = _true_and_belief(lab, exp)
    cam = _cam(lab, s=0.001)
    obs = detect(truth, I4, cam, np.random.default_rng(0))
    condition_particle_belief_on_query(b, obs, cam, I4)
    h = exp.greedy.box_half_width
    for j in range(2):
        assert b.mass_in_box(j, truth[j, 0] - h, truth[j, 0] + h, truth[j, 1] - h, truth[j, 1] + h) >= 0.99
        assert np.linalg.norm(b.mean(j) - truth[j]) < 0.002


@pytest.mark.parametrize("dev", [(0.02, -0.01, 0.0), (0.0, 0.0, np.deg2rad(2))])
def test_trusting_is_biased_by_exactly_d(lab, exp, dev):
    _, truth, b = _true_and_belief(lab, exp)
    d = planar_deviation(*dev)
    cam = _cam(lab, s=0.001)
    obs = detect(truth, d, cam, np.random.default_rng(0))
    trusting, oracle = b, b.copy()
    condition_particle_belief_on_query(trusting, obs, cam, I4)  # trusting: assumes D = I
    condition_particle_belief_on_query(oracle, obs, cam, d)  # oracle: knows D
    shifted = apply_deviation(d, truth)
    for j in range(2):
        assert np.linalg.norm(trusting.mean(j) - shifted[j]) < 0.0015  # the trusting belief sits at D . p
        assert np.linalg.norm(oracle.mean(j) - truth[j]) < 0.0015


def test_reinvigoration_keeps_camera_term(lab, exp):
    # After the query, probes trigger reinvigoration: fresh draws come from the post-query sampler, MH keeps the
    # camera likelihood in the target, and every particle stays consistent with the probe history.
    _, truth, b = _true_and_belief(lab, exp)
    cam = _cam(lab, s=0.01)
    obs = detect(truth, I4, cam, np.random.default_rng(0))
    condition_particle_belief_on_query(b, obs, cam, I4)
    for q in (truth[0] + [0.025, 0.0], truth[0] + [-0.025, 0.0], truth[0] + [0.0, 0.025], truth[0]):
        b.update(Sense(*q), SenseObs(bool(np.all(np.abs(truth[0] - q) < 0.02))))
    assert b.stats["reinvigorations"] >= 1 and b.stats["gibbs_moves"] > 0
    _, lik = replay_history(b.model, b.pos, b.history)
    assert np.all(lik[b.w > 0] > 0) and np.all(b.base_lik(b.pos) > 0)
    h = 0.02
    assert b.mass_in_box(0, truth[0, 0] - h, truth[0, 0] + h, truth[0, 1] - h, truth[0, 1] + h) > 0.99


def test_factored_hungarian_update(lab, exp):
    mu = np.array([[-0.80, -0.90], [-0.64, -0.66]])
    fb = FactoredMaskedBelief(belief_model(lab, exp), mu, 0.05, 0.0)
    cam = _cam(lab, s=0.005)
    obs = DetectionObs(((-0.63, -0.67), (-0.79, -0.89)))  # given in swapped order
    pairs = factored_query_update(fb, obs, cam, I4)
    assert sorted(pairs) == [(0, 1), (1, 0)]
    k = 0.05 ** 2 / (0.05 ** 2 + 0.005 ** 2)
    assert np.allclose(fb.slots[1].mu, mu[1] + k * (np.array([-0.63, -0.67]) - mu[1]))
    assert fb.slots[0].sigma == pytest.approx(np.sqrt(0.05 ** 2 * 0.005 ** 2 / (0.05 ** 2 + 0.005 ** 2)))

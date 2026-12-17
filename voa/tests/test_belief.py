"""ParticleBelief and FactoredMaskedBelief: known answers, agreement at N = 1, reinvigoration, determinism."""

import dataclasses

import numpy as np
import pytest
from scipy.special import ndtr

from voa_core.belief import (
    BeliefDepletedError, FactoredMaskedBelief, ParticleBelief, belief_model, make_belief, replay_history,
)
from voa_core.experiments.env import GraspObs, PickAndPlace, Sense, SenseObs

MU1 = np.array([[-0.72, -0.78]])
MU2 = np.array([[-0.80, -0.90], [-0.62, -0.62]])


def _rng(s=0):
    return np.random.default_rng(s)


def _particle(lab, exp, mu, sigma, seed=0, n=None):
    if n is not None:
        exp = dataclasses.replace(exp, belief=dataclasses.replace(exp.belief, n_particles=n))
    return make_belief("particle", lab, exp, mu, sigma, _rng(seed))


def _factored(lab, exp, mu, sigma, margin=None):
    m = exp.factored_belief.no_update_margin if margin is None else margin
    return FactoredMaskedBelief(belief_model(lab, exp), mu, sigma, m)


def _box(x, y, h):
    return (x - h, x + h, y - h, y + h)


# ---------------------------------------------------------------- known answers


def test_factored_prior_mass_is_analytic(lab, exp):
    # Far from the workspace edges the truncation is negligible: mass = product of 1D CDF differences.
    b = _factored(lab, exp, MU1, 0.02)
    h = 0.015
    expected = (ndtr(h / 0.02) - ndtr(-h / 0.02)) ** 2
    assert b.mass_in_box(0, *_box(*MU1[0], h)) == pytest.approx(expected, rel=1e-3)
    assert np.allclose(b.mean(0), MU1[0], atol=1e-6)
    s = b.marginal_samples(0, 20000, _rng())
    assert np.allclose(s.mean(axis=0), MU1[0], atol=4 * 0.02 / np.sqrt(20000))
    assert s.std(axis=0) == pytest.approx([0.02, 0.02], rel=0.05)


def test_particle_prior_matches_drop_point(lab, exp):
    b = _particle(lab, exp, MU1, 0.02)
    assert np.allclose(b.mean(0), MU1[0], atol=4 * 0.02 / np.sqrt(b.n_particles))
    assert b.n_remaining == 1 and b.alive_prob(0) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["particle", "factored"])
def test_miss_clears_footprint(lab, exp, kind):
    b = _particle(lab, exp, MU1, 0.05) if kind == "particle" else _factored(lab, exp, MU1, 0.05)
    hx, _ = belief_model(lab, exp).footprint_half
    shrink = 0.0 if kind == "particle" else exp.factored_belief.no_update_margin
    before = b.mass_in_box(0, *_box(*MU1[0], hx - shrink))
    assert before > 0.03
    b.update(Sense(*MU1[0]), SenseObs(False))
    assert b.mass_in_box(0, *_box(*MU1[0], hx - shrink - 1e-9)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("kind", ["particle", "factored"])
def test_hit_concentrates_inside_footprint(lab, exp, kind):
    b = _particle(lab, exp, MU1, 0.05) if kind == "particle" else _factored(lab, exp, MU1, 0.05)
    hx, _ = belief_model(lab, exp).footprint_half
    grow = 0.0 if kind == "particle" else exp.factored_belief.no_update_margin
    q = MU1[0] + [0.03, -0.01]
    assert b.mass_in_box(0, *_box(*q, hx + grow)) < 0.3
    b.update(Sense(*q), SenseObs(True))
    assert b.mass_in_box(0, *_box(*q, hx + grow + 1e-9)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("kind", ["particle", "factored"])
def test_grasp_success_removes_and_failure_masks(lab, exp, kind):
    mk = (lambda mu: _particle(lab, exp, mu, 0.02)) if kind == "particle" else (lambda mu: _factored(lab, exp, mu, 0.02))
    tx, _ = belief_model(lab, exp).grasp_tol_half
    b = mk(MU1)
    b.update(PickAndPlace(*MU1[0]), GraspObs(False))
    assert b.mass_in_box(0, *_box(*MU1[0], tx - 1e-9)) == pytest.approx(0.0, abs=1e-12)
    assert b.n_remaining == 1
    b2 = mk(MU2)
    b2.update(PickAndPlace(*MU2[1]), GraspObs(True))
    assert b2.n_remaining == 1
    assert b2.alive_prob(1) == pytest.approx(0.0, abs=1e-9) and b2.alive_prob(0) == pytest.approx(1.0)
    assert b2.sample(5, _rng()).shape == (5, 1, 2)


def test_soft_probe_noise_keeps_mass(lab, exp):
    noisy = dataclasses.replace(exp, observation=dataclasses.replace(exp.observation, p_false_neg=0.2))
    b = make_belief("particle", lab, noisy, MU1, 0.05, _rng())
    box = _box(*MU1[0], 0.02)
    before = b.mass_in_box(0, *box)
    b.update(Sense(*MU1[0]), SenseObs(False))
    # Bayes: m' = 0.2 m / (0.2 m + (1 - m)) for the footprint mass m.
    expected = 0.2 * before / (0.2 * before + (1 - before))
    assert b.mass_in_box(0, *box) == pytest.approx(expected, abs=0.01)


# ---------------------------------------------------------------- agreement at N = 1

HISTORY_N1 = [
    (Sense(-0.72, -0.78), SenseObs(False)),
    (Sense(-0.69, -0.80), SenseObs(False)),
    (Sense(-0.74, -0.74), SenseObs(True)),
    (PickAndPlace(-0.735, -0.735), GraspObs(False)),
]


def test_beliefs_agree_at_n1(lab, exp):
    # Same model: margin 0 makes the factored update the exact Bayes update at N = 1.
    pb = _particle(lab, exp, MU1, 0.05, seed=3)
    fb = _factored(lab, exp, MU1, 0.05, margin=0.0)
    for a, o in HISTORY_N1:
        pb.update(a, o)
        fb.update(a, o)
        n_eff = pb.ess()
        tol_mean = 5 * 0.03 / np.sqrt(n_eff)  # posterior std <= 3 cm here; 5-sigma MC tolerance
        assert np.allclose(pb.mean(0), fb.mean(0), atol=tol_mean), (a, pb.mean(0), fb.mean(0))
        for box in (_box(-0.73, -0.75, 0.015), _box(-0.75, -0.73, 0.01), _box(-0.70, -0.76, 0.02)):
            pm, fm = pb.mass_in_box(0, *box), fb.mass_in_box(0, *box)
            assert abs(pm - fm) < 5 * np.sqrt(max(fm * (1 - fm), 1e-4) / n_eff) + 1e-3, (a, box, pm, fm)


# ---------------------------------------------------------------- N = 2


def test_hit_near_a_does_not_collapse_b(lab, exp):
    b = _particle(lab, exp, MU2, 0.05)
    box_b = _box(*MU2[1], 0.05)
    mean_b, mass_b = b.mean(1), b.mass_in_box(1, *box_b)
    b.update(Sense(*(MU2[0] + 0.01)), SenseObs(True))
    assert np.linalg.norm(b.mean(1) - mean_b) < 0.005
    assert b.mass_in_box(1, *box_b) == pytest.approx(mass_b, abs=0.03)
    hx, hy = belief_model(lab, exp).footprint_half
    assert b.mass_in_box(0, *_box(*(MU2[0] + 0.01), hx)) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------- reinvigoration


def test_reinvigoration_under_misses_stays_consistent(lab, exp):
    b = _particle(lab, exp, MU1, 0.05, n=2000)
    xs = np.linspace(-0.80, -0.64, 5)
    for x in xs:
        for y in (-0.80, -0.76):
            b.update(Sense(x, y), SenseObs(False))
    assert b.stats["reinvigorations"] >= 1
    assert b.stats["cap_hits"] == 0
    _, lik = replay_history(b.model, b.pos, b.history)
    assert np.all(lik[b.w > 0] > 0), "a weighted particle contradicts a past observation"
    # Reinvigoration replaces duplicates: the particle set keeps many distinct configurations.
    assert len(np.unique(b.pos[:, 0, 0])) > 0.5 * b.n_particles


def test_depletion_recovers_or_raises(lab, exp):
    b = _particle(lab, exp, MU1, 0.02, n=500)
    # A hit 4 sigma away: almost no particle survives, the full depletion path refills from the prior.
    q = MU1[0] + [0.0, 0.10]
    b.update(Sense(*q), SenseObs(True))
    assert b.mass_in_box(0, *_box(*q, 0.02)) == pytest.approx(1.0)
    # An impossible history (hit outside the workspace support is not allowed, so use contradictory hits).
    tiny = dataclasses.replace(exp, belief=dataclasses.replace(exp.belief, n_particles=50, reinvig_batch=100,
                                                                 reinvig_max_draws=200))
    c = make_belief("particle", lab, tiny, MU1, 0.02, _rng())
    c.update(Sense(-0.72, -0.78), SenseObs(True))
    with pytest.raises(BeliefDepletedError):
        c.update(Sense(-0.62, -0.78), SenseObs(True))  # 10 cm away: the single object cannot touch both


# ---------------------------------------------------------------- determinism and copy


def _run_history(lab, exp, seed):
    b = _particle(lab, exp, MU2, 0.05, seed=seed, n=1000)
    for a, o in [(Sense(-0.80, -0.90), SenseObs(False)), (Sense(-0.78, -0.92), SenseObs(True)),
                 (PickAndPlace(-0.78, -0.92), GraspObs(True))]:
        b.update(a, o)
    return b


def test_seeded_determinism(lab, exp):
    a, b, c = _run_history(lab, exp, 5), _run_history(lab, exp, 5), _run_history(lab, exp, 6)
    assert np.array_equal(a.pos, b.pos) and np.array_equal(a.w, b.w) and np.array_equal(a.alive, b.alive)
    assert not np.array_equal(a.pos, c.pos)


def test_copy_is_independent(lab, exp):
    a = _run_history(lab, exp, 5)
    b = a.copy()
    b.update(Sense(-0.62, -0.62), SenseObs(False))
    assert len(a.history) == 3 and len(b.history) == 4
    f = _factored(lab, exp, MU2, 0.05)
    g = f.copy()
    g.update(Sense(-0.62, -0.62), SenseObs(False))
    assert f.slots[1].masks == [] and len(g.slots[1].masks) == 1


def test_interfaces_match(lab, exp):
    for b in (_particle(lab, exp, MU2, 0.05, n=500), _factored(lab, exp, MU2, 0.05)):
        assert isinstance(b, (ParticleBelief, FactoredMaskedBelief))
        assert b.n_objects == 2 and b.n_remaining == 2
        assert b.sample(7, _rng()).shape == (7, 2, 2)
        assert b.marginal_samples(1, 9, _rng()).shape == (9, 2)
        assert b.mean(0).shape == (2,)


def test_gibbs_rejuvenation_keeps_diversity_at_n2(lab, exp):
    # The joint-draw acceptance collapses here (two hits and a grasp at N = 2); Gibbs moves keep the set diverse.
    mu = np.array([[-0.67069379, -0.98156191], [-0.80287678, -0.99256256]])
    b = _particle(lab, exp, mu, 0.05, seed=0)
    for a, o in [(Sense(-0.6707, -0.9816), SenseObs(False)), (Sense(-0.63, -0.95), SenseObs(True)),
                 (PickAndPlace(-0.627, -0.948), GraspObs(True)), (Sense(-0.80, -0.99), SenseObs(False)),
                 (Sense(-0.735, -0.94), SenseObs(True))]:
        b.update(a, o)
    _, lik = replay_history(b.model, b.pos, b.history)
    assert np.all(lik[b.w > 0] > 0)
    assert b.stats["gibbs_moves"] > 0
    alive_pos = b.pos[b.alive].reshape(-1, 2)
    assert len(np.unique(alive_pos[:, 0])) > 0.3 * b.n_particles
    # The remaining object is inside the last hit footprint in every particle.
    assert np.all(np.abs(alive_pos - [-0.735, -0.94]) < 0.02)

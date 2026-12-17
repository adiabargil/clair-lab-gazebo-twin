"""The greedy policy: concentrated -> grasp, diffuse -> sense, last-step grasp, sense separation."""

import dataclasses

import numpy as np
import pytest

from voa_core.belief import make_belief
from voa_core.experiments.env import PickAndPlace, Sense, SenseObs
from voa_core.policies.greedy import GreedyPolicy, best_grasp_point

MU = np.array([[-0.72, -0.78]])


def _policy(lab, exp, seed=0, **over):
    cfg = dataclasses.replace(exp.greedy, **over)
    p = GreedyPolicy(cfg, lab.workspace)
    p.reset(None, np.random.default_rng(seed))
    return p


def _point_belief(lab, exp, xy, n=200):
    """A hand-built ParticleBelief with all mass on one point."""
    b = make_belief("particle", lab, dataclasses.replace(exp, belief=dataclasses.replace(exp.belief, n_particles=n)),
                    np.array([xy]), 0.02, np.random.default_rng(0))
    b.pos[:] = np.array(xy)
    return b


def test_concentrated_belief_grasps_there(lab, exp):
    xy = (-0.70, -0.85)
    b = _point_belief(lab, exp, xy)
    a = _policy(lab, exp).act(b, steps_left=10)
    assert isinstance(a, PickAndPlace) and (a.x, a.y) == pytest.approx(xy)


def test_diffuse_belief_senses(lab, exp):
    b = make_belief("particle", lab, exp, MU, 0.10, np.random.default_rng(0))
    a = _policy(lab, exp).act(b, steps_left=10)
    assert isinstance(a, Sense)
    assert lab.workspace.contains((a.x, a.y))


def test_factored_belief_supported(lab, exp):
    b = make_belief("factored", lab, exp, MU, 0.10, np.random.default_rng(0))
    assert isinstance(_policy(lab, exp).act(b, steps_left=10), Sense)


@pytest.mark.parametrize("flag,expected", [(True, PickAndPlace), (False, Sense)])
def test_grasp_on_last_step(lab, exp, flag, expected):
    b = make_belief("particle", lab, exp, MU, 0.10, np.random.default_rng(0))
    p = _policy(lab, exp, grasp_on_last_step=flag)
    assert isinstance(p.act(b, steps_left=2), Sense)
    assert isinstance(p.act(b, steps_left=1), expected)


def test_sense_never_repeated_within_separation(lab, exp):
    # A belief that does not change after a miss (miss far from all particles is impossible to arrange
    # for every candidate, so instead freeze the belief): the greedy keeps choosing the same best point,
    # and the nudge must keep every sense point >= min_sense_separation from all earlier ones.
    b = make_belief("particle", lab, exp, MU, 0.05, np.random.default_rng(0))
    p = _policy(lab, exp, threshold=1.0, grasp_on_last_step=False)
    pts = []
    for _ in range(25):
        a = p.act(b, steps_left=10)
        assert isinstance(a, Sense)
        pts.append((a.x, a.y))
    pts = np.array(pts)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    d[np.diag_indices(len(pts))] = np.inf
    assert d.min() >= exp.greedy.min_sense_separation - 1e-12


def test_policy_uses_only_belief_and_is_seeded(lab, exp):
    b = make_belief("particle", lab, exp, MU, 0.05, np.random.default_rng(0))
    a1 = _policy(lab, exp, seed=4).act(b, 10)
    a2 = _policy(lab, exp, seed=4).act(b, 10)
    assert a1 == a2


def test_mass_after_hit_is_partial(lab, exp):
    # After a hit the mass is spread over the 4 x 4 cm footprint, so the best 3 x 3 cm box holds a large
    # but not full share: about 9/16 for a flat posterior, more for a peaked one.
    b = make_belief("particle", lab, exp, MU, 0.02, np.random.default_rng(0))
    b.update(Sense(*MU[0]), SenseObs(True))
    (score, _, _), _ = best_grasp_point(b, exp.greedy, np.random.default_rng(0))
    assert 9 / 16 - 0.05 < score < 1.0


def test_dense_sensed_patch_relaxes_separation_instead_of_raising(lab, exp):
    # D23: all the mass sits inside a patch that is already probed on a 2 mm grid, so no candidate is >= 3 mm from
    # every sensed point and nudging cannot escape. The policy senses the candidate farthest from the sensed points.
    xy = (-0.72, -0.78)
    b = _point_belief(lab, exp, xy)
    p = _policy(lab, exp, threshold=1.1, grasp_on_last_step=False)
    g = np.arange(-0.05, 0.0501, 0.002)
    p.sensed = [np.array([xy[0] + dx, xy[1] + dy]) for dx in g for dy in g]
    a = p.act(b, steps_left=10)
    assert isinstance(a, Sense) and np.allclose((a.x, a.y), xy)
    assert p.last_info["separation_relaxed"] < exp.greedy.min_sense_separation

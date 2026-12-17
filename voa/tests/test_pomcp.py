"""POMCP domain: the pomdp_py models agree with GeometricEnv; the planner runs and is seeded."""

import numpy as np
import pytest

from voa_core.experiments.env import GeometricEnv, PickAndPlace, Sense
from voa_core.experiments.runner import Condition, belief_factory_for, make_policy, run_episode
from voa_core.policies.pomcp import NOOP, ObservationModel, PAction, PObs, PState, RewardModel, TransitionModel
from voa_core.world import Episode, sample_episode


def _random_case(lab, rng):
    ws = lab.workspace
    n = int(rng.integers(1, 5))
    while True:
        p = np.column_stack([rng.uniform(*ws.x, n), rng.uniform(*ws.y, n)])
        d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(n)
        if d.min() >= lab.min_object_spacing:
            break
    j = int(rng.integers(n))
    if rng.uniform() < 0.6:  # near an object, so hits and grasp successes happen often
        xy = p[j] + rng.uniform(-0.025, 0.025, 2)
    else:
        xy = np.array([rng.uniform(*ws.x), rng.uniform(*ws.y)])
    xy = np.clip(xy, [ws.x[0], ws.y[0]], [ws.x[1], ws.y[1]])
    kind = Sense if rng.uniform() < 0.5 else PickAndPlace
    return p, int(rng.integers(1, 21)), kind(float(xy[0]), float(xy[1]))


def test_models_match_geometric_env(lab, exp):
    rng = np.random.default_rng(0)
    T, O, R = TransitionModel(lab, exp), ObservationModel(lab, exp, np.random.default_rng(1)), RewardModel(exp)
    counts = {"hit": 0, "success": 0, "timeout": 0}
    for i in range(1000):
        p, steps_left, a = _random_case(lab, rng)
        env = GeometricEnv(lab, exp)
        env.reset(Episode(drop_points=p, true_positions=p, sigma=0.05, seed=i))
        env.steps_left = steps_left
        res = env.step(a)
        s = PState(p, env.lab.goal_xy, steps_left)
        pa = PAction.from_env(a)
        s2 = T.sample(s, pa)
        o = O.sample(s2, pa)
        assert o == PObs.from_env(res.obs), (i, p, a)
        assert R.breakdown(s, pa, s2) == res.reward_breakdown, (i, p, a)
        assert R.sample(s, pa, s2) == res.reward
        assert s2.steps_left == res.info["steps_left"] and len(s2.positions) == res.info["n_remaining"]
        assert s2.terminal == res.done
        remaining = np.array(env._positions).reshape(-1, 2)
        assert np.allclose(np.array(s2.positions).reshape(-1, 2), remaining)
        assert s2.robot_xy == pytest.approx(res.info["robot_xy"])
        counts["hit"] += o == PObs("Sense", True)
        counts["success"] += o == PObs("PickAndPlace", True)
        counts["timeout"] += res.reward_breakdown["timeout"] != 0
    assert min(counts.values()) > 20, counts  # every branch was exercised


def test_terminal_states_absorb(lab, exp):
    T, R = TransitionModel(lab, exp), RewardModel(exp)
    s = PState([], lab.goal_xy, 5)
    assert s.terminal and T.sample(s, NOOP) == s and R.sample(s, NOOP, s) == 0.0
    s = PState([[-0.7, -0.8]], lab.goal_xy, 0)
    assert s.terminal and R.sample(s, PAction("Sense", -0.7, -0.8), s) == 0.0


@pytest.mark.parametrize("n", [1, 2])
def test_pomcp_runs_and_is_deterministic(lab, exp, n):
    import dataclasses
    small = dataclasses.replace(exp, pomcp=dataclasses.replace(exp.pomcp, num_sims=100, belief_particles=200),
                                task=dataclasses.replace(exp.task, horizon=4))
    logs = []
    for _ in range(2):
        env = GeometricEnv(lab, small)
        ep = sample_episode(lab, small.prior, n, 0.05, 1)
        log, _ = run_episode(env, belief_factory_for(Condition(n, 0.05, "pomcp"), lab, small),
                             make_policy("pomcp", lab, small), ep, 0.015)
        logs.append(log)
    assert logs[0] == logs[1]
    assert 1 <= logs[0]["steps"] <= 4
    for a in logs[0]["actions"]:
        assert lab.workspace.contains((a["x"], a["y"]))


@pytest.mark.parametrize("mode", ["focused", "all"])
def test_localized_object_gets_a_pick_candidate(lab, exp, mode):
    # D15: after a hit, slot 0 is the least uncertain of 3 slots, so the 2-slot focus set excludes it.
    import dataclasses
    from voa_core.belief import make_belief
    from voa_core.experiments.env import SenseObs
    from voa_core.policies.pomcp import PolicyModel, _NodeBeliefs
    a = dataclasses.replace(exp.pomcp.action_sampling, pick_candidates=mode)
    e = dataclasses.replace(exp, pomcp=dataclasses.replace(exp.pomcp, action_sampling=a))
    mu = np.array([[-0.80, -0.90], [-0.62, -0.62], [-0.85, -0.65]])
    b = make_belief("particle", lab, e, mu, 0.05, np.random.default_rng(0))
    hit = mu[0] + [0.01, 0.0]
    b.update(Sense(*hit), SenseObs(True))
    pos, alive = b.sample_weighted_particles(500, np.random.default_rng(1))
    pm = PolicyModel(lab, e)
    pm.bind(_NodeBeliefs(b.model, pos, alive), [tuple(hit)], [tuple(hit)], np.random.default_rng(2))
    picks = [c for c in pm.candidates(()) if c.kind == "PickAndPlace"]
    near = [c for c in picks if max(abs(c.x - hit[0]), abs(c.y - hit[1])) < 0.02]
    assert len(picks) == (3 if mode == "all" else 2)
    assert bool(near) == (mode == "all")

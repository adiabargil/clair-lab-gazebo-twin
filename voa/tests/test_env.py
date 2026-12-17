"""GeometricEnv: hand-computed returns, termination, determinism."""

import dataclasses

import numpy as np
import pytest

from voa_core.experiments.env import (
    REWARD_KEYS, GeometricEnv, GraspObs, PickAndPlace, Sense, SenseObs,
)
from voa_core.world import Episode, sample_episode


def _env(lab, exp, horizon=None):
    if horizon is not None:
        exp = dataclasses.replace(exp, task=dataclasses.replace(exp.task, horizon=horizon))
    return GeometricEnv(lab, exp)


def _episode(positions, seed=0):
    p = np.array(positions, dtype=float)
    return Episode(drop_points=p.copy(), true_positions=p, sigma=0.05, seed=seed)


def test_one_object_episode_returns_96(lab, exp):
    env = _env(lab, exp)
    obs0 = env.reset(_episode([[-0.70, -0.80]]))
    assert obs0.n_objects == 1 and obs0.steps_left == exp.task.horizon

    r1 = env.step(Sense(-0.60, -0.60))
    assert r1.obs == SenseObs(False) and r1.reward == -1.0 and not r1.done
    assert env.robot_xy == (-0.60, -0.60)

    r2 = env.step(Sense(-0.71, -0.79))
    assert r2.obs == SenseObs(True) and r2.reward == -1.0 and not r2.done

    r3 = env.step(PickAndPlace(-0.705, -0.795))
    assert r3.obs == GraspObs(True) and r3.done
    assert r3.reward_breakdown == {"deliver": 100.0, "fail_grasp": 0.0, "timeout": 0.0, "probe": 0.0, "manip": -2.0}
    assert r3.info["delivered_index"] == 0 and r3.info["n_remaining"] == 0
    assert env.robot_xy == tuple(lab.goal_xy)

    assert r1.reward + r2.reward + r3.reward == 96.0
    with pytest.raises(RuntimeError):
        env.step(Sense(-0.7, -0.8))


def test_failed_grasp(lab, exp):
    env = _env(lab, exp)
    env.reset(_episode([[-0.70, -0.80]]))
    r = env.step(PickAndPlace(-0.65, -0.80))
    assert r.obs == GraspObs(False) and not r.done
    assert r.reward == -52.0 and r.reward_breakdown["fail_grasp"] == -50.0
    assert env.robot_xy == (-0.65, -0.80) and env.n_remaining == 1


def test_two_object_timeout_applied_once(lab, exp):
    env = _env(lab, exp, horizon=3)
    env.reset(_episode([[-0.80, -0.90], [-0.62, -0.62]]))
    results = [
        env.step(PickAndPlace(-0.62, -0.62)),  # delivers object 1: +100 - 2
        env.step(Sense(-0.60, -0.95)),  # miss: -1
        env.step(Sense(-0.60, -0.90)),  # miss, horizon reached: -1 - 100 (one object left)
    ]
    assert [r.done for r in results] == [False, False, True]
    assert results[0].info["delivered_index"] == 1
    timeouts = [r.reward_breakdown["timeout"] for r in results]
    assert timeouts == [0.0, 0.0, -100.0]
    assert sum(r.reward for r in results) == 98.0 - 1.0 - 1.0 - 100.0
    assert results[-1].info["n_remaining"] == 1 and results[-1].info["steps_left"] == 0


def test_delivered_object_no_longer_sensed(lab, exp):
    env = _env(lab, exp)
    env.reset(_episode([[-0.70, -0.80], [-0.60, -0.60]]))
    env.step(PickAndPlace(-0.70, -0.80))
    assert env.step(Sense(-0.70, -0.80)).obs == SenseObs(False)


def test_breakdown_sums_to_reward(lab, exp):
    env = _env(lab, exp, horizon=2)
    env.reset(_episode([[-0.70, -0.80]]))
    for a in (PickAndPlace(-0.6, -0.6), Sense(-0.7, -0.8)):
        r = env.step(a)
        assert set(r.reward_breakdown) == set(REWARD_KEYS)
        assert r.reward == sum(r.reward_breakdown.values())


def _run(lab, exp, seed, actions):
    env = _env(lab, exp)
    env.reset(sample_episode(lab, exp.prior, 2, 0.05, seed))
    out = []
    for a in actions:
        out.append(env.step(a))
        if out[-1].done:
            break
    return out


def test_determinism_same_seed_same_results(lab, exp):
    # Noisy sensing so that the sensing stream actually matters.
    noisy = dataclasses.replace(exp, observation=dataclasses.replace(
        exp.observation, p_false_pos=0.2, p_false_neg=0.2, probe_pos_std=0.01))
    ws = lab.workspace
    grid = [(x, y) for x in np.linspace(*ws.x, 4) for y in np.linspace(*ws.y, 4)]
    actions = [Sense(x, y) for x, y in grid] + [PickAndPlace(*grid[5])]
    a = _run(lab, noisy, 11, actions)
    b = _run(lab, noisy, 11, actions)
    assert len(a) == len(b) > 0
    for ra, rb in zip(a, b):
        assert ra.obs == rb.obs and ra.reward == rb.reward and ra.done == rb.done
        assert ra.reward_breakdown == rb.reward_breakdown and ra.info == rb.info


def test_step_before_reset_fails(lab, exp):
    with pytest.raises(RuntimeError):
        _env(lab, exp).step(Sense(0.0, 0.0))


@pytest.mark.parametrize("action_cls", [Sense, PickAndPlace])
@pytest.mark.parametrize("xy", [(-0.95, -0.80), (-0.70, -0.50), (-0.53, -0.80), (-0.70, -1.01)])
def test_action_outside_workspace_raises(lab, exp, action_cls, xy):
    # Spec 13c.6: outside actions are rejected, not clipped.
    env = _env(lab, exp)
    env.reset(_episode([[-0.70, -0.80]]))
    with pytest.raises(ValueError, match="outside the workspace"):
        env.step(action_cls(*xy))


def test_actor_start_defaults_to_goal(lab, exp):
    assert exp.task.actor_start_xy is None
    env = _env(lab, exp)
    obs0 = env.reset(_episode([[-0.70, -0.80]]))
    assert obs0.robot_xy == tuple(lab.goal_xy)


def test_actor_start_from_config(lab, exp):
    exp2 = dataclasses.replace(exp, task=dataclasses.replace(exp.task, actor_start_xy=(-0.40, -1.20)))
    obs0 = GeometricEnv(lab, exp2).reset(_episode([[-0.70, -0.80]]))
    assert obs0.robot_xy == (-0.40, -1.20)

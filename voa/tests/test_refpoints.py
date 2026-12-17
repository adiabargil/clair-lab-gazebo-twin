"""Spec 09 (2b, D4), change B: the k-reference-point check is exact and reduces to the legacy check for k = 1."""

import json

import numpy as np
import pytest

from voa_core.config import CONFIG_DIR, load_experiment, with_overrides
from voa_core.experiments.env import GeometricEnv
from voa_core.experiments.runner import Condition, _episode_job, _init_worker
from voa_core.experiments.seeding import stream_rng
from voa_core.policies.plans import execute_pre_task, make_aware_belief, plan_steps
from voa_core.sensing.camera import deviation_for_level
from voa_core.sensing.deviation import DevBelief, dev_apply, rot
from voa_core.world import sample_episode

CFG09 = CONFIG_DIR / "experiments" / "example_voa.yaml"
P1 = (-0.90, -1.00)
P2 = (-0.54, -0.55)
P3 = (-0.54, -1.00)  # synthetic third point (never run)
SC = 0.003


@pytest.fixture(scope="module")
def exp09():
    return load_experiment(CFG09)


def _z(d, p, rng):
    return dev_apply(np.array([d], float), np.array([p], float))[0, 0] + SC * rng.standard_normal(2)


def _belief(st, sy_deg, pts, d, seed=1, pool=20000):
    rng = np.random.default_rng(seed)
    b = DevBelief(st, np.deg2rad(sy_deg), P1, SC, (), pool)
    for p in pts:
        b = b.with_check(_z(d, p, rng), p)
    return b


def _lin_cov(st, sy, pts, d):
    """Linearized Gaussian posterior covariance of (dx, dy, dpsi) at d (prior diag, checks at pts)."""
    jm = np.array([[0.0, -1.0], [1.0, 0.0]])
    info = np.zeros((3, 3))
    for p in pts:
        jac = np.zeros((2, 3))
        jac[:, :2] = np.eye(2)
        jac[:, 2] = rot(np.array([d[2]]))[0] @ jm @ np.array(p)
        info += jac.T @ jac / SC ** 2
    prior = np.array([1 / st ** 2 if st > 0 else 1e12] * 2 + [1 / sy ** 2])
    return np.linalg.inv(info + np.diag(prior))


def _wcov(x):
    return np.cov(x.T)


# ---------------------------------------------------------------- (1) k = 1 identity, legacy path untouched

def test_k1_identity():
    rng = np.random.default_rng(3)
    z = _z((0.01, -0.02, 0.03), P1, rng)
    legacy = DevBelief(0.05, np.deg2rad(3), P1, SC, (), 20000).with_check(z)
    via_point = DevBelief(0.05, np.deg2rad(3), P1, SC, (), 20000).with_check(z, P1)
    assert legacy == via_point and legacy.check_points == ()
    explicit = DevBelief(0.05, np.deg2rad(3), P1, SC, legacy.checks, 20000, (P1,))  # new path, one point
    for b in (via_point, explicit):
        assert np.array_equal(legacy.sample(500, np.random.default_rng(7)), b.sample(500, np.random.default_rng(7)))
    dev = legacy.sample(50, np.random.default_rng(1))
    assert np.array_equal(legacy.log_density(dev), explicit.log_density(dev))
    # two checks at p_ref (the same-point control) keep the legacy representation
    two = legacy.with_check(z, P1)
    assert two.check_points == () and len(two.checks) == 2


def test_first_point_appends_after_legacy_checks():
    b = DevBelief(0.05, 0.05, P1, SC, (), 100).with_check((0.0, 0.0)).with_check((1.0, 1.0), P2)
    assert b.check_points == (P1, P2) and not b.coincident


# ---------------------------------------------------------------- (2) two points, yaw-only prior

@pytest.mark.parametrize("st", [0.0, 0.08])
def test_two_points_yaw(st):
    d = (0.0, 0.0, np.deg2rad(3.0)) if st == 0 else (0.03, -0.02, np.deg2rad(3.0))
    b = _belief(st, 5.0, [P1, P2], d, pool=200000)
    s = b.sample(20000, np.random.default_rng(5))
    sd = s[:, 2].std()
    ana = np.sqrt(_lin_cov(st, np.deg2rad(5.0), [P1, P2], d)[2, 2])
    assert abs(s[:, 2].mean() - d[2]) < 3 * sd
    assert abs(sd / ana - 1) < 0.15
    if st > 0:  # translation free: the yaw sd is the SPEC's sqrt(2) s_c / |p1 - p2| (combined with the prior)
        spec = np.sqrt(2) * SC / np.linalg.norm(np.subtract(P1, P2))
        assert abs(sd / (1 / np.sqrt(1 / spec ** 2 + 1 / np.deg2rad(5.0) ** 2)) - 1) < 0.15


# ---------------------------------------------------------------- (3) combined prior: one point leaves the ridge

def test_combined_ridge():
    st, sy = 0.08, np.deg2rad(5.0)
    d = (0.05, -0.04, np.deg2rad(3.0))
    one = _belief(st, 5.0, [P1], d, pool=200000).sample(20000, np.random.default_rng(2))
    p = np.array(P1)
    ridge_prior = 1 / np.sqrt(p @ p / st ** 2 + 1 / sy ** 2)  # prior sd along "rotate about p_ref,1"
    assert one[:, 2].std() > 0.5 * ridge_prior
    two = _belief(st, 5.0, [P1, P2], d, pool=200000).sample(20000, np.random.default_rng(2))
    ana = np.sqrt(np.diag(_lin_cov(st, sy, [P1, P2], d)))
    assert np.all(two.std(axis=0) < 3 * ana)
    assert two[:, 2].std() < 0.2 * one[:, 2].std()


# ---------------------------------------------------------------- (4) brute force against a grid of log_density

def test_brute_force_grid():
    st, sy = 0.01, np.deg2rad(1.0)
    d = (0.004, -0.006, np.deg2rad(0.5))
    b = _belief(st, 1.0, [P1, P2], d, seed=4, pool=400000)
    s = b.sample(40000, np.random.default_rng(9))
    cov = _lin_cov(st, sy, [P1, P2], d)
    sd = np.sqrt(np.diag(cov))
    centre = s.mean(axis=0)
    axes = [np.linspace(centre[i] - 6 * sd[i], centre[i] + 6 * sd[i], 41) for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    lp = b.log_density(g)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    gm = w @ g
    gc = (g - gm).T @ ((g - gm) * w[:, None])
    se = s.std(axis=0) / np.sqrt(len(s) / 10)  # conservative: importance resampling (ESS about n / 10)
    assert np.all(np.abs(s.mean(axis=0) - gm) < 5 * se)
    assert np.all(np.abs(np.sqrt(np.diag(_wcov(s))) / np.sqrt(np.diag(gc)) - 1) < 0.05)
    corr_s, corr_g = np.corrcoef(s.T), gc / np.sqrt(np.outer(np.diag(gc), np.diag(gc)))
    assert np.all(np.abs(corr_s - corr_g) < 0.05)


# ---------------------------------------------------------------- (5) reduction at sigma_D = 0

def _run(lab, exp, planner, level, seed, n=1, sigma=0.05):
    _init_worker(lab, exp, Condition(n, sigma, planner, deviation=level))
    return json.loads(_episode_job(seed)[0])


@pytest.mark.parametrize("n", [1, 2])
def test_reduction_at_zero(lab, exp09, n):
    for seed in range(10000, 10004):
        ref = _run(lab, exp09, "aware-greedy", "St0y0", seed, n)
        for plan in ("check_info", "check_info_n2", "check_info_same2"):
            got = _run(lab, exp09, f"{plan}-greedy", "St0y0", seed, n)
            for k in ("return", "actions", "outcomes", "belief_trace", "steps"):
                assert got[k] == ref[k], (plan, seed, k)
            task = lambda d: {k: v for k, v in d["reward_totals"].items() if k not in ("query", "check")}  # noqa: E731
            assert task(got) == task(ref) and got["reward_totals"].get("check") == 0.0


def test_first_check_shared(lab, exp09):
    for seed in range(10000, 10004):
        k1 = _run(lab, exp09, "check_info-greedy", "St0.05y3", seed)["plan"]
        k2 = _run(lab, exp09, "check_info_n2-greedy", "St0.05y3", seed)["plan"]
        kk = _run(lab, exp09, "check_info_same2-greedy", "St0.05y3", seed)["plan"]
        assert "check_obs_all" not in k1
        assert k2["check_obs"] == k1["check_obs"] == k2["check_obs_all"][0] == kk["check_obs_all"][0]
        assert len(k2["check_obs_all"]) == 2 and len(kk["check_obs_all"]) == 2
        assert k2["dev_log"][0] == k1["dev_log"][0]
        assert k2["dev_log"][1]["ref"] == 1 and "ref" not in kk["dev_log"][1]
        assert k2["steps"] == ["check", "check:1", "info"] and kk["steps"] == ["check", "check:0", "info"]


# ---------------------------------------------------------------- (6) importance-pool health (D4)

def _pre_task_belief(lab, exp, plan, level, seed, n=1):
    env = GeometricEnv(lab, exp)
    ep = sample_episode(lab, exp.prior, n, 0.05, seed)
    obs0 = env.reset(ep, deviation_for_level(level, ep.seed))
    b = make_aware_belief(lab, exp, obs0.drop_points, obs0.sigma, stream_rng(ep.seed, "belief"), level)
    steps = plan_steps(plan)
    cut = tuple(s for s in steps if s != "info")
    import voa_core.policies.plans as pl
    orig = pl.PLAN_STEPS.get(plan)
    pl.PLAN_STEPS[plan] = cut
    try:
        execute_pre_task(env, b, plan, lab, exp, level)
    finally:
        if orig is None:
            del pl.PLAN_STEPS[plan]
        else:
            pl.PLAN_STEPS[plan] = orig
    return b


@pytest.mark.parametrize("level", ["St0y5", "St0.08y5", "St0.05y3"])
def test_psi_pool_ess(lab, exp09, level, capsys):
    """Recorded diagnostic only (Adi 2026-12-02, P3-1 option (a)): no threshold; ESS goes to the smoke report and F9."""
    ess = [_pre_task_belief(lab, exp09, "check_info_n2", level, s).dev_belief.psi_pool_ess(np.random.default_rng(0))
           for s in range(10000, 10010)]
    with capsys.disabled():
        print(f"\n[D4] psi-pool ESS {level}: min {min(ess):.0f}, median {np.median(ess):.0f} of 20000")
    assert all(np.isfinite(ess)) and all(1.0 <= e <= 20000.0 + 1e-6 for e in ess)


# ---------------------------------------------------------------- (7) generic k = 3 (synthetic third point)

def test_generic_k3(lab, exp09):
    exp3 = with_overrides(exp09, {"aware.check.ref_points": [list(P1), list(P2), list(P3)]})
    assert plan_steps("check_info_n3") == ("check", "check:1", "check:2", "info")
    with pytest.raises(KeyError):
        plan_steps("check_info_n1")
    for seed in (10000, 10001):
        b2 = _pre_task_belief(lab, exp3, "check_info_n2", "St0.08y5", seed)
        b3 = _pre_task_belief(lab, exp3, "check_info_n3", "St0.08y5", seed)
        assert len(b3.dev_belief.checks) == 3 and b3.dev_belief.check_points == (P1, P2, P3)
        s2 = b2.dev_belief.sample(20000, np.random.default_rng(1)).std(axis=0)
        s3 = b3.dev_belief.sample(20000, np.random.default_rng(1)).std(axis=0)
        assert np.all(s3 <= 1.10 * s2)
        assert b3.dev_log[-1]["centre_std"] <= 1.10 * b2.dev_log[-1]["centre_std"]


def test_ref_point_outside_workspace(lab, exp09):
    exp_bad = with_overrides(exp09, {"aware.check.ref_points": [list(P1), [-0.2, -0.55]]})
    env = GeometricEnv(lab, exp_bad)
    with pytest.raises(ValueError):
        env.ref_point(1)

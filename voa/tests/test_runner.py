"""Episode runner, condition runner (determinism, resume) and metrics with known answers."""

import json

import numpy as np
import pytest

from voa_core.analysis.metrics import bootstrap_ci, summarize, wilson_ci
from voa_core.experiments.env import GeometricEnv
from voa_core.experiments.runner import Condition, belief_factory_for, load_jsonl, make_policy, run_condition, run_episode
from voa_core.world import sample_episode


def test_run_episode_log_is_consistent(lab, exp):
    cond = Condition(1, 0.05, "greedy")
    env = GeometricEnv(lab, exp)
    ep = sample_episode(lab, exp.prior, 1, 0.05, 3)
    log, timing = run_episode(env, belief_factory_for(cond, lab, exp), make_policy("greedy", lab, exp), ep, 0.015)
    assert log["steps"] == len(log["actions"]) == len(log["outcomes"]) == len(log["rewards"]) == len(timing["plan_s"])
    assert log["return"] == pytest.approx(sum(sum(r.values()) for r in log["rewards"]))
    assert log["n_senses"] + sum(a["type"] == "PickAndPlace" for a in log["actions"]) == log["steps"]
    assert log["steps"] <= exp.task.horizon
    assert log["success"] == (log["delivered"] == 1)
    assert len(log["belief_trace"]) == log["steps"]  # prior + one per non-terminal step
    json.dumps(log)  # serializable


def test_condition_jsonl_is_byte_identical(lab, exp, tmp_path):
    cond = Condition(1, 0.05, "greedy")
    seeds = list(range(6))
    a = run_condition(lab, exp, cond, seeds, tmp_path / "a", workers=1)
    b = run_condition(lab, exp, cond, seeds, tmp_path / "b", workers=1)
    c = run_condition(lab, exp, cond, seeds, tmp_path / "c", workers=3)
    assert a.read_bytes() == b.read_bytes() == c.read_bytes()
    assert [x["seed"] for x in load_jsonl(a)] == seeds


def test_two_object_condition_is_deterministic(lab, exp, tmp_path):
    cond = Condition(2, 0.05, "greedy")
    a = run_condition(lab, exp, cond, [0, 1], tmp_path / "a")
    b = run_condition(lab, exp, cond, [0, 1], tmp_path / "b")
    assert a.read_bytes() == b.read_bytes()


def test_resume_after_truncation(lab, exp, tmp_path):
    cond = Condition(1, 0.02, "greedy")
    full = run_condition(lab, exp, cond, [0, 1, 2, 3], tmp_path / "full")
    part_dir = tmp_path / "part"
    p = run_condition(lab, exp, cond, [0, 1], part_dir)
    with open(p, "a") as f:
        f.write('{"seed": 2, "trunc')  # simulated crash mid-line
    run_condition(lab, exp, cond, [0, 1, 2, 3], part_dir)
    assert p.read_bytes() == full.read_bytes()


def test_factored_condition_runs(lab, exp, tmp_path):
    p = run_condition(lab, exp, Condition(1, 0.05, "greedy", "factored", 0.0), [0, 1], tmp_path)
    assert p.name == "N1_s0.05_greedy_factored_m0.jsonl" and len(load_jsonl(p)) == 2


def test_wilson_known_answer():
    # Wilson 95% for 8/10: (0.4902, 0.9433) (standard textbook value).
    p, lo, hi = wilson_ci(8, 10, 0.95)
    assert p == 0.8 and lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert wilson_ci(10, 10, 0.95)[2] == pytest.approx(1.0)


def test_bootstrap_constant_and_normal():
    rng = np.random.default_rng(0)
    assert bootstrap_ci(np.full(20, 3.0), 500, 0.95, rng) == (3.0, 3.0, 3.0)
    x = np.random.default_rng(1).normal(0, 1, 400)
    m, lo, hi = bootstrap_ci(x, 2000, 0.95, rng)
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(400), rel=0.15)


def test_summarize(lab, exp, tmp_path):
    p = run_condition(lab, exp, Condition(1, 0.02, "greedy"), list(range(5)), tmp_path)
    row = summarize(load_jsonl(p), exp.metrics)
    assert row["n_episodes"] == 5
    assert row["return_lo"] <= row["return_mean"] <= row["return_hi"]
    comps = sum(row[f"r_{k}_mean"] for k in ("deliver", "fail_grasp", "timeout", "probe", "manip"))
    assert comps == pytest.approx(row["return_mean"])


def test_return_per_object_known_answer(lab, exp, tmp_path):
    from voa_core.analysis.metrics import episode_scalars
    p = run_condition(lab, exp, Condition(2, 0.02, "greedy"), list(range(4)), tmp_path)
    logs = load_jsonl(p)
    for lg in logs:
        assert episode_scalars(lg)["return_per_object"] == pytest.approx(lg["return"] / 2)
    row = summarize(logs, exp.metrics)
    assert row["return_per_object_mean"] == pytest.approx(row["return_mean"] / 2)
    assert row["return_per_object_lo"] <= row["return_per_object_mean"] <= row["return_per_object_hi"]
    # synthetic: returns 300 and 100 at N = 4 -> per object 75 and 25, mean 50
    fake = [{**logs[0], "return": r, "true_positions": [[0, 0]] * 4} for r in (300.0, 100.0)]
    assert [episode_scalars(f)["return_per_object"] for f in fake] == [75.0, 25.0]


def _row(cond, n, s, metrics):
    r = {"condition": cond, "planner": "greedy", "belief": "particle", "n_objects": n, "sigma": s}
    for k, (m, lo, hi) in metrics.items():
        r[f"{k}_mean"], r[f"{k}_lo"], r[f"{k}_hi"] = m, lo, hi
    return r


def test_acceptance_trend_check():
    from voa_core.analysis.acceptance import check_2b, trend_check
    rows = [_row("a", 1, 0.02, {"n_senses": (2, 1, 3), "return_per_object": (80, 70, 90)}),
            _row("b", 2, 0.02, {"n_senses": (4, 3, 5), "return_per_object": (70, 60, 80)}),
            _row("c", 4, 0.02, {"n_senses": (4, 3.5, 4.5), "return_per_object": (75, 65, 85)})]
    senses, rpo = check_2b(rows)
    assert senses.passed and "within CI" in senses.detail  # 4 -> 4 is a tie inside the CIs
    assert rpo.passed and "1/2 strict" in rpo.detail  # 70 -> 75 is a reversal, but not a significant one
    rows[2]["return_per_object_mean"], rows[2]["return_per_object_lo"], rows[2]["return_per_object_hi"] = 95, 90, 99
    assert not check_2b(rows)[1].passed  # significant reversal (CIs [60, 80] and [90, 99] separated)
    assert not trend_check([], "sigma", "return", -1, "empty").passed

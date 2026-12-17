"""analysis/voa.py: paired empirical VOA and the ranking metrics, on synthetic logs with known answers."""

import numpy as np
import pytest

from voa_core.analysis.voa import (
    PairingError, empirical_voa, normalized_regret, partial_order_agreement, top_k_accuracy, top_k_selection,
)


def _logs(returns, n_obj=2, seeds=None, shift_world=None):
    seeds = list(range(len(returns))) if seeds is None else seeds
    out = []
    for s, r in zip(seeds, returns):
        tp = [[-0.7 + 0.001 * s, -0.8]] * n_obj
        if shift_world == s:
            tp = [[-0.6, -0.8]] * n_obj
        out.append({"seed": s, "return": float(r), "true_positions": tp, "drop_points": tp, "planner": "x",
                    "n_objects": n_obj, "sigma": 0.05})
    return out


def test_zero_voa_identical_runs():
    r = np.random.default_rng(0).normal(50, 30, 100)
    v = empirical_voa(_logs(r), _logs(r))
    assert v["voa_return"] == (0.0, 0.0, 0.0) and v["n"] == 100


def test_constant_shift_has_zero_width_ci():
    r = np.random.default_rng(1).normal(50, 30, 60)
    v = empirical_voa(_logs(r + 12.5), _logs(r))
    assert v["voa_return"] == pytest.approx((12.5, 12.5, 12.5))
    assert v["voa_return_per_object"] == pytest.approx((6.25, 6.25, 6.25))


def test_paired_ci_is_tighter_than_unpaired_spread():
    rng = np.random.default_rng(2)
    base = rng.normal(0, 100, 200)  # large between-episode variance, small paired noise
    v = empirical_voa(_logs(base + 5 + rng.normal(0, 1, 200)), _logs(base))
    m, lo, hi = v["voa_return"]
    assert lo < 5 < hi and hi - lo < 1.0


def test_order_of_logs_does_not_matter():
    r = np.arange(10.0)
    a, b = _logs(r + 1), _logs(r)
    assert empirical_voa(a[::-1], b)["voa_return"] == empirical_voa(a, b)["voa_return"]


def test_refuses_unpaired_inputs():
    r = np.zeros(5)
    with pytest.raises(PairingError, match="seed sets differ"):
        empirical_voa(_logs(r), _logs(r, seeds=[0, 1, 2, 3, 9]))
    with pytest.raises(PairingError, match="duplicated"):
        empirical_voa(_logs(r, seeds=[0, 0, 1, 2, 3]), _logs(r))
    with pytest.raises(PairingError, match="common random numbers"):
        empirical_voa(_logs(r, shift_world=3), _logs(r))
    with pytest.raises(PairingError):
        empirical_voa([], [])


EMP = {"a": (10.0, 9.0, 11.0), "b": (5.0, 4.0, 6.0), "c": (0.0, -1.0, 1.0), "d": (-4.0, -5.0, -3.0)}


def test_perfect_ranking():
    pred = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}
    assert partial_order_agreement(pred, EMP) == 1.0
    assert normalized_regret(pred, EMP) == 0.0
    assert top_k_accuracy(pred, EMP, 1) == 1.0 and top_k_accuracy(pred, EMP, 2) == 1.0
    assert top_k_selection(pred, EMP, 1) == 1.0


def test_reversed_ranking():
    pred = {"a": 0.0, "b": 1.0, "c": 2.0, "d": 3.0}
    assert partial_order_agreement(pred, EMP) == 0.0
    assert normalized_regret(pred, EMP) == 1.0  # picks d, the worst
    assert top_k_accuracy(pred, EMP, 2) == 0.0
    assert top_k_selection(pred, EMP, 2) == 0.0


def test_ties():
    # empirical CIs of a and b overlap: that pair is excluded from POA
    emp = {"a": (10.0, 8.0, 12.0), "b": (9.0, 7.0, 11.0), "c": (0.0, -1.0, 1.0)}
    pred = {"a": 1.0, "b": 2.0, "c": 0.0}  # gets the unresolved pair "wrong", the resolved ones right
    assert partial_order_agreement(pred, emp) == 1.0
    # predicted tie for best: the action id breaks it (D18), so "a" is chosen, the empirical best: regret 0
    assert normalized_regret({"a": 1.0, "b": 1.0, "c": 0.0}, emp) == 0.0
    # all equal empirically: regret 0, POA undefined
    flat = {k: (1.0, 0.0, 2.0) for k in "abc"}
    assert normalized_regret({"a": 0.0, "b": 1.0, "c": 2.0}, flat) == 0.0
    assert np.isnan(partial_order_agreement({"a": 0.0, "b": 1.0, "c": 2.0}, flat))


def test_poa_tie_in_h_on_confident_pair_is_disagreement():
    # D17: strict ">" in Goshen et al. App. 1.9.1, so a tie in h on a pair of P counts 0, not 1/2
    emp = {"a": (10.0, 9.0, 11.0), "b": (5.0, 4.0, 6.0)}
    assert partial_order_agreement({"a": 1.0, "b": 1.0}, emp) == 0.0
    emp3 = {"a": (10.0, 9.0, 11.0), "b": (5.0, 4.0, 6.0), "c": (0.0, -1.0, 1.0)}
    # a > b tied in h (0), a > c right (1), b > c right (1): 2/3
    assert partial_order_agreement({"a": 1.0, "b": 1.0, "c": 0.0}, emp3) == pytest.approx(2 / 3)


def test_top_k_sets_never_exceed_k():
    from voa_core.analysis.voa import _top_k
    # empirical tie at the k-th place: T_k^E is not extended (D17); the action id breaks the tie (b before c)
    emp2 = {"a": (5.0, 4, 6), "b": (3.0, 2, 4), "c": (3.0, 2, 4), "d": (0.0, -1, 1)}
    v = {a: m[0] for a, m in emp2.items()}
    assert _top_k(v, 2) == {"a", "b"}
    assert top_k_accuracy({"a": 3.0, "c": 2.0, "b": 1.0, "d": 0.0}, emp2, 2) == 0.5
    assert top_k_accuracy({"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}, emp2, 2) == 1.0
    rng = np.random.default_rng(0)
    for _ in range(200):
        vals = {str(i): float(rng.integers(0, 3)) for i in range(int(rng.integers(1, 8)))}  # many ties
        for k in range(1, len(vals) + 1):
            assert len(_top_k(vals, k)) == k
            emp = {a: (x, x, x) for a, x in vals.items()}
            assert 0.0 <= top_k_accuracy(vals, emp, k) <= 1.0
    # selection: predicted tie for best is broken by the action id ("b" < "c"), the same rule as T_k
    assert top_k_selection({"a": 0.0, "b": 2.0, "c": 2.0, "d": 0.0}, emp2, 2) == 1.0
    assert top_k_selection({"a": 0.0, "b": 2.0, "c": 2.0, "d": 0.0}, emp2, 1) == 0.0
    assert top_k_selection({"a": 0.0, "c": 2.0, "e": 0.0, "d": 0.0} | {}, {**{k: emp2[k] for k in "acd"}, "e": (9.0, 8, 10)}, 1) == 0.0


def test_ranking_inputs_must_match():
    with pytest.raises(ValueError):
        normalized_regret({"a": 1.0}, {"b": (0, 0, 0)})
    with pytest.raises(ValueError):
        top_k_accuracy({"a": 1.0}, {"a": (0, 0, 0)}, 2)


def test_cli_on_run_dirs(lab, exp, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import compute_voa
    from voa_core.experiments.runner import Condition, run_condition
    run_condition(lab, exp, Condition(1, 0.02, "greedy"), [0, 1, 2], tmp_path / "a")
    run_condition(lab, exp, Condition(1, 0.02, "greedy"), [0, 1, 2], tmp_path / "b")
    rows = compute_voa.main(["--assisted", str(tmp_path / "a"), "--baseline", str(tmp_path / "b"),
                             "--out", str(tmp_path / "v.csv")])
    assert len(rows) == 1 and rows[0]["voa_return_mean"] == 0.0 and (tmp_path / "v.csv").exists()
    run_condition(lab, exp, Condition(1, 0.02, "greedy"), [0, 1, 5], tmp_path / "c")
    with pytest.raises(PairingError):
        compute_voa.main(["--assisted", str(tmp_path / "c"), "--baseline", str(tmp_path / "b")])


def test_load_run_refuses_two_planners_without_filter(lab, exp, tmp_path):
    from voa_core.analysis.voa import load_run
    from voa_core.experiments.runner import Condition, run_condition
    import dataclasses
    small = dataclasses.replace(exp, pomcp=dataclasses.replace(exp.pomcp, num_sims=20, belief_particles=50),
                                task=dataclasses.replace(exp.task, horizon=3))
    run_condition(lab, small, Condition(1, 0.02, "greedy"), [0, 1], tmp_path)
    run_condition(lab, small, Condition(1, 0.02, "pomcp"), [0, 1], tmp_path)
    with pytest.raises(ValueError, match="select a planner"):
        load_run(tmp_path)
    assert load_run(tmp_path, "pomcp")[(1, 0.02, "particle")][0]["planner"] == "pomcp"


def test_d18_one_tie_break_for_regret_and_selection():
    # D18 (2026-11-18): Normalized Regret and Top-k Selection use the same a*_h (action-id tie-break)
    emp = {"a": (0.0, -1.0, 1.0), "b": (10.0, 9.0, 11.0), "c": (5.0, 4.0, 6.0)}
    pred = {"a": 3.0, "b": 3.0, "c": 1.0}  # predicted tie between a and b; the id picks "a" (the empirical worst)
    assert normalized_regret(pred, emp) == pytest.approx(1.0)
    assert top_k_selection(pred, emp, 1) == 0.0  # same a*_h = "a", not in T_1^E = {b}
    pred2 = {"b": 3.0, "c": 3.0, "a": 1.0}  # tie between b and c: "b" chosen, the best
    assert normalized_regret(pred2, emp) == 0.0
    assert top_k_selection(pred2, emp, 1) == 1.0

"""Empirical Value of Assistance and VOA-ranking metrics (Goshen and Keren, CoRL 2025).

Empirical VOA ("VOA definition and estimation"). Goshen and Keren define
U_VOA(alpha, beta) = E[V^pi(tau(beta, alpha, omega))] - V^pi(beta) and estimate it from paired episodes with and
without the help, with bootstrap CIs. Here the pairing is by seed under common random numbers: episode i of the
assisted run and episode i of the baseline run share the world (drop points, true positions) and the seed. The
estimator is the mean of the per-seed return differences, with a **paired** percentile bootstrap (the same resampled
seed indices for both arms), which is the right CI for a CRN design. The estimator refuses inputs that are not paired:
different seed sets, duplicated seeds, or a seed whose world differs between the two runs.

Ranking metrics (Goshen et al., Appendix 1.9.1; spec 01 13f, D17): compare a *predicted* VOA ranking h of candidate
assistance actions (e.g. a heuristic such as h_FO) with the *empirical* VOA E of the same actions.
- Partial Order Agreement: a_j > a_k with confidence iff CI_low(a_j) > CI_high(a_k); P is the set of such pairs.
  Agree = |{(a_j, a_k) in P : h(a_j) > h(a_k)}| / |P|. The comparison is a strict `>`, so a tie in h on a pair of P
  counts as a **disagreement** (0). NaN if P is empty. Averaged over beliefs by the caller.
- Normalized Regret: (VOA(a*_E) - VOA(a*_h)) / (max VOA - min VOA), with VOA the empirical mean, a*_E the empirical best
  and a*_h the predicted best: the first action of `_ranked(h)`, i.e. ties for the best broken by the action id
  (`str(a)`, ascending), the same rule as Top-k (Adi's decision on D18, 2026-11-18: one tie-break everywhere).
  0 when every action has the same VOA.
- Top-k Accuracy: |T_k^E  intersect  T_k^h| / k. Each T_k holds exactly k actions: sort by value (descending), ties broken by
  the action id (`str(a)`, ascending), take the first k. T_k^E is **not** extended with ties at the k-th value.
- Top-k Selection Rate: I[a*_h in T_k^E], with a*_h = the first action of the same ordering of h (action-id tie-break).
  Averaged over beliefs by the caller.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class PairingError(ValueError):
    """The assisted and baseline logs are not paired over common seeds (CRN)."""


def _index(logs: list[dict], name: str) -> dict[int, dict]:
    seeds = [int(lg["seed"]) for lg in logs]
    if len(set(seeds)) != len(seeds):
        raise PairingError(f"{name}: duplicated seeds")
    return {int(lg["seed"]): lg for lg in logs}


def _n_objects(lg: dict) -> int:
    return len(lg["true_positions"])


def empirical_voa(log_assisted: list[dict], log_baseline: list[dict], resamples: int = 2000, level: float = 0.95,
                  seed: int = 0) -> dict:
    """Paired empirical VOA of the assisted runs over the baseline runs (see module docstring).

    Returns {"n", "seeds", "voa_return": (mean, lo, hi), "voa_return_per_object": (mean, lo, hi),
    "assisted_return", "baseline_return"}. If the assisted episodes paid a query cost (reward_totals["query"], spec 02),
    also "voa_return_gross" and "voa_return_per_object_gross": the VOA with the query cost added back (spec 02 T6:
    gross is the primary number, net = "voa_return" the secondary). Raises PairingError for unpaired inputs.
    """
    A, B = _index(log_assisted, "assisted"), _index(log_baseline, "baseline")
    if set(A) != set(B):
        only_a, only_b = sorted(set(A) - set(B))[:5], sorted(set(B) - set(A))[:5]
        raise PairingError(f"seed sets differ: only assisted {only_a}..., only baseline {only_b}...")
    if not A:
        raise PairingError("no episodes")
    seeds = sorted(A)
    for s in seeds:
        for key in ("drop_points", "true_positions"):
            if key in A[s] and key in B[s] and not np.allclose(A[s][key], B[s][key]):
                raise PairingError(f"seed {s}: {key} differ between the runs (not common random numbers)")
    ra = np.array([float(A[s]["return"]) for s in seeds])
    rb = np.array([float(B[s]["return"]) for s in seeds])
    n = np.array([_n_objects(A[s]) for s in seeds])
    rq = np.array([float(A[s].get("reward_totals", {}).get("query", 0.0)) for s in seeds])
    has_query = any("query" in A[s].get("reward_totals", {}) for s in seeds)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(seeds), size=(resamples, len(seeds)))  # one index set for every metric
    a = (1 - level) / 2

    def ci(d):
        m = d[idx].mean(axis=1)
        return float(d.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))

    out = {"n": len(seeds), "seeds": seeds, "voa_return": ci(ra - rb), "voa_return_per_object": ci((ra - rb) / n),
           "assisted_return": float(ra.mean()), "baseline_return": float(rb.mean())}
    if has_query:
        out["voa_return_gross"] = ci(ra - rq - rb)
        out["voa_return_per_object_gross"] = ci((ra - rq - rb) / n)
    return out


# ---------------------------------------------------------------- ranking metrics


def _check_keys(predicted: dict, empirical: dict):
    if set(predicted) != set(empirical) or not predicted:
        raise ValueError("predicted and empirical must rank the same non-empty set of actions")


def partial_order_agreement(predicted: dict, empirical: dict) -> float:
    """predicted: action -> predicted VOA; empirical: action -> (mean, lo, hi)."""
    _check_keys(predicted, empirical)
    acts = sorted(predicted, key=str)
    agree, total = 0.0, 0
    for i, a in enumerate(acts):
        for b in acts[i + 1:]:
            (ma, la, ha), (mb, lb, hb) = empirical[a], empirical[b]
            if ha < lb:
                sign = -1  # a < b with confidence
            elif hb < la:
                sign = 1
            else:
                continue
            total += 1
            dp = predicted[a] - predicted[b]
            agree += float(np.sign(dp) == sign)  # strict: a tie in h (dp == 0) is a disagreement (D17)
    return agree / total if total else float("nan")


def normalized_regret(predicted: dict, empirical: dict) -> float:
    _check_keys(predicted, empirical)
    v = {a: float(empirical[a][0]) for a in empirical}
    chosen = _ranked(predicted)[0]  # D18 (decided 2026-11-18): the action-id tie-break, as Top-k
    hi, lo = max(v.values()), min(v.values())
    return 0.0 if hi == lo else (hi - v[chosen]) / (hi - lo)


def _ranked(values: dict) -> list:
    """Actions by value, descending; ties broken by the action id str(a), ascending (D17)."""
    return sorted(values, key=lambda a: (-values[a], str(a)))


def _top_k(values: dict, k: int) -> set:
    """Exactly k actions (D17: no extension with ties at the k-th value)."""
    return set(_ranked(values)[:k])


def top_k_accuracy(predicted: dict, empirical: dict, k: int) -> float:
    _check_keys(predicted, empirical)
    if not 1 <= k <= len(predicted):
        raise ValueError(f"k must be in [1, {len(predicted)}]")
    v = {a: float(empirical[a][0]) for a in empirical}
    return len(_top_k(predicted, k) & _top_k(v, k)) / k


def top_k_selection(predicted: dict, empirical: dict, k: int) -> float:
    _check_keys(predicted, empirical)
    if not 1 <= k <= len(predicted):
        raise ValueError(f"k must be in [1, {len(predicted)}]")
    v = {a: float(empirical[a][0]) for a in empirical}
    return float(_ranked(predicted)[0] in _top_k(v, k))


# ---------------------------------------------------------------- run directories


def load_run(run_dir: Path, planner: str | None = None) -> dict[tuple, list[dict]]:
    """Episode logs of a run directory, keyed by (n_objects, sigma, belief), plus the deviation level for assisted
    runs (spec 02), optionally for one planner only.
    Raises ValueError if two files map to the same key (e.g. two planners in one directory and no planner given)."""
    out = {}
    for p in sorted(Path(run_dir).glob("*.jsonl")):
        if p.name.endswith("_timing.jsonl"):
            continue
        logs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        if not logs or (planner is not None and logs[0]["planner"] != planner):
            continue
        lg = logs[0]
        key = (int(lg["n_objects"]), float(lg["sigma"]), lg.get("belief", "particle"))
        if "deviation_level" in lg:
            key += (lg["deviation_level"],)
        if key in out:
            raise ValueError(f"{run_dir}: more than one file for {key}; select a planner")
        out[key] = logs
    return out


def voa_table(assisted_dir: Path, baseline_dir: Path, resamples: int, level: float, seed: int,
              assisted_planner: str | None = None, baseline_planner: str | None = None) -> list[dict]:
    """One row per condition present in both runs. An assisted condition (n, sigma, belief, deviation) is paired with
    the baseline condition (n, sigma, belief)."""
    A, B = load_run(assisted_dir, assisted_planner), load_run(baseline_dir, baseline_planner)
    rows = []
    for key in sorted(A, key=lambda k: tuple(str(v) for v in k)):
        bkey = key if key in B else key[:3]
        if bkey not in B:
            continue
        r = empirical_voa(A[key], B[bkey], resamples, level, seed)
        extra = {}
        if "voa_return_gross" in r:
            for name in ("voa_return_gross", "voa_return_per_object_gross"):
                extra.update({f"{name}_{s}": v for s, v in zip(("mean", "lo", "hi"), r[name])})
        rows.append({"n_objects": key[0], "sigma": key[1], "belief": key[2],
                     "deviation_level": key[3] if len(key) > 3 else "", "n": r["n"],
                     "assisted_planner": A[key][0]["planner"], "baseline_planner": B[key][0]["planner"],
                     "assisted_return": r["assisted_return"], "baseline_return": r["baseline_return"],
                     **{f"voa_return_{s}": v for s, v in zip(("mean", "lo", "hi"), r["voa_return"])},
                     **{f"voa_return_per_object_{s}": v for s, v in zip(("mean", "lo", "hi"), r["voa_return_per_object"])},
                     **extra})
    return rows

"""Per-condition aggregates (spec 01, section 11): means with bootstrap CIs, success rates with Wilson CIs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from voa_core.config import MetricsConfig

# Per-episode scalar metrics: name -> function(log) -> float
REWARD_COMPONENTS = ("deliver", "fail_grasp", "timeout", "probe", "manip")


def _time_mean(trace: list[dict], key: str) -> float:
    vals = [v for step in trace for v in step[key] if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def query_scalars(log: dict, window: int) -> dict[str, float]:
    """Spec 02, section 11, for an episode with a Helper query (assisted planners)."""
    q = log["query"]
    tp = np.asarray(log["true_positions"], float)
    dx, dy, dyaw = q["deviation"]
    c, s_ = np.cos(dyaw), np.sin(dyaw)
    shifted = tp @ np.array([[c, -s_], [s_, c]]).T + [dx, dy]  # D p
    shift = shifted - tp
    mean = np.asarray(q["post_query_mean"], float)
    mag = np.linalg.norm(shift, axis=1)
    if np.all(mag > 0):  # signed bias of the post-query mean along the direction of the shift D p - p
        bias = float(np.mean(np.sum((mean - tp) * shift, axis=1) / mag))
    else:
        bias = float("nan")
    acts = log["actions"][:window]
    early = sum(1 for a, o in zip(acts, log["outcomes"][:window]) if a["type"] == "PickAndPlace" and not o)
    return {
        "r_query": float(log["reward_totals"]["query"]),
        "return_gross": float(log["return"]) - float(log["reward_totals"]["query"]),
        "fallback": float(len(log["fallback_events"]) > 0),
        "failed_grasps_early": float(early),
        "shift_mean": float(mag.mean()),
        "bias_along_shift": bias,
        "post_query_err": float(np.mean(np.linalg.norm(mean - tp, axis=1))),
        "p_true_association": float(q["p_true_association"]),
    }


ASSIST_KEYS = ("query", "check", "calib")


def plan_scalars(log: dict) -> dict[str, float]:
    """Spec 03: assistance cost, gross return, fallback, calib executed, and the adaptive choice (one-hot)."""
    from voa_core.policies.plans import PLAN_STEPS
    cost = -sum(float(log["reward_totals"].get(k, 0.0)) for k in ASSIST_KEYS)
    p = log["plan"]
    out = {"assist_cost": cost, "return_gross": float(log["return"]) + cost,
           "fallback": float(len(log.get("fallback_events", [])) > 0), "calibrated": float("calib" in p["steps"])}
    if p["plan"] == "adaptive":
        out.update({f"chose_{k}": float(p["chosen"] == k) for k in PLAN_STEPS})
    return out


def episode_scalars(log: dict, window: int | None = None) -> dict[str, float]:
    out = {
        "delivery_fraction": float(log["delivery_fraction"]),
        "return": float(log["return"]),
        "return_per_object": float(log["return"]) / len(log["true_positions"]),  # spec 13d, D12: scale-free in N
        "n_senses": float(log["n_senses"]),
        "n_failed_grasps": float(log["n_failed_grasps"]),
        "steps": float(log["steps"]),
        "belief_err": _time_mean(log["belief_trace"], "err"),
        "belief_mass_true": _time_mean(log["belief_trace"], "mass_true"),
        "belief_err_initial": _time_mean(log["belief_trace"][:1], "err"),
    }
    for k in REWARD_COMPONENTS:
        out[f"r_{k}"] = float(log["reward_totals"][k])
    if "query" in log:  # spec 02 (absent for no_assist, whose summary columns stay as they were)
        out.update(query_scalars(log, window if window is not None else 3))
    if "plan" in log:  # spec 03
        out.update(plan_scalars(log))
    return out


def bootstrap_ci(x: np.ndarray, resamples: int, level: float, rng: np.random.Generator) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile bootstrap of the mean. NaNs are dropped."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(resamples, len(x)))
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def wilson_ci(k: int, n: int, level: float) -> tuple[float, float, float]:
    """(p_hat, lo, hi) Wilson score interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(p), float(max(0.0, c - h)), float(min(1.0, c + h))


def summarize(logs: list[dict], cfg: MetricsConfig, timings: list[dict] | None = None,
              window: int | None = None) -> dict:
    """One summary row (flat dict) for the episodes of one condition. `window` = assist.failed_grasp_window."""
    rng = np.random.default_rng(cfg.bootstrap_seed)
    first = logs[0]
    row = {"condition": first["condition"], "n_objects": first["n_objects"], "sigma": first["sigma"],
           "planner": first["planner"], "belief": first["belief"], "n_episodes": len(logs)}
    if "deviation_level" in first:
        row["deviation_level"] = first["deviation_level"]
    scal = [episode_scalars(lg, window) for lg in logs]
    for key in scal[0]:
        m, lo, hi = bootstrap_ci(np.array([s[key] for s in scal]), cfg.bootstrap_resamples, cfg.ci_level, rng)
        row[f"{key}_mean"], row[f"{key}_lo"], row[f"{key}_hi"] = m, lo, hi
    k = sum(bool(lg["success"]) for lg in logs)
    row["success_rate"], row["success_lo"], row["success_hi"] = wilson_ci(k, len(logs), cfg.ci_level)
    # delivery rate over objects (binomial over all objects of all episodes)
    nobj = sum(lg["n_objects"] for lg in logs)
    kd = sum(lg["delivered"] for lg in logs)
    row["delivery_rate"], row["delivery_rate_lo"], row["delivery_rate_hi"] = wilson_ci(kd, nobj, cfg.ci_level)
    if timings:
        plan = np.concatenate([np.asarray(t["plan_s"], float) for t in timings]) if timings else np.array([])
        row["plan_s_mean"] = float(plan.mean()) if len(plan) else float("nan")
        row["plan_s_p95"] = float(np.quantile(plan, 0.95)) if len(plan) else float("nan")
        upd = np.concatenate([np.asarray(t["update_s"], float) for t in timings] + [np.zeros(0)])
        row["update_s_mean"] = float(upd.mean()) if len(upd) else float("nan")
        row["episode_s_mean"] = float(np.mean([sum(t["plan_s"]) + sum(t["update_s"]) for t in timings]))
    return row


def summarize_dir(run_dir: Path, cfg: MetricsConfig, window: int | None = None) -> list[dict]:
    """Summaries of every <condition>.jsonl in run_dir, written to run_dir/summary.csv."""
    run_dir = Path(run_dir)
    rows = []
    for p in sorted(run_dir.glob("*.jsonl")):
        if p.name.endswith("_timing.jsonl"):
            continue
        logs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        if not logs:
            continue
        tp = p.with_name(p.stem + "_timing.jsonl")
        timings = [json.loads(x) for x in tp.read_text().splitlines() if x.strip()] if tp.exists() else None
        rows.append(summarize(logs, cfg, timings, window))
    if rows:
        write_csv(rows, run_dir / "summary.csv")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

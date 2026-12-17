"""Episode runner and condition runner (spec 01, sections 10 and 11).

`run_episode` plays one episode and returns its log as a plain dict (JSON-ready). `run_condition` runs a
seed list and appends one JSON line per episode to `<out_dir>/<condition>.jsonl` as each episode finishes,
in seed order, so a crash loses at most the episodes in flight. A rerun skips seeds already in the file.

Determinism: the episode log contains only seeded quantities, so the same config and seeds give a
byte-identical JSONL file (also across worker counts). Wall-clock planning times are not reproducible,
so they go to a sidecar `<condition>_timing.jsonl` with the same line order.

Ground truth (true positions, delivered index) is read from the episode and from `StepResult.info` for
logging only. Policies and beliefs never see it.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from voa_core.belief import Belief, make_belief
from voa_core.config import AWARE_PLANS, ExperimentConfig, LabConfig
from voa_core.experiments.env import SenseObs
from voa_core.experiments.seeding import stream_rng
from voa_core.world import sample_episode


@dataclass(frozen=True)
class Condition:
    n_objects: int
    sigma: float
    planner: str  # "greedy", "pomcp", or an assisted planner "trusting-<base>" / "oracle-<base>" (spec 02)
    belief: str = "particle"  # "particle" or "factored"
    factored_margin: float | None = None  # override factored_belief.no_update_margin (None = config)
    deviation: str | None = None  # spec 02 deviation level label (e.g. "t0.01", "y1"); assisted planners only
    obj_prefix: str = "N"  # spec 09 2e: label prefix of the object count; v2 batch cells use "M" (not in as_dict)

    def __post_init__(self):
        if self.assisted != (self.deviation is not None):
            raise ValueError(f"{self.planner}: a deviation level is required for assisted planners and only for them")

    @property
    def assisted(self) -> bool:
        return self.planner.split("-")[0] in ("trusting", "oracle") + AWARE_PLANS

    @property
    def plan(self) -> str | None:
        """Spec 03 plan name (aware, check_info, check_decide, calib_info, adaptive) or None."""
        p = self.planner.split("-")[0]
        return p if p in AWARE_PLANS else None

    @property
    def base_planner(self) -> str:
        return self.planner.split("-", 1)[1] if self.assisted else self.planner

    @property
    def name(self) -> str:
        s = f"{self.obj_prefix}{self.n_objects}_s{self.sigma:.2f}_{self.planner}_{self.belief}"
        if self.factored_margin is not None:
            s += f"_m{self.factored_margin:g}"
        if self.deviation is not None:
            s += f"_D{self.deviation}"
        return s

    def as_dict(self) -> dict:
        d = {"n_objects": self.n_objects, "sigma": self.sigma, "planner": self.planner, "belief": self.belief,
             "factored_margin": self.factored_margin}
        if self.deviation is not None:  # absent for no_assist, so its logs stay byte-identical
            d["deviation_level"] = self.deviation
        return d


def _f(x) -> float:
    return float(x)


def make_policy(planner: str, lab: LabConfig, exp: ExperimentConfig):
    if planner.split("-")[0] in ("trusting", "oracle") + AWARE_PLANS:  # spec 02/03: the same planners, conditioned belief
        planner = planner.split("-", 1)[1]
    if planner == "greedy":
        from voa_core.policies.greedy import GreedyPolicy
        return GreedyPolicy(exp.greedy, lab.workspace)
    if planner == "pomcp":
        from voa_core.policies.pomcp import PomcpPolicy
        return PomcpPolicy(lab, exp)
    raise ValueError(f"unknown planner {planner!r}")


def belief_factory_for(cond: Condition, lab: LabConfig, exp: ExperimentConfig) -> Callable:
    import dataclasses

    exp_b = exp
    if cond.factored_margin is not None:
        exp_b = dataclasses.replace(exp, factored_belief=dataclasses.replace(
            exp.factored_belief, no_update_margin=cond.factored_margin))

    def factory(obs0, seed: int) -> Belief:
        return make_belief(cond.belief, lab, exp_b, obs0.drop_points, obs0.sigma, stream_rng(seed, "belief"))

    if cond.plan is not None:  # spec 03: joint (X, D) belief at the condition's sigma_D level
        from voa_core.policies.plans import make_aware_belief

        def factory(obs0, seed: int, plan: str | None = None) -> Belief:  # noqa: F811
            from voa_core.policies.plans import TRUST_BELIEF_PLANS, TRUST_PASS_PLANS
            if plan == "none" or plan in TRUST_BELIEF_PLANS or plan in TRUST_PASS_PLANS:  # none: the spec 01 belief, as the frozen no_assist;
                # D66 (plan K): the object-only belief, conditioned on the query under D = I as trusting
                return make_belief(cond.belief, lab, exp_b, obs0.drop_points, obs0.sigma, stream_rng(seed, "belief"))
            return make_aware_belief(lab, exp_b, obs0.drop_points, obs0.sigma, stream_rng(seed, "belief"),
                                     cond.deviation)

    return factory


def belief_snapshot(belief: Belief, true_positions: np.ndarray, remaining: list[int], box_half: float) -> dict:
    """Per-slot error of the belief mean and belief mass in the box around the truth.

    Slot j is compared with true object j (both are "the object dropped at mu_j"); only objects still on the
    table are scored. NaN errors (slot surely delivered in the belief) are logged as null.
    """
    err, mass = [], []
    for j in remaining:
        m = belief.mean(j)
        p = true_positions[j]
        e = float(np.linalg.norm(m - p)) if np.all(np.isfinite(m)) else None
        err.append(e)
        mass.append(_f(belief.mass_in_box(j, p[0] - box_half, p[0] + box_half, p[1] - box_half, p[1] + box_half)))
    return {"objects": list(remaining), "err": err, "mass_true": mass}


@dataclass(frozen=True)
class AssistSpec:
    """How an episode uses the Helper (spec 02): the deviation level and which D the Actor assumes."""

    deviation: str  # level label
    assumed: str  # "identity" (trusting), "true" (oracle) or "belief" (spec 03 plans: the D belief)
    plan: str | None = None  # spec 03 plan (aware, check_info, check_decide, calib_info, adaptive)

    @staticmethod
    def for_condition(cond: "Condition") -> "AssistSpec | None":
        if not cond.assisted:
            return None
        if cond.plan is not None:
            return AssistSpec(cond.deviation, "belief", cond.plan)
        return AssistSpec(cond.deviation, "identity" if cond.planner.startswith("trusting") else "true")


def _query_log(env, belief, obs, info, deviation, assumed, cam=None) -> dict:
    """What the log keeps of the t = 0 query (spec 02, section 11). `cam`: the camera model (default env.camera)."""
    from voa_core.sensing.camera import association_posterior, deviation_params
    cam = env.camera if cam is None else cam
    hyps, wts = association_posterior(belief.drop_points, belief.sigma, obs, cam, assumed, env.lab.workspace)
    true_h = tuple(int(v) for v in info["true_association"])
    order = np.argsort(-wts, kind="stable")[:5]
    means = [belief.mean(j) for j in range(belief.n_objects)]
    return {
        "deviation": list(deviation_params(deviation)),
        "assumed_deviation": list(deviation_params(assumed)),
        "detections": [list(p) for p in obs.points],
        "true_association": list(true_h),
        "p_true_association": _f(sum(w for h, w in zip(hyps, wts) if tuple(h) == true_h)),
        "association_top": [[list(hyps[k]), _f(wts[k])] for k in order],
        "post_query_mean": [[_f(v) for v in m] for m in means],
    }


def _aware_pre_task(env, belief_factory, obs0, episode, assist: AssistSpec, deviation, chooser,
                    deviation_params_he=None) -> tuple:
    """Spec 03: choose (adaptive) and execute the plan's pre-task sequence. Returns (belief, plan_log, costs, t_query)."""
    from voa_core.policies.plans import execute_pre_task
    from voa_core.sensing.camera import deviation_params
    plan, plan_log = assist.plan, {"plan": assist.plan}
    t0 = time.perf_counter()
    if plan == "adaptive":
        choice = chooser.choose(obs0, assist.deviation, stream_rng(episode.seed, "adaptive"))
        plan = choice["chosen"]
        plan_log.update(choice)
    t_choose = time.perf_counter() - t0
    belief = belief_factory(obs0, episode.seed, plan)
    t0 = time.perf_counter()
    pre = execute_pre_task(env, belief, plan, env.lab, env.exp, assist.deviation)
    t_query = time.perf_counter() - t0
    if pre.get("belief") is not None:  # prompt 28: check_test_trust_aware replaces the object-only belief on a fail
        belief = pre["belief"]
    if getattr(env.exp, "batch", None) is not None:  # spec 09 2d: the true D after the plan, from the backend (logging)
        dev_after = np.array(env.ground_truth()["deviations"][env.lab.roles.helper], float)
    else:
        dev_after = env.deviation
    plan_log.update(executed=plan, steps=pre["steps"], deviation=list(deviation_params(deviation)),
                    deviation_after=list(deviation_params(dev_after)),
                    dev_log=list(getattr(belief, "dev_log", [])))
    for k in ("decide_centre_std", "check_obs", "test_passed", "check_outlier", "check_obs_all"):
        if k in pre:
            plan_log[k] = pre[k]
    if deviation_params_he is not None:  # spec 04: the 6 hand-eye parameters before and after the plan
        plan_log["dev_params"] = [_f(v) for v in deviation_params_he]
        plan_log["dev_params_after"] = [_f(v) for v in (env.dev_params if env.dev_params is not None
                                                         else deviation_params_he)]
    if pre["query"] is not None:
        plan_log["detections"] = [list(p) for p in pre["query"].points]
        plan_log["true_association"] = [int(v) for v in pre["query_info"]["true_association"]]
        plan_log["post_query_mean"] = [[_f(v) for v in belief.mean(j)] for j in range(belief.n_objects)]
    return belief, plan_log, pre["costs"], {"query_s": t_query, "choose_s": t_choose}


def _dbelief_err(belief, true_params):
    """Prompt 28: [translation error in cm, yaw error in degrees] of the D belief mean (base part, params 0..2) against the
    true D; None for an object-only belief (no D belief)."""
    from voa_core.belief.deviation import DeviationParticleBelief
    if not isinstance(belief, DeviationParticleBelief):
        return None
    m = np.asarray(belief.summary()["mean"], float)
    t = np.asarray(true_params, float)
    return [_f(100.0 * np.linalg.norm(m[:2] - t[:2])), _f(np.degrees(abs(m[2] - t[2])))]


def _d_unc_json(e: dict) -> dict:
    return {"u": _f(e["u"]), "c": [_f(v) for v in e["c"]], "s": [_f(v) for v in e["s"]]}


def _d_unc_entry(belief) -> dict:
    """Spec 09 2c, D1: after a camera-evidence fallback the D column is stale (never resampled again), so the entry is
    null with "fallback": true; a point-mass D belief is exact, not stale, and keeps its (zero) value."""
    if belief.fallback_events and not belief.dev_belief.point_mass:
        return {"u": None, "c": None, "s": None, "fallback": True}
    return _d_unc_json(belief.d_uncertainty())


def run_episode(env, belief_factory: Callable, policy, episode, box_half: float,
                assist: AssistSpec | None = None, chooser=None, deviation_override=None) -> tuple[dict, dict]:
    """Play one episode on `env` (a `WorldBackend`; GeometricEnv for every legacy config). See `_run_episode`.

    Spec 09 2d (K2): under a non-geometric backend a `BackendExecutionError` ends the episode, which is written as
    {"seed", "invalid": reason}; it is never retried. The geometric backend never raises it (no catch there)."""
    from voa_core.experiments.backend import BackendExecutionError, backend_name
    if backend_name(env.exp) == "geometric":
        return _run_episode(env, belief_factory, policy, episode, box_half, assist, chooser, deviation_override)
    try:
        return _run_episode(env, belief_factory, policy, episode, box_half, assist, chooser, deviation_override)
    except BackendExecutionError as e:
        return {"seed": int(episode.seed), "invalid": e.reason}, {"seed": int(episode.seed)}


def _run_episode(env, belief_factory: Callable, policy, episode, box_half: float,
                 assist: AssistSpec | None = None, chooser=None, deviation_override=None) -> tuple[dict, dict]:
    """Play one episode. Returns (log, timing). `log` is deterministic; `timing` holds wall-clock times.

    With `assist` (spec 02), the Helper query is taken at t = 0 before the Actor's first action: it is charged c_query
    (reward_totals["query"]), does not use an Actor step, and conditions the belief under the assumed deviation
    (identity for trusting, the true D for oracle). The initial belief_trace entry is then the post-query belief."""
    query_log, deviation = None, None
    v2 = getattr(env.exp, "batch", None) is not None  # spec 09 2d: v2 path uses only the WorldBackend methods
    helper = env.lab.roles.helper
    if assist is not None:
        from voa_core.sensing.camera import Query, deviation_for_level
        from voa_core.sensing.handeye import deviation_he, geometry_from_config, he_matrix, is_he_label
        if deviation_override is not None:  # spec 04 sequences: the persistent true D, (params (6,), 4 x 4 matrix)
            he_params, deviation = deviation_override
        elif is_he_label(assist.deviation):  # spec 04 F4/F5
            he_params = deviation_he(env.exp, assist.deviation, episode.seed)
            deviation = he_matrix(geometry_from_config(env.exp.handeye, env.lab), he_params)
        else:
            he_params = None
            deviation = deviation_for_level(assist.deviation, episode.seed)
        if v2:
            obs0 = env.reset(episode, {helper: deviation})
        else:
            obs0 = env.reset(episode, deviation)
            env.dev_params = he_params
    else:
        obs0 = env.reset(episode)
    t_query, pre_costs, plan_log = None, None, None
    if assist is not None and assist.plan is not None:
        belief, plan_log, pre_costs, t_query = _aware_pre_task(env, belief_factory, obs0, episode, assist, deviation,
                                                               chooser, he_params)
    else:
        belief = belief_factory(obs0, episode.seed)
    if assist is not None and assist.plan is None:
        a = env.exp.assist
        qres = env.helper_detections(helper) if v2 else env.step(Query())
        cam = env.camera_model(helper) if v2 else env.camera
        assumed = np.eye(4) if assist.assumed == "identity" else deviation
        t0 = time.perf_counter()
        belief.condition_on_query(qres.obs, cam, assumed, a.association, a.query_max_draws)
        t_query = time.perf_counter() - t0
        query_log = _query_log(env, belief, qres.obs, qres.info, deviation, assumed, cam)
        if he_params is not None:
            query_log["dev_params"] = [_f(v) for v in he_params]
    policy.reset(obs0, stream_rng(episode.seed, "policy"))
    steps_left = obs0.steps_left
    remaining = list(range(episode.n_objects))
    tp = np.array(episode.true_positions)
    actions, outcomes, rewards, policy_info = [], [], [], []
    trace = [belief_snapshot(belief, tp, remaining, box_half)]
    dtrace = None  # prompt 28 (D71): D-belief error after the plan and after every task step, new plans only
    if plan_log is not None:
        from voa_core.policies.plans import DBELIEF_TRACE_PLANS
        if plan_log.get("plan") in DBELIEF_TRACE_PLANS:
            dtrue = plan_log["dev_params"] if "dev_params" in plan_log else plan_log["deviation"]
            dtrace = [_dbelief_err(belief, dtrue)]
    dunc = None  # spec 09 2c (change C): D uncertainty along the task, aware agent only, flag on
    bt = getattr(env.exp, "batch", None)
    if bt is not None and bt.log_d_uncertainty and plan_log is not None and hasattr(belief, "d_unc_pre"):
        dunc = [_d_unc_entry(belief)]
    moving = None if getattr(env, "objects_static", True) else []  # K4: objects can move (non-geometric backends)
    t_plan, t_update = [], []
    totals = None
    while True:
        t0 = time.perf_counter()
        a = policy.act(belief, steps_left)
        t_plan.append(time.perf_counter() - t0)
        res = env.step(a)
        actions.append({"type": type(a).__name__, "x": _f(a.x), "y": _f(a.y)})
        outcomes.append(bool(res.obs.occupied) if isinstance(res.obs, SenseObs) else bool(res.obs.success))
        rewards.append({k: _f(v) for k, v in res.reward_breakdown.items()})
        info = getattr(policy, "last_info", {}) or {}
        policy_info.append({k: (_f(v) if isinstance(v, (float, np.floating)) else v) for k, v in info.items()})
        totals = {k: (totals or {}).get(k, 0.0) + v for k, v in rewards[-1].items()}
        if "delivered_index" in res.info:
            remaining.remove(int(res.info["delivered_index"]))
        if moving is not None:
            moving.append(env.ground_truth()["true_positions"])
        steps_left = res.info["steps_left"]
        if res.done:
            break
        t0 = time.perf_counter()
        belief.update(a, res.obs)
        t_update.append(time.perf_counter() - t0)
        trace.append(belief_snapshot(belief, tp, remaining, box_half))
        if dtrace is not None:
            dtrace.append(_dbelief_err(belief, dtrue))
        if dunc is not None:
            dunc.append(_d_unc_entry(belief))
    n = episode.n_objects
    delivered = n - len(remaining)
    if pre_costs is not None:
        totals = {**totals, **pre_costs}
    elif assist is not None:
        totals = {**totals, "query": 0.0 - env.exp.assist.c_query}  # spec 09 2a: 0.0 - c, never -0.0
    log = {
        "seed": int(episode.seed),
        "drop_points": episode.drop_points.tolist(),
        "true_positions": tp.tolist(),
        "actions": actions,
        "outcomes": outcomes,
        "rewards": rewards,
        "reward_totals": totals,
        "return": _f(sum(totals.values())),
        "steps": len(actions),
        "delivered": delivered,
        "delivery_fraction": delivered / n,
        "success": delivered == n,
        "n_senses": sum(1 for x in actions if x["type"] == "Sense"),
        "n_failed_grasps": sum(1 for x, o in zip(actions, outcomes) if x["type"] == "PickAndPlace" and not o),
        "belief_trace": trace,
        "belief_stats": dict(getattr(belief, "stats", {})),
        "policy_info": policy_info,
    }
    if bt is not None and bt.cost_free:  # spec 09 2a: assistance is cost-free; a violation stops the run (no silent fix)
        _assert_cost_free(totals, log["return"])
    if moving is not None:
        log["true_positions_now"] = moving
    if os.environ.get("VOA_LOG_COUNTERS") == "1":  # reporting only, off by default
        log["belief_counters"] = dict(getattr(belief, "event_counts", {}))
    if plan_log is not None:
        log["plan"] = plan_log
        if dtrace is not None:
            plan_log["dbelief_trace_cm_deg"] = dtrace
        if dunc is not None:
            plan_log["d_unc_prior"] = _d_unc_json(belief.d_unc_prior)
            plan_log["d_unc_pre"] = [_d_unc_json(e) for e in belief.d_unc_pre]
            plan_log["d_unc_trace"] = dunc
        log["fallback_events"] = list(getattr(belief, "fallback_events", []))
    elif assist is not None:
        log["query"] = query_log
        log["fallback_events"] = list(getattr(belief, "fallback_events", []))
    timing = {"seed": int(episode.seed), "plan_s": t_plan, "update_s": t_update}
    if isinstance(t_query, dict):
        timing.update(t_query)
    elif t_query is not None:
        timing["query_s"] = t_query
    return log, timing


ASSIST_KEYS = ("query", "check", "calib")


def _assert_cost_free(totals: dict, ret: float) -> None:
    """Spec 09 2a: every assistance key present is exactly 0.0 and the return is the sum of the task reward terms."""
    from voa_core.experiments.env import REWARD_KEYS
    bad = {k: totals[k] for k in ASSIST_KEYS if k in totals and totals[k] != 0.0}
    if bad:
        raise AssertionError(f"cost-free batch: non-zero assistance keys {bad}")
    task = _f(sum(totals[k] for k in REWARD_KEYS if k in totals))
    if ret != task:
        raise AssertionError(f"cost-free batch: return {ret!r} != sum of task terms {task!r}")


# ---------------------------------------------------------------- condition runner

_W: dict = {}


def _init_worker(lab, exp, cond):
    from voa_core.experiments.backend import make_backend
    _W.update(lab=lab, exp=exp, cond=cond, env=make_backend(lab, exp),
              factory=belief_factory_for(cond, lab, exp), policy=make_policy(cond.planner, lab, exp), chooser=None)
    if cond.plan == "adaptive":
        from voa_core.policies.plans import AdaptiveChooser
        _W["chooser"] = AdaptiveChooser(lab, exp)
    if cond.assisted and exp.assist is None:
        raise ValueError(f"{cond.name}: assisted planners need an experiment config with an `assist` section")


def _episode_job(seed: int) -> tuple[str, str]:
    return episode_lines(_W["lab"], _W["exp"], _W["cond"], _W["env"], _W["factory"], _W["policy"], _W["chooser"], seed)


def episode_lines(lab, exp, cond: Condition, env, factory, policy, chooser, seed: int) -> tuple[str, str]:
    """One episode of `cond` at `seed` as its (JSONL line, timing line); shared by run_condition and the batch runner."""
    ep = sample_episode(lab, exp.prior, cond.n_objects, cond.sigma, seed)
    log, timing = run_episode(env, factory, policy, ep, exp.metrics.truth_box_half, AssistSpec.for_condition(cond),
                              chooser)
    log = {"condition": cond.name, **cond.as_dict(), **log}
    timing = {"condition": cond.name, **timing}
    return json.dumps(log, sort_keys=True), json.dumps(timing, sort_keys=True)


def _done_seeds(path: Path) -> list[int]:
    if not path.exists():
        return []
    seeds = []
    for line in path.read_text().splitlines():
        try:
            seeds.append(json.loads(line)["seed"])
        except (json.JSONDecodeError, KeyError):
            break  # a truncated last line (crash) is dropped and rerun
    return seeds


def run_condition(
    lab: LabConfig, exp: ExperimentConfig, cond: Condition, seeds: list[int], out_dir: Path, workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Run `seeds` for `cond`, appending to out_dir/<cond.name>.jsonl. Resumes after the seeds already present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cond.name}.jsonl"
    tpath = out_dir / f"{cond.name}_timing.jsonl"
    done = _done_seeds(path)
    if done != seeds[: len(done)]:
        raise RuntimeError(f"{path} holds seeds {done[:5]}... that do not match the requested seed list")
    if done:  # rewrite cleanly (drops a truncated tail line)
        lines = path.read_text().splitlines()[: len(done)]
        path.write_text("".join(line + "\n" for line in lines))
        tl = tpath.read_text().splitlines()[: len(done)] if tpath.exists() else []
        tpath.write_text("".join(line + "\n" for line in tl))
    todo = seeds[len(done):]
    if not todo:
        return path
    with open(path, "a") as f, open(tpath, "a") as ft:
        if workers <= 1:
            _init_worker(lab, exp, cond)
            results = map(_episode_job, todo)
            pool = None
        else:
            pool = mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(lab, exp, cond))
            results = pool.imap(_episode_job, todo)
        try:
            for k, (line, tline) in enumerate(results, start=1):
                f.write(line + "\n")
                f.flush()
                ft.write(tline + "\n")
                ft.flush()
                if progress:
                    progress(f"{cond.name}: {len(done) + k}/{len(seeds)}")
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    return path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


__all__ = ["AssistSpec", "Condition", "belief_factory_for", "load_jsonl", "make_policy", "run_condition", "run_episode"]

"""Spec 03 section 7: the fixed assistance plans (pre-task sequences) and the adaptive plan chooser.

A plan is a pre-task sequence of Helper actions taken at t = 0 (none of them counts toward H, E5), followed by the spec 01
task policy on the resulting belief. `execute_pre_task` is shared by the real episodes and by the adaptive planner's
simulations, so both run exactly the same plan logic.

Adaptive (the method): Goshen and Keren's Monte Carlo VOA estimator ("VOA definition and
estimation", Algorithm 1) on the extended action set: M states (X, D) are sampled from the Actor's prior belief, every plan
is simulated from the same M states with the greedy task policy in a model copy, and the plan value is the mean gross
return minus the plan's assistance costs (eq:extended_voa up to the common V(beta), which does not change the argmax).
Ties are broken by the plan name (D18: one action-id tie-break everywhere).
"""

from __future__ import annotations

import re

import numpy as np

from voa_core.belief.base import BeliefDepletedError
from voa_core.sensing.deviation import Calib, Check, DevBelief, parse_sigma_label

PLAN_STEPS = {
    "none": (),
    "aware": ("info",),
    "check_info": ("check", "info"),
    "check_decide": ("check", "decide", "info"),
    "calib_info": ("calib", "info"),
    # spec 04 section 6: "test" = the binary check; on fail, check_test calibrates and check_test_skip stops (no info)
    "check_test": ("test", "info"),
    "check_test_skip": ("test", "info"),
    "check_est": ("check", "info"),
    # prompt 13 (D64): one measurement z; ||z - p_ref|| > theta_check -> the check_test fail branch (calib, info),
    # else the check_est branch (z to the D belief, info)
    "check_gated": ("gated", "info"),
    # prompt 15 (D66): plan (K) of the Proposition. The check_test steps (test; on a fail calib), then the trusting query:
    # the task belief is the object-only belief (D = I, no D particles) on a pass and after a recalibration alike
    "check_test_trust": ("test", "info"),
    # prompt 15 Phase C (D67): the object-only belief, query likelihood with the inflated covariance Sigma_eff
    "inflated": ("info",),
    # prompt 28 (D71, additions only): what to do after a failed check. Same test / check as the reference plan on a
    # pass; on a fail no Calib step.
    "check_test_nocal": ("test", "info"),        # joint belief; fail: no calib, query conditioned with the joint belief
    "check_test_trust_aware": ("test", "info"),  # pass: check_test_trust; fail: joint belief (start-of-task prior), query
    "check_test_trust_skip": ("test", "info"),   # pass: check_test_trust; fail: no query, object-only belief
    "check_gated_skip": ("gated", "info"),       # pass: check_gated; fail: no calib, no query (joint belief)
    # spec 09 2b: checks at reference points 0 and 1 (alpha_k2q), and the same-point control (alpha_kkq)
    "check_info_n2": ("check", "check:1", "info"),
    "check_info_same2": ("check", "check:0", "info"),
}

# spec 09 2b: plans that log every check measurement (`check_obs_all`); generic check_info_n<k> are added by plan_steps
REF_POINT_PLANS = ("check_info_n2", "check_info_same2")
_GENERIC_N = re.compile(r"^check_info_n(?P<k>[0-9]+)$")


def plan_steps(plan: str) -> tuple[str, ...]:
    """The pre-task steps of `plan`. Generic check_info_n<k> (k >= 2): checks at reference points 0 .. k-1, then the
    query (spec 09 2b; accepted and unit-tested, run only for k = 2)."""
    if plan in PLAN_STEPS:
        return PLAN_STEPS[plan]
    m = _GENERIC_N.match(plan)
    if m and int(m["k"]) >= 2:
        return ("check",) + tuple(f"check:{i}" for i in range(1, int(m["k"]))) + ("info",)
    raise KeyError(plan)


def is_ref_point_plan(plan: str) -> bool:
    return plan in REF_POINT_PLANS or bool(_GENERIC_N.match(plan))

# prompt 28: the new plans, executed by `_execute_recal_variants` (the existing branches of execute_pre_task are untouched)
RECAL_VARIANT_PLANS = ("check_test_nocal", "check_test_trust_aware", "check_test_trust_skip", "check_gated_skip")
# prompt 28: the task belief starts object-only (trusting) and is the joint belief only after a fail (trust_aware)
TRUST_PASS_PLANS = ("check_test_trust_aware", "check_test_trust_skip")
# prompt 28: plans whose log carries the D-belief error after the plan and after every task step ("dbelief_trace")
DBELIEF_TRACE_PLANS = ("check_test_nocal", "check_test_trust_aware", "check_gated_skip")

# prompt 15 (D66): plans whose task belief is the object-only (spec 01 / spec 02 trusting) belief, not the joint (X, D)
TRUST_BELIEF_PLANS = ("check_test_trust", "inflated")


def dev_prior(exp, label: str, lab=None):
    """The Actor's D prior at level `label` (E1; well specified: equal to the sampling distribution). Spec 04 hand-eye
    labels (He<s>) give a HandEyeDevBelief."""
    from voa_core.sensing.handeye import is_he_label, make_dev_prior
    if is_he_label(label):
        if lab is None:
            from voa_core.config import load_lab
            lab = load_lab()
        return make_dev_prior(exp, lab, label)
    st, sy = parse_sigma_label(label)
    aw = exp.aware
    return DevBelief(st, float(np.deg2rad(sy)), tuple(aw.check.p_ref), aw.check.pos_std, (), aw.belief.yaw_pool)


def workspace_centre(lab) -> tuple[float, float]:
    ws = lab.workspace
    return (0.5 * (ws.x[0] + ws.x[1]), 0.5 * (ws.y[0] + ws.y[1]))


def make_aware_belief(lab, exp, drop_points, sigma, rng, label: str, n_particles: int | None = None,
                      dev_belief=None):
    """The joint (X, D) belief at level `label`; `dev_belief` overrides the level prior (spec 04 sequences, D43)."""
    from voa_core.belief.deviation import DeviationParticleBelief, HandEyeParticleBelief
    from voa_core.belief.model import belief_model
    from voa_core.sensing.handeye import calib_std, is_he_label
    b = exp.belief
    if is_he_label(label):
        return HandEyeParticleBelief(
            belief_model(lab, exp), drop_points, sigma, n_particles or b.n_particles, b.ess_threshold_frac,
            b.reinvig_batch, b.reinvig_max_draws, b.rejuv_sweeps, b.rejuv_tries, rng,
            dev_belief if dev_belief is not None else dev_prior(exp, label, lab), exp.aware.belief,
            workspace_centre(lab), exp.handeye.belief, calib_std(exp))
    return DeviationParticleBelief(
        belief_model(lab, exp), drop_points, sigma, n_particles or b.n_particles, b.ess_threshold_frac,
        b.reinvig_batch, b.reinvig_max_draws, b.rejuv_sweeps, b.rejuv_tries, rng, dev_prior(exp, label),
        exp.aware.belief, workspace_centre(lab))


def decide_threshold(lab, exp) -> float:
    """check_decide: calib iff the D displacement std at the workspace centre exceeds the grasp tolerance (D33)."""
    from voa_core.config import object_geometry
    return float(min(object_geometry(lab, exp).grasp_tol_half))


def execute_pre_task(env, belief, plan: str, lab, exp, label: str | None = None) -> dict:
    """Run the pre-task sequence of `plan` on env and belief. Returns {"costs": {...}, "steps": [...], "query": obs,
    "query_info": info, "deviation_before_calib": ...}. `belief` must be a DeviationParticleBelief unless plan == none
    or plan in TRUST_BELIEF_PLANS. `label` (the deviation level) is needed by plan inflated only (D67)."""
    from voa_core.sensing.camera import Query
    if getattr(exp, "batch", None) is not None:  # spec 09 (2g): removed plans are unreachable from a batch config
        from voa_core.config import ConfigError
        from voa_core.experiments.v2_registry import V2_AGENT_PLANS
        if plan not in V2_AGENT_PLANS and not _GENERIC_N.match(plan):
            raise ConfigError(f"plan {plan!r} is removed in spec 09 (allowed: {V2_AGENT_PLANS})")
    if plan in RECAL_VARIANT_PLANS:
        return _execute_recal_variants(env, belief, plan, lab, exp, label)
    out = {"costs": {}, "steps": [], "query": None, "query_info": None}

    def charge(res):
        for k, v in res.reward_breakdown.items():
            out["costs"][k] = out["costs"].get(k, 0.0) + v

    # spec 09 2d: the v2 plans (config 09) reach the world only through the WorldBackend methods; legacy plans keep
    # their env.step(Query()/Check()) call sites (byte identity). Both routes call the same GeometricEnv code.
    from voa_core.experiments.env import ref_point_xy
    v2 = getattr(exp, "batch", None) is not None
    for step in plan_steps(plan):
        if out.get("test_passed") is False and plan == "check_test_skip":
            break  # spec 04 F2: after a fail, check_test_skip drops the assistance (no info)
        if step == "test":
            from voa_core.sensing.handeye import CheckTest
            res = env.step(CheckTest())
            charge(res)
            if plan not in TRUST_BELIEF_PLANS:
                belief.test_update(res.obs.passed)
            out["test_passed"] = bool(res.obs.passed)
            out["check_obs"] = res.info.get("check_z")
            if "check_outlier" in res.info:  # prompt 12 (D62)
                out["check_outlier"] = res.info["check_outlier"]
            out["steps"].append(step)
            if not res.obs.passed and plan in ("check_test", "check_test_trust"):  # F2: calib, then info
                res = env.step(Calib())
                charge(res)
                if plan not in TRUST_BELIEF_PLANS:
                    belief.calib_update()
                out["steps"].append("calib")
            continue
        if step == "gated":  # prompt 13 (D64)
            res = env.step(Check())
            charge(res)
            z = np.array(res.obs.point, float)
            passed = bool(np.linalg.norm(z - np.array(exp.aware.check.p_ref, float)) <= exp.handeye.check_test.theta)
            out["test_passed"] = passed
            out["check_obs"] = [float(z[0]), float(z[1])]
            if "check_outlier" in res.info:
                out["check_outlier"] = res.info["check_outlier"]
            if passed:  # as check_est: the residual enters the D belief
                belief.check_update(res.obs)
                out["steps"].append("check")
            else:  # as check_test on a fail: the fail outcome, then calib (same belief calls, same draws)
                belief.test_update(False)
                out["steps"].append("test")
                res = env.step(Calib())
                charge(res)
                belief.calib_update()
                out["steps"].append("calib")
            continue
        if step == "decide":
            s = belief.summary()["centre_std"]
            out["decide_centre_std"] = s
            if s <= decide_threshold(lab, exp):
                continue
            step = "calib"
        if step == "check":
            res = env.reference_measurement(lab.roles.helper, 0) if v2 else env.step(Check())
            charge(res)
            belief.check_update(res.obs)
            out["check_obs"] = list(res.obs.point)
            if "check_outlier" in res.info:  # prompt 12 (D62)
                out["check_outlier"] = res.info["check_outlier"]
            if is_ref_point_plan(plan):  # spec 09 2b: every check measurement, first included (new plans only)
                out.setdefault("check_obs_all", []).append(list(res.obs.point))
        elif step.startswith("check:"):  # spec 09 2b: a check at reference point k (index k of aware.check.ref_points)
            k = int(step.split(":")[1])
            res = env.reference_measurement(lab.roles.helper, k) if v2 else env.step(Check(index=k))
            charge(res)
            belief.check_update(res.obs, point=ref_point_xy(lab, exp, k), ref=k)
            out.setdefault("check_obs_all", []).append(list(res.obs.point))
            if "check_outlier" in res.info:
                out.setdefault("check_outlier_all", []).append(res.info["check_outlier"])
        elif step == "calib":
            res = env.step(Calib())
            charge(res)
            c = exp.aware.calib
            belief.calib_update(c.sigma_t, float(np.deg2rad(c.sigma_yaw_deg)))
        elif step == "info":
            a = exp.assist
            res = env.helper_detections(lab.roles.helper) if v2 else env.step(Query())
            charge(res)
            cam = env.camera_model(lab.roles.helper) if v2 else env.camera
            if plan == "inflated":  # D67: the single-Gaussian marginal of the start-of-task D prior
                from voa_core.sensing.inflated import InflatedModel, condition_inflated
                model = InflatedModel.build(exp, lab, label, env.camera.pos_std)
                condition_inflated(belief, res.obs, env.camera, model, a.association, a.query_max_draws,
                                   exp.aware.belief.info_pool_factor)
            else:
                assumed = np.eye(4) if plan in TRUST_BELIEF_PLANS else None  # D66: the trusting update (D = I)
                belief.condition_on_query(res.obs, cam, assumed, a.association, a.query_max_draws)
            out["query"], out["query_info"] = res.obs, res.info
        out["steps"].append(step)
    return out


def _execute_recal_variants(env, belief, plan: str, lab, exp, label: str | None) -> dict:
    """Prompt 28 (D71): the four what-to-do-after-a-failed-check variants. The pass branch makes the same env calls and the
    same belief calls as its reference plan (check_test, check_test_trust, check_gated), so a pass episode equals the
    reference episode. On a fail none of them makes a Calib step. `out["belief"]` is set when the task belief is replaced
    (check_test_trust_aware on a fail)."""
    from voa_core.sensing.camera import Query
    out = {"costs": {}, "steps": [], "query": None, "query_info": None}
    a = exp.assist

    def charge(res):
        for k, v in res.reward_breakdown.items():
            out["costs"][k] = out["costs"].get(k, 0.0) + v

    def query(b, assumed):
        res = env.step(Query())
        charge(res)
        b.condition_on_query(res.obs, env.camera, assumed, a.association, a.query_max_draws)
        out["query"], out["query_info"] = res.obs, res.info
        out["steps"].append("info")
        return b

    if plan == "check_gated_skip":
        res = env.step(Check())
        charge(res)
        z = np.array(res.obs.point, float)
        passed = bool(np.linalg.norm(z - np.array(exp.aware.check.p_ref, float)) <= exp.handeye.check_test.theta)
        out["test_passed"] = passed
        out["check_obs"] = [float(z[0]), float(z[1])]
        if "check_outlier" in res.info:
            out["check_outlier"] = res.info["check_outlier"]
        if passed:  # as check_gated: the residual enters the D belief, then the query
            belief.check_update(res.obs)
            out["steps"].append("check")
            query(belief, None)
        else:  # the fail outcome enters the D belief (as check_gated); no calib, no query
            belief.test_update(False)
            out["steps"].append("test")
        return out

    from voa_core.sensing.handeye import CheckTest
    res = env.step(CheckTest())
    charge(res)
    passed = bool(res.obs.passed)
    out["test_passed"] = passed
    out["check_obs"] = res.info.get("check_z")
    if "check_outlier" in res.info:
        out["check_outlier"] = res.info["check_outlier"]
    out["steps"].append("test")
    if plan == "check_test_nocal":  # joint belief; the test outcome (pass or fail) enters it, then the query
        belief.test_update(passed)
        query(belief, None)
    elif passed:  # the trusting pass branch of check_test_trust: no belief update, the query under D = I
        query(belief, np.eye(4))
    elif plan == "check_test_trust_skip":  # fail: no query, the object-only belief
        pass
    else:  # check_test_trust_aware, fail: the joint belief at the start-of-task prior, the fail outcome, then the query
        from voa_core.experiments.seeding import stream_rng
        joint = make_aware_belief(lab, exp, belief.drop_points, belief.sigma, stream_rng(env._episode.seed, "belief"),
                                  label)
        joint.test_update(False)
        out["belief"] = query(joint, None)
    return out


def plan_cost(plan: str, exp, calibrated: float = 0.0) -> float:
    """Assistance cost of a plan (positive magnitude); `calibrated` = probability that check_decide calibrated."""
    a, w = exp.assist, exp.aware
    c = {"none": 0.0, "aware": a.c_query, "inflated": a.c_query, "check_info": w.c_check + a.c_query,
         "check_est": w.c_check + a.c_query,
         "calib_info": w.c_calib + a.c_query}.get(plan)
    if plan in ("check_test", "check_gated", "check_test_trust"):  # `calibrated` = probability of a fail
        c = w.c_check + a.c_query + calibrated * w.c_calib
    if plan in ("check_test_nocal", "check_test_trust_aware"):  # prompt 28: no calib, the query always
        c = w.c_check + a.c_query
    if plan in ("check_test_skip", "check_test_trust_skip", "check_gated_skip"):  # `calibrated` = P(fail) (then no info)
        c = w.c_check + (1.0 - calibrated) * a.c_query
    if plan == "check_decide":
        c = w.c_check + calibrated * w.c_calib + a.c_query
    return float(c)


class AdaptiveChooser:
    """Chooses a plan at t = 0 by the estimated extended VOA (module docstring). Greedy task policy in the simulations."""

    def __init__(self, lab, exp):
        from voa_core.experiments.env import GeometricEnv
        from voa_core.policies.greedy import GreedyPolicy
        import dataclasses
        self.lab, self.exp = lab, exp
        self.cfg = exp.aware.adaptive
        q = self.cfg.rollout_outlier_prob
        if q is not None:  # prompt 17 (D70): the simulations' world has its own outlier probability
            exp_env = dataclasses.replace(exp, aware=dataclasses.replace(
                exp.aware, check=dataclasses.replace(exp.aware.check, outlier_prob=float(q))))
        else:
            exp_env = exp
        self.env = GeometricEnv(lab, exp_env)
        self.policy = GreedyPolicy(exp.greedy, lab.workspace)
        # D34: the simulations' beliefs are smaller (sim_particles) with proportionally smaller reinvigoration batches
        self.exp_sim = dataclasses.replace(exp, belief=dataclasses.replace(
            exp.belief, n_particles=self.cfg.sim_particles, reinvig_batch=self.cfg.sim_reinvig_batch,
            reinvig_max_draws=self.cfg.sim_reinvig_max_draws))

    def _simulate(self, plan, ep, deviation, label, dev_belief=None):
        from voa_core.belief import make_belief
        from voa_core.experiments.seeding import stream_rng
        lab, exp = self.lab, self.exp_sim
        obs0 = self.env.reset(ep, deviation)
        rng = stream_rng(ep.seed, "belief")
        if plan == "none":
            belief = make_belief("particle", lab, exp, obs0.drop_points, obs0.sigma, rng)
        else:
            belief = make_aware_belief(lab, exp, obs0.drop_points, obs0.sigma, rng, label, dev_belief=dev_belief)
        pre = execute_pre_task(self.env, belief, plan, lab, exp)
        self.policy.reset(obs0, stream_rng(ep.seed, "policy"))
        steps_left, gross = obs0.steps_left, 0.0
        while True:
            a = self.policy.act(belief, steps_left)
            res = self.env.step(a)
            gross += res.reward
            if res.done:
                break
            belief.update(a, res.obs)
            steps_left = res.info["steps_left"]
        return gross, -sum(pre["costs"].values()), "calib" in pre["steps"] or pre.get("test_passed") is False

    def choose(self, obs0, label: str, rng: np.random.Generator, dev_belief=None, plans=None) -> dict:
        """Estimated values of every plan from M shared prior samples; returns the log entry with the choice.
        Spec 04: `dev_belief` replaces the level prior (sequences, D43) and `plans` the configured choice set.
        `p_calib` of a check_test plan is its fail rate (check_test calibrates exactly on a fail)."""
        from voa_core.belief.model import belief_model, sample_prior
        from voa_core.sensing.deviation import planar_matrix
        from voa_core.world import Episode
        from voa_core.sensing.handeye import he_matrix, is_he_label
        model = belief_model(self.lab, self.exp)
        db = dev_belief if dev_belief is not None else dev_prior(self.exp, label, self.lab)
        to_matrix = (lambda d: he_matrix(db.geom, d)) if is_he_label(label) else planar_matrix
        plans = list(plans if plans is not None else self.cfg.active_plans)  # D65
        gross = {p: [] for p in plans}
        cost = {p: [] for p in plans}
        calib = {p: [] for p in plans}
        errors = 0
        for _ in range(self.cfg.n_sims):
            x = np.zeros((0,))
            while len(x) == 0:
                x, _ = sample_prior(model, obs0.drop_points, obs0.sigma, 1, rng)
            d = db.sample(1, rng)[0]
            ep = Episode(drop_points=obs0.drop_points, true_positions=x[0], sigma=obs0.sigma,
                         seed=int(rng.integers(0, 2 ** 31 - 1)))
            sims = {}
            try:
                for p in plans:
                    sims[p] = self._simulate(p, ep, to_matrix(d), label, dev_belief)
            except BeliefDepletedError:
                errors += 1
                continue
            for p in plans:
                g, c, cal = sims[p]
                gross[p].append(g)
                cost[p].append(c)
                calib[p].append(float(cal))
        est = {}
        for p in plans:
            g = np.array(gross[p])
            est[p] = {"gross": float(g.mean()), "gross_se": float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else 0.0,
                      "cost": float(np.mean(cost[p])), "p_calib": float(np.mean(calib[p])),
                      "net": float(g.mean() - np.mean(cost[p]))}
        chosen = sorted(plans, key=lambda p: (-est[p]["net"], p))[0]
        return {"chosen": chosen, "estimates": est, "n_sims": len(gross[plans[0]]), "sim_errors": errors}

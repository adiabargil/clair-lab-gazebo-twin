"""Load and validate config/lab.yaml and config/experiments/*.yaml into frozen dataclasses.

Loading is strict: a missing key, an unknown key or a wrong type raises ConfigError.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


class ConfigError(ValueError):
    """Raised when a config file is missing keys, has unknown keys or has invalid values."""


# ---------------------------------------------------------------- lab.yaml


@dataclass(frozen=True)
class Workspace:
    x: tuple[float, float]
    y: tuple[float, float]

    def contains(self, xy: tuple[float, float]) -> bool:
        return self.x[0] <= xy[0] <= self.x[1] and self.y[0] <= xy[1] <= self.y[1]


@dataclass(frozen=True)
class Table:
    center: tuple[float, float, float]
    size: tuple[float, float]


@dataclass(frozen=True)
class RobotBase:
    xyz: tuple[float, float, float]
    yaw: float


@dataclass(frozen=True)
class Robots:
    ur5e_1: RobotBase
    ur5e_2: RobotBase


@dataclass(frozen=True)
class Roles:
    actor: str
    helper: str


@dataclass(frozen=True)
class ObjectType:
    """Geometry of one object type (spec 13b). Half extents are (x, y) in metres."""

    footprint_half_extents: tuple[float, float]  # probe contact region
    grasp_tol_half: tuple[float, float]  # grasp success region


@dataclass(frozen=True)
class LabConfig:
    workspace: Workspace
    goal_xy: tuple[float, float]
    table2: Table
    table2_top_z: float
    robots: Robots
    roles: Roles
    object_types: dict[str, ObjectType]
    min_object_spacing: float


# ---------------------------------------------------------------- experiment yaml


@dataclass(frozen=True)
class TaskConfig:
    object_type: str
    n_objects: int
    n_objects_validation: int
    horizon: int
    actor_start_xy: tuple[float, float] | None  # None = lab goal_xy (spec 13c.3)


@dataclass(frozen=True)
class PriorConfig:
    sigma_levels: tuple[float, ...]
    max_rejection_retries: int


@dataclass(frozen=True)
class ObservationConfig:
    p_false_pos: float
    p_false_neg: float
    probe_pos_std: float


@dataclass(frozen=True)
class RewardConfig:
    r_deliver: float
    c_fail_grasp: float
    c_timeout: float
    c_probe: float
    c_manip: float
    gamma: float


@dataclass(frozen=True)
class BeliefConfig:
    n_particles: int
    ess_threshold_frac: float
    reinvigoration: str
    reinvig_batch: int
    reinvig_max_draws: int
    rejuv_sweeps: int
    rejuv_tries: int


@dataclass(frozen=True)
class FactoredBeliefConfig:
    no_update_margin: float  # reference value (spec 13d, D4: 0)
    variants: dict[str, float]  # named margins, e.g. {"old_lab": 0.005}, reported once (spec 13d)


@dataclass(frozen=True)
class GreedyConfig:
    n_samples_per_object: int
    box_half_width: float
    threshold: float
    min_sense_separation: float
    grasp_on_last_step: bool


@dataclass(frozen=True)
class ActionSamplingConfig:
    n_objects_for_actions: int
    points_per_object: int
    sense_actions_per_object: int
    min_dist_from_previous: float
    pick_candidates: str  # "focused" (13a.5: picks only for the focused slots) or "all" (D15: every alive slot)


@dataclass(frozen=True)
class PomcpConfig:
    num_sims: int
    max_depth: int
    rollout_policy: str
    belief_particles: int
    exploration_const: float | str | None  # number; "reward_range" = r_deliver + c_fail_grasp (spec 13d, D10); None = pomdp_py default
    action_sampling: ActionSamplingConfig


@dataclass(frozen=True)
class MetricsConfig:
    truth_box_half: float
    ci_level: float
    bootstrap_resamples: int
    bootstrap_seed: int
    accept_min_delivery: float  # spec 12.1: delivery at N = 1, sigma = 0.02 must be >= this


@dataclass(frozen=True)
class StageGrid:
    n_objects: tuple[int, ...]
    sigma: tuple[float, ...]
    planners: tuple[str, ...]
    episodes_per_condition: int


@dataclass(frozen=True)
class GridConfig:
    common_random_numbers: bool
    stage_a: StageGrid
    stage_b: StageGrid


@dataclass(frozen=True)
class CameraConfig:
    """Helper camera (spec 02, section 6.2). All values [verify]."""

    fov: tuple[float, float, float, float] | None  # xmin, xmax, ymin, ymax (world); None = the workspace
    pos_std: float  # m
    p_miss: float
    fp_rate: float  # expected false positives per image


@dataclass(frozen=True)
class DeviationConfig:
    """The deviation sweep (spec 02 T5): two 1-D sweeps sharing D = 0."""

    translation: tuple[float, ...]  # |t| in m, at yaw 0
    yaw_deg: tuple[float, ...]  # |yaw| in degrees, at t = 0


@dataclass(frozen=True)
class AssistGrid:
    n_objects: tuple[int, ...]
    sigma: tuple[float, ...]
    planners: tuple[str, ...]
    deviations: tuple[str, ...]  # level labels (see deviation_levels); ["all"] = every level of the sweep
    episodes_per_condition: int
    horizon: int


@dataclass(frozen=True)
class AssistConfig:
    """The Helper query of spec 02 (forced at t = 0, T2)."""

    c_query: float  # C_info [verify]
    association: str  # "marginal" (T3) or "map"
    query_max_draws: int  # cap on joint draws of the exact post-query sampler per call (implementation choice)
    failed_grasp_window: int  # k of "failed grasps in the first k steps after the query" (spec 02, section 11)
    camera: CameraConfig
    deviation: DeviationConfig | None = None  # spec 02 sweep; legacy only (absent in config 09)
    grids: dict[str, AssistGrid] | None = None  # legacy CLI grids (absent in config 09)


@dataclass(frozen=True)
class CheckConfig:
    """Spec 03 E3: the Helper observes one known reference point (a fiducial on the table)."""

    pos_std: float  # s_c, m [verify]
    p_ref: tuple[float, float]  # world frame [verify]
    # prompt 12 (D62): with probability outlier_prob the measurement is D . p_ref + N(0, outlier_std^2 I_2) instead of
    # D . p_ref + N(0, s_c^2 I_2) (a bad detection). Absent / None = 0: prompt 11, no extra draws (byte-identical).
    outlier_prob: float | None = None
    outlier_std: float | None = None  # m; None = 0.05 when outlier_prob > 0
    # spec 09 (2b): reference points of the k-point check, world frame [m]; ref_points[0] == p_ref. None = p_ref only.
    ref_points: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class CalibConfig:
    """Spec 03 E4: the residual deviation after a recalibration, N(0, Sigma_calib)."""

    sigma_t: float  # m [verify]
    sigma_yaw_deg: float  # deg [verify]


@dataclass(frozen=True)
class AwareBeliefConfig:
    """Spec 03 section 6: implementation choices of DeviationParticleBelief (speed and mixing; not physical)."""

    info_pool_factor: float  # D draws in the importance pool per particle of the info update
    spacing_retries: int  # re-draws of X | Z, D for rows that violate the spacing
    yaw_pool: int  # 1-D importance pool of the D-only sampler (dpsi)
    shift_steps: tuple[float, ...]  # m, std of the common-shift MH proposals
    rotate_steps_deg: tuple[float, ...]  # deg, std of the common-rotation MH proposals
    ridge_tries: int  # MH steps per proposal scale per sweep


@dataclass(frozen=True)
class AdaptiveConfig:
    """Spec 03 section 7: the plan chooser (Goshen's Monte Carlo VOA estimator on the extended action set)."""

    plans: tuple[str, ...]
    n_sims: int  # M simulations per plan (shared states across plans)
    sim_particles: int  # particles of the beliefs inside the simulations (D34)
    sim_reinvig_batch: int  # their reinvigoration batch (D34)
    sim_reinvig_max_draws: int  # their reinvigoration cap (D34)
    # prompt 14 (D65): named candidate sets; `candidate_set` (a key of `candidate_sets`) replaces `plans` when given.
    # Both absent = the prompt 10 to 13 behaviour (the chooser uses `plans`).
    candidate_sets: dict[str, tuple[str, ...]] | None = None
    candidate_set: str | None = None
    # prompt 17 (D70): outlier probability of the check measurement inside the chooser's simulations. None = as the world
    # (aware.check.outlier_prob, the prompt 16 behaviour); 0.0 = a chooser that assumes no bad detections (misspecified).
    rollout_outlier_prob: float | None = None

    @property
    def active_plans(self) -> tuple[str, ...]:
        return self.candidate_sets[self.candidate_set] if self.candidate_set else self.plans


@dataclass(frozen=True)
class AwareGrid:
    n_objects: tuple[int, ...]
    sigma: tuple[float, ...]
    planners: tuple[str, ...]
    levels: tuple[str, ...]  # sigma_D labels (St..y..), ["all"] = every level
    episodes_per_condition: int
    horizon: int


@dataclass(frozen=True)
class AwareConfig:
    """Spec 03: deviation-aware assistance."""

    c_check: float  # C_check [verify]
    translation_sigma: tuple[float, ...]  # sigma_t levels, m (E2), at sigma_psi = 0
    yaw_sigma_deg: tuple[float, ...]  # sigma_psi levels, deg (E2), at sigma_t = 0
    combined: tuple[tuple[float, float], ...]  # (sigma_t m, sigma_psi deg) pairs (E2)
    check: CheckConfig
    belief: AwareBeliefConfig
    # spec 09 (2g): legacy-only fields, optional (absent in config 09; removed features)
    c_calib: float | None = None  # C_calib [verify]
    calib: CalibConfig | None = None
    adaptive: AdaptiveConfig | None = None
    grids: dict[str, AwareGrid] | None = None


@dataclass(frozen=True)
class HandEyeUnitSigma:
    """Spec 04 F5: per-component prior std at scale s = 1."""

    base_t: float  # m, each of dx, dy
    base_yaw_deg: float  # deg
    cam_deg: float  # deg, each of the three camera rotations


@dataclass(frozen=True)
class CheckTestConfig:
    """Spec 04 F1: the binary check passes iff ||z - p_ref|| <= theta."""

    theta: float  # m [verify]


@dataclass(frozen=True)
class HandEyeBeliefConfig:
    """Spec 04 section 5: implementation choices of the hand-eye D belief (not physical)."""

    dev_pool: int  # importance pool of the D-only sampler
    cam_steps_deg: tuple[float, ...]  # deg, std of the camera random-walk MH proposals


@dataclass(frozen=True)
class SequenceConfig:
    """Spec 04 F6: multi-task sequences."""

    n_tasks: tuple[int, ...]  # K [verify]
    p_dist: tuple[float, ...]  # disturbance probability before each task after the first [verify]
    n_objects: int
    sigma: float
    horizon: int
    n_sequences: int
    task_seed_stride: int  # task seed = stride * sequence seed + k
    policies: tuple[str, ...]
    adaptive_plans: tuple[str, ...]  # the choice set of adaptive_seq / adaptive_myopic
    adaptive_n_sims: int  # M inside the sequences (D45)
    value_table: str | None = None  # path (repo-relative) of the Phase 3 value table for adaptive_seq (D44)


@dataclass(frozen=True)
class HandEyeConfig:
    """Spec 04: the hand-eye deviation, the binary check and sequences. Absent: the spec 03 planar model."""

    camera_centre: tuple[float, float, float]  # m, world frame [verify] (D39)
    unit_sigma: HandEyeUnitSigma
    scales: tuple[float, ...]  # s levels (F5)
    calib_cam_deg: float  # camera part of the calib residual std (D40)
    check_test: CheckTestConfig
    belief: HandEyeBeliefConfig
    sequence: SequenceConfig
    grids: dict[str, AwareGrid]
    base_only: bool | None = None  # spec 05: true = the camera part is zero (std 0); absent / null = spec 04


@dataclass(frozen=True)
class JumpSequenceConfig:
    """Spec 05 section 4: sequences with jumps at an unknown rate lambda (Beta prior)."""

    lambdas: tuple[float, ...]  # true jump rates [verify]
    n_tasks: tuple[int, ...]  # K
    prior_strength: float  # a + b of the Beta prior
    prior_mean_factors: tuple[float, ...]  # prior mean = factor x true lambda (1 = matched)
    n_sequences: int
    n_sequences_adaptive_long: int  # D45: the adaptive policies at the largest K
    policies: tuple[str, ...]
    robust_policies: tuple[str, ...]  # run with the misspecified priors
    q_draws: int  # Monte Carlo draws for q_j = P(pass | j jumps) (D50)
    value_table: str | None = None  # repo-relative CSV, V(plan, s, p) from Phase 3 (D52)
    thresholds: str | None = None  # repo-relative CSV, the Phase 3 p thresholds per level (threshold_seq)
    # prompt 11 F2 (D58): true = the start-of-task D belief and p_k use the filter's own posterior over j (check outcomes
    # since the last calib included); None / false = prompt 10 (lambda posterior only, spec 05 section 4)
    carry_checks: bool | None = None
    value_table_j: str | None = None  # prompt 11 F1 (D57): repo-relative CSV, V(plan, s, j) for table_seq / adaptive_seq_j


@dataclass(frozen=True)
class JumpConfig:
    """Spec 05: base-only deviation with jumps. Labels He<s>p<p> (single task) and the sequence block."""

    p: tuple[float, ...]  # single-task jump probabilities
    scales: tuple[float, ...]  # the base-only levels s (D48)
    single_scales: tuple[float, ...]  # the Phase 3 main levels
    sequence: JumpSequenceConfig
    j_counts: tuple[int, ...] | None = None  # prompt 11 F1 (D57): j of the value table V(plan, s, j)
    table_scales: tuple[float, ...] | None = None  # prompt 11 F1: the levels of that table


@dataclass(frozen=True)
class BatchGrid:
    """Spec 09 (2g): one run unit = one subdirectory of the batch."""

    batch: str  # "A" | "B"
    policy: str  # "greedy" | "pomcp"
    horizon: int  # H of this unit (task.horizon of its resolved config)
    n_seeds: int  # seeds base_seed .. base_seed + n_seeds - 1
    n_objects: tuple[int, ...]  # M
    sigma: tuple[float, ...]  # object prior std, m
    agents: tuple[str, ...]  # none, trusting, aware, oracle, check_info, check_info_n2, check_info_same2
    levels: tuple[str, ...]  # St..y.. labels, ["all"] = every level
    enabled_by: str | None = None  # name of a boolean BatchConfig flag that must be true for the unit to run


@dataclass(frozen=True)
class BatchConfig:
    """Spec 09 (2a, 2c, 2d, 2e): the VOA batch."""

    cost_free: bool  # every assistance cost is 0 (asserted in config, per episode and in the analysis)
    world_backend: str  # "geometric" | "gazebo_ros2" (documented stub)
    log_d_uncertainty: bool  # log plan.d_unc_prior / d_unc_pre / d_unc_trace (spec 09 2c)
    same_point_control: bool  # enables the check_info_same2 control (O1)
    grids: dict[str, BatchGrid]


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    base_seed: int
    task: TaskConfig
    prior: PriorConfig
    observation: ObservationConfig
    reward: RewardConfig
    belief: BeliefConfig
    factored_belief: FactoredBeliefConfig
    greedy: GreedyConfig
    pomcp: PomcpConfig
    metrics: MetricsConfig
    grid: GridConfig
    assist: AssistConfig | None = None  # spec 02; absent in base.yaml
    aware: AwareConfig | None = None  # spec 03; absent in 01 and 02
    handeye: HandEyeConfig | None = None  # spec 04; absent in 01 to 03
    jump: JumpConfig | None = None  # spec 05; absent in 01 to 04
    batch: BatchConfig | None = None  # spec 09 (VOA batch); absent in 01 to 08


# ---------------------------------------------------------------- strict builder


def _convert(value, tp, path: str):
    """Convert a parsed yaml value to type `tp`, or raise ConfigError."""
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        errors = []
        for a in inner:  # first member type that accepts the value wins (declaration order)
            try:
                return _convert(value, a, path)
            except ConfigError as e:
                errors.append(str(e))
        raise ConfigError(f"{path}: {value!r} matches none of {inner}: {errors}")
    if origin is tuple:
        args = typing.get_args(tp)
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            if len(value) == 0:
                raise ConfigError(f"{path}: list must be non-empty")
            return tuple(_convert(v, args[0], f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{path}: expected {len(args)} values, got {len(value)}")
        return tuple(_convert(v, a, f"{path}[{i}]") for i, (v, a) in enumerate(zip(value, args)))
    if origin is dict:
        key_tp, val_tp = typing.get_args(tp)
        if not isinstance(value, dict) or len(value) == 0:
            raise ConfigError(f"{path}: expected a non-empty mapping, got {value!r}")
        return {_convert(k, key_tp, f"{path}.<key>"): _convert(v, val_tp, f"{path}.{k}") for k, v in value.items()}
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected bool, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected int, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected str, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported type {tp!r}")


def _build(cls, data, path: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    optional = {f.name for f in dataclasses.fields(cls) if f.default is None}
    missing = [n for n in names if n not in data and n not in optional]
    unknown = [k for k in data if k not in names]
    if missing or unknown:
        raise ConfigError(f"{path or '<root>'}: missing keys {missing}, unknown keys {unknown}")
    prefix = f"{path}." if path else ""
    return cls(**{n: _convert(data[n], hints[n], prefix + n) for n in names if n in data})


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml(path: Path) -> dict:
    """Read a yaml mapping. A top-level `base: <file>` (relative to this file) is loaded first and deep-merged under
    this file, so an experiment can extend another without copying it (e.g. 02_trusting extends 01_no_assist)."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    if "base" in data:
        base = _read_yaml(path.parent / data.pop("base"))
        data = _deep_merge(base, data)
    return data


# ---------------------------------------------------------------- validation

EXPLORATION_CONST_NAMES = ("reward_range",)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _validate_lab(lab: LabConfig) -> None:
    ws = lab.workspace
    _check(ws.x[0] < ws.x[1] and ws.y[0] < ws.y[1], "workspace: limits must satisfy min < max")
    _check(not ws.contains(lab.goal_xy), "goal_xy must lie outside the workspace")
    for name, ot in lab.object_types.items():
        _check(all(h > 0 for h in ot.footprint_half_extents), f"object_types.{name}.footprint_half_extents must be > 0")
        _check(all(h > 0 for h in ot.grasp_tol_half), f"object_types.{name}.grasp_tol_half must be > 0")
        _check(lab.min_object_spacing >= 2 * max(ot.footprint_half_extents),
               f"min_object_spacing must be >= the footprint width of object type {name!r}")
    _check(all(s > 0 for s in lab.table2.size), "table2.size must be > 0")
    robots = [f.name for f in dataclasses.fields(Robots)]
    _check(lab.roles.actor in robots and lab.roles.helper in robots, f"roles must name robots in {robots}")
    _check(lab.roles.actor != lab.roles.helper, "roles: actor and helper must be different robots")


def _validate_experiment(exp: ExperimentConfig) -> None:
    t, o, r, b, g, p = exp.task, exp.observation, exp.reward, exp.belief, exp.greedy, exp.pomcp
    _check(t.n_objects >= 1 and t.n_objects_validation >= 1, "task: n_objects must be >= 1")
    _check(t.horizon >= 1, "task.horizon must be >= 1")
    _check(all(s > 0 for s in exp.prior.sigma_levels), "prior.sigma_levels must be > 0")
    _check(exp.prior.max_rejection_retries >= 1, "prior.max_rejection_retries must be >= 1")
    _check(0.0 <= o.p_false_pos <= 1.0 and 0.0 <= o.p_false_neg <= 1.0, "observation: probabilities in [0, 1]")
    _check(o.probe_pos_std >= 0, "observation.probe_pos_std must be >= 0")
    _check(r.r_deliver > 0, "reward.r_deliver must be > 0")
    for k in ("c_fail_grasp", "c_timeout", "c_probe", "c_manip"):
        _check(getattr(r, k) >= 0, f"reward.{k} is a cost magnitude and must be >= 0")
    _check(0.0 < r.gamma <= 1.0, "reward.gamma must be in (0, 1]")
    _check(b.n_particles >= 1, "belief.n_particles must be >= 1")
    _check(0.0 < b.ess_threshold_frac <= 1.0, "belief.ess_threshold_frac must be in (0, 1]")
    _check(exp.base_seed >= 0, "base_seed must be >= 0")
    _check(exp.factored_belief.no_update_margin >= 0, "factored_belief.no_update_margin must be >= 0")
    _check(b.reinvig_batch >= 1 and b.reinvig_max_draws >= b.reinvig_batch,
           "belief: reinvig_batch must be >= 1 and reinvig_max_draws >= reinvig_batch")
    _check(b.rejuv_sweeps >= 0 and b.rejuv_tries >= 1, "belief: rejuv_sweeps must be >= 0 and rejuv_tries >= 1")
    _check(b.reinvigoration in ("prior_constrained_by_history",), "belief.reinvigoration: unknown method")
    _check(g.n_samples_per_object >= 1 and g.box_half_width > 0, "greedy: invalid sampling parameters")
    _check(0.0 < g.threshold <= 1.0, "greedy.threshold must be in (0, 1]")
    _check(g.min_sense_separation >= 0, "greedy.min_sense_separation must be >= 0")
    _check(p.num_sims >= 1 and p.max_depth >= 1, "pomcp: num_sims and max_depth must be >= 1")
    _check(p.belief_particles >= 1, "pomcp.belief_particles must be >= 1")
    _check(p.rollout_policy in ("greedy",), "pomcp.rollout_policy: unknown policy")
    _check(p.exploration_const is None or p.exploration_const in EXPLORATION_CONST_NAMES
           or (not isinstance(p.exploration_const, str) and p.exploration_const >= 0),
           f"pomcp.exploration_const must be >= 0, null or one of {EXPLORATION_CONST_NAMES}")
    _check(all(m >= 0 for m in exp.factored_belief.variants.values()), "factored_belief.variants: margins must be >= 0")
    a = p.action_sampling
    _check(a.n_objects_for_actions >= 1 and a.points_per_object >= 1 and a.sense_actions_per_object >= 1,
           "pomcp.action_sampling: counts must be >= 1")
    _check(a.min_dist_from_previous >= 0, "pomcp.action_sampling.min_dist_from_previous must be >= 0")
    _check(a.pick_candidates in ("focused", "all"), "pomcp.action_sampling.pick_candidates must be 'focused' or 'all'")
    mc = exp.metrics
    _check(mc.truth_box_half > 0 and 0.0 < mc.ci_level < 1.0 and mc.bootstrap_resamples >= 1 and mc.bootstrap_seed >= 0,
           "metrics: invalid values")
    for stage_name in ("stage_a", "stage_b"):
        st = getattr(exp.grid, stage_name)
        _check(all(n >= 1 for n in st.n_objects), f"grid.{stage_name}.n_objects must be >= 1")
        _check(all(s > 0 for s in st.sigma), f"grid.{stage_name}.sigma must be > 0")
        _check(all(pl in ("greedy", "pomcp") for pl in st.planners), f"grid.{stage_name}.planners: unknown planner")
        _check(st.episodes_per_condition >= 1, f"grid.{stage_name}.episodes_per_condition must be >= 1")
    a = exp.assist
    if a is not None:
        c = a.camera
        _check(a.c_query >= 0, "assist.c_query is a cost magnitude and must be >= 0")
        _check(a.association in ("marginal", "map"), "assist.association must be 'marginal' or 'map'")
        _check(a.query_max_draws >= 1 and a.failed_grasp_window >= 1, "assist: counts must be >= 1")
        _check(c.pos_std > 0 and 0.0 <= c.p_miss < 1.0 and c.fp_rate >= 0, "assist.camera: invalid values")
        _check(c.fov is None or (c.fov[0] < c.fov[1] and c.fov[2] < c.fov[3]), "assist.camera.fov: min < max")
        if a.deviation is not None:
            _check(all(t >= 0 for t in a.deviation.translation) and all(y > 0 for y in a.deviation.yaw_deg),
                   "assist.deviation: translations >= 0, yaws > 0")
        _check(a.grids is None or a.deviation is not None, "assist.grids: needs assist.deviation")
        known = deviation_levels(a.deviation) if a.deviation is not None else ()
        for gname, g in (a.grids or {}).items():
            _check(all(pl in ASSISTED_PLANNERS + ("greedy", "pomcp") for pl in g.planners),
                   f"assist.grids.{gname}.planners: unknown planner")
            _check(g.deviations == ("all",) or all(d in known for d in g.deviations),
                   f"assist.grids.{gname}.deviations: unknown level (known: {known})")
            _check(g.episodes_per_condition >= 1 and g.horizon >= 1, f"assist.grids.{gname}: counts must be >= 1")


    w = exp.aware
    if w is not None:
        _check(exp.assist is not None, "aware: needs the assist section (camera, c_query) of spec 02")
        _check(w.c_check >= 0 and (w.c_calib is None or w.c_calib >= 0), "aware: costs must be >= 0")
        _check(all(t >= 0 for t in w.translation_sigma) and all(y >= 0 for y in w.yaw_sigma_deg),
               "aware: sigma levels must be >= 0")
        _check(0.0 <= (w.check.outlier_prob or 0.0) <= 1.0 and (w.check.outlier_std is None or w.check.outlier_std > 0),
               "aware.check: outlier_prob in [0, 1], outlier_std > 0")
        _check(w.check.pos_std > 0 and (w.calib is None or (w.calib.sigma_t >= 0 and w.calib.sigma_yaw_deg >= 0)),
               "aware: invalid noise")
        rp = w.check.ref_points
        if rp is not None:
            _check(tuple(rp[0]) == tuple(w.check.p_ref), "aware.check.ref_points[0] must equal aware.check.p_ref")
            _check(len(set(tuple(q) for q in rp)) == len(rp), "aware.check.ref_points must be pairwise distinct")
        b = w.belief
        _check(b.info_pool_factor >= 1 and b.spacing_retries >= 1 and b.yaw_pool >= 1 and b.ridge_tries >= 0,
               "aware.belief: invalid counts")
        _check(all(v > 0 for v in b.shift_steps + b.rotate_steps_deg), "aware.belief: steps must be > 0")
        if w.adaptive is not None:
            _check(all(p in ("none",) + AWARE_PLANS[:-1] for p in w.adaptive.plans), "aware.adaptive.plans: unknown plan")
            cs = w.adaptive.candidate_sets or {}
            _check(all(p in ("none",) + AWARE_PLANS[:-1] for v in cs.values() for p in v),
                   "aware.adaptive.candidate_sets: unknown plan")
            _check(w.adaptive.candidate_set is None or w.adaptive.candidate_set in cs,
                   "aware.adaptive.candidate_set: not a key of candidate_sets")
            _check(w.adaptive.rollout_outlier_prob is None or 0.0 <= w.adaptive.rollout_outlier_prob <= 1.0,
                   "aware.adaptive.rollout_outlier_prob in [0, 1]")
            _check(w.adaptive.n_sims >= 1 and w.adaptive.sim_particles >= 1, "aware.adaptive: counts must be >= 1")
        known = aware_levels(w)
        for gname, g in (w.grids or {}).items():
            _check(all(pl in AWARE_PLANNERS + ASSISTED_PLANNERS for pl in g.planners),
                   f"aware.grids.{gname}.planners: unknown planner")
            _check(g.levels == ("all",) or all(d in known for d in g.levels), f"aware.grids.{gname}.levels: unknown")
    h = exp.handeye
    if h is not None:
        _check(exp.aware is not None, "handeye: needs the aware section of spec 03")
        _check(all(s >= 0 for s in h.scales) and h.check_test.theta > 0 and h.belief.dev_pool >= 1, "handeye: invalid")
        sq = h.sequence
        _check(all(k >= 1 for k in sq.n_tasks) and all(0 <= p <= 1 for p in sq.p_dist), "handeye.sequence: invalid")
        _check(all(p in SEQUENCE_POLICIES for p in sq.policies), "handeye.sequence.policies: unknown policy")
        _check(all(p in ("aware", "check_test", "calib_info") for p in sq.adaptive_plans),
               "handeye.sequence.adaptive_plans: unknown plan")
        known = handeye_levels(h)
        for gname, g in h.grids.items():
            _check(all(pl in AWARE_PLANNERS + ASSISTED_PLANNERS for pl in g.planners),
                   f"handeye.grids.{gname}.planners: unknown planner")
            _check(g.levels == ("all",) or (g.levels == ("jump",) and exp.jump is not None)
                   or all(d in known for d in g.levels), f"handeye.grids.{gname}.levels: unknown")
    j = exp.jump
    if j is not None:
        _check(h is not None and bool(h.base_only), "jump: needs the handeye section with base_only: true (spec 05)")
        _check(all(0 <= p <= 1 for p in j.p) and all(s >= 0 for s in j.scales), "jump: invalid p or scales")
        js = j.sequence
        _check(all(0 < v < 1 for v in js.lambdas) and js.prior_strength > 0 and all(f > 0 for f in js.prior_mean_factors)
               and all(0 < f * v < 1 for f in js.prior_mean_factors for v in js.lambdas), "jump.sequence: invalid prior")
        _check(all(p in JUMP_SEQUENCE_POLICIES for p in js.policies + js.robust_policies),
               "jump.sequence: unknown policy")
    if exp.batch is not None:
        _validate_batch(exp)


def batch_cell_planner(agent: str, policy: str) -> str:
    """Spec 09 (2g): agent of a batch grid -> code cell string (`--planners` value): none -> policy, else agent-policy."""
    return policy if agent == "none" else f"{agent}-{policy}"


def _validate_batch(exp: ExperimentConfig) -> None:
    """Spec 09 (2g) guards: removed features are unreachable from a batch config; assistance is cost-free (2a)."""
    from voa_core.experiments.v2_registry import V2_PLANNERS
    from voa_core.sensing.deviation import is_sigma_label
    bt = exp.batch
    _check(exp.handeye is None, "batch: the hand-eye model is removed (spec 09 0.3)")
    _check(exp.jump is None, "batch: the jump model is removed (spec 09 0.3)")
    _check(bt.world_backend in ("geometric", "gazebo_ros2"), "batch.world_backend: 'geometric' or 'gazebo_ros2'")
    _check(exp.assist is not None and exp.aware is not None, "batch: needs the assist and aware sections")
    w = exp.aware
    _check(w.check.outlier_prob in (None, 0.0), "batch: bad detections are removed (aware.check.outlier_prob must be 0)")
    _check(w.calib is None and w.adaptive is None, "batch: recalibration and the adaptive chooser are removed")
    if bt.cost_free:
        _check(exp.assist.c_query == 0.0, "batch.cost_free: assist.c_query must be 0")
        _check(w.c_check == 0.0, "batch.cost_free: aware.c_check must be 0")
        _check(w.c_calib in (None, 0.0), "batch.cost_free: aware.c_calib must be absent or 0")
    known = aware_levels(w)
    agents = set()
    for name, g in bt.grids.items():
        _check(g.batch in ("A", "B"), f"batch.grids.{name}.batch must be 'A' or 'B'")
        _check(g.policy in ("greedy", "pomcp"), f"batch.grids.{name}.policy must be 'greedy' or 'pomcp'")
        _check(g.horizon >= 1 and g.n_seeds >= 1, f"batch.grids.{name}: horizon and n_seeds must be >= 1")
        _check(all(m >= 1 for m in g.n_objects) and all(s > 0 for s in g.sigma), f"batch.grids.{name}: invalid M or sigma")
        _check(g.enabled_by in (None, "same_point_control"), f"batch.grids.{name}.enabled_by: unknown flag")
        for a in g.agents:
            _check(batch_cell_planner(a, g.policy) in V2_PLANNERS, f"batch.grids.{name}: agent {a!r} is not a v2 agent")
        _check(g.levels == ("all",) or all(is_sigma_label(lv) and lv in known for lv in g.levels),
               f"batch.grids.{name}.levels: every level must be a St..y.. label of the aware sweep")
        agents.update(g.agents)
    if "check_info_same2" in agents:
        _check(bt.same_point_control, "batch: check_info_same2 needs batch.same_point_control: true")
    if "check_info_n2" in agents:
        _check(w.check.ref_points is not None and len(w.check.ref_points) >= 2,
               "batch: check_info_n2 needs aware.check.ref_points with >= 2 points")


# ---------------------------------------------------------------- public API


def load_lab(path: Path | str = CONFIG_DIR / "lab.yaml") -> LabConfig:
    lab = _build(LabConfig, _read_yaml(Path(path)), "")
    _validate_lab(lab)
    return lab


def load_experiment(path: Path | str) -> ExperimentConfig:
    exp = _build(ExperimentConfig, _read_yaml(Path(path)), "")
    _validate_experiment(exp)
    return exp


def object_geometry(lab: LabConfig, exp: ExperimentConfig) -> ObjectType:
    """The geometry of the experiment's object type (spec 13b: the single source of geometry)."""
    if exp.task.object_type not in lab.object_types:
        raise ConfigError(
            f"task.object_type {exp.task.object_type!r} is not in lab object_types {sorted(lab.object_types)}"
        )
    return lab.object_types[exp.task.object_type]


def actor_start_xy(lab: LabConfig, exp: ExperimentConfig) -> tuple[float, float]:
    """The Actor's start pose (spec 13c.3): task.actor_start_xy, or goal_xy when it is null."""
    xy = exp.task.actor_start_xy if exp.task.actor_start_xy is not None else lab.goal_xy
    return (float(xy[0]), float(xy[1]))


ASSISTED_PLANNERS = ("trusting-greedy", "trusting-pomcp", "oracle-greedy", "oracle-pomcp")
# spec 03 section 7; spec 04 section 6 adds check_test, check_test_skip, check_est (adaptive stays last)
AWARE_PLANS = ("aware", "check_info", "check_decide", "calib_info", "check_test", "check_test_skip", "check_est",
               "check_gated", "check_test_trust", "inflated", "check_test_nocal", "check_test_trust_aware",
               "check_test_trust_skip", "check_gated_skip",
               "check_info_n2", "check_info_same2",  # spec 09 2b (k reference points; same-point control)
               "adaptive")  # prompt 13: check_gated (D64); prompt 28 (D71)
SEQUENCE_POLICIES = ("trust_always", "check_every", "calib_first", "calib_first_check", "calib_every", "oracle_seq",
                     "adaptive_myopic", "adaptive_seq")  # spec 04 section 7
JUMP_SEQUENCE_POLICIES = SEQUENCE_POLICIES + ("threshold_seq",  # spec 05 section 4
                                               "table_seq", "adaptive_seq_j", "check_est_every",
                                               "check_gated_every")  # prompt 11 F3
AWARE_PLANNERS = tuple(f"{p}-{b}" for p in AWARE_PLANS for b in ("greedy", "pomcp"))


def aware_levels(aw: "AwareConfig") -> tuple[str, ...]:
    """Every sigma_D level of spec 03 E2 (sigma_D = 0 once): translation sweep, yaw sweep, combined."""
    from voa_core.sensing.deviation import sigma_label
    out = [sigma_label(t, 0.0) for t in aw.translation_sigma]
    out += [sigma_label(0.0, y) for y in aw.yaw_sigma_deg]
    out += [sigma_label(t, y) for t, y in aw.combined]
    return tuple(dict.fromkeys(out))


def handeye_levels(he: "HandEyeConfig") -> tuple[str, ...]:
    """Every hand-eye level of spec 04 F5: He<s>."""
    from voa_core.sensing.handeye import he_label
    return tuple(dict.fromkeys(he_label(s) for s in he.scales))


def jump_levels(j: "JumpConfig", scales=None) -> tuple[str, ...]:
    """Spec 05 single-task labels He<s>p<p> for the given scales (default: the Phase 3 main levels) and every p."""
    from voa_core.sensing.jump import jump_label
    return tuple(jump_label(s, p) for s in (scales if scales is not None else j.single_scales) for p in j.p)


def deviation_label(kind: str, value: float) -> str:
    """Level label: "t0" (D = I), "t0.005" (translation in m), "y1" (yaw in degrees)."""
    return "t0" if value == 0 else f"{kind}{value:g}"


def deviation_levels(dev: DeviationConfig) -> tuple[str, ...]:
    """Every level of the two 1-D sweeps (spec 02 T5), D = 0 once: translations, then yaws."""
    out = [deviation_label("t", t) for t in dev.translation]
    out += [deviation_label("y", y) for y in dev.yaw_deg if deviation_label("y", y) not in out]
    return tuple(dict.fromkeys(out))


def parse_deviation_label(label: str) -> tuple[str, float]:
    """("t", metres) or ("y", degrees)."""
    if label[:1] not in ("t", "y"):
        raise ConfigError(f"deviation level {label!r} must start with 't' (translation, m) or 'y' (yaw, deg)")
    return label[0], float(label[1:])


def resolve_exploration_const(exp: ExperimentConfig) -> float | None:
    """The POMCP UCB constant (spec 13d, D10). "reward_range" = r_deliver + c_fail_grasp, the reward span of one grasp
    (Silver and Veness: R_hi - R_lo). A number is used as is. None means the pomdp_py default."""
    c = exp.pomcp.exploration_const
    if c == "reward_range":
        return float(exp.reward.r_deliver + exp.reward.c_fail_grasp)
    return None if c is None else float(c)


def factored_margin(exp: ExperimentConfig, variant: str | None = None) -> float:
    """The factored-belief no_update_margin: the reference value, or a named variant (spec 13d, D4)."""
    if variant is None:
        return exp.factored_belief.no_update_margin
    if variant not in exp.factored_belief.variants:
        raise ConfigError(f"unknown factored_belief variant {variant!r}; known: {sorted(exp.factored_belief.variants)}")
    return exp.factored_belief.variants[variant]


def with_overrides(exp: ExperimentConfig, overrides: dict[str, object]) -> ExperimentConfig:
    """A copy of exp with dotted-path overrides (e.g. {"pomcp.exploration_const": 150.0}), re-validated."""
    data = dataclasses.asdict(exp)
    for path, value in overrides.items():
        node = data
        keys = path.split(".")
        for k in keys[:-1]:
            if not isinstance(node, dict) or k not in node:
                raise ConfigError(f"override {path!r}: unknown key {k!r}")
            node = node[k]
        if keys[-1] not in node:
            raise ConfigError(f"override {path!r}: unknown key {keys[-1]!r}")
        node[keys[-1]] = value

    def lists(x):  # asdict gives tuples; the strict builder expects yaml-style lists
        if isinstance(x, dict):
            return {k: lists(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [lists(v) for v in x]
        return x

    new = _build(ExperimentConfig, lists(data), "")
    _validate_experiment(new)
    return new

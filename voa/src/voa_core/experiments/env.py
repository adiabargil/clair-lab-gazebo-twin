"""The Environment protocol and the physics-free GeometricEnv (spec 01, sections 3, 5, 6, 7).

Policies interact only through `reset` and `step`. GeometricEnv is the fast core implementation;
RosEnv (ros/ layer, later) implements the same protocol on Gazebo or the real robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Protocol, Union

import numpy as np

from voa_core.config import ExperimentConfig, LabConfig, actor_start_xy, object_geometry
from voa_core.experiments.seeding import stream_rng
from voa_core.sensing import grasp_outcome, probe_outcome
from voa_core.world import Episode

# ---------------------------------------------------------------- actions and observations


@dataclass(frozen=True)
class Sense:
    x: float
    y: float


@dataclass(frozen=True)
class PickAndPlace:
    x: float
    y: float


Action = Union[Sense, PickAndPlace]


@dataclass(frozen=True)
class SenseObs:
    occupied: bool


@dataclass(frozen=True)
class GraspObs:
    success: bool


Obs = Union[SenseObs, GraspObs]


@dataclass(frozen=True)
class Observation0:
    """What the Actor knows at the start of an episode."""

    drop_points: np.ndarray  # (N, 2)
    sigma: float
    n_objects: int
    robot_xy: tuple[float, float]
    steps_left: int


REWARD_KEYS = ("deliver", "fail_grasp", "timeout", "probe", "manip")


@dataclass(frozen=True)
class StepResult:
    obs: Obs
    reward: float  # sum of reward_breakdown values
    reward_breakdown: dict[str, float]  # signed, keys REWARD_KEYS
    done: bool
    info: dict = field(default_factory=dict)  # observable state + ground truth for logging; policies must not read it


class Environment(Protocol):
    """The Actor-only part of `experiments.backend.WorldBackend` (spec 09 2d, D5): one boundary, not two protocols."""

    def reset(self, episode: Episode) -> Observation0: ...

    def step(self, action: Action) -> StepResult: ...


def reward_terms(action: Action, outcome: bool, delivered: bool, n_remaining_after: int, steps_left_after: int,
                 exp: ExperimentConfig) -> dict[str, float]:
    """Spec 09 2d (K3): the signed reward breakdown of one Actor step, shared by every world backend.

    `outcome` is the observation (Sense: occupied; PickAndPlace: success), `delivered` whether an object reached the goal,
    `n_remaining_after` / `steps_left_after` the counts after the step. The timeout (c_timeout per remaining object) is
    charged once, at the terminal step. Keys are REWARD_KEYS in that order."""
    r = exp.reward
    br = dict.fromkeys(REWARD_KEYS, 0.0)
    if isinstance(action, Sense):
        br["probe"] = -r.c_probe
    elif isinstance(action, PickAndPlace):
        br["manip"] = -r.c_manip
        if delivered:
            br["deliver"] = r.r_deliver
        else:
            br["fail_grasp"] = -r.c_fail_grasp
    else:
        raise TypeError(f"unknown action {action!r}")
    done = n_remaining_after == 0 or steps_left_after == 0
    if done and n_remaining_after > 0:
        br["timeout"] = -r.c_timeout * n_remaining_after  # applied once, at the terminal step
    return br


def ref_point_xy(lab: LabConfig, exp: ExperimentConfig, index: int = 0) -> tuple[float, float]:
    """Spec 09 2b: reference point k (world frame, m) from config: aware.check.ref_points[k]; p_ref for k = 0 or when
    no list is configured. A configuration fact, so beliefs and plans read it without asking the backend."""
    c = exp.aware.check
    if index == 0 or c.ref_points is None:
        if index != 0:
            raise ValueError(f"reference point {index} needs aware.check.ref_points")
        return tuple(c.p_ref)
    pt = tuple(c.ref_points[index])
    if not lab.workspace.contains(pt):
        raise ValueError(f"reference point {index} {pt} is outside the workspace")
    return pt


# ---------------------------------------------------------------- GeometricEnv


class GeometricEnv:
    """Geometric model: deterministic geometry plus the configured probe noise (0 by default).

    Spec 02: with `exp.assist` set, `reset(episode, deviation)` takes the true deviation D of the Helper channel and
    `step(Query())` returns the Helper's detections (camera stream of the seed), charged `c_query`. The query does not
    use an Actor step and is allowed only before the first Actor action (T2: forced at t = 0)."""

    def __init__(self, lab: LabConfig, exp: ExperimentConfig):
        self.lab = lab
        self.exp = exp
        self.geom = object_geometry(lab, exp)
        self._episode: Episode | None = None
        self.camera = None
        self.steps_left = exp.task.horizon  # spec 09 2d: WorldBackend attributes exist also before reset
        self._ids: list[int] = []
        self.objects_static = True  # spec 09 2d (K4): objects move only when delivered
        if exp.assist is not None:
            from voa_core.sensing.camera import camera_model
            self.camera = camera_model(exp.assist.camera, lab.workspace)

    def reset(self, episode: Episode, deviation=None) -> Observation0:
        """`deviation`: the true 4 x 4 D (legacy), or a mapping {helper robot id: D} (WorldBackend, exactly one Helper)."""
        if isinstance(deviation, Mapping):
            if set(deviation) != {self.lab.roles.helper}:
                raise ValueError(f"geometric backend: one deviation for helper {self.lab.roles.helper!r}, got "
                                 f"{sorted(deviation)}")
            deviation = deviation[self.lab.roles.helper]
        self._episode = episode
        self.deviation = None if deviation is None else np.array(deviation, dtype=float)
        self.dev_params = None  # spec 04: the 6 hand-eye parameters of `deviation` (set by the runner, or by calib)
        self._n_actor_steps = 0
        self._n_checks = 0
        self._positions = np.array(episode.true_positions, dtype=float)  # remaining objects
        self._ids = list(range(episode.n_objects))  # episode index of each remaining object
        self.robot_xy = actor_start_xy(self.lab, self.exp)  # spec 13c.3
        self.steps_left = self.exp.task.horizon
        self.done = False
        self._rng = stream_rng(episode.seed, "sensing")
        return Observation0(
            drop_points=episode.drop_points.copy(), sigma=episode.sigma, n_objects=episode.n_objects,
            robot_xy=self.robot_xy, steps_left=self.steps_left,
        )

    @property
    def n_remaining(self) -> int:
        return len(self._ids)

    def step(self, action: Action) -> StepResult:
        if self._episode is None:
            raise RuntimeError("step() called before reset()")
        if self.done:
            raise RuntimeError("step() called on a finished episode")
        from voa_core.sensing.camera import Query
        if isinstance(action, Query):
            return self._query()
        from voa_core.sensing.deviation import Calib, Check
        from voa_core.sensing.handeye import CheckTest
        if isinstance(action, Check):
            return self._check(action.index)
        if isinstance(action, CheckTest):
            return self._check_test()
        if isinstance(action, Calib):
            return self._calib()
        self._n_actor_steps += 1
        o = self.exp.observation
        info: dict = {}
        x, y = float(action.x), float(action.y)
        if not self.lab.workspace.contains((x, y)):
            # Spec 13c.6: an action outside the workspace is a policy bug; fail loudly, never clip.
            raise ValueError(f"action {action!r} is outside the workspace {self.lab.workspace}")

        delivered = False
        if isinstance(action, Sense):
            occupied = probe_outcome(self._positions, x, y, self.geom.footprint_half_extents,
                                     o.p_false_pos, o.p_false_neg, o.probe_pos_std, self._rng)
            obs: Obs = SenseObs(occupied=occupied)
            outcome = occupied
            self.robot_xy = (x, y)
        elif isinstance(action, PickAndPlace):
            success, j = grasp_outcome(self._positions, x, y, self.geom.grasp_tol_half)
            obs = GraspObs(success=success)
            outcome = delivered = success
            if success:
                info["delivered_index"] = self._ids.pop(j)
                self._positions = np.delete(self._positions, j, axis=0)
                self.robot_xy = tuple(float(v) for v in self.lab.goal_xy)
            else:
                self.robot_xy = (x, y)
        else:
            raise TypeError(f"unknown action {action!r}")

        self.steps_left -= 1
        self.done = self.n_remaining == 0 or self.steps_left == 0
        br = reward_terms(action, outcome, delivered, self.n_remaining, self.steps_left, self.exp)
        info.update(robot_xy=self.robot_xy, steps_left=self.steps_left, n_remaining=self.n_remaining)
        return StepResult(obs=obs, reward=float(sum(br.values())), reward_breakdown=br, done=self.done, info=info)

    # ---------------------------------------------------------------- spec 09 2d: the WorldBackend methods

    def _helper(self, helper: str) -> None:
        if helper != self.lab.roles.helper:
            raise ValueError(f"geometric backend has one Helper, {self.lab.roles.helper!r}, not {helper!r}")

    def helper_detections(self, helper: str) -> StepResult:
        """The Helper query (no Actor step): detections D . p + noise in the world frame [m]."""
        self._helper(helper)
        return self._query()

    def reference_measurement(self, helper: str, ref: int) -> StepResult:
        """Check at reference point `ref` (no Actor step): D . p_ref + noise in the world frame [m]."""
        self._helper(helper)
        return self._check(ref)

    def camera_model(self, helper: str):
        """The camera MODEL the belief uses (config, not the simulator)."""
        self._helper(helper)
        return self.camera

    def ground_truth(self) -> dict:
        """Logging only (policies and beliefs never call it): remaining object positions [m] and the true D per Helper."""
        dev = {} if self.deviation is None else {self.lab.roles.helper: self.deviation.tolist()}
        return {"true_positions": self._positions.tolist(), "object_ids": list(self._ids), "deviations": dev}

    def _query(self) -> StepResult:
        """The Helper image (spec 02, 6.2): z = D p + nu for the objects on the table, through the true deviation."""
        from voa_core.experiments.seeding import stream_rng
        from voa_core.sensing.camera import detect_with_truth
        if self.camera is None or self.deviation is None:
            raise RuntimeError("Query needs exp.assist and a deviation at reset()")
        if self._n_actor_steps > 0:
            raise RuntimeError("Query is forced at t = 0 (spec 02 T2): no Actor action may precede it")
        rng = stream_rng(self._episode.seed, "camera")
        obs, assoc = detect_with_truth(self._positions, self.deviation, self.camera, rng)
        src = [self._ids[k] if k >= 0 else -1 for k in assoc]  # episode object index per detection
        cost = 0.0 - self.exp.assist.c_query  # spec 09 2a: 0.0 - c, never -0.0
        return StepResult(obs=obs, reward=cost, reward_breakdown={"query": cost}, done=False,
                          info={"true_association": src, "steps_left": self.steps_left, "n_remaining": self.n_remaining})

    # ---------------------------------------------------------------- spec 03: check and calib (pre-task phase)

    def _pre_task(self, name: str) -> None:
        if self.exp.aware is None or self.deviation is None:
            raise RuntimeError(f"{name} needs exp.aware and a deviation at reset()")
        if self._n_actor_steps > 0:
            raise RuntimeError(f"{name} is a pre-task action (spec 03 E5): no Actor action may precede it")

    def ref_point(self, index: int = 0) -> tuple[float, float]:
        """Spec 09 2b: reference point k (world frame, m); see `ref_point_xy`."""
        return ref_point_xy(self.lab, self.exp, index)

    def _check(self, index: int = 0) -> StepResult:
        """E3: z = D . p_k + nu, noise from the episode's `check` stream; charged c_check, no Actor step. Each check
        has its own draws (`_check_rng`), so the first check is the same whatever follows (spec 09 2b)."""
        from voa_core.sensing.deviation import check_observation
        self._pre_task("Check")
        aw = self.exp.aware
        self._n_checks = getattr(self, "_n_checks", 0)
        rng = self._check_rng()
        obs = check_observation(self.deviation, self.ref_point(index), aw.check.pos_std, rng)
        info = {"steps_left": self.steps_left, "n_remaining": self.n_remaining}
        z, outlier = self._outlier(np.array(obs.point), rng)
        if outlier is not None:
            from voa_core.sensing.deviation import CheckObs
            obs = CheckObs((float(z[0]), float(z[1])))
            info["check_outlier"] = outlier
        cost = 0.0 - aw.c_check  # spec 09 2a
        return StepResult(obs=obs, reward=cost, reward_breakdown={"check": cost}, done=False, info=info)

    def _check_rng(self):
        """The episode `check` stream, advanced past the draws of the earlier checks (each check has its own draws)."""
        rng = stream_rng(self._episode.seed, "check")
        for _ in range(self._n_checks):
            rng.standard_normal(2)
            if self._outlier_prob() > 0:  # prompt 12 (D62): u and the outlier draw of that check
                rng.random()
                rng.standard_normal(2)
        self._n_checks += 1
        return rng

    def _outlier_prob(self) -> float:
        return float(self.exp.aware.check.outlier_prob or 0.0)

    def _outlier(self, z: np.ndarray, rng):
        """Prompt 12 (D62): with prob outlier_prob, z := D . p_ref + N(0, outlier_std^2 I_2). Returns (z, flag); flag is
        None (and nothing is drawn) when outlier_prob = 0. u and the draw are taken whether or not the check is an
        outlier, so the outlier sets of two outlier_prob values are nested (paired episodes)."""
        q = self._outlier_prob()
        if q <= 0:
            return z, None
        from voa_core.sensing.camera import apply_deviation
        c = self.exp.aware.check
        u = rng.random()
        e = (0.05 if c.outlier_std is None else c.outlier_std) * rng.standard_normal(2)
        if u >= q:
            return z, False
        return apply_deviation(self.deviation, np.array([c.p_ref], float))[0] + e, True

    def _check_test(self) -> StepResult:
        """Spec 04 F1: the binary check, z = D . p_ref + nu (episode `check` stream), pass iff ||z - p_ref|| <= theta."""
        from voa_core.sensing.handeye import check_test_observation
        self._pre_task("CheckTest")
        aw = self.exp.aware
        rng = self._check_rng()
        theta = self.exp.handeye.check_test.theta
        obs, z = check_test_observation(self.deviation, aw.check.p_ref, aw.check.pos_std, theta, rng)
        info = {"steps_left": self.steps_left, "n_remaining": self.n_remaining, "check_z": z}
        zo, outlier = self._outlier(np.array(z), rng)
        if outlier is not None:  # the pass or fail test applies its threshold to the (possibly outlier) z
            from voa_core.sensing.handeye import CheckTestObs
            obs = CheckTestObs(bool(np.linalg.norm(zo - np.array(aw.check.p_ref, float)) <= theta))
            info["check_z"] = [float(zo[0]), float(zo[1])]
            info["check_outlier"] = outlier
        cost = 0.0 - aw.c_check  # spec 09 2a
        return StepResult(obs=obs, reward=cost, reward_breakdown={"check": cost}, done=False, info=info)

    def _calib(self) -> StepResult:
        """E4: the true deviation is replaced by a fresh residual delta ~ N(0, Sigma_calib) (episode `calib` stream).
        Spec 04 (exp.handeye set): the hand-eye residual (D40); `dev_params` holds its 6 parameters."""
        from voa_core.sensing.deviation import CalibObs, calib_residual
        self._pre_task("Calib")
        c = self.exp.aware.calib
        if self.exp.handeye is not None:
            from voa_core.sensing.handeye import calib_residual_he, geometry_from_config, he_matrix
            self.dev_params = calib_residual_he(self.exp, self._episode.seed)
            self.deviation = he_matrix(geometry_from_config(self.exp.handeye, self.lab), self.dev_params)
        else:
            self.deviation = calib_residual(self._episode.seed, c.sigma_t, np.deg2rad(c.sigma_yaw_deg))
        cost = 0.0 - self.exp.aware.c_calib  # spec 09 2a
        return StepResult(obs=CalibObs(), reward=cost, reward_breakdown={"calib": cost}, done=False,
                          info={"steps_left": self.steps_left, "n_remaining": self.n_remaining})

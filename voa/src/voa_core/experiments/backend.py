"""The world-backend boundary (spec 09 2d, work order change D, D5, D9 / K1-K10).

Belief, policy and VOA/analysis code talk to the world only through `WorldBackend`. The geometric simulator
(`experiments.env.GeometricEnv`) is backend 1; a Gazebo + ROS2 Humble backend (`backend_gazebo_stub.GazeboRos2Backend`,
a documented stub) can be added later without touching `belief/`, `policies/` or `analysis/`. No ROS import here.

Units and frames (K1): all I/O is planar, in the world frame (= the Helper base, `helper_base` in TF), metres and radians.
Reported points (detections, reference measurements) are already mapped through the STORED Helper relation, i.e. they
are D . p (`sensing/deviation.py`). Every method is blocking. No ROS type crosses the boundary.

`Environment` (`experiments.env`) is the Actor-only part of this protocol (reset, step); `WorldBackend` extends it, so
there is one boundary, not two parallel protocols (D5).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import numpy as np

from voa_core.config import ExperimentConfig, LabConfig
from voa_core.experiments.env import Action, Environment, Observation0, StepResult
from voa_core.world import Episode

RobotId = str  # keys of lab.robots (e.g. "ur5e_1"); roles from lab.roles, never a literal
RefPointId = int  # index into aware.check.ref_points (0 = p_ref)

BACKENDS = ("geometric", "gazebo_ros2")


class BackendExecutionError(RuntimeError):
    """K2: the only exception a backend may raise for an execution failure (motion planning, controller, timeout,
    perception). Under a non-geometric backend `run_episode` writes the episode as `"invalid": reason` and stops it;
    it is never retried silently. The geometric backend never raises it."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = str(reason)


@runtime_checkable
class WorldBackend(Environment, Protocol):
    """One world (simulated or real) for one episode at a time.

    reset(episode, deviations): `episode` and the true 4 x 4 planar D per Helper (relative to the Actor) exactly as the
        core sampled them from the seeded streams (K6); a backend never samples objects or D itself.
    step(action): one Actor action (Sense or PickAndPlace); consumes one horizon step; reward from
        `experiments.env.reward_terms` (K3).
    helper_detections(helper): the Helper query; no Actor step.
    reference_measurement(helper, ref): one check at reference point `ref`; no Actor step.
    camera_model(helper): the camera MODEL the belief uses (for Gazebo: the config model, not the simulator).
    ground_truth(): logging only; policies and beliefs MUST NOT call it.
    objects_static: True when objects move only by delivery (geometric); when False the runner logs
        `true_positions_now` after every Actor step (K4).
    """

    lab: LabConfig
    exp: ExperimentConfig
    steps_left: int
    objects_static: bool

    def reset(self, episode: Episode, deviations: Mapping[RobotId, np.ndarray]) -> Observation0: ...

    def step(self, action: Action) -> StepResult: ...

    def helper_detections(self, helper: RobotId) -> StepResult: ...

    def reference_measurement(self, helper: RobotId, ref: RefPointId) -> StepResult: ...

    def camera_model(self, helper: RobotId): ...

    def ground_truth(self) -> dict: ...

    @property
    def n_remaining(self) -> int: ...


def make_backend(lab: LabConfig, exp: ExperimentConfig) -> WorldBackend:
    """`batch.world_backend` (default geometric): `GeometricEnv`; gazebo_ros2 raises (the Gazebo backends live in voa/gazebo)."""
    name = "geometric" if exp.batch is None else exp.batch.world_backend
    if name == "geometric":
        from voa_core.experiments.env import GeometricEnv
        return GeometricEnv(lab, exp)
    if name == "gazebo_ros2":
        raise NotImplementedError("gazebo_ros2 is not built into the core; run it in Gazebo with voa/gazebo/run_in_gazebo.py")
    raise ValueError(f"unknown world backend {name!r}; expected one of {BACKENDS}")


def backend_name(exp: ExperimentConfig) -> str:
    return "geometric" if exp.batch is None else exp.batch.world_backend


__all__ = ["BACKENDS", "BackendExecutionError", "RefPointId", "RobotId", "WorldBackend", "backend_name", "make_backend"]

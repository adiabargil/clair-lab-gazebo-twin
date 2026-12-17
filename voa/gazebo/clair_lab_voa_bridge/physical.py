"""Gazebo world backend, physical mode: every observation comes from the twin, which behaves as the lab does.

`GazeboBackend` is a `WorldBackend` (core `experiments.backend`) whose observations all come from the Gazebo lab twin:

  Query   /helper/detect: the Helper's RGB-D frame with sensor noise, the lab's box-centre detector, stored D chain.
          The detections are the observation as reported (no core noise, no miss draw, no offset correction).
  Check   /helper/measure_ref on a fresh frame with sensor noise. A tag that is not detected is measured again on a
          new frame (check_retries); no modelled outlier is added.
  Sense   /actor/probe: occupied = the physical stop height (tilted fingertip probe, lab sense_height_tilted).
  PickAndPlace  /actor/pick_place: success = a cube physically reached the goal; that cube is then removed from the
          world (a delivered object leaves the task, as in the core).
  objects_static = False: after every Actor step the remaining cube positions are read from Gazebo (K4).

Kept from the comparison backend: a failed reset is retried once (Gazebo world service timeouts). Independence of
episodes: the reset removes every cube, spawns exactly cube_1 .. cube_M at the episode positions, sends both arms to
their start configurations and opens the gripper; this backend checks the cube set and positions again (reset_tol)
and fails the episode otherwise. The noise seeds of the Helper calls are drawn from the episode's own `camera` and
`check` streams, so an episode is reproducible and shares no random numbers with another.
Ground truth (cube poses) is used for the log, for the association in info (logging only) and for the positions the
core's bookkeeping holds; the policy and the belief never read it. Numbers: config/gazebo_physical.yaml.
"""

from __future__ import annotations

import math
import time

import numpy as np

from voa_core.experiments.backend import BackendExecutionError
from voa_core.experiments.env import GeometricEnv, GraspObs, PickAndPlace, Sense, SenseObs, StepResult, reward_terms
from voa_core.experiments.seeding import stream_rng

from std_srvs.srv import Trigger

from clair_lab_interfaces.srv import Detect, GetGroundTruth, MeasureRef, PickPlace, Probe, RemoveCube, ResetEpisode

SEED_MAX = 2 ** 62


class GazeboBackend(GeometricEnv):
    def __init__(self, lab, exp, ros, cfg: dict):
        super().__init__(lab, exp)
        self.ros = ros
        self.objects_static = False
        self.match_tol = float(cfg["match_tol"])        # m, detection -> cube association (log only)
        self.reset_tol = float(cfg["reset_tol"])        # m, spawned cube vs episode position
        self.check_retries = int(cfg["check_retries"])  # extra frames when a reference tag is not detected
        self.gz_log: dict = {}
        self._names: list[str] = []

    # ------------------------------------------------------------------ helpers
    def _call(self, srv, name, req, what):
        t0 = time.monotonic()
        r = self.ros.call(srv, name, req)
        dt = time.monotonic() - t0
        if not r.ok:
            raise BackendExecutionError(f"{what}: {r.message}")
        return r, dt

    def _truth(self) -> dict:
        r, _ = self._call(GetGroundTruth, "/clair_lab/get_ground_truth", GetGroundTruth.Request(), "ground truth")
        return {n: (p.position.x, p.position.y, p.position.z) for n, p in zip(r.cube_names, r.cube_poses)}

    def _event(self, **kw):
        self.gz_log["events"].append(kw)

    def _sync_positions(self) -> dict:
        """Remaining cube positions from Gazebo (objects move: K4). A remaining cube that left the world (it cannot
        here; cubes are only removed on delivery) would fail the episode."""
        named = self._truth()
        missing = [n for n in self._names if n not in named]
        if missing:
            raise BackendExecutionError(f"remaining cubes not in the world: {missing}")
        self._positions = np.array([named[n][:2] for n in self._names], float).reshape(-1, 2)
        return named

    # ------------------------------------------------------------------ WorldBackend
    def reset(self, episode, deviation=None):
        obs0 = super().reset(episode, deviation)
        from voa_core.sensing.camera import deviation_params
        dx, dy, dyaw = deviation_params(self.deviation) if self.deviation is not None else (0.0, 0.0, 0.0)
        p = np.asarray(episode.true_positions, float).reshape(-1, 2)
        req = ResetEpisode.Request(cube_x=[float(v) for v in p[:, 0]], cube_y=[float(v) for v in p[:, 1]],
                                   dev_x=float(dx), dev_y=float(dy), dev_yaw=float(dyaw))
        self.gz_log = {"seed": int(episode.seed), "deviation": [dx, dy, dyaw], "events": [], "reset_retries": 0}
        t0 = time.monotonic()
        # The Actor ends a skill where it worked (skills.actor_home_after false); a planned move home first keeps the
        # reset's direct (unplanned) joint move short. A failure here shows up as a failed reset below.
        h = self.ros.call(Trigger, "/actor/home", Trigger.Request())
        self.gz_log["home"] = h.message
        r = self.ros.call(ResetEpisode, "/clair_lab/reset_episode", req)
        if not r.ok:
            self.gz_log["reset_retries"] += 1
            r = self.ros.call(ResetEpisode, "/clair_lab/reset_episode", req)
            if not r.ok:
                raise BackendExecutionError(f"reset failed twice: {r.message}")
        self._names = [f"cube_{k + 1}" for k in range(len(p))]
        named = self._truth()
        if sorted(named) != sorted(self._names):
            raise BackendExecutionError(f"after reset the world holds {sorted(named)}, expected {self._names}")
        gz = np.array([named[n][:2] for n in self._names], float).reshape(-1, 2)
        off = float(np.max(np.linalg.norm(gz - p, axis=1))) if len(p) else 0.0
        if off > self.reset_tol:
            raise BackendExecutionError(f"after reset a cube is {1000 * off:.1f} mm from its episode position")
        self._positions = gz
        self._n_checks = 0
        self.gz_log.update(reset_s=time.monotonic() - t0, spawn_offset_mm=1000 * off)
        return obs0

    def _query(self) -> StepResult:
        from voa_core.sensing.camera import DetectionObs, apply_deviation
        if self.camera is None or self.deviation is None:
            raise RuntimeError("Query needs exp.assist and a deviation at reset()")
        if self._n_actor_steps > 0:
            raise RuntimeError("Query is forced at t = 0 (spec 02 T2)")
        seed = int(stream_rng(self._episode.seed, "camera").integers(SEED_MAX))
        r, dt = self._call(Detect, "/helper/detect", Detect.Request(noise_seed=seed), "detect")
        zs = np.column_stack([np.array(r.x, float), np.array(r.y, float)]) if len(r.x) else np.zeros((0, 2))
        zt = np.column_stack([np.array(r.x_true, float), np.array(r.y_true, float)]) if len(r.x) else np.zeros((0, 2))
        p = np.asarray(self._positions, float).reshape(-1, 2)
        # association for the log: the nearest cube (true chain), within match_tol
        src, used = [], set()
        for i in range(len(zs)):
            d = np.linalg.norm(p - zt[i], axis=1) if len(p) else np.zeros(0)
            j = int(np.argmin(d)) if len(d) else -1
            ok = j >= 0 and d[j] <= self.match_tol and j not in used
            if ok:
                used.add(j)
            src.append(self._ids[j] if ok else -1)
        model = apply_deviation(self.deviation, p) if len(p) else np.zeros((0, 2))
        err = [float(1000 * np.linalg.norm(zs[i] - model[self._ids.index(s)])) if s >= 0 else None
               for i, s in enumerate(src)]
        obs = DetectionObs(tuple((float(a), float(b)) for a, b in zs))
        self._event(kind="detect", wall_s=dt, noise_seed=seed, n=len(zs), source=src, err_vs_dp_mm=err,
                    missed=[int(self._ids[j]) for j in range(len(p)) if self._ids[j] not in src])
        cost = 0.0 - self.exp.assist.c_query
        return StepResult(obs=obs, reward=cost, reward_breakdown={"query": cost}, done=False,
                          info={"true_association": src, "steps_left": self.steps_left, "n_remaining": self.n_remaining})

    def _check(self, index: int = 0) -> StepResult:
        from voa_core.sensing.camera import apply_deviation
        from voa_core.sensing.deviation import CheckObs
        self._pre_task("Check")
        aw = self.exp.aware
        rng = stream_rng(self._episode.seed, "check")
        seeds = rng.integers(SEED_MAX, size=(self._n_checks + 1) * (1 + self.check_retries))
        base = self._n_checks * (1 + self.check_retries)
        self._n_checks += 1
        pref = np.array(self.ref_point(index), float)
        model = apply_deviation(self.deviation, pref[None])[0]
        tries, dt_sum = 0, 0.0
        for a in range(1 + self.check_retries):
            tries += 1
            r, dt = self._call(MeasureRef, "/helper/measure_ref",
                               MeasureRef.Request(use_last_image=False, noise_seed=int(seeds[base + a])), "measure_ref")
            dt_sum += dt
            if index < len(r.found) and r.found[index]:
                break
        else:
            raise BackendExecutionError(f"reference tag {index} not detected in {tries} frames")
        z = np.array([r.x[index], r.y[index]], float)
        self._event(kind="check", ref=int(index), wall_s=dt_sum, frames=tries,
                    err_vs_dp_mm=float(1000 * np.linalg.norm(z - model)))
        cost = 0.0 - aw.c_check
        return StepResult(obs=CheckObs((float(z[0]), float(z[1]))), reward=cost, reward_breakdown={"check": cost},
                          done=False, info={"steps_left": self.steps_left, "n_remaining": self.n_remaining})

    def _check_test(self):
        raise BackendExecutionError("CheckTest has no Gazebo implementation")

    def _calib(self):
        raise BackendExecutionError("Calib has no Gazebo implementation")

    def step(self, action):
        if not isinstance(action, (Sense, PickAndPlace)) or self.done or self._episode is None:
            return super().step(action)  # Query / Check dispatch, and the core's own errors
        x, y = float(action.x), float(action.y)
        if not self.lab.workspace.contains((x, y)):
            return super().step(action)  # raises (policy bug), as in the geometric backend
        self._n_actor_steps += 1
        before = {n: tuple(self._positions[i]) for i, n in enumerate(self._names)}
        info: dict = {}
        delivered = False
        if isinstance(action, Sense):
            r, dt = self._call(Probe, "/actor/probe", Probe.Request(x=x, y=y), "probe")
            outcome = bool(r.occupied)
            obs = SenseObs(occupied=outcome)
            self.robot_xy = (x, y)
            phys = {"stop_height_mm": float(1000 * r.stop_height), "contact": bool(r.contact),
                    "contact_with": r.contact_with, "cube_shift_mm": float(1000 * r.cube_shift)}
        else:
            r, dt = self._call(PickPlace, "/actor/pick_place", PickPlace.Request(x=x, y=y), "pick_place")
            outcome = delivered = bool(r.delivered)
            obs = GraspObs(success=outcome)
            phys = {"grasped": bool(r.grasped)}
            if delivered:
                name = f"cube_{r.delivered_index + 1}"
                if name not in self._names:
                    raise BackendExecutionError(f"pick_place delivered {name}, not a remaining cube {self._names}")
                j = self._names.index(name)
                info["delivered_index"] = self._ids.pop(j)
                self._names.pop(j)
                self._call(RemoveCube, "/clair_lab/remove_cube", RemoveCube.Request(name=name), "remove_cube")
                self.robot_xy = tuple(float(v) for v in self.lab.goal_xy)
                phys["delivered_cube"] = name
            else:
                self.robot_xy = (x, y)
        named = self._sync_positions()
        moved = {n: 1000 * math.hypot(named[n][0] - before[n][0], named[n][1] - before[n][1])
                 for n in self._names}
        self.steps_left -= 1
        self.done = self.n_remaining == 0 or self.steps_left == 0
        br = reward_terms(action, outcome, delivered, self.n_remaining, self.steps_left, self.exp)
        info.update(robot_xy=self.robot_xy, steps_left=self.steps_left, n_remaining=self.n_remaining)
        dist = {n: math.hypot(x - px, y - py) for n, (px, py) in before.items()}
        self._event(kind=type(action).__name__, x=x, y=y, wall_s=dt, outcome=outcome,
                    nearest_cube_mm=float(1000 * min(dist.values())) if dist else None,
                    max_cube_moved_mm=float(max(moved.values())) if moved else 0.0,
                    off_table=[n for n in self._names if named[n][2] < 0.0], **phys)
        return StepResult(obs=obs, reward=float(sum(br.values())), reward_breakdown=br, done=self.done, info=info)

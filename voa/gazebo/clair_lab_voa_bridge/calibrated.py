"""Gazebo world backend with calibrated sensing: the twin's Helper sensing brought to the core's sensor model.

`GazeboCalibratedBackend` is the physical backend (`GazeboBackend`: physical probe and pick-and-place outcomes, objects move,
delivered cubes removed, reset checks) with the Helper's sensing brought to the core's sensor model on the Gazebo side:

  G3 Query  the twin's detector point (RGB-D frame with sensor noise, the lab's estimator, stored D chain), minus the
            detector calibration map b(z) fitted once with D = 0, takes the place of D . p in the core's
            `detect_with_truth`; the miss draws and the N(0, pos_std^2) noise are the core's own draws from the
            episode's `camera` stream, so a Gazebo detection differs from the geometric detection of the same seed only by
            the twin's residual error. A cube the twin's detector does not report is dropped (logged).
  G4 Check  the twin's AprilTag measurement of p_ref,k minus the tag's calibration offset takes the place
            of D . p_ref,k in `check_observation`; noise and outlier draws are the core's (`check` stream).

The Gazebo sensor noise of each frame is seeded from a stream of the episode seed that the core does not use
(SENSOR_STREAM_*), so the core's `camera` and `check` draws are consumed exactly as in the geometric world.
The calibration corrections use only the measured point (never ground truth or D). Numbers: config/gazebo_calibrated.yaml.
"""

from __future__ import annotations

import numpy as np

from voa_core.experiments.backend import BackendExecutionError
from voa_core.experiments.env import StepResult

from clair_lab_interfaces.srv import Detect, MeasureRef

from clair_lab_voa_bridge.physical import SEED_MAX, GazeboBackend

SENSOR_STREAM_DETECT = 105  # not in voa_core.experiments.seeding.STREAMS (ids 0-7 there)
SENSOR_STREAM_CHECK = 106


class GazeboCalibratedBackend(GazeboBackend):
    def __init__(self, lab, exp, ros, cfg: dict):
        super().__init__(lab, exp, ros, cfg)
        # b(z) = C^T [z_x, z_y, z_x^2, z_y^2, z_x z_y, 1] (world, m), fitted once with D = 0
        self.bias_C = np.array(cfg["detector_bias_map"]["C"], float).reshape(6, 2)
        self.tag_offset = [np.array(o, float).reshape(2) for o in cfg["tag_offset"]]  # m, per reference point

    def _bias(self, z: np.ndarray) -> np.ndarray:
        x, y = z[:, 0], z[:, 1]
        return np.column_stack([x, y, x * x, y * y, x * y, np.ones(len(z))]) @ self.bias_C

    def _sensor_seed(self, stream: int, k: int) -> int:
        return int(np.random.default_rng([int(self._episode.seed), stream]).integers(SEED_MAX, size=k + 1)[k])

    def _query(self) -> StepResult:
        from voa_core.experiments.seeding import stream_rng
        from voa_core.sensing.camera import DetectionObs, apply_deviation
        if self.camera is None or self.deviation is None:
            raise RuntimeError("Query needs exp.assist and a deviation at reset()")
        if self._n_actor_steps > 0:
            raise RuntimeError("Query is forced at t = 0 (spec 02 T2)")
        seed = self._sensor_seed(SENSOR_STREAM_DETECT, 0)
        r, dt = self._call(Detect, "/helper/detect", Detect.Request(noise_seed=seed), "detect")
        zs = np.column_stack([np.array(r.x, float), np.array(r.y, float)]) if len(r.x) else np.zeros((0, 2))
        zt = np.column_stack([np.array(r.x_true, float), np.array(r.y_true, float)]) if len(r.x) else np.zeros((0, 2))
        zc = zs - self._bias(zs) if len(zs) else zs  # G3 calibration, measured point only
        p = np.asarray(self._positions, float).reshape(-1, 2)
        model = apply_deviation(self.deviation, p)
        # association (true chain, nearest within match_tol): which twin detection belongs to which cube; log only
        base, twin_seen, used = model.copy(), np.zeros(len(p), bool), set()
        for j in range(len(p)):
            if len(zt):
                d = np.linalg.norm(zt - p[j], axis=1)
                i = int(np.argmin(d))
                if d[i] <= self.match_tol and i not in used:
                    used.add(i)
                    base[j] = zc[i]
                    twin_seen[j] = True
        # the core's draws, exactly as detect_with_truth makes them
        cam = self.camera
        rng = stream_rng(self._episode.seed, "camera")
        seen = cam.in_fov(p) & (rng.uniform(size=len(p)) >= cam.p_miss)
        z = base[seen] + cam.pos_std * rng.standard_normal((int(seen.sum()), 2))
        k = rng.poisson(cam.fp_rate) if cam.fp_rate > 0 else 0
        fp = np.column_stack([rng.uniform(cam.fov[0], cam.fov[1], k), rng.uniform(cam.fov[2], cam.fov[3], k)])
        perm = rng.permutation(len(z) + k)
        src0 = np.concatenate([np.nonzero(seen)[0], np.full(k, -1)])[perm]
        allz = np.concatenate([z, fp])[perm]
        keep = np.array([s < 0 or twin_seen[s] for s in src0], bool)  # a cube the twin missed is not reported
        allz, src0 = allz[keep], src0[keep]
        obs = DetectionObs(tuple((float(a), float(b)) for a, b in allz))
        src = [self._ids[int(v)] if v >= 0 else -1 for v in src0]
        self._event(kind="detect", wall_s=dt, noise_seed=seed, n_gz=len(zs), gz_unmatched=len(zs) - len(used),
                    gz_missed=[int(self._ids[j]) for j in range(len(p)) if not twin_seen[j]],
                    core_missed=[int(self._ids[j]) for j in range(len(p)) if not seen[j]],
                    err_vs_dp_mm=[float(1000 * np.linalg.norm(base[j] - model[j])) if twin_seen[j] else None
                                  for j in range(len(p))])
        cost = 0.0 - self.exp.assist.c_query
        return StepResult(obs=obs, reward=cost, reward_breakdown={"query": cost}, done=False,
                          info={"true_association": src, "steps_left": self.steps_left, "n_remaining": self.n_remaining})

    def _check(self, index: int = 0) -> StepResult:
        from voa_core.sensing.camera import apply_deviation
        from voa_core.sensing.deviation import CheckObs
        self._pre_task("Check")
        aw = self.exp.aware
        n0 = self._n_checks * (1 + self.check_retries)  # sensor seeds of this check's frames
        rng = self._check_rng()  # the core's draws of this check (advances self._n_checks)
        pref = np.array(self.ref_point(index), float)
        model = apply_deviation(self.deviation, pref[None])[0]
        tries, dt_sum = 0, 0.0
        for a in range(1 + self.check_retries):
            tries += 1
            seed = self._sensor_seed(SENSOR_STREAM_CHECK, n0 + a)
            r, dt = self._call(MeasureRef, "/helper/measure_ref",
                               MeasureRef.Request(use_last_image=False, noise_seed=seed), "measure_ref")
            dt_sum += dt
            if index < len(r.found) and r.found[index]:
                break
        else:
            raise BackendExecutionError(f"reference tag {index} not detected in {tries} frames")
        base = np.array([r.x[index], r.y[index]], float) - self.tag_offset[index]  # G4 calibration
        z = base + aw.check.pos_std * rng.standard_normal(2)  # the core's draw (check_observation)
        info = {"steps_left": self.steps_left, "n_remaining": self.n_remaining}
        zz, outlier = self._outlier(z, rng)
        if outlier is not None:
            info["check_outlier"] = outlier
        self._event(kind="check", ref=int(index), wall_s=dt_sum, frames=tries,
                    err_vs_dp_mm=float(1000 * np.linalg.norm(base - model)))
        cost = 0.0 - aw.c_check
        return StepResult(obs=CheckObs((float(zz[0]), float(zz[1]))), reward=cost, reward_breakdown={"check": cost},
                          done=False, info=info)

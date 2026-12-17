"""Spec 09 (2d, D5, D8, D9 / K1-K10), change D: one world-backend boundary; a different backend plugs in unchanged."""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from voa_core.config import CONFIG_DIR, actor_start_xy, load_experiment, object_geometry, with_overrides
from voa_core.experiments.backend import BackendExecutionError, WorldBackend, make_backend
from voa_core.experiments.env import (
    REWARD_KEYS, GeometricEnv, GraspObs, Observation0, PickAndPlace, Sense, SenseObs, StepResult, reward_terms,
    ref_point_xy,
)
from voa_core.experiments.runner import (
    AssistSpec, Condition, _episode_job, _init_worker, belief_factory_for, make_policy, run_episode,
)
from voa_core.experiments.seeding import stream_rng
from voa_core.sensing import grasp_outcome, probe_outcome
from voa_core.sensing.camera import camera_model, deviation_params, detect_with_truth
from voa_core.sensing.deviation import check_observation, dev_apply, planar_matrix
from voa_core.world import sample_episode

SRC = Path(__file__).resolve().parents[1] / "src" / "voa_core"
CFG09 = CONFIG_DIR / "experiments" / "example_voa.yaml"
ALLOWED_ENV_NAMES = {"Action", "Obs", "Sense", "PickAndPlace", "SenseObs", "GraspObs", "Observation0", "StepResult",
                     "REWARD_KEYS"}


@pytest.fixture(scope="module")
def exp09():
    return load_experiment(CFG09)


# ---------------------------------------------------------------- (1) import separation, (2) protocol

def _env_imports(path: Path):
    tree = ast.parse(path.read_text())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("voa_core.experiments"):
            out.append((n.module, {a.name for a in n.names}))
        elif isinstance(n, ast.Import):
            out += [(a.name, set()) for a in n.names if a.name.startswith("voa_core.experiments")]
    return out


def test_import_separation():
    files = sorted((SRC / "belief").glob("*.py")) + sorted((SRC / "analysis").glob("*.py"))
    files += [SRC / "policies" / "greedy.py", SRC / "policies" / "pomcp.py"]
    for f in files:
        for mod, names in _env_imports(f):
            if mod == "voa_core.experiments.seeding":
                continue
            assert mod == "voa_core.experiments.env", f"{f.name} imports {mod}"
            assert names <= ALLOWED_ENV_NAMES, f"{f.name} imports {names - ALLOWED_ENV_NAMES} from experiments.env"
        names = {n.id for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Attribute)}
        assert "GeometricEnv" not in names, f.name


def test_geometric_env_is_a_world_backend(lab, exp09):
    env = GeometricEnv(lab, exp09)
    assert isinstance(env, WorldBackend) and env.objects_static
    assert isinstance(make_backend(lab, exp09), GeometricEnv)


def test_reset_mapping(lab, exp09):
    env = GeometricEnv(lab, exp09)
    ep = sample_episode(lab, exp09.prior, 1, 0.05, 10000)
    d = planar_matrix((0.01, -0.02, 0.03))
    a, b = env.reset(ep, d), GeometricEnv(lab, exp09).reset(ep, {lab.roles.helper: d})
    assert np.array_equal(a.drop_points, b.drop_points)
    with pytest.raises(ValueError):
        env.reset(ep, {lab.roles.actor: d})
    with pytest.raises(ValueError):
        env.helper_detections(lab.roles.actor)


# ---------------------------------------------------------------- (3) a different backend plugs in unchanged

class FakeBackend:
    """Test-only in-memory WorldBackend built from the sensing functions (not from GeometricEnv). It exposes only the
    protocol: any legacy call (env.step(Query()), env.camera, env._episode, env.ref_point) fails with AttributeError."""

    def __init__(self, lab, exp, fail_at: int | None = None, static: bool = True):
        self.lab, self.exp = lab, exp
        self.geom = object_geometry(lab, exp)
        self._cam = camera_model(exp.assist.camera, lab.workspace)
        self.steps_left = exp.task.horizon
        self.objects_static = static
        self.fail_at = fail_at
        self._ids: list[int] = []

    def reset(self, episode, deviations):
        assert set(deviations) == {self.lab.roles.helper}
        self._seed = episode.seed
        self._d = np.array(deviations[self.lab.roles.helper], float)
        self._pos = np.array(episode.true_positions, float)
        self._ids = list(range(episode.n_objects))
        self._rng = stream_rng(episode.seed, "sensing")
        self._n_checks = self._n_steps = 0
        self.steps_left = self.exp.task.horizon
        return Observation0(drop_points=episode.drop_points.copy(), sigma=episode.sigma, n_objects=episode.n_objects,
                            robot_xy=actor_start_xy(self.lab, self.exp), steps_left=self.steps_left)

    @property
    def n_remaining(self):
        return len(self._ids)

    def step(self, action):
        if not isinstance(action, (Sense, PickAndPlace)):
            raise TypeError("the fake backend takes Actor actions only")
        self._n_steps += 1
        if self.fail_at is not None and self._n_steps == self.fail_at:
            raise BackendExecutionError("motion planning failed (fake)")
        o, info, delivered = self.exp.observation, {}, False
        if isinstance(action, Sense):
            outcome = probe_outcome(self._pos, action.x, action.y, self.geom.footprint_half_extents, o.p_false_pos,
                                    o.p_false_neg, o.probe_pos_std, self._rng)
            obs = SenseObs(occupied=outcome)
        else:
            outcome, j = grasp_outcome(self._pos, action.x, action.y, self.geom.grasp_tol_half)
            obs, delivered = GraspObs(success=outcome), outcome
            if outcome:
                info["delivered_index"] = self._ids.pop(j)
                self._pos = np.delete(self._pos, j, axis=0)
        self.steps_left -= 1
        br = reward_terms(action, outcome, delivered, self.n_remaining, self.steps_left, self.exp)
        done = self.n_remaining == 0 or self.steps_left == 0
        info.update(steps_left=self.steps_left, n_remaining=self.n_remaining)
        return StepResult(obs=obs, reward=float(sum(br.values())), reward_breakdown=br, done=done, info=info)

    def helper_detections(self, helper):
        assert helper == self.lab.roles.helper and self._n_steps == 0
        obs, assoc = detect_with_truth(self._pos, self._d, self._cam, stream_rng(self._seed, "camera"))
        c = 0.0 - self.exp.assist.c_query
        return StepResult(obs=obs, reward=c, reward_breakdown={"query": c}, done=False,
                          info={"true_association": [self._ids[k] if k >= 0 else -1 for k in assoc]})

    def reference_measurement(self, helper, ref):
        assert helper == self.lab.roles.helper and self._n_steps == 0
        rng = stream_rng(self._seed, "check")
        for _ in range(self._n_checks):
            rng.standard_normal(2)
        self._n_checks += 1
        obs = check_observation(self._d, ref_point_xy(self.lab, self.exp, ref), self.exp.aware.check.pos_std, rng)
        c = 0.0 - self.exp.aware.c_check
        return StepResult(obs=obs, reward=c, reward_breakdown={"check": c}, done=False, info={})

    def camera_model(self, helper):
        return self._cam

    def ground_truth(self):
        return {"true_positions": self._pos.tolist(), "deviations": {self.lab.roles.helper: self._d.tolist()}}


def _line(lab, exp, env, planner, level, seed, n):
    cond = Condition(n, 0.05, planner, deviation=level)
    ep = sample_episode(lab, exp.prior, n, 0.05, seed)
    log, _ = run_episode(env, belief_factory_for(cond, lab, exp), make_policy(planner, lab, exp), ep,
                         exp.metrics.truth_box_half, AssistSpec.for_condition(cond), None)
    return json.dumps({"condition": cond.name, **cond.as_dict(), **log}, sort_keys=True)


@pytest.mark.parametrize("planner,n", [("check_info_n2-greedy", 2), ("trusting-greedy", 2), ("check_info-pomcp", 1)])
def test_fake_backend_identical(lab, exp09, planner, n):
    fake = FakeBackend(lab, exp09)
    assert isinstance(fake, WorldBackend)
    seeds = (10000, 10001, 10002) if "greedy" in planner else (10000,)
    for seed in seeds:
        _init_worker(lab, exp09, Condition(n, 0.05, planner, deviation="St0.05y3"))
        ref = _episode_job(seed)[0]
        assert _line(lab, exp09, fake, planner, "St0.05y3", seed, n) == ref, (planner, seed)


# ---------------------------------------------------------------- (4) reward_terms equals the GeometricEnv breakdown

def test_reward_terms_all_branches(lab, exp09):
    exp = with_overrides(exp09, {"task.horizon": 3})
    rng = np.random.default_rng(5)
    seen = set()
    for seed in range(10000, 10060):
        env = GeometricEnv(lab, exp)
        ep = sample_episode(lab, exp.prior, 2, 0.05, seed)
        env.reset(ep, planar_matrix((0.0, 0.0, 0.0)))
        while not env.done:
            tp = env._positions
            if rng.random() < 0.5 and len(tp):
                p = tp[rng.integers(len(tp))] + rng.normal(0, 0.01, 2)
                p = np.clip(p, [lab.workspace.x[0], lab.workspace.y[0]], [lab.workspace.x[1], lab.workspace.y[1]])
                a = PickAndPlace(float(p[0]), float(p[1]))
            else:
                a = Sense(float(rng.uniform(*lab.workspace.x)), float(rng.uniform(*lab.workspace.y)))
            res = env.step(a)
            outcome = res.obs.occupied if isinstance(res.obs, SenseObs) else res.obs.success
            delivered = isinstance(a, PickAndPlace) and outcome
            br = reward_terms(a, outcome, delivered, env.n_remaining, env.steps_left, exp)
            assert list(br) == list(REWARD_KEYS) and br == res.reward_breakdown
            assert all(np.signbit(br[k]) == np.signbit(res.reward_breakdown[k]) for k in br)
            seen |= {k for k, v in br.items() if v != 0.0}
    assert seen == {"probe", "manip", "deliver", "fail_grasp", "timeout"}


# ---------------------------------------------------------------- (5) invalid episodes, K4 moving objects

def test_backend_error_gives_invalid_line(lab, exp09):
    exp = with_overrides(exp09, {"batch.world_backend": "gazebo_ros2"})
    bad = _line(lab, exp, FakeBackend(lab, exp, fail_at=1), "check_info-greedy", "St0.03y2", 10000, 1)
    assert json.loads(bad)["invalid"] == "motion planning failed (fake)"
    ok = json.loads(_line(lab, exp, FakeBackend(lab, exp), "check_info-greedy", "St0.03y2", 10001, 1))
    assert "invalid" not in ok and ok["steps"] >= 1
    with pytest.raises(BackendExecutionError):  # the geometric backend never swallows it
        _line(lab, exp09, FakeBackend(lab, exp09, fail_at=1), "check_info-greedy", "St0.03y2", 10000, 1)


def test_moving_objects_logged(lab, exp09):
    d = json.loads(_line(lab, exp09, FakeBackend(lab, exp09, static=False), "aware-greedy", "St0.03y2", 10000, 2))
    assert len(d["true_positions_now"]) == d["steps"]
    s = json.loads(_line(lab, exp09, FakeBackend(lab, exp09), "aware-greedy", "St0.03y2", 10000, 2))
    assert "true_positions_now" not in s
    s.pop("true_positions_now", None), d.pop("true_positions_now")
    assert s == d


# ---------------------------------------------------------------- K5, D8, K9, K8

def test_deviation_params_round_trip():
    rng = np.random.default_rng(2)
    for _ in range(20):
        p = (rng.normal(0, 0.05), rng.normal(0, 0.05), rng.normal(0, 0.1))
        assert np.allclose(deviation_params(planar_matrix(p)), p, atol=1e-15)


def test_stored_transform_direction():
    """D8: a point measured by the Helper (true chain, nominal frame) reported through the stored base pose
    T(world, helper_base_stored) = D gives D . p, as dev_apply."""
    rng = np.random.default_rng(4)
    for _ in range(10):
        d = np.array([rng.normal(0, 0.05), rng.normal(0, 0.05), rng.normal(0, 0.1)])
        p = np.array([rng.uniform(-0.9, -0.54), rng.uniform(-1.0, -0.55)])
        t_true = np.eye(3)  # helper_base = world (identity)
        p_helper = np.linalg.inv(t_true) @ np.array([*p, 1.0])  # what the Helper measures in its own base frame
        c, s = np.cos(d[2]), np.sin(d[2])
        t_stored = np.array([[c, -s, d[0]], [s, c, d[1]], [0, 0, 1.0]])  # static TF world -> helper_base_stored = D
        reported = (t_stored @ p_helper)[:2]
        assert np.allclose(reported, dev_apply(d[None], p[None])[0, 0], atol=1e-14)


def test_python310_compatible():
    assert sys.version_info[:2] >= (3, 10)
    for f in sorted(SRC.rglob("*.py")):
        ast.parse(f.read_text(), filename=str(f), feature_version=(3, 10))
        assert "tomllib" not in f.read_text() and "typing import Self" not in f.read_text(), f


def _get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def test_frozen_key_paths(lab):
    labd = yaml.safe_load((CONFIG_DIR / "lab.yaml").read_text())
    for p in ("workspace.x", "workspace.y", "goal_xy", "table2.center", "table2.size", "table2_top_z", "roles.actor",
              "roles.helper", "min_object_spacing", "object_types.cube"):
        _get(labd, p)
    for rid in labd["robots"]:
        _get(labd, f"robots.{rid}.xyz"), _get(labd, f"robots.{rid}.yaw")
    c9 = yaml.safe_load(CFG09.read_text())
    assert _get(c9, "aware.check.p_ref") is not None and len(_get(c9, "aware.check.ref_points")) == 2

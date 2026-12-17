"""Tests for config loading and validation."""

import copy

import pytest
import yaml

from voa_core.config import (
    CONFIG_DIR,
    ConfigError,
    ExperimentConfig,
    LabConfig,
    load_experiment,
    load_lab,
    object_geometry,
)

LAB_PATH = CONFIG_DIR / "lab.yaml"
EXP_PATH = CONFIG_DIR / "experiments" / "base.yaml"


def test_configs_load(lab, exp):
    assert isinstance(lab, LabConfig)
    assert isinstance(exp, ExperimentConfig)
    assert exp.name == "01_no_assist"


def test_known_values(lab, exp):
    assert lab.workspace.x == (-0.90, -0.54)
    assert lab.workspace.y == (-1.00, -0.55)
    assert lab.goal_xy == (-0.45, -1.15)
    cube = lab.object_types["cube"]
    assert cube.footprint_half_extents == (0.02, 0.02)
    assert cube.grasp_tol_half == (0.015, 0.015)
    assert lab.min_object_spacing == 0.07
    assert exp.task.object_type == "cube"
    assert exp.task.n_objects == 4
    assert exp.task.horizon == 20
    assert exp.prior.sigma_levels == (0.02, 0.05, 0.10)


def test_workspace_non_empty(lab):
    ws = lab.workspace
    assert ws.x[1] - ws.x[0] > 0
    assert ws.y[1] - ws.y[0] > 0


def test_goal_outside_workspace(lab):
    assert not lab.workspace.contains(lab.goal_xy)


def test_reward_signs(exp):
    r = exp.reward
    assert r.r_deliver > 0
    for c in (r.c_fail_grasp, r.c_timeout, r.c_probe, r.c_manip):
        assert c >= 0


def test_frozen(lab):
    with pytest.raises(Exception):
        lab.min_object_spacing = 1.0


def _write(tmp_path, data):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_missing_key_fails(tmp_path):
    data = yaml.safe_load(EXP_PATH.read_text())
    del data["reward"]["c_probe"]
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(_write(tmp_path, data))


def test_unknown_key_fails(tmp_path):
    data = yaml.safe_load(LAB_PATH.read_text())
    data["workspace"]["z"] = [0.0, 1.0]
    with pytest.raises(ConfigError, match="unknown keys"):
        load_lab(_write(tmp_path, data))


def test_negative_cost_fails(tmp_path):
    data = copy.deepcopy(yaml.safe_load(EXP_PATH.read_text()))
    data["reward"]["c_fail_grasp"] = -50.0
    with pytest.raises(ConfigError):
        load_experiment(_write(tmp_path, data))


def test_goal_inside_workspace_fails(tmp_path):
    data = yaml.safe_load(LAB_PATH.read_text())
    data["goal_xy"] = [-0.7, -0.8]
    with pytest.raises(ConfigError, match="outside"):
        load_lab(_write(tmp_path, data))


def test_spec_13a_values(lab, exp):
    assert lab.roles.actor == "ur5e_2"
    assert lab.roles.helper == "ur5e_1"
    assert lab.table2_top_z == 0.0
    assert exp.base_seed == 0
    assert exp.belief.ess_threshold_frac == 0.5
    assert exp.greedy.grasp_on_last_step is True
    a = exp.pomcp.action_sampling
    assert (a.n_objects_for_actions, a.points_per_object, a.sense_actions_per_object) == (2, 200, 2)


def test_spec_13d_values(exp):
    from voa_core.config import factored_margin
    assert exp.pomcp.action_sampling.min_dist_from_previous == 0.003  # 13f, D14 (was 0.02, 13d D9)
    assert exp.pomcp.action_sampling.pick_candidates == "all"  # 13f, D15
    assert exp.pomcp.exploration_const == "reward_range"  # D10
    assert exp.factored_belief.no_update_margin == 0.0  # D4
    assert factored_margin(exp) == 0.0 and factored_margin(exp, "old_lab") == 0.005
    with pytest.raises(ConfigError, match="variant"):
        factored_margin(exp, "nope")


def test_reward_range_resolution(exp):
    from voa_core.config import resolve_exploration_const, with_overrides
    assert resolve_exploration_const(exp) == 150.0  # 100 + 50
    assert resolve_exploration_const(with_overrides(exp, {"reward.c_fail_grasp": 25.0})) == 125.0
    assert resolve_exploration_const(with_overrides(exp, {"reward.r_deliver": 80.0, "reward.c_fail_grasp": 100.0})) == 180.0
    assert resolve_exploration_const(with_overrides(exp, {"pomcp.exploration_const": 7})) == 7.0
    assert resolve_exploration_const(with_overrides(exp, {"pomcp.exploration_const": None})) is None
    with pytest.raises(ConfigError):
        with_overrides(exp, {"pomcp.exploration_const": "reward_rang"})
    with pytest.raises(ConfigError):
        with_overrides(exp, {"pomcp.exploration_const": -1.0})


def test_exploration_const_number_accepted(tmp_path):
    data = yaml.safe_load(EXP_PATH.read_text())
    data["pomcp"]["exploration_const"] = 1.4
    assert load_experiment(_write(tmp_path, data)).pomcp.exploration_const == 1.4


def test_missing_nested_key_fails(tmp_path):
    data = yaml.safe_load(EXP_PATH.read_text())
    del data["pomcp"]["action_sampling"]["points_per_object"]
    with pytest.raises(ConfigError, match="missing keys"):
        load_experiment(_write(tmp_path, data))


def test_unknown_role_fails(tmp_path):
    data = yaml.safe_load(LAB_PATH.read_text())
    data["roles"]["actor"] = "ur3"
    with pytest.raises(ConfigError, match="roles"):
        load_lab(_write(tmp_path, data))


def test_same_robot_both_roles_fails(tmp_path):
    data = yaml.safe_load(LAB_PATH.read_text())
    data["roles"]["helper"] = data["roles"]["actor"]
    with pytest.raises(ConfigError, match="different"):
        load_lab(_write(tmp_path, data))


def test_object_geometry_resolves(lab, exp):
    assert object_geometry(lab, exp) is lab.object_types["cube"]


def test_unknown_object_type_fails(tmp_path, lab):
    data = yaml.safe_load(EXP_PATH.read_text())
    data["task"]["object_type"] = "sphere"
    exp = load_experiment(_write(tmp_path, data))
    with pytest.raises(ConfigError, match="object_type"):
        object_geometry(lab, exp)


def test_second_object_type_accepted(tmp_path):
    data = yaml.safe_load(LAB_PATH.read_text())
    data["object_types"]["bolt"] = {"footprint_half_extents": [0.03, 0.01], "grasp_tol_half": [0.01, 0.005]}
    lab = load_lab(_write(tmp_path, data))
    assert lab.object_types["bolt"].footprint_half_extents == (0.03, 0.01)


def test_object_type_missing_field_fails(tmp_path):
    data = yaml.safe_load(LAB_PATH.read_text())
    del data["object_types"]["cube"]["grasp_tol_half"]
    with pytest.raises(ConfigError, match="missing keys"):
        load_lab(_write(tmp_path, data))


def test_removed_observation_keys_rejected(tmp_path):
    data = yaml.safe_load(EXP_PATH.read_text())
    data["observation"]["sense_half_width"] = 0.02
    with pytest.raises(ConfigError, match="unknown keys"):
        load_experiment(_write(tmp_path, data))


def test_actor_start_xy_accepts_value(tmp_path):
    data = yaml.safe_load(EXP_PATH.read_text())
    data["task"]["actor_start_xy"] = [-0.4, -1.2]
    assert load_experiment(_write(tmp_path, data)).task.actor_start_xy == (-0.4, -1.2)


def test_with_overrides(exp):
    from voa_core.config import with_overrides
    e = with_overrides(exp, {"pomcp.exploration_const": 150.0, "pomcp.action_sampling.min_dist_from_previous": 0.003})
    assert e.pomcp.exploration_const == 150.0 and e.pomcp.action_sampling.min_dist_from_previous == 0.003
    assert e.greedy == exp.greedy
    with pytest.raises(ConfigError):
        with_overrides(exp, {"pomcp.nope": 1})
    with pytest.raises(ConfigError):
        with_overrides(exp, {"reward.c_probe": -1.0})

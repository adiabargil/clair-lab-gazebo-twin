"""The values the VOA core shares with the Gazebo twin agree: config/lab.yaml and the example experiment (reference
points) against src/clair_lab_gazebo/config/lab_params.yaml. Plain YAML; no ROS needed."""

from pathlib import Path

import pytest
import yaml

from voa_core.config import CONFIG_DIR

TWIN = Path(__file__).resolve().parents[2] / "src" / "clair_lab_gazebo" / "config" / "lab_params.yaml"
pytestmark = pytest.mark.skipif(not TWIN.exists(), reason="twin package not next to voa/")


def _y(p):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _close(a, b, tol=1e-12):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return abs(float(a) - float(b)) <= tol


def test_shared_values_agree():
    lab, twin = _y(CONFIG_DIR / "lab.yaml"), _y(TWIN)
    exp = _y(CONFIG_DIR / "experiments" / "example_voa.yaml")
    pairs = {
        "workspace.x": (lab["workspace"]["x"], twin["workspace"]["x"]),
        "workspace.y": (lab["workspace"]["y"], twin["workspace"]["y"]),
        "goal_xy": (lab["goal_xy"], twin["goal_xy"]),
        "table2.center": (lab["table2"]["center"][:2], twin["tables"]["table2"]["center_xy"]),
        "table2.size": (lab["table2"]["size"][:2], twin["tables"]["table2"]["size_xy"]),
        "table_top_z": (lab["table2_top_z"], twin["table_top_z"]),
        "min_object_spacing": (lab["min_object_spacing"], twin["min_object_spacing"]),
        "cube edge": ([2 * h for h in lab["object_types"]["cube"]["footprint_half_extents"]],
                      [twin["objects"]["cube"]["edge"]] * 2),
        "reference points": (exp["aware"]["check"]["ref_points"], [r["xy"] for r in twin["reference_points"]]),
    }
    for rid, r in lab["robots"].items():
        pairs[f"{rid}.xyz"] = (r["xyz"], twin["robots"][rid]["xyz"])
        pairs[f"{rid}.yaw"] = (r["yaw"], twin["robots"][rid]["yaw"])
    bad = [f"{k}: core {a} != twin {b}" for k, (a, b) in pairs.items() if not _close(a, b)]
    assert not bad, bad
    for role in ("actor", "helper"):
        assert twin["robots"][lab["roles"][role]]["role"] == role

"""Generate the MoveIt 2 configuration of the CLAIR lab twin from lab_params.yaml and the combined URDF.

Outputs (in --out, default /tmp/clair_lab_gen, next to the Gazebo files of clair_lab_gazebo.generate):
  clair_lab_robots.urdf        (from clair_lab_gazebo.generate, unchanged)
  clair_lab_robots_mock.urdf   the same URDF with ros2_control on mock_components/GenericSystem (no Gazebo)
  clair_lab.srdf               groups helper_arm, actor_arm, actor_gripper; named states; end effectors; disabled
                               collision pairs: Adjacent (from the URDF) plus the pairs sampled by sample_collisions
                               (config/disabled_collisions.yaml, used while its key matches)
  kinematics.yaml, joint_limits.yaml, pilz_cartesian_limits.yaml, ompl_planning.yaml, moveit_controllers.yaml

No number is typed here: every value comes from lab_params.yaml (moveit:, robots:, actor_gripper:).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import xml.etree.ElementTree as ET

import yaml

from clair_lab_gazebo import generate as gen

MOCK_PLUGIN = "mock_components/GenericSystem"


def roles(p: dict) -> dict:
    return {r["role"]: r for r in p["robots"].values()}


def group_names(p: dict) -> dict[str, str]:
    """{'helper': 'helper_arm', 'actor': 'actor_arm'} from moveit.groups."""
    out = {}
    for gname, g in p["moveit"]["groups"].items():
        out[p["robots"][g["robot"]]["role"]] = gname
    return out


def gripper_joints(p: dict) -> list[str]:
    ap = roles(p)["actor"]["prefix"]
    return [f"{ap}finger_left_joint", f"{ap}finger_right_joint"]


def arm_joints(prefix: str) -> list[str]:
    return [prefix + j for j in gen.UR_JOINTS]


def _sub(parent, tag, **attrib):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrib.items()})


def build_srdf(p: dict) -> str:
    r = roles(p)
    gn = group_names(p)
    g = p["actor_gripper"]
    root = ET.Element("robot", name="clair_lab")
    for role in ("helper", "actor"):
        pref = r[role]["prefix"]
        grp = _sub(root, "group", name=gn[role])
        _sub(grp, "chain", base_link=f"{pref}base_link", tip_link=f"{pref}tool0")
    grip = _sub(root, "group", name=p["moveit"]["gripper_group"])
    for j in gripper_joints(p):
        _sub(grip, "joint", name=j)

    def state(name, group, joints, values):
        s = _sub(root, "group_state", name=name, group=group)
        for j, v in zip(joints, values):
            _sub(s, "joint", name=j, value=f"{float(v):.10g}")

    hp, ap = r["helper"]["prefix"], r["actor"]["prefix"]
    state("helper_detect", gn["helper"], arm_joints(hp), r["helper"]["detection_configs"]["q_detect_full"])
    state("helper_home", gn["helper"], arm_joints(hp), r["helper"]["home_joints"])
    state("actor_home", gn["actor"], arm_joints(ap), r["actor"]["home_joints"])
    state("open", p["moveit"]["gripper_group"], gripper_joints(p), [g["open"]] * 2)
    state("closed", p["moveit"]["gripper_group"], gripper_joints(p), [g["closed"]] * 2)
    # one end effector on tool0: an SRDF end effector's parent link must belong to its parent group, and the chain
    # ends at tool0. The grasp and probe TCPs are URDF frames (actor_grasp_tcp, actor_probe_tcp) used through TF.
    _sub(root, "end_effector", name="actor_gripper_ee", parent_link=f"{ap}tool0",
         group=p["moveit"]["gripper_group"], parent_group=gn["actor"])
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def mock_urdf(urdf: str) -> str:
    """Replace every ros2_control hardware plugin by mock_components (initial_value params are kept)."""
    root = ET.fromstring(urdf.split("?>", 1)[1] if urdf.startswith("<?xml") else urdf)
    for rc in root.findall("ros2_control"):
        hw = rc.find("hardware/plugin")
        hw.text = MOCK_PLUGIN
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def kinematics_yaml(p: dict) -> dict:
    k = p["moveit"]["kinematics"]
    return {gname: {"kinematics_solver": k["solver"], "kinematics_solver_search_resolution": k["search_resolution"],
                    "kinematics_solver_timeout": k["timeout"]} for gname in p["moveit"]["groups"]}


def joint_limits_yaml(p: dict) -> dict:
    m = p["moveit"]
    g = p["actor_gripper"]
    lim = {}
    for role, r in roles(p).items():
        for j in arm_joints(r["prefix"]):
            lim[j] = {"has_acceleration_limits": True, "max_acceleration": m["max_acceleration"]}
    for j in gripper_joints(p):
        lim[j] = {"has_velocity_limits": True, "max_velocity": g["finger_velocity"],
                  "has_acceleration_limits": True, "max_acceleration": m["gripper_max_acceleration"]}
    return {"joint_limits": lim}


def cartesian_limits_yaml(p: dict) -> dict:
    return {"cartesian_limits": dict(p["moveit"]["cartesian_limits"])}


def ompl_yaml(p: dict) -> dict:
    m = p["moveit"]
    cfg = m["ompl_planner"]
    out = {"planning_plugin": "ompl_interface/OMPLPlanner",
           "request_adapters": ("default_planner_request_adapters/AddTimeOptimalParameterization "
                                "default_planner_request_adapters/FixWorkspaceBounds "
                                "default_planner_request_adapters/FixStartStateBounds "
                                "default_planner_request_adapters/FixStartStateCollision "
                                "default_planner_request_adapters/FixStartStatePathConstraints"),
           "start_state_max_bounds_error": 0.1,
           "planner_configs": {cfg: {"type": "geometric::RRTConnect", "range": m["ompl_range"]}}}
    for gname in list(m["groups"]) + [m["gripper_group"]]:
        out[gname] = {"planner_configs": [cfg], "default_planner_config": cfg}
    return out


def moveit_controllers_yaml(p: dict) -> dict:
    r = roles(p)
    ctrls = {}
    names = []
    for role in ("helper", "actor"):
        n = f"{role}_joint_trajectory_controller"
        names.append(n)
        ctrls[n] = {"type": "FollowJointTrajectory", "action_ns": "follow_joint_trajectory", "default": True,
                    "joints": arm_joints(r[role]["prefix"])}
    names.append("actor_gripper_controller")
    ctrls["actor_gripper_controller"] = {"type": "FollowJointTrajectory", "action_ns": "follow_joint_trajectory",
                                         "default": True, "joints": gripper_joints(p)}
    m = p["moveit"]
    return {"moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
            "moveit_simple_controller_manager": {"controller_names": names, **ctrls},
            "trajectory_execution": {"allowed_execution_duration_scaling": m["execution_duration_scaling"],
                                     "allowed_goal_duration_margin": m["execution_goal_margin"],
                                     "allowed_start_tolerance": 0.01}}


def _strip_urdf(urdf: str) -> ET.Element:
    root = ET.fromstring(urdf.split("?>", 1)[1] if urdf.startswith("<?xml") else urdf)
    for el in [e for e in root if e.tag in ("gazebo", "ros2_control")]:
        root.remove(el)
    return root


def adjacent_pairs(urdf: str) -> list[tuple[str, str]]:
    """Links with collision geometry joined by one joint, after skipping links without geometry (tool0, flange, TCP
    frames, ...): the 'Adjacent' pairs of the MoveIt Setup Assistant."""
    root = _strip_urdf(urdf)
    has_geom = {l.get("name"): l.find("collision") is not None for l in root.findall("link")}
    parent = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
    pairs = set()
    for link, geom in has_geom.items():
        if not geom:
            continue
        a = parent.get(link)
        while a is not None and not has_geom.get(a, False):
            a = parent.get(a)
        if a is not None:
            pairs.add(tuple(sorted((link, a))))
    # links with geometry hanging off the same geometry-less frame chain from one geometry link are covered above;
    # siblings below one geometry link (e.g. the camera body and the wrist) are adjacent to that link only
    return sorted(pairs)


def collision_key(urdf: str, srdf_base: str, p: dict) -> str:
    """Identifies the sampled collision matrix: link geometry and groups, not Gazebo or ros2_control elements."""
    sampling = {k: p["moveit"][k] for k in ("collision_trials", "collision_min_fraction")}
    root = _strip_urdf(urdf)
    # empty leaf frames (TCP links) carry no geometry: moving one does not change the collision matrix
    parents = {j.find("parent").get("link") for j in root.findall("joint")}
    empty = {l.get("name") for l in root.findall("link") if len(l) == 0 and l.get("name") not in parents}
    for el in [e for e in root if (e.tag == "link" and e.get("name") in empty)
               or (e.tag == "joint" and e.find("child").get("link") in empty)]:
        root.remove(el)
    return hashlib.sha256((ET.tostring(root, encoding="unicode") + srdf_base + repr(sampling)).encode()).hexdigest()


def sampled_pairs_path() -> str:
    """config/disabled_collisions.yaml of this package (source tree when available, else the installed share)."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(os.path.dirname(os.path.realpath(here)), "config", "disabled_collisions.yaml")
    if os.path.isdir(os.path.dirname(src)):
        return src
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("clair_lab_moveit_config"), "config", "disabled_collisions.yaml")


def with_disabled(srdf_base: str, pairs: list[tuple[str, str, str]]) -> str:
    root = ET.fromstring(srdf_base.split("?>", 1)[1] if srdf_base.startswith("<?xml") else srdf_base)
    for l1, l2, reason in pairs:
        _sub(root, "disable_collisions", link1=l1, link2=l2, reason=reason)
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def generate(out_dir: str, params_path: str | None = None,
             gazebo_paths: dict | None = None) -> dict[str, str]:
    """Write every MoveIt file. The SRDF gets the Adjacent pairs plus the sampled pairs of
    config/disabled_collisions.yaml when its key matches the current URDF and groups; otherwise only the Adjacent
    pairs and paths['collisions_sampled'] = 'no' (run `sample_collisions` with move_group up, then relaunch)."""
    p = gen.load_params(params_path)
    paths = dict(gazebo_paths or gen.generate(out_dir, params_path))
    with open(paths["urdf"], encoding="utf-8") as f:
        urdf = f.read()
    paths["urdf_mock"] = os.path.join(out_dir, "clair_lab_robots_mock.urdf")
    with open(paths["urdf_mock"], "w", encoding="utf-8") as f:
        f.write(mock_urdf(urdf))
    # controllers for mock hardware: same file with wall-clock time (the node-specific use_sim_time in the Gazebo
    # file would override a launch-level one)
    with open(paths["controllers"], encoding="utf-8") as f:
        ctrl = yaml.safe_load(f)
    ctrl["controller_manager"]["ros__parameters"]["use_sim_time"] = False
    paths["controllers_mock"] = os.path.join(out_dir, "controllers_mock.yaml")
    with open(paths["controllers_mock"], "w", encoding="utf-8") as f:
        yaml.safe_dump(ctrl, f, sort_keys=False)
    srdf_base = build_srdf(p)
    adj = [(a, b, "Adjacent") for a, b in adjacent_pairs(urdf)]
    paths["srdf_adjacent"] = os.path.join(out_dir, "clair_lab_adjacent.srdf")
    with open(paths["srdf_adjacent"], "w", encoding="utf-8") as f:
        f.write(with_disabled(srdf_base, adj))
    paths["collision_key"] = collision_key(urdf, srdf_base, p)
    pairs = list(adj)
    paths["collisions_sampled"] = "no"
    sp = sampled_pairs_path()
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        if doc.get("key") == paths["collision_key"]:
            pairs += [tuple(x) for x in doc.get("pairs", []) if x[2] != "Adjacent"]
            paths["collisions_sampled"] = "yes"
    paths["srdf"] = os.path.join(out_dir, "clair_lab.srdf")
    with open(paths["srdf"], "w", encoding="utf-8") as f:
        f.write(with_disabled(srdf_base, pairs))
    for name, doc in (("kinematics", kinematics_yaml(p)), ("joint_limits", joint_limits_yaml(p)),
                      ("pilz_cartesian_limits", cartesian_limits_yaml(p)), ("ompl_planning", ompl_yaml(p)),
                      ("moveit_controllers", moveit_controllers_yaml(p))):
        paths[name] = os.path.join(out_dir, f"{name}.yaml")
        with open(paths[name], "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/clair_lab_gen")
    ap.add_argument("--params", default=None)
    a = ap.parse_args(argv)
    for k, v in generate(a.out, a.params).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

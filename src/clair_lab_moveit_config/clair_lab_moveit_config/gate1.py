"""Gate 1 (run with clair_lab_moveit.launch.py up, mock hardware or Gazebo):

  - both planning groups exist (move_group answers for each);
  - per arm: PTP plans (and executions) to the named states, and PTP plans to n seeded reachable targets above table2;
  - rejected: a target inside table2, and an Actor target that would hit the Helper (the same target is accepted with
    the Helper moved away, so the rejection is the collision);
  - a LIN descent of moveit.gate1.lin_descent above a workspace corner.
Prints PASS/FAIL lines and a JSON summary; exit code 0 when everything passes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter

from clair_lab_gazebo import generate as gen
from clair_lab_moveit_config import generate_moveit as gm
from clair_lab_moveit_config.moveit_client import MoveItClient, down_rotation, make_pose

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def named_states(srdf_path: str) -> dict[str, tuple[str, list[str], list[float]]]:
    out = {}
    for gs in ET.parse(srdf_path).getroot().findall("group_state"):
        js = gs.findall("joint")
        out[gs.get("name")] = (gs.get("group"), [j.get("name") for j in js], [float(j.get("value")) for j in js])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-time", action="store_true", help="use_sim_time (Gazebo)")
    ap.add_argument("--gen-dir", default="/tmp/clair_lab_gen")
    a = ap.parse_args(argv)
    rclpy.init()
    node = Node("clair_lab_gate1", parameter_overrides=[Parameter("use_sim_time", value=a.sim_time)])
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    p = gen.load_params()
    m, g1, sk = p["moveit"], p["moveit"]["gate1"], p["skills"]
    r = gm.roles(p)
    gn = gm.group_names(p)
    mc = MoveItClient(node, m["planning_frame"])
    report("move_group services and execute action", mc.wait_ready(120.0))
    states = named_states(f"{a.gen_dir}/clair_lab.srdf")
    summary = {"plan_times": {}, "counts": {}}
    rot = down_rotation(sk["tool_yaw"])
    pt = g1["planning_time"]

    def go(state):
        group, names, vals = states[state]
        res = mc.plan_ptp(group, mc.joint_goal(names, vals), sk["ptp_velocity_scaling"], sk["ptp_acceleration_scaling"], pt)
        ok = res.ok and mc.execute(res.traj, 120.0)[0]
        return ok, res

    # groups and named states
    for state in ("helper_detect", "helper_home", "actor_home", "open", "closed", "open"):
        ok, res = go(state)
        report(f"PTP plan + execute to named state {state}", ok,
               f"{res.pipeline}/{res.planner}, planning {res.planning_time:.3f} s {res.message}")
    ok, _ = go("helper_detect")   # the Helper works from helper_detect

    # seeded reachable targets above table2, per arm: uniform over table2 and target_z, kept when a collision-free IK
    # solution exists (that is what 'reachable' means
    # here). The draw is inset by edge_inset from the table edges, where the walls stand: next to a wall a state can
    # be collision-free for IK yet invalid for the planner, which pads the robot links; every kept target must then plan
    rng = np.random.default_rng(g1["seed"])
    t2 = p["tables"]["table2"]
    (cx, cy), (sx, sy) = t2["center_xy"], t2["size_xy"]
    top = p["table_top_z"]
    for role in ("actor", "helper"):
        link = f"{r[role]['prefix']}tool0"
        targets, drawn = [], 0
        hx, hy = sx / 2 - g1["edge_inset"], sy / 2 - g1["edge_inset"]
        while len(targets) < g1["n_targets"] and drawn < 50 * g1["n_targets"]:
            drawn += 1
            xyz = (rng.uniform(cx - hx, cx + hx), rng.uniform(cy - hy, cy + hy),
                   top + rng.uniform(*g1["target_z"]))
            if mc.ik(gn[role], link, make_pose(xyz, rot)) is not None:
                targets.append(xyz)
        times, n_ok, fails = [], 0, []
        for xyz in targets:
            res = mc.plan_ptp_pose(gn[role], link, make_pose(xyz, rot), sk["ptp_velocity_scaling"],
                                   sk["ptp_acceleration_scaling"], pt, attempts=sk["plan_attempts"])
            n_ok += res.ok
            times.append(res.planning_time)
            if not res.ok:
                fails.append([round(v, 3) for v in xyz] + [res.message])
        summary["counts"][f"{role}_targets"] = [n_ok, len(targets), drawn]
        summary[f"{role}_target_failures"] = fails
        summary["plan_times"][f"{role}_targets"] = [round(float(np.mean(times)), 4), round(float(np.max(times)), 4)]
        report(f"{role}: PTP plans to {len(targets)} seeded reachable targets above table2",
               n_ok == len(targets) == g1["n_targets"],
               f"{n_ok}/{len(targets)} succeed ({drawn} drawn, the rest without collision-free IK), planning time "
               f"mean {np.mean(times):.3f} s, max {np.max(times):.3f} s")

    # rejected: inside table2
    ws = p["workspace"]
    xc, yc = np.mean(ws["x"]), np.mean(ws["y"])
    res = mc.plan_ptp(gn["actor"], mc.pose_goal(f"{r['actor']['prefix']}tool0", make_pose((xc, yc, top - 0.05), rot)),
                      sk["ptp_velocity_scaling"], sk["ptp_acceleration_scaling"], pt)
    report("actor: target inside table2 is rejected", not res.ok, f"error code {res.error_code}")

    # rejected: a target that would hit the other arm. The arms' reach overlaps near the midpoint of the two bases:
    # the Actor parks its tool0 there, then the same point is requested for the Helper (rejected); with the Actor back
    # home the Helper's request is accepted, so the rejection was the collision.
    hp, apf = r["helper"]["prefix"], r["actor"]["prefix"]
    # candidate points on the segment between the two bases (the only region both arms reach), first one where each
    # arm alone has a collision-free IK solution
    go("helper_home")
    go("actor_home")
    hb, ab = np.array(r["helper"]["xyz"][:2]), np.array(r["actor"]["xyz"][:2])
    shared = None
    for frac in g1["shared_fractions"]:
        for zz in g1["shared_heights"]:
            q = hb + frac * (ab - hb)
            cand = (float(q[0]), float(q[1]), top + zz)
            if all(mc.ik(gn[role], f"{r[role]['prefix']}tool0", make_pose(cand, rot)) is not None
                   for role in ("helper", "actor")):
                shared = cand
                break
        if shared:
            break
    if shared is None:
        report("a point both arms reach", False, "none of the candidates")
    else:
        res = mc.plan_ptp_pose(gn["actor"], f"{apf}tool0", make_pose(shared, rot), sk["ptp_velocity_scaling"],
                               sk["ptp_acceleration_scaling"], pt, attempts=sk["plan_attempts"])
        ok = res.ok and mc.execute(res.traj, 120.0)[0]
        report("actor: tool0 to a point both arms reach", ok, f"({shared[0]:.3f}, {shared[1]:.3f}, {shared[2]:.3f})")
        res = mc.plan_ptp_pose(gn["helper"], f"{hp}tool0", make_pose(shared, rot), sk["ptp_velocity_scaling"],
                               sk["ptp_acceleration_scaling"], pt, attempts=sk["plan_attempts"])
        report("helper: same point, occupied by the Actor, is rejected", ok and not res.ok,
               f"error code {res.error_code} {res.message}")
        go("actor_home")
        res = mc.plan_ptp_pose(gn["helper"], f"{hp}tool0", make_pose(shared, rot), sk["ptp_velocity_scaling"],
                               sk["ptp_acceleration_scaling"], pt, attempts=sk["plan_attempts"])
        report("helper: same point accepted with the Actor at home (rejection was the collision)", res.ok,
               f"{res.pipeline}/{res.planner} error code {res.error_code}")
    go("helper_detect")

    # LIN descent above a workspace corner
    x1, y1 = ws["x"][1], ws["y"][1]
    z_hi = top + sk["hover_height"] + p["actor_gripper"]["tcp_grasp_xyz"][2] + g1["lin_descent"]
    res = mc.plan_ptp(gn["actor"], mc.pose_goal(f"{apf}tool0", make_pose((x1, y1, z_hi), rot)),
                      sk["ptp_velocity_scaling"], sk["ptp_acceleration_scaling"], pt)
    ok = res.ok and mc.execute(res.traj, 120.0)[0]
    report("actor: PTP to above the workspace corner (x1, y1)", ok, f"tool0 z = {z_hi:.3f}")
    t0 = time.monotonic()
    res = mc.plan_lin(gn["actor"], mc.pose_goal(f"{apf}tool0", make_pose((x1, y1, z_hi - g1["lin_descent"]), rot)),
                      sk["lin_velocity_scaling"], sk["lin_acceleration_scaling"], pt)
    ok2 = res.ok and mc.execute(res.traj, 120.0)[0]
    summary["plan_times"]["lin"] = round(res.planning_time, 4)
    report(f"actor: LIN descent of {g1['lin_descent']} m", ok2,
           f"planning {res.planning_time:.3f} s, {len(res.traj.joint_trajectory.points) if res.traj else 0} points, "
           f"{time.monotonic() - t0:.1f} s wall incl. execution {res.message}")
    go("actor_home")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    summary["passed"], summary["failed"] = len(RESULTS) - n_fail, n_fail
    print("GATE1_SUMMARY " + json.dumps(summary))
    print(f"{len(RESULTS) - n_fail} passed, {n_fail} failed")
    ex.shutdown()
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

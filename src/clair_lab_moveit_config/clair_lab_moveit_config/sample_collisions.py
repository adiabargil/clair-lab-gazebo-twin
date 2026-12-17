"""Disabled collision pairs by sampling, through move_group's /check_state_validity (MoveIt's own FCL checker on the
same URDF and collision meshes as planning).

Run with clair_lab_moveit.launch.py up (mock hardware; the SRDF then has the Adjacent pairs only). For
moveit.collision_trials seeded random states (every arm and finger joint uniform within its URDF limits) it records
which robot link pairs are in contact. Result, written to config/disabled_collisions.yaml of this package:
  Adjacent  links joined by one joint (from the URDF; always disabled)
  Always    in contact in >= moveit.collision_min_fraction of the samples
  Never     never in contact in any sample, and both links on the SAME arm (with its gripper or camera). Pairs between
            the two arms are never disabled: random joint samples rarely bring the arms together, so 'never seen' does
            not mean 'cannot collide' there.
Pairs in contact at the start configurations ('Default' in the Setup Assistant) are listed but not disabled.
The file carries the key of the URDF geometry and groups; generate_moveit uses it only while the key matches.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
import yaml
from moveit_msgs.srv import GetStateValidity
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from clair_lab_gazebo import generate as gen
from clair_lab_moveit_config import generate_moveit as gm
from clair_lab_moveit_config.moveit_client import wait


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", default="/tmp/clair_lab_gen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: config/disabled_collisions.yaml of this package")
    a = ap.parse_args(argv)
    p = gen.load_params()
    m = p["moveit"]
    gpaths = gm.generate(a.gen_dir)
    with open(gpaths["urdf"], encoding="utf-8") as f:
        urdf = f.read()
    root = gm._strip_urdf(urdf)
    links = sorted(l.get("name") for l in root.findall("link") if l.find("collision") is not None)
    joints = [(j.get("name"), float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
              for j in root.findall("joint") if j.get("type") in ("revolute", "prismatic")]
    adj = set(gm.adjacent_pairs(urdf))
    r = gm.roles(p)
    prefixes = (r["helper"]["prefix"], r["actor"]["prefix"])

    def owner(link):
        return next((q for q in prefixes if link.startswith(q)), None)

    rclpy.init()
    node = Node("clair_lab_sample_collisions")
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    cli = node.create_client(GetStateValidity, "/check_state_validity")
    if not cli.wait_for_service(timeout_sec=120.0):
        print("/check_state_validity not available", file=sys.stderr)
        sys.exit(1)

    def contacts(names, values) -> set[tuple[str, str]]:
        req = GetStateValidity.Request()
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = [float(v) for v in values]
        fut = cli.call_async(req)
        if not wait(fut, 30.0):
            raise RuntimeError("check_state_validity timed out")
        out = set()
        for c in fut.result().contacts:
            a_, b_ = c.contact_body_1, c.contact_body_2
            if c.body_type_1 == c.ROBOT_LINK and c.body_type_2 == c.ROBOT_LINK:
                out.add(tuple(sorted((a_, b_))))
        return out

    # start configurations ('Default', reported only)
    start = {}
    for role in ("helper", "actor"):
        start.update(dict(zip(gm.arm_joints(r[role]["prefix"]), r[role]["initial_joints"])))
    for jn in gm.gripper_joints(p):
        start[jn] = p["actor_gripper"]["open"]
    default = contacts(list(start), list(start.values()))

    rng = np.random.default_rng(a.seed)
    names = [j[0] for j in joints]
    lo = np.array([j[1] for j in joints])
    hi = np.array([j[2] for j in joints])
    n = int(m["collision_trials"])
    count: dict[tuple[str, str], int] = {}
    t0 = time.monotonic()
    for k in range(n):
        for pair in contacts(names, rng.uniform(lo, hi)):
            count[pair] = count.get(pair, 0) + 1
        if (k + 1) % 2000 == 0:
            print(f"{k + 1}/{n} samples, {time.monotonic() - t0:.0f} s", flush=True)
    pairs = []
    for a_, b_ in sorted(adj):
        pairs.append([a_, b_, "Adjacent"])
    always = never = cross_kept = 0
    for a_, b_ in itertools.combinations(links, 2):
        pr = (a_, b_)
        if pr in adj:
            continue
        c = count.get(pr, 0)
        if c >= m["collision_min_fraction"] * n:
            pairs.append([a_, b_, "Always"])
            always += 1
        elif c == 0:
            if owner(a_) == owner(b_):
                pairs.append([a_, b_, "Never"])
                never += 1
            else:
                cross_kept += 1
    srdf_base = gm.build_srdf(p)
    doc = {"key": gm.collision_key(urdf, srdf_base, p), "trials": n, "seed": a.seed,
           "min_collision_fraction": m["collision_min_fraction"],
           "counts": {"Adjacent": len(adj), "Always": always, "Never": never,
                      "cross_arm_never_seen_kept_enabled": cross_kept,
                      "pairs_seen_in_contact": len(count), "links_with_geometry": len(links)},
           "default_pairs_in_contact_not_disabled": [list(x) for x in sorted(default)],
           "seconds": round(time.monotonic() - t0, 1),
           "pairs": pairs}
    out = a.out or gm.sampled_pairs_path()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Generated by `ros2 run clair_lab_moveit_config sample_collisions` (see its docstring). Do not edit.\n")
        yaml.safe_dump(doc, f, sort_keys=False)
    print(yaml.safe_dump({k: v for k, v in doc.items() if k != "pairs"}, sort_keys=False))
    print(f"written: {out}")
    ex.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

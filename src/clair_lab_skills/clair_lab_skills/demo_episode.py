"""Scripted episode: reset (M cubes, D non-zero) -> /helper/detect -> /helper/measure_ref ->
Actor probes the detected positions in the order given -> pick and place of the first occupied one -> ground truth.
Prints one JSON line per step (skill, request, response, wall and sim time). Exit code 0 when every step is ok
(Gate 4). A failed reset is retried once (a Gazebo world service can time out under load, as in Gate 3) and the retry
is printed. Probes that find no cube are valid results: with D non-zero the stored positions can miss every cube, and
the pick and place step is then skipped and printed as skipped, which is not a failure.

  ros2 run clair_lab_skills demo_episode --seed S
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter

from clair_lab_gazebo import generate as gen
from clair_lab_interfaces.srv import Detect, GetGroundTruth, MeasureRef, PickPlace, Probe, ResetEpisode
from clair_lab_moveit_config.moveit_client import wait
from clair_lab_skills.gate3 import sample_cubes, sample_dev


def _fields(msg) -> dict:
    out = {}
    for k in msg.get_fields_and_field_types():
        v = getattr(msg, k)
        if hasattr(v, "get_fields_and_field_types"):
            v = _fields(v)
        elif isinstance(v, (list, tuple)) or type(v).__name__ == "array":
            v = [(_fields(e) if hasattr(e, "get_fields_and_field_types") else e) for e in v]
        out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(argv)
    rclpy.init()
    node = Node("clair_lab_demo_episode", parameter_overrides=[Parameter("use_sim_time", value=True)])
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    p = gen.load_params()
    demo = p["skills"]["demo"]
    g3 = p["skills"]["gate3"]
    rng = np.random.default_rng(a.seed)
    cubes = sample_cubes(rng, p, demo["m"], g3["inset"])
    dev = sample_dev(rng, g3)
    all_ok = True
    clis = {}

    def step(skill, srv, name, req, timeout=600.0):
        nonlocal all_ok
        if name not in clis:
            clis[name] = node.create_client(srv, name)
        cli = clis[name]
        cli.wait_for_service(timeout_sec=120.0)
        t0, s0 = time.monotonic(), node.get_clock().now().nanoseconds
        fut = cli.call_async(req)
        r = fut.result() if wait(fut, timeout) else None
        ok = r is not None and getattr(r, "ok", False)
        all_ok &= ok
        print(json.dumps({"seed": a.seed, "skill": skill, "request": _fields(req),
                          "response": None if r is None else _fields(r), "wall_s": round(time.monotonic() - t0, 3),
                          "sim_s": round((node.get_clock().now().nanoseconds - s0) / 1e9, 3)},
                         default=float), flush=True)
        return r

    reset_req = ResetEpisode.Request(cube_x=[c[0] for c in cubes], cube_y=[c[1] for c in cubes], dev_x=dev[0],
                                     dev_y=dev[1], dev_yaw=dev[2])
    ok_before = all_ok
    r = step("reset_episode", ResetEpisode, "/clair_lab/reset_episode", reset_req)
    if r is None or not r.ok:
        all_ok = ok_before
        print(json.dumps({"seed": a.seed, "skill": "reset_retry", "message": None if r is None else r.message}),
              flush=True)
        step("reset_episode", ResetEpisode, "/clair_lab/reset_episode", reset_req)
    det = step("detect", Detect, "/helper/detect", Detect.Request())
    step("measure_ref", MeasureRef, "/helper/measure_ref", MeasureRef.Request(use_last_image=True))
    target = None
    for x, y in zip(det.x if det else [], det.y if det else []):
        r = step("probe", Probe, "/actor/probe", Probe.Request(x=float(x), y=float(y)))
        if r is not None and r.ok and r.occupied:
            target = (x, y)
            break
    if target is None:
        print(json.dumps({"seed": a.seed, "skill": "pick_place", "skipped": "no occupied probe"}), flush=True)
    else:
        step("pick_place", PickPlace, "/actor/pick_place", PickPlace.Request(x=float(target[0]), y=float(target[1])))
    step("ground_truth", GetGroundTruth, "/clair_lab/get_ground_truth", GetGroundTruth.Request())
    print(json.dumps({"seed": a.seed, "episode_ok": bool(all_ok)}), flush=True)
    ex.shutdown()
    rclpy.shutdown()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

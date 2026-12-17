"""Gate 2 (skills node up; mock hardware or Gazebo):
  - every service exists and answers;
  - bad inputs (outside table2, NaN) give ok = false;
  - the stored-chain mapping used by /helper/detect and /helper/measure_ref equals D . (true-chain point) to 1e-9 m on
    a synthetic camera point, with the transforms read from TF (with --publish-d the D frame is published here, for
    mock hardware where clair_lab_world does not run).
Exit code 0 when everything passes.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import StaticTransformBroadcaster

from clair_lab_gazebo import generate as gen
from clair_lab_interfaces.srv import Detect, MeasureRef, PickPlace, Probe
from clair_lab_moveit_config import generate_moveit as gm
from clair_lab_moveit_config.moveit_client import wait
from clair_lab_skills import perception as pc
from clair_lab_skills.skills_node import tf_matrix

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-time", action="store_true")
    ap.add_argument("--publish-d", default="0.03,-0.02,0.05", help="dx,dy,dyaw to publish as helper_base_stored "
                                                                 "(empty: read the one clair_lab_world publishes)")
    a = ap.parse_args(argv)
    rclpy.init()
    node = Node("clair_lab_gate2", parameter_overrides=[Parameter("use_sim_time", value=a.sim_time)])
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    p = gen.load_params()
    hp = gm.roles(p)["helper"]["prefix"]
    t2 = p["tables"]["table2"]
    (cx, cy), (sx, sy) = t2["center_xy"], t2["size_xy"]
    ws = p["workspace"]
    xc, yc = float(np.mean(ws["x"])), float(np.mean(ws["y"]))

    def call(srv, name, req, timeout):
        cli = node.create_client(srv, name)
        if not cli.wait_for_service(timeout_sec=60.0):
            return None
        fut = cli.call_async(req)
        return fut.result() if wait(fut, timeout) else None

    # services exist and answer
    tmo = p["skills"]["service_timeout_s"] * 2
    for srv, name, req in ((Detect, "/helper/detect", Detect.Request()),
                           (MeasureRef, "/helper/measure_ref", MeasureRef.Request(use_last_image=True)),
                           (Probe, "/actor/probe", Probe.Request(x=xc, y=yc)),
                           (PickPlace, "/actor/pick_place", PickPlace.Request(x=xc, y=yc))):
        r = call(srv, name, req, tmo)
        report(f"{name} answers", r is not None, "no answer" if r is None else f"ok={r.ok}: {r.message}")
    # bad inputs
    outside = (cx + sx / 2 + 0.1, cy)
    for srv, name in ((Probe, "/actor/probe"), (PickPlace, "/actor/pick_place")):
        for label, (x, y) in (("outside table2", outside), ("NaN", (math.nan, yc)), ("inf", (xc, math.inf))):
            r = call(srv, name, srv.Request(x=float(x), y=float(y)), 30.0)
            report(f"{name} rejects {label}", r is not None and not r.ok,
                   "no answer" if r is None else f"ok={r.ok}: {r.message}")

    # stored chain = D . true chain, from TF
    from tf2_ros import Buffer, TransformListener
    from rclpy.time import Time
    buf = Buffer()
    TransformListener(buf, node)
    if a.publish_d:
        dx, dy, dyaw = (float(v) for v in a.publish_d.split(","))
        br = StaticTransformBroadcaster(node)
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "world", "helper_base_stored"
        t.transform.translation.x, t.transform.translation.y = dx, dy
        t.transform.rotation.z, t.transform.rotation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
        br.sendTransform(t)

    def look(parent, child):
        end = time.monotonic() + 30.0
        while time.monotonic() < end:
            if buf.can_transform(parent, child, Time()):
                return tf_matrix(buf.lookup_transform(parent, child, Time()))
            time.sleep(0.05)
        return None

    hb = f"{hp}base"
    t_hb_c, t_w_hb, d = look(hb, f"{hp}camera_optical_frame"), look("world", hb), look("world", "helper_base_stored")
    if any(m is None for m in (t_hb_c, t_w_hb, d)):
        report("stored chain = D . true point (TF)", False, "missing TF")
    else:
        rng = np.random.default_rng(2)
        worst = 0.0
        for _ in range(50):
            pcam = np.append(rng.uniform([-0.3, -0.2, 0.4], [0.3, 0.2, 0.9]), 1.0)
            f = pc.Frame(np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.float32), pc.Intrinsics(1, 1, 0, 0),
                         t_hb_c, t_w_hb, d)
            stored, true = f.t_stored @ pcam, f.t_true @ pcam
            worst = max(worst, float(np.max(np.abs(stored - d @ np.linalg.inv(t_w_hb) @ true))))
        report("stored chain = D . true point (TF, 50 synthetic points)", worst < 1e-9, f"max residual {worst:.1e} m, "
               f"D = ({d[0, 3]:.4f}, {d[1, 3]:.4f}, {math.atan2(d[1, 0], d[0, 0]):.4f})")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"{len(RESULTS) - n_fail} passed, {n_fail} failed")
    ex.shutdown()
    rclpy.shutdown()
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

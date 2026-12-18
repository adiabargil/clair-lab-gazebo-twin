"""Gate 3: the skills in Gazebo (cell, MoveIt and skills node up). Every random choice is seeded.

  --probe    10 points on a cube and 10 empty points (>= gate3.empty_clearance from every cube), D non-zero:
             correct occupied/empty, stop_height statistics, cubes moved by more than skills.probe_cube_moved_tol
  --pick     n attempts on single cubes at seeded positions in the workspace (tag inset rule respected)
  --detect   n resets with M = 2..5 cubes and different D: per-cube true-chain error, miss rate, stored = D . true;
             tag centres (true chain) and the share of frames with each tag found, occlusions listed
  --all      everything
Writes one JSON line per measurement to --out (default ~/clair_lab_gate3_<time>.jsonl) and a summary at the end.
Collision (always): contact sensors on the Actor's arm links and fingers; any contact with something other than a
cube is listed as a collision. The smallest Helper-Actor capsule gap over the run is sampled from TF.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter

from clair_lab_gazebo import generate as gen
from std_srvs.srv import Trigger

from clair_lab_interfaces.srv import Detect, GetGroundTruth, MeasureRef, PickPlace, Probe, ResetEpisode
from clair_lab_moveit_config.moveit_client import wait


class Runner:
    def __init__(self, node: Node, p: dict, out):
        self.node, self.p, self.out = node, p, out
        self.cli = {}
        self.reset_retries: list[str] = []

    def call(self, srv, name, req, timeout=600.0):
        if name not in self.cli:
            self.cli[name] = self.node.create_client(srv, name)
        cli = self.cli[name]
        if not cli.wait_for_service(timeout_sec=120.0):
            raise RuntimeError(f"{name} not available")
        t0 = time.monotonic()
        fut = cli.call_async(req)
        if not wait(fut, timeout):
            raise RuntimeError(f"{name} timed out")
        return fut.result(), time.monotonic() - t0

    def log(self, **kw):
        self.out.write(json.dumps(kw) + "\n")
        self.out.flush()
        print(json.dumps(kw), flush=True)

    def reset(self, cubes, dev):
        req = ResetEpisode.Request(cube_x=[float(c[0]) for c in cubes], cube_y=[float(c[1]) for c in cubes],
                                   dev_x=float(dev[0]), dev_y=float(dev[1]), dev_yaw=float(dev[2]))
        # the reset's own joint move is not collision-checked: bring the Actor home through MoveIt first (the skills
        # leave it where they ended when skills.actor_home_after is false)
        h, _ = self.call(Trigger, "/actor/home", Trigger.Request())
        if not h.success:
            self.log(test="home_failed", message=h.message)
        r, dt = self.call(ResetEpisode, "/clair_lab/reset_episode", req)
        if not r.ok:   # one retry: a Gazebo world service can time out under load; every retry is counted
            self.reset_retries.append(r.message)
            self.log(test="reset_retry", message=r.message)
            r, dt = self.call(ResetEpisode, "/clair_lab/reset_episode", req)
            if not r.ok:
                raise RuntimeError(f"reset failed twice: {r.message}")
        return dt

    def truth(self):
        r, _ = self.call(GetGroundTruth, "/clair_lab/get_ground_truth", GetGroundTruth.Request())
        return {n: (ps.position.x, ps.position.y) for n, ps in zip(r.cube_names, r.cube_poses)}


class Monitor:
    """Collision log for the whole run: every contact of an Actor arm link or finger (Gazebo contact sensors) whose
    other body is not a cube is a collision; and the smallest Helper-Actor gap from TF, sampled every
    gate3.monitor_period_s (capsules of checks.link_radius around the UR link centrelines, as check_setup
    --clearance)."""

    def __init__(self, node: Node, p: dict):
        from ros_gz_interfaces.msg import Contacts
        from tf2_ros import Buffer, TransformListener
        self.node, self.p = node, p
        self.lock = threading.Lock()
        self.collisions: dict[tuple[str, str], int] = {}
        self.first: dict[tuple[str, str], str] = {}   # wall clock of the first contact, to match the skills log
        self.cube_contacts = 0
        self.min_gap = (math.inf, None)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, node, spin_thread=False)
        sk = p["skills"]
        for t in (sk["probe_contact_topic"], sk["arm_contact_topic"]):
            node.create_subscription(Contacts, t, self._on_contacts, 50)
        node.create_timer(sk["gate3"]["monitor_period_s"], self._sample)
        from clair_lab_moveit_config import generate_moveit as gm
        r = gm.roles(p)
        self.prefixes = (r["helper"]["prefix"], r["actor"]["prefix"])

    def _on_contacts(self, msg):
        with self.lock:
            for c in msg.contacts:
                a, b = c.collision1.name, c.collision2.name
                own, other = (a, b) if "::" + self.prefixes[1] in a else (b, a)
                if other.startswith("cube_"):
                    self.cube_contacts += 1
                    continue
                key = (own.split("::")[1] if "::" in own else own, "::".join(other.split("::")[:2]))
                self.collisions[key] = self.collisions.get(key, 0) + 1
                self.first.setdefault(key, time.strftime("%H:%M:%S"))

    def _chain(self, prefix):
        from rclpy.time import Time
        from clair_lab_gazebo.check_setup import UR_LINKS
        pts = []
        for link in UR_LINKS:
            try:
                t = self.tf.lookup_transform("world", prefix + link, Time()).transform.translation
            except Exception:  # noqa: BLE001 - TF not ready yet
                return None
            pts.append(np.array([t.x, t.y, t.z]))
        return list(zip(pts[:-1], pts[1:]))

    def _sample(self):
        from clair_lab_gazebo.check_setup import _seg_dist
        h, a = self._chain(self.prefixes[0]), self._chain(self.prefixes[1])
        if h is None or a is None:
            return
        d = min(_seg_dist(p, q, u, v, n=11) for p, q in h for u, v in a) - 2 * self.p["checks"]["link_radius"]
        with self.lock:
            if d < self.min_gap[0]:
                self.min_gap = (d, time.strftime("%H:%M:%S"))

    def result(self) -> dict:
        with self.lock:
            return {"collisions": [[k[0], k[1], n, self.first[k]] for k, n in sorted(self.collisions.items())],
                    "cube_contact_messages": self.cube_contacts,
                    "min_helper_actor_gap_m": round(self.min_gap[0], 4), "min_gap_at": self.min_gap[1],
                    "min_clearance_m": self.p["checks"]["min_clearance"]}


def sample_cubes(rng, p, m, inset):
    (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
    sp = p["min_object_spacing"]
    while True:
        pts = []
        for _ in range(1000):
            q = (rng.uniform(x0 + inset, x1 - inset), rng.uniform(y0 + inset, y1 - inset))
            if all(math.hypot(q[0] - a, q[1] - b) >= sp for a, b in pts):
                pts.append(q)
                if len(pts) == m:
                    return pts


def sample_dev(rng, g3):
    return (rng.uniform(-g3["dev_xy_max"], g3["dev_xy_max"]), rng.uniform(-g3["dev_xy_max"], g3["dev_xy_max"]),
            rng.uniform(-g3["dev_yaw_max"], g3["dev_yaw_max"]))


def run_probe(R: Runner, rng, g3, summary):
    p, s = R.p, R.p["skills"]
    rows = []
    n_each = g3["n_probe_each"]
    for i in range(n_each):
        cubes = sample_cubes(rng, p, g3["probe_cubes"], g3["inset"])
        dev = sample_dev(rng, g3)
        R.reset(cubes, dev)
        # one point on a cube (within the core probe footprint of the centre) and one empty point
        c = cubes[int(rng.integers(len(cubes)))]
        j = g3["on_cube_jitter"]
        on = (c[0] + rng.uniform(-j, j), c[1] + rng.uniform(-j, j))
        (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
        while True:
            e = (rng.uniform(x0, x1), rng.uniform(y0, y1))
            if min(math.hypot(e[0] - a, e[1] - b) for a, b in cubes) >= g3["empty_clearance"]:
                break
        for label, q in (("on_cube", on), ("empty", e)):
            r, dt = R.call(Probe, "/actor/probe", Probe.Request(x=float(q[0]), y=float(q[1])))
            want = label == "on_cube"
            row = dict(test="probe", i=i, label=label, x=q[0], y=q[1], dev=dev, ok=r.ok, occupied=r.occupied,
                       correct=bool(r.ok and r.occupied == want), stop_height=r.stop_height, contact=r.contact,
                       contact_with=r.contact_with, cube_shift=r.cube_shift, wall_s=dt, message=r.message)
            rows.append(row)
            R.log(**row)
    for label in ("on_cube", "empty"):
        hs = [r["stop_height"] for r in rows if r["label"] == label and r["ok"]]
        summary[f"probe_{label}_stop_height_mean_sd"] = [float(np.mean(hs)) if hs else None,
                                                         float(np.std(hs)) if hs else None]
    summary["probe_correct"] = [sum(r["correct"] for r in rows), len(rows)]
    summary["probe_cube_moved"] = [(r["i"], r["label"], r["cube_shift"]) for r in rows
                                   if r["cube_shift"] == r["cube_shift"] and r["cube_shift"] > s["probe_cube_moved_tol"]]
    summary["probe_wall_s_mean"] = float(np.mean([r["wall_s"] for r in rows]))
    summary["probe_contact_partners"] = sorted({r["contact_with"] for r in rows if r["contact"]})


def run_pick(R: Runner, rng, g3, summary):
    p = R.p
    rows = []
    for i in range(g3["n_pick"]):
        cube = sample_cubes(rng, p, 1, g3["inset"])
        dev = sample_dev(rng, g3)
        R.reset(cube, dev)
        r, dt = R.call(PickPlace, "/actor/pick_place", PickPlace.Request(x=float(cube[0][0]), y=float(cube[0][1])))
        row = dict(test="pick", i=i, x=cube[0][0], y=cube[0][1], ok=r.ok, grasped=r.grasped, delivered=r.delivered,
                   delivered_index=r.delivered_index, wall_s=dt, message=r.message)
        rows.append(row)
        R.log(**row)
    summary["pick_delivered"] = [sum(r["delivered"] for r in rows), len(rows)]
    summary["pick_wall_s_mean"] = float(np.mean([r["wall_s"] for r in rows]))
    summary["pick_failures"] = [(r["i"], r["message"]) for r in rows if not r["delivered"]]


def run_detect(R: Runner, rng, g3, summary):
    p = R.p
    errs, n_cubes, n_found, stored_res, tag_err = [], 0, 0, [], {}
    evec, tag_vec, n_false, n_det = [], {}, 0, 0
    tag_found = {}
    occl = []
    for i in range(g3["n_detect"]):
        m = int(rng.integers(g3["detect_m"][0], g3["detect_m"][1] + 1))
        cubes = sample_cubes(rng, p, m, g3["inset"])
        dev = sample_dev(rng, g3)
        R.reset(cubes, dev)
        gt = R.truth()
        r, dt = R.call(Detect, "/helper/detect", Detect.Request())
        if not r.ok:
            R.log(test="detect", i=i, ok=False, message=r.message)
            continue
        d = np.array([[math.cos(dev[2]), -math.sin(dev[2]), dev[0]], [math.sin(dev[2]), math.cos(dev[2]), dev[1]],
                      [0, 0, 1.0]])
        meas_true = list(zip(r.x_true, r.y_true))
        n_det += len(meas_true)
        n_false += sum(1 for mx, my in meas_true
                       if min(math.hypot(mx - gx, my - gy) for gx, gy in gt.values()) >= g3["match_radius"])
        per = []
        for name, (gx, gy) in sorted(gt.items()):
            n_cubes += 1
            if not meas_true:
                per.append((name, None))
                continue
            j = int(np.argmin([math.hypot(mx - gx, my - gy) for mx, my in meas_true]))
            e = math.hypot(meas_true[j][0] - gx, meas_true[j][1] - gy)
            if e < g3["match_radius"]:
                n_found += 1
                errs.append(e)
                evec.append((meas_true[j][0] - gx, meas_true[j][1] - gy))
                exp = d @ np.array([meas_true[j][0], meas_true[j][1], 1.0])
                stored_res.append(math.hypot(r.x[j] - exp[0], r.y[j] - exp[1]))
                per.append((name, e))
            else:
                per.append((name, None))
        tr, _ = R.call(MeasureRef, "/helper/measure_ref", MeasureRef.Request(use_last_image=True))
        tags = []
        if tr.ok:
            for tid, f, xt, yt, ref in zip(tr.ids, tr.found, tr.x_true, tr.y_true, p["reference_points"]):
                tag_found.setdefault(tid, []).append(bool(f))
                if f:
                    tag_err.setdefault(tid, []).append(math.hypot(xt - ref["xy"][0], yt - ref["xy"][1]))
                    tag_vec.setdefault(tid, []).append((xt - ref["xy"][0], yt - ref["xy"][1]))
                else:
                    near = min(cubes, key=lambda c: math.hypot(c[0] - ref["xy"][0], c[1] - ref["xy"][1]))
                    occl.append(dict(frame=i, tag=tid, nearest_cube=near,
                                     distance=math.hypot(near[0] - ref["xy"][0], near[1] - ref["xy"][1])))
                tags.append((tid, bool(f)))
        R.log(test="detect", i=i, ok=True, m=m, dev=dev, cubes=cubes, per_cube_error=per, n_detected=len(r.x),
              tags=tags, wall_s=dt)
    summary["detect_error_mean_sd_max_mm"] = ([1000 * float(np.mean(errs)), 1000 * float(np.std(errs)),
                                               1000 * float(np.max(errs))] if errs else None)
    if evec:
        ev = 1000 * np.array(evec)
        summary["detect_error_xy_bias_mm"] = ev.mean(0).round(2).tolist()
        summary["detect_error_xy_sd_mm"] = ev.std(0).round(2).tolist()
    summary["detect_false_positives"] = [n_false, n_det]
    summary["detect_miss_rate"] = [n_cubes - n_found, n_cubes]
    summary["detect_stored_residual_max_m"] = float(max(stored_res)) if stored_res else None
    summary["tag_error_mean_max_mm"] = {t: [1000 * float(np.mean(v)), 1000 * float(np.max(v))]
                                        for t, v in tag_err.items()}
    summary["tag_error_xy_bias_sd_mm"] = {t: [(1000 * np.array(v)).mean(0).round(2).tolist(),
                                              (1000 * np.array(v)).std(0).round(2).tolist()]
                                          for t, v in tag_vec.items()}
    summary["tag_found_share"] = {t: [sum(v), len(v)] for t, v in tag_found.items()}
    summary["tag_not_found"] = occl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for f in ("probe", "pick", "detect", "all"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--short", action="store_true",
                    help="smoke version: 2 probes (1 on a cube, 1 empty), 1 pick and place, 1 detect + measure_ref")
    ap.add_argument("--out", default=os.path.expanduser(f"~/clair_lab_gate3_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"))
    a = ap.parse_args(argv)
    rclpy.init()
    node = Node("clair_lab_gate3", parameter_overrides=[Parameter("use_sim_time", value=True)])
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    p = gen.load_params()
    g3 = dict(p["skills"]["gate3"])
    if a.short:
        g3.update(n_probe_each=1, n_pick=1, n_detect=1)
        if not (a.probe or a.pick or a.detect):
            a.all = True   # --short alone runs every part
    summary = {"seed": g3["seed"], "short": a.short}
    mon = Monitor(node, p)
    with open(a.out, "w", encoding="utf-8") as out:
        R = Runner(node, p, out)
        if a.all or a.probe:
            run_probe(R, np.random.default_rng(g3["seed"]), g3, summary)
        if a.all or a.pick:
            run_pick(R, np.random.default_rng(g3["seed"] + 1), g3, summary)
        if a.all or a.detect:
            run_detect(R, np.random.default_rng(g3["seed"] + 2), g3, summary)
        summary["reset_retries"] = R.reset_retries
        summary["collision"] = mon.result()
        c = summary["collision"]
        summary["collision"]["pass"] = (not c["collisions"]) and c["min_helper_actor_gap_m"] >= c["min_clearance_m"]
        R.log(test="summary", **summary)
    checks = {"collision": summary["collision"]["pass"]}
    if "probe_correct" in summary:
        checks["probe"] = summary["probe_correct"][0] == summary["probe_correct"][1]
    if "pick_delivered" in summary:
        n_ok, n = summary["pick_delivered"]
        checks["pick"] = n_ok >= math.ceil(g3["pick_min_share"] * n)
    if "detect_miss_rate" in summary:
        checks["detect"] = (summary["detect_stored_residual_max_m"] is not None
                            and summary["detect_stored_residual_max_m"] < g3["stored_tol"])
    print("GATE3_SUMMARY " + json.dumps(summary))
    print("GATE3_CHECKS " + json.dumps(checks), flush=True)
    code = 0 if all(checks.values()) else 1
    try:
        ex.shutdown(timeout_sec=5.0)
        rclpy.shutdown()
    finally:
        # the result is decided; rclpy can abort in C++ while the spin thread winds down ("terminate called without
        # an active exception", seen on a CI runner), which must not change the exit code
        os._exit(code)


if __name__ == "__main__":
    main()

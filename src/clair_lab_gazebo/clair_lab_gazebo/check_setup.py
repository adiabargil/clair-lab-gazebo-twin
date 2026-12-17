"""Check the running CLAIR lab twin and print a PASS/FAIL table.

  check_setup                 frames, joint states, camera topics, what the camera sees at its start pose
  check_setup --move          also sends one trajectory to each arm and to the gripper and checks the final error
  check_setup --services      also tests the clair_lab_world services: two reset_episode calls with different cubes
                              and D, ground truth, stored-base TF, start configurations and camera chains after each
  check_setup --clearance     also moves the Actor over the workspace corners and the goal (hover and grasp height)
                              and checks from TF that the Helper, at its start configuration, keeps out of the
                              workspace and clear of the Actor
  check_setup --tags          also resets an episode with five cubes and checks, in ONE image from the Helper start,
                              that both AprilTags are detected (ids, centres vs p_ref) and that every cube is found
  check_setup --cube=X,Y      also finds the spawned cube in the image (colour threshold + depth), maps it to world
                              through the true Helper chain and through the stored one (helper_base_stored = D),
                              and compares with the spawn position: true ~ (X, Y), stored ~ D . (X, Y)
Run with the launch file up (same ROS_DOMAIN_ID). Uses only numpy and standard ROS 2 Humble messages.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from clair_lab_gazebo import generate as gen

RESULTS: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def tf_matrix(t) -> np.ndarray:
    q = t.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r
    tr = t.transform.translation
    m[:3, 3] = (tr.x, tr.y, tr.z)
    return m


def yaw_of(m: np.ndarray) -> float:
    return math.atan2(m[1, 0], m[0, 0])


def ang_diff(a: float, b: float) -> float:
    return abs(math.remainder(a - b, 2 * math.pi))


class Checker(Node):
    def __init__(self):
        super().__init__("clair_lab_check", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self)
        self.msgs: dict[str, object] = {}
        for topic, typ in (("/joint_states", JointState), ("/helper/camera/image", Image),
                           ("/helper/camera/depth_image", Image), ("/helper/camera/camera_info", CameraInfo)):
            self.create_subscription(typ, topic, lambda m, t=topic: self.msgs.__setitem__(t, m), 10)

    def spin_until(self, cond, timeout: float) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if cond():
                return True
        return False

    def lookup(self, parent: str, child: str, timeout: float = 20.0):
        ok = self.spin_until(lambda: self.buf.can_transform(parent, child, Time()), timeout)
        return tf_matrix(self.buf.lookup_transform(parent, child, Time())) if ok else None

    def move(self, controller: str, joints: list[str], target: list[float], seconds: float) -> float | None:
        cli = ActionClient(self, FollowJointTrajectory, f"/{controller}/follow_joint_trajectory")
        if not cli.wait_for_server(timeout_sec=20.0):
            return None
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joints
        pt = JointTrajectoryPoint(positions=[float(v) for v in target])
        pt.time_from_start = Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9))
        goal.trajectory.points = [pt]
        fut = cli.send_goal_async(goal)
        self.spin_until(lambda: fut.done(), 20.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return None
        res = gh.get_result_async()
        self.spin_until(lambda: res.done(), seconds * 20 + 30)  # sim may run slower than real time
        self.msgs.pop("/joint_states", None)
        self.spin_until(lambda: "/joint_states" in self.msgs, 10.0)
        js = self.msgs.get("/joint_states")
        if js is None:
            return None
        pos = dict(zip(js.name, js.position))
        return max(abs(pos[j] - t) for j, t in zip(joints, target))


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def fresh_images(n: Checker, after_ns: int, timeout: float = 30.0) -> bool:
    """Wait for an RGB and a depth image both stamped (sim time) after `after_ns`."""
    def ok():
        return all(t in n.msgs and stamp_ns(n.msgs[t]) > after_ns
                   for t in ("/helper/camera/image", "/helper/camera/depth_image"))
    return n.spin_until(ok, timeout)


def cube_check(n: Checker, p: dict, hp: str, x: float, y: float, label: str = "") -> None:
    """Find the cube near (x, y) in the latest RGB-D frame, map its top face to world through the true Helper chain
    and through the stored one (helper_base_stored = D); true ~ (x, y), stored = D . true."""
    c = {**p["helper_camera"], **gen.sim_intrinsics(p["helper_camera"])}
    img, dep = n.msgs.get("/helper/camera/image"), n.msgs.get("/helper/camera/depth_image")
    # one TF snapshot: true chain = world <- helper_base <- optical frame,
    # stored chain = world <- helper_base_stored (= D) <- optical frame (same helper_base -> optical)
    t_w_hb = n.lookup("world", f"{hp}base")
    t_hb_c = n.lookup(f"{hp}base", f"{hp}camera_optical_frame")
    ms = n.lookup("world", "helper_base_stored")
    if img is None or dep is None or t_w_hb is None or t_hb_c is None:
        report(f"cube test{label}", False, "no image, depth or camera TF")
        return
    rgb = np.frombuffer(img.data, np.uint8).reshape(img.height, img.width, -1)[:, :, :3].astype(int)
    # orange cube (cube_sdf colour): chromaticity test, independent of shading (lit top face ~ (227, 187, 118),
    # shaded side ~ (155, 127, 79), wooden table ~ (187, 165, 142))
    r_, g_, b_ = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mask = (r_ > 60) & (r_ >= g_) & (g_ > b_) & (r_ - b_ > 0.3 * r_)
    d = np.frombuffer(dep.data, np.float32).reshape(dep.height, dep.width)
    vs, us = np.nonzero(mask & np.isfinite(d) & (d > 0))
    z = d[vs, us]
    pcam = np.stack([(us - c["cx"]) * z / c["fx"], (vs - c["cy"]) * z / c["fy"], z, np.ones_like(z)])
    pw = t_w_hb @ t_hb_c @ pcam
    # the camera sees the top face and one or two side faces; the side faces bias a plain mean towards the camera, so
    # keep the top face only (points within edge/8 of the top) of the cube near (x, y), and average them
    edge = p["objects"]["cube"]["edge"]
    top = (pw[2] > p["table_top_z"] + edge - edge / 8) & (np.hypot(pw[0] - x, pw[1] - y) < 1.5 * edge)
    if top.sum() < 20:
        report(f"cube top face found{label}", False, f"{int(top.sum())} top-face pixels of {len(us)} cube pixels")
        return
    p_true = pw[:, top].mean(axis=1)
    err = float(np.hypot(p_true[0] - x, p_true[1] - y))
    report(f"cube via true chain = spawn xy{label}", err < 0.01,
           f"measured ({p_true[0]:.4f}, {p_true[1]:.4f}) vs ({x:.4f}, {y:.4f}), error {100 * err:.2f} cm "
           f"({int(top.sum())} top-face pixels)")
    if ms is not None:
        p_stored = (ms @ t_hb_c @ pcam)[:, top].mean(axis=1)
        exp = ms @ np.linalg.inv(t_w_hb) @ p_true          # D . p (helper_base = world here)
        e2 = float(np.hypot(p_stored[0] - exp[0], p_stored[1] - exp[1]))
        shift = p_stored[:2] - p_true[:2]
        report(f"cube via stored chain = D . p{label}", e2 < 1e-6,
               f"stored ({p_stored[0]:.4f}, {p_stored[1]:.4f}), shift from true ({100 * shift[0]:.2f}, "
               f"{100 * shift[1]:.2f}) cm, residual {e2:.1e} m")


def call(n: Checker, cli, req, timeout: float):
    fut = cli.call_async(req)
    n.spin_until(fut.done, timeout)
    return fut.result()


def services_check(n: Checker, p: dict, roles: dict) -> None:
    """Two /clair_lab/reset_episode calls with different cubes and D; after each: response, ground truth (cube poses
    and D), the TF of the stored Helper base, the arms at their start configurations, and the camera chains."""
    from clair_lab_interfaces.srv import GetGroundTruth, ResetEpisode, SetDeviation
    hp = roles["helper"]["prefix"]
    reset = n.create_client(ResetEpisode, "/clair_lab/reset_episode")
    truth = n.create_client(GetGroundTruth, "/clair_lab/get_ground_truth")
    setdev = n.create_client(SetDeviation, "/clair_lab/set_deviation")
    ok = all(cl.wait_for_service(timeout_sec=30.0) for cl in (reset, truth, setdev))
    report("clair_lab_world services available", ok)
    if not ok:
        return
    (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
    e = p["objects"]["cube"]["edge"]
    cases = [  # test inputs: cubes near the two reference corners, then one cube at the centre; translation + yaw
        ([(x0 + 1.5 * e, y0 + 1.5 * e), (x1 - 1.5 * e, y1 - 1.5 * e)], (0.02, -0.01, 0.03)),
        ([((x0 + x1) / 2, (y0 + y1) / 2)], (-0.03, 0.02, -0.05)),
    ]
    tol = p["world_node"]["cube_pos_tol"]
    for i, (cubes, dev) in enumerate(cases, start=1):
        lab = f" [reset {i}]"
        req = ResetEpisode.Request()
        req.cube_x, req.cube_y = [c[0] for c in cubes], [c[1] for c in cubes]
        req.dev_x, req.dev_y, req.dev_yaw = dev
        t0 = time.time()
        r = call(n, reset, req, 300.0)
        report(f"reset_episode ok{lab}", r is not None and r.ok,
               "no response" if r is None else f"{r.message} ({time.time() - t0:.1f} s incl. call)")
        if r is None or not r.ok:
            continue
        after = n.get_clock().now().nanoseconds
        g = call(n, truth, GetGroundTruth.Request(), 30.0)
        if g is None or not g.ok:
            report(f"get_ground_truth{lab}", False, "no response" if g is None else g.message)
            continue
        want = [f"cube_{k}" for k in range(1, len(cubes) + 1)]
        report(f"ground truth cube names{lab}", list(g.cube_names) == want, f"{list(g.cube_names)}")
        errs = [float(np.hypot(ps.position.x - cx, ps.position.y - cy))
                for ps, (cx, cy) in zip(g.cube_poses, cubes)]
        zs = [ps.position.z for ps in g.cube_poses]
        z_ok = all(abs(zz - (p["table_top_z"] + e / 2)) < tol for zz in zs)
        report(f"ground truth cube poses{lab}", len(errs) == len(cubes) and max(errs) < tol and z_ok,
               f"max xy offset {1000 * max(errs, default=0):.2f} mm, z {[round(zz, 4) for zz in zs]}")
        report(f"ground truth D{lab}", np.allclose((g.dev_x, g.dev_y, g.dev_yaw), dev, atol=1e-12),
               f"({g.dev_x}, {g.dev_y}, {g.dev_yaw})")
        n.spin_until(lambda: False, 1.0)          # let the new static TF arrive
        ms = n.lookup("world", "helper_base_stored")
        tf_ok = ms is not None and abs(ms[0, 3] - dev[0]) < 1e-9 and abs(ms[1, 3] - dev[1]) < 1e-9 \
            and ang_diff(yaw_of(ms), dev[2]) < 1e-9
        report(f"TF world->helper_base_stored = D{lab}", tf_ok,
               "" if ms is None else f"({ms[0, 3]:.4f}, {ms[1, 3]:.4f}, {yaw_of(ms):.5f})")
        n.msgs.pop("/joint_states", None)
        n.spin_until(lambda: "/joint_states" in n.msgs, 10.0)
        js = n.msgs.get("/joint_states")
        if js is not None:
            pos = dict(zip(js.name, js.position))
            for role in ("helper", "actor"):
                rr = roles[role]
                names = [rr["prefix"] + j for j in gen.UR_JOINTS]
                em = max(abs(pos[j] - q) for j, q in zip(names, rr["initial_joints"]))
                report(f"{role} at its start configuration{lab}", em < p["world_node"]["joint_tol"],
                       f"max error {em:.4f} rad")
        if fresh_images(n, after):
            for cx, cy in cubes:
                cube_check(n, p, hp, cx, cy, lab)
        else:
            report(f"fresh camera images{lab}", False, "none after the reset")
    # set_deviation alone
    sreq = SetDeviation.Request()
    sreq.dev_x, sreq.dev_y, sreq.dev_yaw = 0.0, 0.0, 0.0
    sr = call(n, setdev, sreq, 30.0)
    n.spin_until(lambda: False, 1.0)
    ms = n.lookup("world", "helper_base_stored")
    report("set_deviation to identity", sr is not None and sr.ok and ms is not None and np.allclose(ms, np.eye(4)),
           "" if sr is None else sr.message)


UR_LINKS = ("base", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
            "tool0")


def _seg_dist(a, b, c, d, n=41) -> float:
    """Approximate distance between segments ab and cd (sampled on ab, exact projection on cd)."""
    v = d - c
    vv = max(float(v @ v), 1e-12)
    best = math.inf
    for s in np.linspace(0.0, 1.0, n):
        q = a + s * (b - a)
        t = min(1.0, max(0.0, float((q - c) @ v) / vv))
        best = min(best, float(np.linalg.norm(q - (c + t * v))))
    return best


def _rect_dist_xy(q, x, y) -> float:
    dx = max(x[0] - q[0], 0.0, q[0] - x[1])
    dy = max(y[0] - q[1], 0.0, q[1] - y[1])
    return math.hypot(dx, dy)


def _chain(n: Checker, prefix: str, extra: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]] | None:
    pts = []
    for link in UR_LINKS:
        m = n.lookup("world", prefix + link, 5.0)
        if m is None:
            return None
        pts.append(m[:3, 3])
    pts += extra
    return list(zip(pts[:-1], pts[1:]))


def _joint_error(n: Checker, names: list[str], q: list[float]) -> float | None:
    n.msgs.pop("/joint_states", None)
    n.spin_until(lambda: "/joint_states" in n.msgs, 10.0)
    js = n.msgs.get("/joint_states")
    if js is None:
        return None
    pos = dict(zip(js.name, js.position))
    return max(abs(pos[j] - t) for j, t in zip(names, q))


def clearance_check(n: Checker, p: dict, roles: dict) -> None:
    """Helper at its start configuration vs the workspace and vs the Actor at hover and grasp over each corner and the
    goal (capsules of radius link_radius around the link centrelines, from TF)."""
    ck = p["checks"]
    hp, ap_ = roles["helper"]["prefix"], roles["actor"]["prefix"]
    ga = p["actor_gripper"]
    cam = n.lookup("world", f"{hp}camera_optical_frame")
    hseg = _chain(n, hp, [] if cam is None else [cam[:3, 3]])
    if hseg is None:
        report("clearance: Helper link frames", False, "TF missing")
        return
    x, y = p["workspace"]["x"], p["workspace"]["y"]
    dws = min(min(_rect_dist_xy(a + s * (b - a), x, y) for s in np.linspace(0, 1, 41)) for a, b in hseg)
    need = ck["link_radius"] + ck["workspace_margin"]
    report("clearance: Helper outside the workspace (xy)", dws >= need,
           f"closest Helper centreline {dws:.3f} m from the workspace rectangle (need >= {need:.3f})")
    names = [ap_ + j for j in gen.UR_JOINTS]
    ctrl = "actor_joint_trajectory_controller"
    tip_z = ga.get("finger_joint_z_sim", ga["finger_joint_z"]) + ga["finger_tip_z"]
    worst = (math.inf, "")
    for target in sorted({k.rsplit("_", 1)[0] for k in ck["actor_reach_joints"]}):
        for stage in ("hover", "grasp", "hover"):
            q = ck["actor_reach_joints"][f"{target}_{stage}"]
            e = n.move(ctrl, names, q, ck["move_time_s"])
            if e is not None and e > p["world_node"]["joint_tol"]:   # slow sim: let the arm settle, then re-read
                n.spin_until(lambda: False, ck["settle_s"])
                e = _joint_error(n, names, q)
            if e is None or e > p["world_node"]["joint_tol"]:
                report(f"clearance: Actor reaches {target}_{stage}", False, f"final error {e}")
                continue
            if stage != "grasp":
                continue
            n.spin_until(lambda: False, 0.3)
            t0 = n.lookup("world", f"{ap_}tool0", 5.0)
            tip = (t0 @ np.array([0.0, 0.0, tip_z, 1.0]))[:3]
            aseg = _chain(n, ap_, [tip])
            if aseg is None:
                report(f"clearance: Actor link frames at {target}", False, "TF missing")
                continue
            dmin = min(_seg_dist(a, b, c, d) for a, b in hseg for c, d in aseg)
            if dmin < worst[0]:
                worst = (dmin, target)
            print(f"  {target}: centreline distance Helper-Actor {dmin:.3f} m, finger tip z {tip[2]:.3f} m")
    gap = worst[0] - 2 * ck["link_radius"]
    report("clearance: Helper clear of the Actor at every reach target", gap >= ck["min_clearance"],
           f"smallest gap {gap:.3f} m at {worst[1]} (centrelines {worst[0]:.3f} m - 2 x {ck['link_radius']} radius; "
           f"need >= {ck['min_clearance']})")
    e = n.move(ctrl, names, roles["actor"]["initial_joints"], 2 * ck["move_time_s"])
    report("clearance: Actor back at start", e is not None and e < p["world_node"]["joint_tol"], f"error {e}")


def _ray_to_plane(t_wc: np.ndarray, c: dict, u: float, v: float, z: float) -> np.ndarray:
    d = t_wc[:3, :3] @ np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
    o = t_wc[:3, 3]
    return o + d * (z - o[2]) / d[2]


def _diag_intersection(cs: np.ndarray) -> tuple[float, float]:
    """Centre of a projected square = intersection of its diagonals (corners in order)."""
    p0, p1, p2, p3 = (np.append(c, 1.0) for c in cs)
    x = np.cross(np.cross(p0, p2), np.cross(p1, p3))
    return float(x[0] / x[2]), float(x[1] / x[2])


def tags_check(n: Checker, p: dict, roles: dict) -> None:
    """Reset with five cubes, then in one RGB-D frame: both AprilTags (ids, centres) and all cubes."""
    import cv2
    from clair_lab_interfaces.srv import GetGroundTruth, ResetEpisode
    ck, mk = p["checks"], p["marker"]
    c = {**p["helper_camera"], **gen.sim_intrinsics(p["helper_camera"])}
    hp = roles["helper"]["prefix"]
    reset = n.create_client(ResetEpisode, "/clair_lab/reset_episode")
    truth = n.create_client(GetGroundTruth, "/clair_lab/get_ground_truth")
    if not (reset.wait_for_service(timeout_sec=30.0) and truth.wait_for_service(timeout_sec=30.0)):
        report("tags: clair_lab_world services", False)
        return
    (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
    i_ = ck["tag_test_inset"]
    cubes = [(x0 + i_, y0 + i_), (x1 - i_, y0 + i_), (x0 + i_, y1 - i_), (x1 - i_, y1 - i_),
             ((x0 + x1) / 2, (y0 + y1) / 2)]
    req = ResetEpisode.Request()
    req.cube_x, req.cube_y = [q[0] for q in cubes], [q[1] for q in cubes]
    req.dev_x = req.dev_y = req.dev_yaw = 0.0
    r = call(n, reset, req, 300.0)
    report("tags: reset with 5 cubes", r is not None and r.ok, "no response" if r is None else r.message)
    if r is None or not r.ok:
        return
    after = n.get_clock().now().nanoseconds
    g = call(n, truth, GetGroundTruth.Request(), 30.0)
    if not fresh_images(n, after) or g is None:
        report("tags: fresh image and ground truth", False)
        return
    img, dep = n.msgs["/helper/camera/image"], n.msgs["/helper/camera/depth_image"]
    t_wc = n.lookup("world", f"{hp}camera_optical_frame")
    rgb = np.frombuffer(img.data, np.uint8).reshape(img.height, img.width, -1)[:, :, :3]
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mk["opencv_dictionary"]))
    prm = cv2.aruco.DetectorParameters_create()
    prm.cornerRefinementMethod = getattr(cv2.aruco, mk["corner_refine"])   # as the skills node (tag 1 needs it)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dic, parameters=prm)
    found = {} if ids is None else {int(i): cs.reshape(4, 2) for i, cs in zip(ids.ravel(), corners)}
    n_ref = len(p["reference_points"])
    want = [int(t) for t in mk["ids"][:n_ref]]
    report("tags: all reference tags detected in one image", all(t in found for t in want),
           f"ids found {sorted(found)}, expected {want}")
    z_tag = p["table_top_z"] + float(mk.get("elevation", 0.0)) + mk["thickness"]   # textured top face
    for k, (tid, rp) in enumerate(zip(want, p["reference_points"]), start=1):
        if tid not in found:
            continue
        cs = found[tid]
        u, v = _diag_intersection(cs)
        q = _ray_to_plane(t_wc, c, u, v, z_tag)
        err = float(np.hypot(q[0] - rp["xy"][0], q[1] - rp["xy"][1]))
        side_px = float(np.mean(np.linalg.norm(cs - np.roll(cs, 1, axis=0), axis=1)))
        report(f"tags: tag {tid} centre = p_ref,{k}", err < ck["tag_pos_tol"],
               f"({q[0]:.4f}, {q[1]:.4f}) vs {rp['xy']}, error {1000 * err:.2f} mm, side {side_px:.0f} px")
    # cubes in the same frame
    rgbi = rgb.astype(int)
    r_, g_, b_ = rgbi[:, :, 0], rgbi[:, :, 1], rgbi[:, :, 2]
    mask = ((r_ > 60) & (r_ >= g_) & (g_ > b_) & (r_ - b_ > 0.3 * r_)).astype(np.uint8)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blobs = [k for k in range(1, nlab) if stats[k, cv2.CC_STAT_AREA] >= ck["min_blob_px"]]
    d = np.frombuffer(dep.data, np.float32).reshape(dep.height, dep.width)
    edge = p["objects"]["cube"]["edge"]
    meas = []
    for k in blobs:
        vs, us = np.nonzero((lab == k) & np.isfinite(d) & (d > 0))
        zc = d[vs, us]
        pc = np.stack([(us - c["cx"]) * zc / c["fx"], (vs - c["cy"]) * zc / c["fy"], zc, np.ones_like(zc)])
        pw = t_wc @ pc
        top = pw[2] > p["table_top_z"] + edge - edge / 8
        if top.sum() >= 10:
            meas.append(pw[:2, top].mean(axis=1))
    gt = [(ps.position.x, ps.position.y) for ps in g.cube_poses]
    report("tags: every cube found in the same image", len(meas) == len(gt),
           f"{len(meas)} cube blobs with a top face, {len(gt)} cubes in Gazebo")
    if meas and gt:
        errs = [min(math.hypot(m[0] - x, m[1] - y) for m in meas) for x, y in gt]
        report("tags: cube centres vs ground truth", max(errs) < ck["cube_pos_tol"],
               f"errors {[round(1000 * e, 1) for e in errs]} mm")


def skills_check(n: Checker, p: dict) -> None:
    """Short Gate 3 (skills node and MoveIt up): reset with two cubes and a non-zero D, one detect plus
    measure_ref, one probe on a cube and one on empty table (ground-truth positions), one pick and place."""
    from clair_lab_interfaces.srv import Detect, GetGroundTruth, MeasureRef, PickPlace, Probe, ResetEpisode
    ck = p["checks"]["skills"]
    clis = {name: n.create_client(t, name) for t, name in (
        (ResetEpisode, "/clair_lab/reset_episode"), (Detect, "/helper/detect"), (MeasureRef, "/helper/measure_ref"),
        (Probe, "/actor/probe"), (PickPlace, "/actor/pick_place"), (GetGroundTruth, "/clair_lab/get_ground_truth"))}
    if not all(c.wait_for_service(timeout_sec=120.0) for c in clis.values()):
        report("skills: services available", False, str([k for k, c in clis.items() if not c.service_is_ready()]))
        return
    cubes, dev = ck["cubes"], ck["dev"]
    req = ResetEpisode.Request(cube_x=[c[0] for c in cubes], cube_y=[c[1] for c in cubes], dev_x=dev[0],
                               dev_y=dev[1], dev_yaw=dev[2])
    r = call(n, clis["/clair_lab/reset_episode"], req, 300.0)
    report("skills: reset with 2 cubes and D", r is not None and r.ok, "no response" if r is None else r.message)
    t0 = time.time()
    r = call(n, clis["/helper/detect"], Detect.Request(), 300.0)
    ok = r is not None and r.ok and len(r.x) == len(cubes)
    errs = [] if r is None else [min(math.hypot(xt - cx, yt - cy) for cx, cy in cubes)
                                 for xt, yt in zip(r.x_true, r.y_true)]
    report("skills: /helper/detect finds every cube", ok and max(errs, default=1.0) < ck["detect_tol"],
           "no response" if r is None else f"{r.message}, true-chain errors {[round(1000 * e, 1) for e in errs]} mm, "
           f"{time.time() - t0:.1f} s wall")
    r = call(n, clis["/helper/measure_ref"], MeasureRef.Request(use_last_image=True), 120.0)
    report("skills: /helper/measure_ref answers", r is not None and r.ok,
           "no response" if r is None else f"{r.message}, found {list(r.found)}")
    for label, (x, y), want in (("on a cube", cubes[0], True), ("empty table", tuple(ck["empty_point"]), False)):
        t0 = time.time()
        r = call(n, clis["/actor/probe"], Probe.Request(x=float(x), y=float(y)), 600.0)
        report(f"skills: /actor/probe {label}", r is not None and r.ok and r.occupied == want,
               "no response" if r is None else f"{r.message}, {time.time() - t0:.1f} s wall")
    t0 = time.time()
    x, y = cubes[1]
    r = call(n, clis["/actor/pick_place"], PickPlace.Request(x=float(x), y=float(y)), 900.0)
    report("skills: /actor/pick_place delivers", r is not None and r.ok and r.delivered,
           "no response" if r is None else f"{r.message}, {time.time() - t0:.1f} s wall")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move", action="store_true")
    ap.add_argument("--cube", default="")
    ap.add_argument("--services", action="store_true", help="test /clair_lab/reset_episode, set_deviation, "
                    "get_ground_truth (two resets with different cubes and D)")
    ap.add_argument("--clearance", action="store_true", help="Helper start vs workspace and Actor reach targets")
    ap.add_argument("--tags", action="store_true", help="both AprilTags and all cubes in one image")
    ap.add_argument("--skills", action="store_true", help="short Gate 3 (MoveIt and skills node up)")
    ap.add_argument("--params", default=None)
    a, _ = ap.parse_known_args(argv)
    p = gen.load_params(a.params)
    roles = {r["role"]: r for r in p["robots"].values()}
    hp, ap_ = roles["helper"]["prefix"], roles["actor"]["prefix"]

    rclpy.init()
    n = Checker()

    # 1. frames
    for role in ("helper", "actor"):
        r = roles[role]
        m = n.lookup("world", f"{r['prefix']}base")
        if m is None:
            report(f"TF world->{r['prefix']}base", False, "not available")
            continue
        err_t = float(np.linalg.norm(m[:2, 3] - np.array(r["xyz"][:2])))
        err_y = ang_diff(yaw_of(m), r["yaw"])
        report(f"TF world->{r['prefix']}base = lab pose", err_t < 1e-4 and err_y < 1e-4,
               f"xy={m[:2, 3].round(4).tolist()} yaw={yaw_of(m):.4f} (lab {r['xyz'][:2]}, {r['yaw']:.4f})")
    ms = n.lookup("world", "helper_base_stored")
    report("TF world->helper_base_stored (= D)", ms is not None,
           "" if ms is None else f"dx={ms[0, 3]:.4f} dy={ms[1, 3]:.4f} dyaw={yaw_of(ms):.5f}")

    # 2. joints
    ok = n.spin_until(lambda: "/joint_states" in n.msgs, 30.0)
    js = n.msgs.get("/joint_states")
    report("joint_states received", ok, "" if js is None else f"{len(js.name)} joints")
    if js is not None:
        pos = dict(zip(js.name, js.position))
        for role in ("helper", "actor"):
            r = roles[role]
            names = [r["prefix"] + j for j in gen.UR_JOINTS]
            if all(j in pos for j in names):
                e = max(abs(pos[j] - q) for j, q in zip(names, r["initial_joints"]))
                report(f"{role} at its initial configuration", e < 0.02, f"max error {e:.4f} rad")
            else:
                report(f"{role} joints present", False, f"missing {[j for j in names if j not in pos]}")

    # 3. camera
    for t in ("/helper/camera/image", "/helper/camera/depth_image", "/helper/camera/camera_info"):
        ok = n.spin_until(lambda t=t: t in n.msgs, 60.0)
        m = n.msgs.get(t)
        det = ""
        if isinstance(m, Image):
            det = f"{m.width}x{m.height} {m.encoding} frame={m.header.frame_id}"
        elif isinstance(m, CameraInfo):
            det = f"K fx={m.k[0]:.2f} fy={m.k[4]:.2f} cx={m.k[2]:.2f} cy={m.k[5]:.2f} (rendered: {gen.sim_intrinsics(p['helper_camera'])})"
        report(f"{t} received", ok, det)

    # 4. what the camera sees (pinhole with the lab intrinsics, true chain)
    c = {**p["helper_camera"], **gen.sim_intrinsics(p["helper_camera"])}
    t_wc = n.lookup("world", f"{hp}camera_optical_frame")
    if t_wc is not None:
        t_cw = np.linalg.inv(t_wc)
        (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
        pts = {"ws corner (x0,y0)": (x0, y0), "ws corner (x1,y0)": (x1, y0), "ws corner (x0,y1)": (x0, y1),
               "ws corner (x1,y1)": (x1, y1), "ws centre": ((x0 + x1) / 2, (y0 + y1) / 2), "goal": tuple(p["goal_xy"])}
        pts.update({f"p_ref,{i}": tuple(rp["xy"]) for i, rp in enumerate(p["reference_points"], start=1)})
        print(f"camera centre in world: {t_wc[:3, 3].round(4).tolist()}")
        for k, (x, y) in pts.items():
            pc = t_cw @ np.array([x, y, p["table_top_z"], 1.0])
            if pc[2] <= 0:
                report(f"camera sees {k}", False, "behind the camera")
                continue
            u = c["fx"] * pc[0] / pc[2] + c["cx"]
            v = c["fy"] * pc[1] / pc[2] + c["cy"]
            inside = 0 <= u < c["width"] and 0 <= v < c["height"] and c["depth_near"] <= pc[2] <= c["depth_far"]
            report(f"camera sees {k}", inside, f"pixel ({u:.0f}, {v:.0f}) depth {pc[2]:.3f} m")

    # 5. optional motion test
    if a.move:
        for role, ctrl in (("helper", "helper_joint_trajectory_controller"),
                           ("actor", "actor_joint_trajectory_controller")):
            r = roles[role]
            names = [r["prefix"] + j for j in gen.UR_JOINTS]
            q0 = list(r["initial_joints"])
            q1 = [q + (0.2 if i == 0 else 0.0) for i, q in enumerate(q0)]
            e1 = n.move(ctrl, names, q1, 4.0)
            if e1 is None or e1 >= 0.01:   # one retry: on a slow machine the first goal can be dropped at startup
                e1 = n.move(ctrl, names, q1, 4.0)
            e0 = n.move(ctrl, names, q0, 4.0)
            report(f"{role} trajectory there and back", e1 is not None and e0 is not None and max(e1, e0) < 0.01,
                   f"final errors {e1}, {e0} rad")
        g = [f"{ap_}finger_left_joint", f"{ap_}finger_right_joint"]
        ga = p["actor_gripper"]
        half = (ga["open"] + ga["closed"]) / 2
        e = n.move("actor_gripper_controller", g, [half, half], 2.0)
        e0 = n.move("actor_gripper_controller", g, [ga["open"], ga["open"]], 2.0)
        report("gripper close half and open", e is not None and e0 is not None and max(e, e0) < 0.002,
               f"final errors {e}, {e0} m")

    # 6. optional cube test (Gate-3 style)
    if a.cube:
        x, y = (float(v) for v in a.cube.split(","))
        cube_check(n, p, hp, x, y)

    # 7. optional test of the clair_lab_world services
    if a.services:
        services_check(n, p, roles)

    # 8. optional clearance test (Helper start vs Actor workspace)
    if a.clearance:
        clearance_check(n, p, roles)

    # 9. optional tag test
    if a.tags:
        tags_check(n, p, roles)

    # 10. optional skills test
    if a.skills:
        skills_check(n, p)

    n.destroy_node()
    rclpy.shutdown()
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail} passed, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

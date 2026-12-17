"""clair_lab_skills: the four skills of the CLAIR lab twin on MoveIt 2.

Services (types in clair_lab_interfaces; every call blocks, has a timeout from lab_params.yaml skills:, and returns
ok = false with a one-line reason on any planning, execution, perception or timeout failure; contract K2):
  /actor/probe        (x, y) -> occupied, stop_height (K10), contact, contact_with, cube_shift
  /actor/pick_place   (x, y) -> grasped, delivered, delivered_index
  /helper/detect      ()     -> cube centres through the STORED chain (D . p), true chain for diagnostics
  /helper/measure_ref (use_last_image) -> AprilTag reference points, stored chain (found = false is valid)
Every reported position is planar x, y in world. Simulation only: never talks to a physical robot.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from moveit_msgs.msg import RobotState
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from clair_lab_gazebo import generate as gen
from clair_lab_gazebo.private_subs import PrivateSubs
from clair_lab_interfaces.srv import Detect, GetGroundTruth, MeasureRef, PickPlace, Probe
from clair_lab_moveit_config import generate_moveit as gm
from clair_lab_moveit_config.moveit_client import MoveItClient, down_rotation, make_pose, wait
from clair_lab_skills import perception as pc


class SkillError(RuntimeError):
    pass


def tf_matrix(t) -> np.ndarray:
    q, tr = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = (tr.x, tr.y, tr.z)
    return m


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


class Skills(Node):
    def __init__(self):
        super().__init__("clair_lab_skills")   # use_sim_time from the launch file (true with Gazebo)
        self.p = gen.load_params()
        self.s = self.p["skills"]
        r = gm.roles(self.p)
        self.hp, self.ap = r["helper"]["prefix"], r["actor"]["prefix"]
        self.groups = gm.group_names(self.p)
        self.helper_detect_q = [float(v) for v in r["helper"]["detection_configs"]["q_detect_full"]]
        self.helper_home_q = [float(v) for v in r["helper"]["home_joints"]]
        self.actor_home_q = [float(v) for v in r["actor"]["home_joints"]]
        self.helper_joints = gm.arm_joints(self.hp)
        self.actor_joints = gm.arm_joints(self.ap)
        self.finger_joints = gm.gripper_joints(self.p)
        self.rot = down_rotation(self.s["tool_yaw"])
        self.actor_base_xy = tuple(float(v) for v in r["actor"]["xyz"][:2])
        # yaw of the Actor's UR controller 'base' frame in world (the old code's robot frame; see pose_convention)
        self.actor_base_yaw = float(r["actor"]["yaw"]) + (math.pi if self.p["pose_convention"] == "base_link" else 0.0)
        self.top = self.p["table_top_z"]
        cam = self.p["helper_camera"]
        k = gen.sim_intrinsics(cam)
        self.k_default = pc.Intrinsics(k["fx"], k["fy"], k["cx"], k["cy"])

        self.cb_io = ReentrantCallbackGroup()
        self.cb_srv = MutuallyExclusiveCallbackGroup()   # one skill at a time
        self.lock = threading.Lock()
        self.msgs: dict[str, object] = {}
        self.contacts: list[tuple[int, str]] = []        # (sim ns, other collision) since the last clear
        self.watch_contacts = False
        self.create_subscription(JointState, "/joint_states", lambda m: self._store("/joint_states", m), 10,
                                 callback_group=self.cb_io)
        # Camera topics are subscribed only while a frame is taken (_take_frame): with the lazy bridge and no
        # subscriber, Gazebo does not render the RGB-D sensor, which is most of the simulation's CPU time.
        self.camera_topics = (("/helper/camera/image", Image), ("/helper/camera/depth_image", Image),
                              ("/helper/camera/camera_info", CameraInfo))
        self.create_subscription(Contacts, self.s["probe_contact_topic"], self._on_contacts, 50,
                                 callback_group=self.cb_io)
        # The probe descent also stops on a contact of an Actor arm link or the gripper
        # body, as the lab's force-limited descent stops on any contact; without it the tilted gripper body can push a
        # cube aside while the fingertip reads no contact
        if self.s.get("probe_stop_on_arm_contact", False):
            self.create_subscription(Contacts, self.s["arm_contact_topic"], self._on_contacts, 50,
                                     callback_group=self.cb_io)
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self, spin_thread=False)
        self.mc = MoveItClient(self, self.p["moveit"]["planning_frame"], callback_group=self.cb_io)
        self.mc.exec_time_factor = self.p["skills"]["execution_wall_factor"]
        self.gripper_cli = ActionClient(self, FollowJointTrajectory, "/actor_gripper_controller/follow_joint_trajectory",
                                        callback_group=self.cb_io)
        # the probe stops the arm through its trajectory controller: a new goal (hold the current position) preempts
        # the descent at once. move_group's ExecuteTrajectory cancel is not answered while it executes (Humble), so a
        # cancel through MoveIt would let the arm press on to probe_min_height.
        self.arm_cli = ActionClient(self, FollowJointTrajectory, "/actor_joint_trajectory_controller/follow_joint_trajectory",
                                    callback_group=self.cb_io)
        self.hold_sent = False
        self.truth_cli = self.create_client(GetGroundTruth, "/clair_lab/get_ground_truth", callback_group=self.cb_io)
        self.last_frame: pc.Frame | None = None

        self.create_service(Probe, "/actor/probe", self._probe, callback_group=self.cb_srv)
        self.create_service(PickPlace, "/actor/pick_place", self._pick_place, callback_group=self.cb_srv)
        self.create_service(Detect, "/helper/detect", self._detect, callback_group=self.cb_srv)
        self.create_service(MeasureRef, "/helper/measure_ref", self._measure_ref, callback_group=self.cb_srv)
        self.create_service(Trigger, "/actor/home", self._home, callback_group=self.cb_srv)
        self.get_logger().info("clair_lab_skills ready: /actor/probe /actor/pick_place /helper/detect "
                               "/helper/measure_ref")

    # ------------------------------------------------------------------ inputs

    def _store(self, topic, msg):
        with self.lock:
            self.msgs[topic] = msg

    def _on_contacts(self, msg: Contacts):
        if not self.watch_contacts or not msg.contacts:
            return
        own = (self.ap,)  # the Actor's own collisions (fingers, arm links, gripper body); the other one is reported
        # record the contact before the hold: the hold ends the descent, and the probe loop must find the contact
        # once the execution is done
        with self.lock:
            for c in msg.contacts:
                a, b = c.collision1.name, c.collision2.name
                other = b if any(o in a for o in own) else a
                self.contacts.append((self.get_clock().now().nanoseconds, other))
            first = not self.hold_sent
            self.hold_sent = True
        if first:
            self._hold_actor()

    def _hold_actor(self) -> None:
        """Preempt the Actor arm's trajectory: hold the current joint positions (reached within probe_hold_s)."""
        pos = self._joint_positions()
        sec = float(self.s["probe_hold_s"])
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.actor_joints)
        goal.trajectory.points = [JointTrajectoryPoint(positions=[float(pos[j]) for j in self.actor_joints],
                                                       time_from_start=Duration(sec=int(sec),
                                                                                nanosec=int((sec % 1) * 1e9)))]
        self.arm_cli.send_goal_async(goal)

    def _joint_positions(self) -> dict[str, float]:
        with self.lock:
            js = self.msgs.get("/joint_states")
        return {} if js is None else dict(zip(js.name, js.position))

    def _lookup(self, parent: str, child: str, timeout_s: float = 5.0) -> np.ndarray:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.tf_buf.can_transform(parent, child, Time()):
                return tf_matrix(self.tf_buf.lookup_transform(parent, child, Time()))
            time.sleep(0.01)
        raise SkillError(f"no TF {parent} -> {child}")

    def _sim_sleep(self, seconds: float, wall_max: float = 60.0) -> None:
        t0 = self.get_clock().now().nanoseconds
        end = time.monotonic() + wall_max
        while self.get_clock().now().nanoseconds - t0 < seconds * 1e9:
            if time.monotonic() > end:
                raise SkillError("simulation clock does not advance")
            time.sleep(0.01)

    def _check_xy(self, x: float, y: float) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise SkillError(f"request ({x}, {y}) is not finite")
        t = self.p["tables"]["table2"]
        (cx, cy), (sx, sy) = t["center_xy"], t["size_xy"]
        if not (cx - sx / 2 <= x <= cx + sx / 2 and cy - sy / 2 <= y <= cy + sy / 2):
            raise SkillError(f"request ({x:.4f}, {y:.4f}) is outside table2")

    def _ground_truth(self) -> dict[str, tuple[float, float]] | None:
        if not self.truth_cli.wait_for_service(timeout_sec=2.0):
            return None
        fut = self.truth_cli.call_async(GetGroundTruth.Request())
        if not wait(fut, 15.0) or fut.result() is None or not fut.result().ok:
            return None
        r = fut.result()
        return {n: (ps.position.x, ps.position.y) for n, ps in zip(r.cube_names, r.cube_poses)}

    # ------------------------------------------------------------------ motion

    def _tool0_for_tcp(self, tcp: str, x: float, y: float, h: float, rot: np.ndarray | None = None) -> tuple:
        g = self.p["actor_gripper"]
        rot = self.rot if rot is None else rot
        off = np.array(g.get(f"tcp_{tcp}_sim_xyz", g[f"tcp_{tcp}_xyz"]), dtype=float)   # simulation TCP if defined
        return tuple(np.array([x, y, self.top + h]) - rot @ off)

    def _probe_rotation(self, x: float, y: float) -> np.ndarray:
        """tool0 orientation (world) of the lab's tilted probe, [OL] get_tilted_pose_6d_for_sensing: in the Actor's UR
        base frame R = Rz(rz) Ry(b) Rx(a) (scipy extrinsic 'xyz' [a, b, rz]), rz = 0 when |y_base| < y_limit (near the
        base), else pi. With probe_tilt: false, the vertical probe (tool z down)."""
        s = self.s
        if not s.get("probe_tilt", False):
            return self.rot
        a, b = (float(v) for v in s["probe_tilt_euler_xy"])
        yaw = self.actor_base_yaw
        bx, by = self.actor_base_xy
        c0, s0 = math.cos(-yaw), math.sin(-yaw)
        y_base = s0 * (x - bx) + c0 * (y - by)
        rz = 0.0 if abs(y_base) < s["probe_tilt_rz_y_limit"] else math.pi

        def rz_(t):
            c, sn = math.cos(t), math.sin(t)
            return np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1.0, 0], [-math.sin(b), 0, math.cos(b)]])
        rx = np.array([[1.0, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        return rz_(yaw) @ rz_(rz) @ ry @ rx

    def _ptp_joints(self, group: str, names, values) -> None:
        s = self.s
        vs, as_ = self._ptp_scaling(False)
        res = self.mc.plan_ptp(group, self.mc.joint_goal(names, values), vs, as_, s["planning_time"],
                               attempts=s["plan_attempts"])
        if not res.ok:
            raise SkillError(f"PTP of {group} to joints failed: {res.message}")
        ok, msg = self.mc.execute(res.traj, s["service_timeout_s"])
        if not ok:
            raise SkillError(f"PTP execution failed: {msg}")

    def _ptp_scaling(self, carry: bool) -> tuple[float, float]:
        """PTP velocity and acceleration scaling: free-space moves with an empty gripper use ptp_empty_*_scaling,
        moves with a cube held keep ptp_*_scaling (falls back to ptp_*_scaling when the empty keys are absent)."""
        s = self.s
        if carry:
            return s["ptp_velocity_scaling"], s["ptp_acceleration_scaling"]
        return (s.get("ptp_empty_velocity_scaling", s["ptp_velocity_scaling"]),
                s.get("ptp_empty_acceleration_scaling", s["ptp_acceleration_scaling"]))

    def _approach(self, above, below, vel: float | None = None, rot: np.ndarray | None = None,
                  carry: bool = False) -> None:
        """PTP of tool0 to `above`, checked first: the LIN from the planned end state down to `below` must plan too.
        Pilz picks the IK branch nearest the current state, and from some branches the descent collides (the Actor's
        upper arm with table2 on low points). Then collision-free IK solutions of `above` from approach_ik_seeds seeded
        random seeds around actor_home are tried, nearest first, as joint goals. The descent itself is planned again from the state
        actually reached."""
        s, grp, link = self.s, self.groups["actor"], f"{self.ap}tool0"
        vel = vel if vel is not None else s["lin_velocity_scaling"]
        rot = self.rot if rot is None else rot

        def lin_ok(names, positions) -> bool:
            st = RobotState(is_diff=True)
            st.joint_state.name, st.joint_state.position = list(names), [float(v) for v in positions]
            return self.mc.plan_lin(grp, self.mc.pose_goal(link, make_pose(below, rot)), vel,
                                    s["lin_acceleration_scaling"], s["planning_time"], start=st).ok

        def run(res) -> None:
            ok, msg = self.mc.execute(res.traj, s["service_timeout_s"])
            if not ok:
                raise SkillError(f"PTP execution failed: {msg}")

        # carrying a cube: OMPL paths (fallback when the straight Pilz PTP collides) are run slower; at the PTP
        # scaling they threw the grasped cube in 5 of 34 transports (2026-12-05)
        osc = s["carry_ompl_scaling"] if carry else 1.0
        vs, as_ = self._ptp_scaling(carry)
        res = self.mc.plan_ptp_pose(grp, link, make_pose(above, rot), vs, as_, s["planning_time"],
                                    attempts=s["plan_attempts"], ompl_scale=osc)
        if res.ok:
            jt = res.traj.joint_trajectory
            if lin_ok(jt.joint_names, jt.points[-1].positions):
                return run(res)
        cur = self._joint_positions()
        q0 = np.array([cur[j] for j in self.actor_joints])
        rng = np.random.default_rng(s["approach_ik_seed"])
        cands = []
        for _ in range(s["approach_ik_seeds"]):
            # seeds around actor_home keep the solutions on the branches near home (no wrapped joints)
            seed = dict(zip(self.actor_joints, np.array(self.actor_home_q)
                            + rng.uniform(-1.0, 1.0, len(self.actor_joints)) * s["approach_ik_seed_spread"]))
            sol = self.mc.ik(grp, link, make_pose(above, rot), seed=seed)
            if sol is None:
                continue
            q = np.array([sol[j] for j in self.actor_joints])
            if lin_ok(self.actor_joints, q):
                cands.append((float(np.max(np.abs(q - q0))), q))
        for _, q in sorted(cands, key=lambda c: c[0]):
            res = self.mc.plan_ptp(grp, self.mc.joint_goal(self.actor_joints, q), vs, as_, s["planning_time"],
                                   attempts=s["plan_attempts"], ompl_scale=osc)
            if res.ok:
                return run(res)
        raise SkillError(f"no PTP to ({above[0]:.3f}, {above[1]:.3f}, {above[2]:.3f}) from which the LIN down to "
                         f"z = {below[2]:.3f} plans ({len(cands)} IK candidates)")

    def _lin_plan(self, xyz, vel: float | None = None, rot: np.ndarray | None = None):
        s = self.s
        rot = self.rot if rot is None else rot
        res = self.mc.plan_lin(self.groups["actor"], self.mc.pose_goal(f"{self.ap}tool0", make_pose(xyz, rot)),
                               vel if vel is not None else s["lin_velocity_scaling"], s["lin_acceleration_scaling"],
                               s["planning_time"])
        if not res.ok:
            raise SkillError(f"LIN to ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) failed: {res.message}")
        return res.traj

    def _lin(self, xyz, vel: float | None = None, rot: np.ndarray | None = None) -> None:
        ok, msg = self.mc.execute(self._lin_plan(xyz, vel, rot), self.s["service_timeout_s"])
        if not ok:
            raise SkillError(f"LIN execution failed: {msg}")

    def _descend(self, xyz) -> bool:
        """LIN down to a grasp pose. MoveIt monitors execution in wall time; when the software-rendered simulation
        runs slower than real time it cancels a motion that is still going. A failed execution is therefore judged by
        where tool0 actually is: within descend_reach_tol of the target counts as reached; otherwise the LIN is sent
        once more from where the arm stopped. False only when the arm still cannot get there (it is blocked)."""
        tol = self.s["descend_reach_tol"]
        for attempt in range(2):
            try:
                self._lin(xyz)
                return True
            except SkillError as e:
                if not str(e).startswith("LIN execution failed"):
                    raise
                self._sim_sleep(0.3)
                at = self._lookup("world", f"{self.ap}tool0")[:3, 3]
                miss = float(np.linalg.norm(at - np.asarray(xyz, float)))
                self.get_logger().info(f"descent attempt {attempt + 1}: {e}; tool0 {1000 * miss:.1f} mm from target")
                if miss <= tol:
                    return True
        return False

    def _lift(self, xyz, rot: np.ndarray | None = None) -> None:
        """Straight up (LIN) away from the table; when the LIN does not plan (near a padded wall the straight path can
        be invalid), a pose PTP (Pilz, then OMPL) to the same pose. Only for moves away from contact."""
        try:
            self._lin(xyz, rot=rot)
            return
        except SkillError as e:
            self.get_logger().warn(f"{e}; lifting with a pose PTP instead")
        s = self.s
        res = self.mc.plan_ptp_pose(self.groups["actor"], f"{self.ap}tool0",
                                    make_pose(xyz, self.rot if rot is None else rot), s["ptp_velocity_scaling"], s["ptp_acceleration_scaling"], s["planning_time"],
                                    attempts=s["plan_attempts"])
        if not res.ok:
            raise SkillError(f"lift to ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}) failed: {res.message}")
        ok, msg = self.mc.execute(res.traj, s["service_timeout_s"])
        if not ok:
            raise SkillError(f"lift execution failed: {msg}")

    def _gripper(self, value: float) -> dict[str, float]:
        """Move both fingers to `value` (blocked fingers stop at the object); returns the final finger positions."""
        if not self.gripper_cli.wait_for_server(timeout_sec=10.0):
            raise SkillError("actor_gripper_controller not available")
        sec = float(self.s["gripper_move_s"])
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.finger_joints
        goal.trajectory.points = [JointTrajectoryPoint(positions=[float(value)] * 2,
                                                       time_from_start=Duration(sec=int(sec),
                                                                                nanosec=int((sec % 1) * 1e9)))]
        fut = self.gripper_cli.send_goal_async(goal)
        if not wait(fut, 10.0) or fut.result() is None or not fut.result().accepted:
            raise SkillError("gripper goal rejected")
        res = fut.result().get_result_async()
        wait(res, sec * self.p["world_node"]["sim_slowdown_max"] + 10.0)   # a blocked finger ends with an error: fine
        self._sim_sleep(0.3)
        pos = self._joint_positions()
        return {j: pos.get(j, math.nan) for j in self.finger_joints}

    def _helper_at_detect(self) -> bool:
        pos = self._joint_positions()
        return all(j in pos and abs(pos[j] - q) < self.s["detect_pose_tol"]
                   for j, q in zip(self.helper_joints, self.helper_detect_q))

    # ------------------------------------------------------------------ skills

    def _run(self, name: str, res, fn, actor_home: bool = False):
        """Run a skill body; every failure becomes ok = false with a one-line reason. With actor_home (and
        skills.actor_home_after) the Actor returns to actor_home afterwards, also after a failure, so every Actor
        skill starts from the same configuration and /clair_lab/reset_episode's direct joint move stays short."""
        t0 = time.monotonic()
        try:
            fn(res)
            res.ok = True
            if not res.message:
                res.message = "ok"
        except SkillError as e:
            res.ok, res.message = False, str(e)
        except Exception as e:  # noqa: BLE001 - every failure must reach the caller as ok = false
            res.ok, res.message = False, f"{type(e).__name__}: {e}"
        if actor_home and self.s["actor_home_after"]:
            try:
                self._ptp_joints(self.groups["actor"], self.actor_joints, self.actor_home_q)
            except Exception as e:  # noqa: BLE001
                if res.ok:
                    res.ok = False
                res.message += f"; return to actor_home failed: {e}"
        dt = time.monotonic() - t0
        self.get_logger().info(f"{name}: ok={res.ok} ({dt:.1f} s wall) {res.message}")
        return res

    def _home(self, req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        """Planned PTP of the Actor to actor_home (collision-checked), skipped when it is already there. With
        actor_home_after false the episode runner calls it before each reset, whose own direct joint move is not
        collision-checked and must start near the start configuration."""
        t0 = time.monotonic()
        try:
            pos = self._joint_positions()
            q = np.array([pos.get(j, math.inf) for j in self.actor_joints])
            if np.max(np.abs(q - np.array(self.actor_home_q))) <= self.s["home_skip_tol"]:
                res.success, res.message = True, "already at actor_home"
            else:
                self._ptp_joints(self.groups["actor"], self.actor_joints, self.actor_home_q)
                res.success, res.message = True, "at actor_home"
        except Exception as e:  # noqa: BLE001 - every failure must reach the caller
            res.success, res.message = False, f"{type(e).__name__}: {e}"
        self.get_logger().info(f"home: ok={res.success} ({time.monotonic() - t0:.1f} s wall) {res.message}")
        return res

    def _probe(self, req: Probe.Request, res: Probe.Response) -> Probe.Response:
        def body(res):
            s = self.s
            self._check_xy(req.x, req.y)
            res.cube_shift = math.nan
            gt0 = self._ground_truth()
            self._gripper(self.p["actor_gripper"]["closed"])
            rot = self._probe_rotation(req.x, req.y)
            start = self._tool0_for_tcp("probe", req.x, req.y, s["probe_start_height"], rot)
            low = self._tool0_for_tcp("probe", req.x, req.y, s["probe_min_height"], rot)
            vel = s["probe_descent_speed"] / self.p["moveit"]["cartesian_limits"]["max_trans_vel"]
            self._approach(start, low, vel, rot)
            traj = self._lin_plan(low, vel, rot)
            if not self.arm_cli.wait_for_server(timeout_sec=10.0):
                raise SkillError("actor_joint_trajectory_controller not available")
            with self.lock:
                self.contacts = []
                self.hold_sent = False
            self.watch_contacts = True
            fut = self.mc.execute_async(traj)
            if fut is None:
                self.watch_contacts = False
                raise SkillError("probe descent rejected by move_group")
            end = time.monotonic() + s["service_timeout_s"]
            hit = None
            while not fut.done() and time.monotonic() < end:
                with self.lock:
                    if self.contacts:
                        hit = self.contacts[0]
                if hit is not None:
                    break   # the contact callback has already preempted the descent (_hold_actor)
                time.sleep(0.002)
            self.watch_contacts = False
            with self.lock:
                if hit is None and self.contacts:
                    hit = self.contacts[0]
            if hit is None and not fut.done():
                self._hold_actor()
                raise SkillError("probe descent timed out")
            if not wait(fut, 10.0):   # move_group reports the preempted execution as aborted
                raise SkillError("move_group did not end the preempted descent")
            self._sim_sleep(0.2)
            tcp = self._lookup("world", f"{self.ap}probe_tcp")
            res.stop_height = float(tcp[2, 3] - self.top)
            res.contact = hit is not None
            res.contact_with = hit[1] if hit else ""
            res.occupied = bool(res.stop_height > s["probe_occupied_threshold"])
            gt_stop = self._ground_truth()
            self._lift(start, rot)
            gt1 = self._ground_truth()

            def shift(a, b):
                if a is None or b is None:
                    return math.nan
                return float(max((math.hypot(b[n][0] - a[n][0], b[n][1] - a[n][1]) for n in a if n in b),
                                 default=0.0))

            res.cube_shift = shift(gt0, gt1)
            res.message = (f"stop_height {res.stop_height:.4f} m, contact {res.contact} ({res.contact_with}), "
                           f"occupied {res.occupied}, cube shift {1000 * res.cube_shift:.1f} mm "
                           f"({1000 * shift(gt0, gt_stop):.1f} mm at the stop)")
        return self._run("probe", res, body, actor_home=True)

    def _pick_place(self, req: PickPlace.Request, res: PickPlace.Response) -> PickPlace.Response:
        def body(res):
            s, g = self.s, self.p["actor_gripper"]
            res.delivered_index = -1
            self._check_xy(req.x, req.y)
            gx, gy = self.p["goal_xy"]
            gt0 = self._ground_truth() or {}
            at_goal0 = {n for n, q in gt0.items() if math.hypot(q[0] - gx, q[1] - gy) <= s["goal_tol"]}
            self._gripper(g["open"])
            hover = self._tool0_for_tcp("grasp", req.x, req.y, s["hover_height"])
            grasp = self._tool0_for_tcp("grasp", req.x, req.y, s["grasp_height"])
            self._approach(hover, grasp)
            if not self._descend(grasp):
                # The open fingers rest on a cube (grasp far off the cube centre) and the arm cannot reach the grasp
                # pose. As on the real arm this is a failed grasp, not a system error: lift away, report nothing
                # grasped (the caller reads the cube positions again).
                self._lift(hover)
                self._sim_sleep(0.5)
                res.grasped, res.delivered = False, False
                res.message = f"descent blocked at ({req.x:.3f}, {req.y:.3f}): grasped False, delivered False"
                return
            fingers = self._gripper(g["closed"])
            res.grasped = bool(all(v > g["closed"] + s["grasp_closed_margin"] for v in fingers.values()))
            edge = self.p["objects"]["cube"]["edge"]
            if res.grasped and s["attach_grasped_cube"]:
                # cube centre in the grasp TCP frame (tool z down): the cube rested on the table when grasped
                self.mc.attach_box("held_cube", f"{self.ap}grasp_tcp", (edge, edge, edge),
                                   (0, 0, s["grasp_height"] - edge / 2),
                                   [f"{self.ap}finger_left", f"{self.ap}finger_right", f"{self.ap}gripper_base",
                                    f"{self.ap}grasp_tcp"])
            try:
                self._lift(hover)
                place = self._tool0_for_tcp("grasp", gx, gy, s["place_height"])
                self._approach(self._tool0_for_tcp("grasp", gx, gy, s["hover_height"]), place,
                               carry=bool(res.grasped))
                self._lin(place)
                self._gripper(g["open"])
            finally:
                if res.grasped and s["attach_grasped_cube"]:
                    self.mc.detach("held_cube", f"{self.ap}grasp_tcp")
            self._lift(self._tool0_for_tcp("grasp", gx, gy, s["hover_height"]))
            self._sim_sleep(0.5)
            gt = self._ground_truth()
            if gt is None:
                raise SkillError("ground truth unavailable (is clair_lab_world running?)")
            names = sorted(gt, key=lambda n: int(n.split("_")[1]))
            for n in names:   # a cube that reached the goal in this call (not one already there)
                if n not in at_goal0 and math.hypot(gt[n][0] - gx, gt[n][1] - gy) <= s["goal_tol"]:
                    res.delivered, res.delivered_index = True, int(n.split("_")[1]) - 1
                    break
            fs = ", ".join(f"{1000 * v:.1f}" for v in fingers.values())
            near = min((math.hypot(gt[n][0] - gx, gt[n][1] - gy) for n in names), default=math.nan)
            res.message = (f"grasped {res.grasped} (fingers {fs} mm), delivered {res.delivered} "
                           f"(index {res.delivered_index}), nearest cube {1000 * near:.1f} mm from goal_xy")
        return self._run("pick_place", res, body, actor_home=True)

    def _take_frame(self) -> pc.Frame:
        s = self.s
        if not self._helper_at_detect():
            self._ptp_joints(self.groups["helper"], self.helper_joints, self.helper_detect_q)
        self._sim_sleep(s["image_settle_s"])
        after = self.get_clock().now().nanoseconds
        with PrivateSubs("clair_lab_skills_camera", [(t, typ, lambda m, t=t: self._store(t, m))
                                                     for t, typ in self.camera_topics]):
            end = time.monotonic() + s["image_timeout_s"]
            while True:
                with self.lock:
                    img, dep, info = (self.msgs.get(t) for t, _ in self.camera_topics)
                if (img is not None and dep is not None and info is not None and stamp_ns(img) > after
                        and stamp_ns(dep) > after):
                    break
                if time.monotonic() > end:
                    raise SkillError("no fresh RGB-D frame")
                time.sleep(0.01)
        k = self.k_default if info is None else pc.Intrinsics(info.k[0], info.k[4], info.k[2], info.k[5])
        rgb = np.frombuffer(img.data, np.uint8).reshape(img.height, img.width, -1)[:, :, :3].copy()
        depth = np.frombuffer(dep.data, np.float32).reshape(dep.height, dep.width).copy()
        hb = f"{self.hp}base"
        return pc.Frame(rgb, depth, k, self._lookup(hb, f"{self.hp}camera_optical_frame"),
                        self._lookup("world", hb), self._lookup("world", "helper_base_stored"), stamp_ns(img))

    def _noise_rng(self, seed: int) -> np.random.Generator | None:
        """Noise generator of one call: seeded by the caller (reproducible, independent between calls); None when the
        caller asks for a noise-free call (seed < 0) or sensor_noise is off."""
        if seed < 0 or not self.s["sensor_noise"]["enabled"]:
            return None
        return np.random.default_rng(int(seed))

    def _noisy(self, f: pc.Frame, rng: np.random.Generator | None) -> pc.Frame:
        if rng is None:
            return f
        n = self.s["sensor_noise"]
        return pc.add_sensor_noise(f, pc.SensorNoise.d400(n["depth_subpixel"], n["depth_f_px"], n["depth_baseline_m"],
                                                          n["rgb_std"]), rng)

    def _detect(self, req: Detect.Request, res: Detect.Response) -> Detect.Response:
        def body(res):
            s = self.s
            rng = self._noise_rng(req.noise_seed)
            f = self._noisy(self._take_frame(), rng)
            self.last_frame = f
            edge = self.p["objects"]["cube"]["edge"]
            if s["detector"] == "lab_bbox":
                b = s["bbox_detector"]
                ws = self.p["workspace"]
                cubes = pc.detect_cubes_bbox(f, self.top, edge, s["min_top_px"], s["top_face_band"], b["min_blob_px"],
                                             (float(np.mean(ws["x"])), float(np.mean(ws["y"]))), b["jitter_px"],
                                             b["win_div"], b["win_min"], b["win_max"], b["offset_max_factor"], rng)
            elif s["detector"] == "top_face":
                cubes = pc.detect_cubes(f, self.top, edge, s["min_top_px"], s["top_face_band"])
            else:
                raise SkillError(f"unknown detector {s['detector']!r}")
            res.x = [float(c.stored_xy[0]) for c in cubes]
            res.y = [float(c.stored_xy[1]) for c in cubes]
            res.x_true = [float(c.true_xy[0]) for c in cubes]
            res.y_true = [float(c.true_xy[1]) for c in cubes]
            res.stamp_ns = int(f.stamp_ns)
            if s["park_helper"]:
                self._ptp_joints(self.groups["helper"], self.helper_joints, self.helper_home_q)
            res.message = f"{len(cubes)} cubes"
        return self._run("detect", res, body)

    def _measure_ref(self, req: MeasureRef.Request, res: MeasureRef.Response) -> MeasureRef.Response:
        def body(res):
            mk = self.p["marker"]
            if req.use_last_image:
                if self.last_frame is None:
                    raise SkillError("no frame from a previous /helper/detect")
                f = self.last_frame
            else:
                f = self._noisy(self._take_frame(), self._noise_rng(req.noise_seed))
            n_ref = len(self.p["reference_points"])
            tags = pc.detect_tags(f, [int(t) for t in mk["ids"][:n_ref]], mk["opencv_dictionary"],
                                  corner_refine=mk.get("corner_refine", "CORNER_REFINE_NONE"))
            res.ids = [t.tag_id for t in tags]
            res.found = [t.found for t in tags]
            res.x = [float(t.stored_xy[0]) for t in tags]
            res.y = [float(t.stored_xy[1]) for t in tags]
            res.x_true = [float(t.true_xy[0]) for t in tags]
            res.y_true = [float(t.true_xy[1]) for t in tags]
            res.message = f"found {[t.tag_id for t in tags if t.found]} of {res.ids}"
        return self._run("measure_ref", res, body)


def main(argv=None):
    rclpy.init(args=argv)
    node = Skills()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

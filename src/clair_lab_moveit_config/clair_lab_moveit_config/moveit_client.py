"""Small rclpy client for move_group (no moveit_py): plan through /plan_kinematic_path with an explicit pipeline and
planner (Pilz PTP / LIN, OMPL RRTConnect), execute through /execute_trajectory (cancellable), forward kinematics
through /compute_fk, and planning-scene edits through /apply_planning_scene.

The node that owns this client must spin in a MultiThreadedExecutor (the waits below poll futures that other threads
complete); `wait` polls with a wall-clock timeout.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (AttachedCollisionObject, BoundingVolume, CollisionObject, Constraints, JointConstraint,
                             MotionPlanRequest, MoveItErrorCodes, OrientationConstraint, PlanningScene,
                             PositionConstraint, RobotState, RobotTrajectory)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPositionFK, GetPositionIK
from rclpy.action import ActionClient
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

PILZ = "pilz_industrial_motion_planner"
OMPL = "ompl"


def wait(fut, timeout_s: float, poll_s: float = 0.01) -> bool:
    end = time.monotonic() + timeout_s
    while not fut.done():
        if time.monotonic() > end:
            return False
        time.sleep(poll_s)
    return True


def quat_from_matrix(r: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w) of a 3x3 rotation."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return tuple(q)


def down_rotation(yaw: float) -> np.ndarray:
    """Tool z axis pointing down: R = Rz(yaw) Rx(pi)."""
    c, s = math.cos(yaw), math.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    rx = np.diag([1.0, -1.0, -1.0])
    return rz @ rx


def make_pose(xyz, rot: np.ndarray) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in xyz)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = quat_from_matrix(rot)
    return p


@dataclass
class PlanResult:
    ok: bool
    traj: RobotTrajectory | None
    planning_time: float
    error_code: int
    pipeline: str
    planner: str
    message: str = ""


class MoveItClient:
    def __init__(self, node: Node, frame: str = "world", callback_group=None):
        self.node = node
        self.frame = frame
        kw = {"callback_group": callback_group} if callback_group is not None else {}
        self.plan_cli = node.create_client(GetMotionPlan, "/plan_kinematic_path", **kw)
        self.fk_cli = node.create_client(GetPositionFK, "/compute_fk", **kw)
        self.ik_cli = node.create_client(GetPositionIK, "/compute_ik", **kw)
        self.scene_cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene", **kw)
        self.exec_cli = ActionClient(node, ExecuteTrajectory, "/execute_trajectory", **kw)
        self._goal_handle = None
        # extra wall seconds allowed per second of trajectory, on top of the timeout of execute(); a simulation that
        # runs slower than real time needs more wall time for the same trajectory
        self.exec_time_factor = 0.0

    def wait_ready(self, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        for cli in (self.plan_cli, self.fk_cli, self.scene_cli):
            if not cli.wait_for_service(timeout_sec=max(0.1, end - time.monotonic())):
                return False
        return self.exec_cli.wait_for_server(timeout_sec=max(0.1, end - time.monotonic()))

    # ------------------------------------------------------------------ requests

    def _request(self, group: str, pipeline: str, planner: str, vel: float, acc: float, planning_time: float,
                 start: RobotState | None) -> MotionPlanRequest:
        req = MotionPlanRequest()
        req.group_name = group
        req.pipeline_id = pipeline
        req.planner_id = planner
        req.num_planning_attempts = 1
        req.allowed_planning_time = float(planning_time)
        req.max_velocity_scaling_factor = float(vel)
        req.max_acceleration_scaling_factor = float(acc)
        if start is not None:
            req.start_state = start
        else:
            req.start_state.is_diff = True
        return req

    @staticmethod
    def joint_goal(names, values, tol: float = 1e-4) -> Constraints:
        c = Constraints()
        for n, v in zip(names, values):
            c.joint_constraints.append(JointConstraint(joint_name=n, position=float(v), tolerance_above=tol,
                                                       tolerance_below=tol, weight=1.0))
        return c

    def pose_goal(self, link: str, pose: Pose, pos_tol: float = 1e-4, rot_tol: float = 1e-3) -> Constraints:
        c = Constraints()
        pc = PositionConstraint()
        pc.header.frame_id = self.frame
        pc.link_name = link
        bv = BoundingVolume()
        bv.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[pos_tol]))
        bp = Pose()
        bp.position = pose.position
        bp.orientation.w = 1.0
        bv.primitive_poses.append(bp)
        pc.constraint_region = bv
        pc.weight = 1.0
        oc = OrientationConstraint()
        oc.header.frame_id = self.frame
        oc.link_name = link
        oc.orientation = pose.orientation
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = rot_tol
        oc.weight = 1.0
        c.position_constraints.append(pc)
        c.orientation_constraints.append(oc)
        return c

    def plan(self, group: str, goal: Constraints, pipeline: str = PILZ, planner: str = "PTP", vel: float = 0.5,
             acc: float = 0.5, planning_time: float = 5.0, start: RobotState | None = None,
             timeout_s: float = 30.0) -> PlanResult:
        req = GetMotionPlan.Request()
        req.motion_plan_request = self._request(group, pipeline, planner, vel, acc, planning_time, start)
        req.motion_plan_request.goal_constraints.append(goal)
        t0 = time.monotonic()
        fut = self.plan_cli.call_async(req)
        if not wait(fut, timeout_s) or fut.result() is None:
            return PlanResult(False, None, time.monotonic() - t0, -1, pipeline, planner, "plan request timed out")
        r = fut.result().motion_plan_response
        ok = r.error_code.val == MoveItErrorCodes.SUCCESS and len(r.trajectory.joint_trajectory.points) > 0
        # wall time of the request (Pilz reports planning_time = 0)
        return PlanResult(ok, r.trajectory if ok else None, time.monotonic() - t0,
                          r.error_code.val, pipeline, planner, "" if ok else f"MoveIt error {r.error_code.val}")

    def plan_ptp(self, group: str, goal: Constraints, vel: float, acc: float, planning_time: float,
                 start: RobotState | None = None, fallback: bool = True, attempts: int = 1,
                 ompl_scale: float = 1.0) -> PlanResult:
        """Pilz PTP; OMPL RRTConnect when Pilz fails, up to `attempts` times (an OMPL path can fail move_group's
        final validity check after smoothing, e.g. a finger grazing a wall; a new attempt samples a new path).
        OMPL plans use vel and acc times ompl_scale."""
        r = self.plan(group, goal, PILZ, "PTP", vel, acc, planning_time, start)
        if r.ok or not fallback:
            return r
        codes = [r.error_code]
        for _ in range(max(1, attempts)):
            r2 = self.plan(group, goal, OMPL, "RRTConnectkConfigDefault", vel * ompl_scale, acc * ompl_scale,
                           planning_time, start)
            if r2.ok:
                return r2
            codes.append(r2.error_code)
        r2.message = f"Pilz PTP and OMPL failed (error codes {codes})"
        return r2

    def plan_ptp_pose(self, group: str, link: str, pose: Pose, vel: float, acc: float, planning_time: float,
                      fallback: bool = True, attempts: int = 2, ompl_scale: float = 1.0) -> PlanResult:
        """PTP to a pose: Pilz PTP with the pose goal (straight joint-space path); if that fails (no IK on Pilz's
        branch, or the straight path collides), OMPL RRTConnect with the same pose goal, up to `attempts` times, then
        OMPL to the joint values of one collision-free IK solution."""
        r = self.plan(group, self.pose_goal(link, pose), PILZ, "PTP", vel, acc, planning_time)
        if r.ok or not fallback:
            return r
        codes = [r.error_code]
        for _ in range(max(1, attempts)):
            r2 = self.plan(group, self.pose_goal(link, pose), OMPL, "RRTConnectkConfigDefault", vel * ompl_scale,
                           acc * ompl_scale, planning_time)
            if r2.ok:
                return r2
            codes.append(r2.error_code)
        # last resort: OMPL can fail to sample a goal state when the collision-free IK branch is narrow; plan to the
        # joint values of a collision-free IK solution (seeded from the current state) instead
        sol = self.ik(group, link, pose)
        if sol is not None:
            r3 = self.plan(group, self.joint_goal(list(sol), list(sol.values())), OMPL, "RRTConnectkConfigDefault",
                           vel * ompl_scale, acc * ompl_scale, planning_time)
            if r3.ok:
                return r3
            codes.append(r3.error_code)
        r2.message = f"Pilz PTP, OMPL and OMPL to an IK joint goal failed (error codes {codes})"
        return r2

    def plan_lin(self, group: str, goal: Constraints, vel: float, acc: float, planning_time: float,
                 start: RobotState | None = None) -> PlanResult:
        return self.plan(group, goal, PILZ, "LIN", vel, acc, planning_time, start)

    # ------------------------------------------------------------------ execution

    def execute_async(self, traj: RobotTrajectory, timeout_s: float = 20.0):
        """Send the trajectory; returns the result future (None if the goal was rejected)."""
        goal = ExecuteTrajectory.Goal(trajectory=traj)
        fut = self.exec_cli.send_goal_async(goal)
        if not wait(fut, timeout_s) or fut.result() is None or not fut.result().accepted:
            return None
        self._goal_handle = fut.result()
        return self._goal_handle.get_result_async()

    def execute(self, traj: RobotTrajectory, timeout_s: float) -> tuple[bool, str]:
        res = self.execute_async(traj)
        if res is None:
            return False, "execute_trajectory goal rejected"
        pts = traj.joint_trajectory.points
        duration = (pts[-1].time_from_start.sec + 1e-9 * pts[-1].time_from_start.nanosec) if pts else 0.0
        if not wait(res, timeout_s + self.exec_time_factor * duration):
            self.cancel()
            return False, "execution timed out"
        code = res.result().result.error_code.val
        return code == MoveItErrorCodes.SUCCESS, "" if code == MoveItErrorCodes.SUCCESS else f"execution error {code}"

    def cancel(self, timeout_s: float = 5.0) -> None:
        if self._goal_handle is not None:
            fut = self._goal_handle.cancel_goal_async()
            wait(fut, timeout_s)

    # ------------------------------------------------------------------ FK and scene

    def fk(self, links: list[str], joint_names: list[str], positions: list[float],
           timeout_s: float = 10.0) -> dict[str, PoseStamped] | None:
        req = GetPositionFK.Request()
        req.header.frame_id = self.frame
        req.fk_link_names = list(links)
        req.robot_state.joint_state.name = list(joint_names)
        req.robot_state.joint_state.position = [float(v) for v in positions]
        req.robot_state.is_diff = True
        fut = self.fk_cli.call_async(req)
        if not wait(fut, timeout_s) or fut.result() is None:
            return None
        r = fut.result()
        if r.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        return dict(zip(r.fk_link_names, r.pose_stamped))

    def ik(self, group: str, link: str, pose: Pose, avoid_collisions: bool = True, timeout_s: float = 1.0,
           seed: dict[str, float] | None = None):
        """Collision-free IK from the current state (or from `seed`, joint name -> value, for the joints it names);
        joint positions of the group or None."""
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = group
        r.ik_link_name = link
        r.avoid_collisions = avoid_collisions
        r.pose_stamped = PoseStamped()
        r.pose_stamped.header.frame_id = self.frame
        r.pose_stamped.pose = pose
        r.robot_state.is_diff = True
        if seed:
            r.robot_state.joint_state.name = list(seed)
            r.robot_state.joint_state.position = [float(v) for v in seed.values()]
        r.timeout.sec = int(timeout_s)
        r.timeout.nanosec = int((timeout_s % 1) * 1e9)
        fut = self.ik_cli.call_async(req)
        if not wait(fut, timeout_s + 10.0) or fut.result() is None:
            return None
        res = fut.result()
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        return dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))

    def apply_scene(self, scene: PlanningScene, timeout_s: float = 10.0) -> bool:
        fut = self.scene_cli.call_async(ApplyPlanningScene.Request(scene=scene))
        return wait(fut, timeout_s) and fut.result() is not None and fut.result().success

    def attach_box(self, name: str, link: str, size, xyz_in_link, touch_links: list[str]) -> bool:
        aco = AttachedCollisionObject()
        aco.link_name = link
        aco.touch_links = list(touch_links)
        co = aco.object
        co.header.frame_id = link
        co.id = name
        co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(s) for s in size]))
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in xyz_in_link)
        p.orientation.w = 1.0
        co.primitive_poses.append(p)
        co.operation = CollisionObject.ADD
        ps = PlanningScene(is_diff=True)
        ps.robot_state.is_diff = True
        ps.robot_state.attached_collision_objects.append(aco)
        return self.apply_scene(ps)

    def detach(self, name: str, link: str) -> bool:
        aco = AttachedCollisionObject()
        aco.link_name = link
        aco.object.id = name
        aco.object.operation = CollisionObject.REMOVE
        ps = PlanningScene(is_diff=True)
        ps.robot_state.is_diff = True
        ps.robot_state.attached_collision_objects.append(aco)
        co = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        co.header.frame_id = self.frame
        ps.world.collision_objects.append(co)
        return self.apply_scene(ps)

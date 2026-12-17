"""clair_lab_world: the episode-level interface of the twin (Gazebo side of the planner <-> Gazebo contract).

Services (types in clair_lab_interfaces):
  /clair_lab/reset_episode     ResetEpisode     arms to their start configurations (and gripper open), remove every
                                                cube_*, spawn cube_1 .. cube_M at the given (x, y) resting on the table,
                                                set D, wait until arms and cubes settle, check the cube poses
  /clair_lab/set_deviation     SetDeviation     static TF world -> helper_base_stored = D
  /clair_lab/get_ground_truth  GetGroundTruth   cube poses from Gazebo and the current D (logging only)
  /clair_lab/remove_cube       RemoveCube       remove one cube (a delivered cube leaves the task)

The node owns the static TF world -> helper_base_stored. Parameters dev_x, dev_y, dev_yaw (launch args) are the
initial D. Every tolerance and timing comes from lab_params.yaml (world_node:). Simulation only.
"""

from __future__ import annotations

import math
import os
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, TransformStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from tf2_ros import StaticTransformBroadcaster
from trajectory_msgs.msg import JointTrajectoryPoint

from clair_lab_interfaces.srv import GetGroundTruth, RemoveCube, ResetEpisode, SetDeviation
from clair_lab_gazebo import generate as gen
from clair_lab_gazebo import gz_world
from clair_lab_gazebo.private_subs import PrivateSubs


def _duration(seconds: float) -> Duration:
    return Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))


class ClairLabWorld(Node):
    def __init__(self):
        super().__init__("clair_lab_world", parameter_overrides=[Parameter("use_sim_time", value=True)])
        for name, default in (("dev_x", 0.0), ("dev_y", 0.0), ("dev_yaw", 0.0)):
            self.declare_parameter(name, default)
        self.declare_parameter("gen_dir", "/tmp/clair_lab_gen")
        self.p = gen.load_params()
        self.cfg = self.p["world_node"]
        self.world = self.p["world_name"]
        roles = {r["role"]: r for r in self.p["robots"].values()}
        self.arms = {}
        for role in ("helper", "actor"):
            r = roles[role]
            self.arms[role] = {"controller": f"{role}_joint_trajectory_controller",
                               "joints": [r["prefix"] + j for j in gen.UR_JOINTS],
                               "start": [float(q) for q in r["initial_joints"]]}
        ap = roles["actor"]["prefix"]
        self.gripper = {"controller": "actor_gripper_controller",
                        "joints": [f"{ap}finger_left_joint", f"{ap}finger_right_joint"],
                        "start": [float(self.p["actor_gripper"]["open"])] * 2}

        gen_dir = self.get_parameter("gen_dir").value
        os.makedirs(gen_dir, exist_ok=True)
        self.cube_sdf = os.path.join(gen_dir, "cube.sdf")
        with open(self.cube_sdf, "w", encoding="utf-8") as f:
            f.write(gen.cube_sdf(self.p, "cube"))

        self.cb_io = ReentrantCallbackGroup()            # action clients, joint states
        self.cb_srv = MutuallyExclusiveCallbackGroup()   # one service request at a time
        self.lock = threading.Lock()
        self.joint_state: JointState | None = None
        # /joint_states is subscribed only while the arms are sent to their start configurations (_move_to_start):
        # at 500 Hz of simulation time it costs a large share of a core when the simulation runs faster than real time
        self.action_clients = {}
        for g in list(self.arms.values()) + [self.gripper]:
            self.action_clients[g["controller"]] = ActionClient(
                self, FollowJointTrajectory, f"/{g['controller']}/follow_joint_trajectory", callback_group=self.cb_io)

        self.tf = StaticTransformBroadcaster(self)
        self.dev = (0.0, 0.0, 0.0)
        self._set_dev(*(float(self.get_parameter(n).value) for n in ("dev_x", "dev_y", "dev_yaw")))

        self.create_service(ResetEpisode, "/clair_lab/reset_episode", self._reset, callback_group=self.cb_srv)
        self.create_service(SetDeviation, "/clair_lab/set_deviation", self._set_dev_srv, callback_group=self.cb_srv)
        self.create_service(GetGroundTruth, "/clair_lab/get_ground_truth", self._ground_truth,
                            callback_group=self.cb_srv)
        self.create_service(RemoveCube, "/clair_lab/remove_cube", self._remove_cube, callback_group=self.cb_srv)
        self.get_logger().info(f"clair_lab_world ready: world '{self.world}', D = {self.dev}")

    # ------------------------------------------------------------------ helpers

    def _on_js(self, msg: JointState) -> None:
        with self.lock:
            self.joint_state = msg

    def _set_dev(self, dx: float, dy: float, dyaw: float) -> None:
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = "helper_base_stored"
        t.transform.translation.x, t.transform.translation.y = dx, dy
        t.transform.rotation.z, t.transform.rotation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
        self.tf.sendTransform(t)
        self.dev = (dx, dy, dyaw)

    def _wait(self, cond, timeout_s: float, poll_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(poll_s)
        return cond()

    def _sim_sleep(self, seconds: float) -> None:
        t0 = self.get_clock().now().nanoseconds
        self._wait(lambda: self.get_clock().now().nanoseconds - t0 >= seconds * 1e9, seconds * 50 + 30,
                   self.cfg["poll_s"])

    def _positions(self) -> dict[str, tuple[float, float]]:
        with self.lock:
            js = self.joint_state
        if js is None:
            return {}
        vel = list(js.velocity) if len(js.velocity) == len(js.name) else [0.0] * len(js.name)
        return {n: (q, v) for n, q, v in zip(js.name, js.position, vel)}

    def _send(self, g: dict, slow: float = 1.0) -> object:
        """Send group g to its start configuration (duration x slow); returns the result future (or raises)."""
        cli = self.action_clients[g["controller"]]
        if not cli.wait_for_server(timeout_sec=self.cfg["server_timeout_s"]):
            raise RuntimeError(f"{g['controller']} action server not available")
        pos = self._positions()
        dist = max((abs(pos[j][0] - q) for j, q in zip(g["joints"], g["start"]) if j in pos), default=math.pi)
        speed = self.cfg["gripper_speed"] if g is self.gripper else self.cfg["arm_speed"]
        seconds = slow * max(self.cfg["min_move_time"], dist / speed)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = g["joints"]
        goal.trajectory.points = [JointTrajectoryPoint(positions=g["start"], time_from_start=_duration(seconds))]
        fut = cli.send_goal_async(goal)
        if not self._wait(fut.done, self.cfg["server_timeout_s"], self.cfg["poll_s"]) or not fut.result().accepted:
            raise RuntimeError(f"{g['controller']} rejected the goal")
        return fut.result().get_result_async(), seconds

    def _move_to_start(self) -> str:
        with self.lock:
            self.joint_state = None
        with PrivateSubs("clair_lab_world_js", [("/joint_states", JointState, self._on_js)]):
            if not self._wait(lambda: self.joint_state is not None, self.cfg["server_timeout_s"], self.cfg["poll_s"]):
                raise RuntimeError("no /joint_states")
            return self._move_to_start_sub()

    def _move_to_start_sub(self) -> str:
        # a move the controller aborts (state tolerance, e.g. on a CPU-starved machine) is sent once more, 3x slower;
        # when the first move succeeds, nothing changes
        try:
            return self._move_to_start_once(1.0)
        except RuntimeError as e:
            self.get_logger().warn(f"move to start failed ({e}); retrying 3x slower")
            return self._move_to_start_once(3.0)

    def _move_to_start_once(self, slow: float) -> str:
        groups = list(self.arms.values()) + [self.gripper]
        pending = [(g, *self._send(g, slow)) for g in groups]     # all groups move at the same time
        for g, res, seconds in pending:
            if not self._wait(res.done, seconds * self.cfg["sim_slowdown_max"] + self.cfg["server_timeout_s"],
                              self.cfg["poll_s"]):
                raise RuntimeError(f"{g['controller']} did not finish")

        def settled() -> bool:
            pos = self._positions()
            for g in groups:
                tol = self.cfg["gripper_tol"] if g is self.gripper else self.cfg["joint_tol"]
                for j, q in zip(g["joints"], g["start"]):
                    if j not in pos or abs(pos[j][0] - q) > tol or abs(pos[j][1]) > self.cfg["joint_vel_tol"]:
                        return False
            return True

        if not self._wait(settled, self.cfg["settle_timeout_s"], self.cfg["poll_s"]):
            pos = self._positions()
            worst = max((abs(pos[j][0] - q), j) for g in groups for j, q in zip(g["joints"], g["start"]) if j in pos)
            raise RuntimeError(f"arms did not settle at their start configurations (worst {worst[1]}: {worst[0]:.4f})")
        return "arms at start"

    # ------------------------------------------------------------------ services

    def _reset(self, req: ResetEpisode.Request, res: ResetEpisode.Response) -> ResetEpisode.Response:
        t0 = time.monotonic()
        xs, ys = list(req.cube_x), list(req.cube_y)
        res.ok = False
        if len(xs) != len(ys):
            res.message = f"cube_x has {len(xs)} values and cube_y {len(ys)}"
            return res
        (tx0, tx1), (ty0, ty1) = self._table_xy()
        bad = [(x, y) for x, y in zip(xs, ys) if not (tx0 <= x <= tx1 and ty0 <= y <= ty1)]
        if bad:
            res.message = f"cubes outside table2: {bad}"
            return res
        if not all(math.isfinite(v) for v in (req.dev_x, req.dev_y, req.dev_yaw)):
            res.message = "D is not finite"
            return res
        try:
            self._move_to_start()
            tmo = int(self.cfg["gz_timeout_ms"])
            for name in sorted(gz_world.cube_poses(self.world)):
                gz_world.remove_model(self.world, name, tmo)
            c = self.p["objects"]["cube"]
            z = self.p["table_top_z"] + c["edge"] / 2 + c["spawn_clearance"]
            yaws = list(req.cube_yaw) or [0.0] * len(xs)
            if len(yaws) != len(xs):
                raise RuntimeError(f"cube_yaw has {len(yaws)} values for {len(xs)} cubes")
            for k, (x, y, yw) in enumerate(zip(xs, ys, yaws), start=1):
                gz_world.spawn_model(self.world, f"cube_{k}", self.cube_sdf, x, y, z, tmo, yaw=yw)
            self._set_dev(req.dev_x, req.dev_y, req.dev_yaw)
            self._sim_sleep(self.cfg["cube_settle_s"])
            gt = gz_world.cube_poses(self.world)
            want = {f"cube_{k}": (x, y) for k, (x, y) in enumerate(zip(xs, ys), start=1)}
            if set(gt) != set(want):
                raise RuntimeError(f"cubes in Gazebo {sorted(gt)} != requested {sorted(want)}")
            err = max((math.hypot(gt[n][0] - x, gt[n][1] - y) for n, (x, y) in want.items()), default=0.0)
            if err > self.cfg["cube_pos_tol"]:
                raise RuntimeError(f"a cube moved {100 * err:.2f} cm while settling")
        except (RuntimeError, gz_world.GzError) as e:
            res.message = str(e)
            self.get_logger().error(f"reset_episode failed: {e}")
            return res
        res.ok = True
        res.message = (f"{len(xs)} cubes, D = ({req.dev_x:.4f}, {req.dev_y:.4f}, {req.dev_yaw:.5f}), max cube "
                       f"offset {1000 * err:.2f} mm, {time.monotonic() - t0:.1f} s wall")
        self.get_logger().info(f"reset_episode: {res.message}")
        return res

    def _table_xy(self):
        t = self.p["tables"]["table2"]
        (cx, cy), (sx, sy) = t["center_xy"], t["size_xy"]
        return (cx - sx / 2, cx + sx / 2), (cy - sy / 2, cy + sy / 2)

    def _set_dev_srv(self, req: SetDeviation.Request, res: SetDeviation.Response) -> SetDeviation.Response:
        if not all(math.isfinite(v) for v in (req.dev_x, req.dev_y, req.dev_yaw)):
            res.ok, res.message = False, "D is not finite"
            return res
        self._set_dev(req.dev_x, req.dev_y, req.dev_yaw)
        res.ok, res.message = True, f"D = {self.dev}"
        return res

    def _remove_cube(self, req: RemoveCube.Request, res: RemoveCube.Response) -> RemoveCube.Response:
        res.ok = False
        if not req.name.startswith("cube_"):
            res.message = f"not a cube: {req.name!r}"
            return res
        # the ign CLI calls fail now and then on a loaded machine (empty reply, std::system_error): try a few times
        for attempt in range(int(self.cfg["gz_cli_attempts"])):
            try:
                if req.name not in gz_world.cube_poses(self.world):
                    if attempt == 0:
                        res.message = f"{req.name} is not in the world"
                        return res
                    break
                gz_world.remove_model(self.world, req.name, int(self.cfg["gz_timeout_ms"]))
                if req.name not in gz_world.cube_poses(self.world):
                    break
                res.message = f"{req.name} still in the world after removal"
            except gz_world.GzError as e:
                res.message = str(e)
            time.sleep(1.0)
        else:
            return res
        res.ok, res.message = True, f"removed {req.name}"
        return res

    def _ground_truth(self, req: GetGroundTruth.Request, res: GetGroundTruth.Response) -> GetGroundTruth.Response:
        try:
            gt = gz_world.cube_poses(self.world)
        except gz_world.GzError as e:
            res.ok, res.message = False, str(e)
            return res
        for name in sorted(gt, key=lambda n: int(n.split("_")[1])):
            x, y, z, qx, qy, qz, qw = gt[name]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, z
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
            res.cube_names.append(name)
            res.cube_poses.append(pose)
        res.dev_x, res.dev_y, res.dev_yaw = self.dev
        res.ok, res.message = True, f"{len(gt)} cubes"
        return res


def main(argv=None):
    rclpy.init(args=argv)
    node = ClairLabWorld()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

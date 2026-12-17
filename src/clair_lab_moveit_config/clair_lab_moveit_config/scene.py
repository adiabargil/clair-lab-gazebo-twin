"""scene_loader: the static MoveIt planning scene of the CLAIR lab twin, from lab_params.yaml.

Boxes for table1, table2 (tops lowered by moveit.table_scene_clearance so that the robot bases standing on them do not
count as colliding), the room walls and any keep-out boxes. Cubes are NOT in the scene: the Actor is blind to them by
design (contact is what the probe measures); a grasped cube is attached by the skills node while it is held.
Applied once through /apply_planning_scene, then the node exits.
"""

from __future__ import annotations

import sys

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

from clair_lab_gazebo import generate as gen


def box(name: str, frame: str, size, center) -> CollisionObject:
    co = CollisionObject()
    co.header.frame_id = frame
    co.id = name
    prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(s) for s in size])
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(c) for c in center)
    pose.orientation.w = 1.0
    co.primitives.append(prim)
    co.primitive_poses.append(pose)
    co.operation = CollisionObject.ADD
    return co


def scene_objects(p: dict) -> list[CollisionObject]:
    frame = p["moveit"]["planning_frame"]
    top = p["table_top_z"] - p["moveit"]["table_scene_clearance"]
    h = p["table_height"]
    objs = []
    for name, t in p["tables"].items():
        (cx, cy), (sx, sy) = t["center_xy"], t["size_xy"]
        objs.append(box(name, frame, (sx, sy, h), (cx, cy, top - h / 2)))
    pad = p["moveit"]["wall_scene_padding"]
    for name, w in p.get("walls", {}).items():   # inflated on every side: the walls are 1 cm thin
        objs.append(box(name, frame, [v + 2 * pad for v in w["size"]], w["center"]))
    for name, k in p.get("keepout_boxes", {}).items():
        objs.append(box(name, frame, k["size"], k["center"]))
    return objs


def main(argv=None):
    rclpy.init(args=argv)
    node = Node("clair_lab_scene_loader")
    p = gen.load_params()
    cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    if not cli.wait_for_service(timeout_sec=120.0):
        node.get_logger().error("/apply_planning_scene not available")
        rclpy.shutdown()
        sys.exit(1)
    ps = PlanningScene(is_diff=True)
    ps.world.collision_objects = scene_objects(p)
    fut = cli.call_async(ApplyPlanningScene.Request(scene=ps))
    rclpy.spin_until_future_complete(node, fut, timeout_sec=30.0)
    ok = fut.done() and fut.result() is not None and fut.result().success
    node.get_logger().info(f"planning scene: {len(ps.world.collision_objects)} objects "
                           f"({', '.join(o.id for o in ps.world.collision_objects)}), success={ok}")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

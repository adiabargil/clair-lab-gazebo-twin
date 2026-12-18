"""Generate the CLAIR lab twin for Gazebo from config/lab_params.yaml.

Outputs (in --out, default /tmp/clair_lab_gen):
  clair_lab_ref<k>.sdf     the static world: floor, two tables, room walls, optional keep-out boxes, workspace outline, goal marker,
                           k reference-point fiducials (k = 1 or 2)
  clair_lab_robots.urdf    one URDF with both arms (helper_ = ur5e_1, actor_ = ur5e_2) from the installed ur_description,
                           the D415 RGB-D sensor on the Helper wrist and the OnRobot 2FG7 (onrobot_2fg7_description) on the Actor;
                           one ros2_control plugin for the whole cell
  controllers.yaml         joint_state_broadcaster, helper/actor joint trajectory controllers, actor gripper controller

No number is typed here: every physical value comes from lab_params.yaml. Run where ROS is installed (needs xacro and the installed
ur_description); `--urdf-in-helper/--urdf-in-actor` let a test feed pre-expanded URDFs instead of calling xacro.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import yaml

UR_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
             "wrist_3_joint")

FLAVORS = {
    # Gazebo Fortress (the ROS 2 Humble default; ur_simulation_gz humble uses ignition.msgs and ign_ros2_control)
    "fortress": {
        "sys": lambda n: (f"ignition-gazebo-{n}-system", f"ignition::gazebo::systems::{_camel(n)}"),
        "frame_tag": "ignition_frame_id",
        "msgs": "ignition.msgs",
    },
    # Gazebo Harmonic / Garden (gz names)
    "harmonic": {
        "sys": lambda n: (f"gz-sim-{n}-system", f"gz::sim::systems::{_camel(n)}"),
        "frame_tag": "gz_frame_id",
        "msgs": "gz.msgs",
    },
}


def _camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("-"))


def default_params_path() -> str:
    # CLAIR_LAB_PARAMS names another parameter file, so a variant of the twin runs without touching lab_params.yaml
    if os.environ.get("CLAIR_LAB_PARAMS"):
        return os.environ["CLAIR_LAB_PARAMS"]
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory("clair_lab_gazebo"), "config", "lab_params.yaml")
    except Exception:  # running from the source tree
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "lab_params.yaml")


def load_params(path: str | None = None) -> dict:
    """The twin's parameters: lab_params.yaml (or the file named by $CLAIR_LAB_PARAMS)."""
    with open(path or default_params_path(), encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt(*v: float) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


# ------------------------------------------------------------------ rotations


def rpy_from_matrix(r) -> tuple[float, float, float]:
    """URDF/SDF rpy (R = Rz(yaw) Ry(pitch) Rx(roll)) from a 3x3 rotation given as nested lists."""
    sp = -r[2][0]
    if abs(sp) > 1.0 - 1e-9:  # gimbal lock: roll is not identifiable, set it to 0
        pitch = math.copysign(math.pi / 2, sp)
        yaw = math.atan2(-r[0][1], r[1][1])
        return 0.0, pitch, yaw
    pitch = math.asin(sp)
    return math.atan2(r[2][1], r[2][2]), pitch, math.atan2(r[1][0], r[0][0])


def matrix_from_rpy(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(a):
    n = math.sqrt(sum(x * x for x in a))
    if n < 1e-12:
        raise ValueError("zero vector")
    return [x / n for x in a]


def camera_link_rpy(optical_axis, image_x) -> tuple[float, float, float]:
    """rpy of a Gazebo camera link (x = optical axis, y = image left, z = image up) in its parent frame."""
    a = _unit(optical_axis)
    u = _unit(image_x)
    if abs(sum(p * q for p, q in zip(a, u))) > 1e-6:
        raise ValueError("helper_camera: optical_axis and image_x must be orthogonal")
    y = [-v for v in u]
    z = _cross(a, y)
    r = [[a[i], y[i], z[i]] for i in range(3)]
    return rpy_from_matrix(r)


def base_link_yaw(p: dict, robot: dict) -> float:
    conv = p["pose_convention"]
    if conv == "ur_base":
        return math.remainder(robot["yaw"] + math.pi, 2 * math.pi)
    if conv == "base_link":
        return robot["yaw"]
    raise ValueError(f"pose_convention must be 'ur_base' or 'base_link', got {conv!r}")


# ------------------------------------------------------------------ world SDF


def _box_link(name, size, pose, color, collision=True, alpha=1.0, mass=None):
    sz = fmt(*size)
    col = (f"<collision name='{name}_col'><geometry><box><size>{sz}</size></box></geometry></collision>"
           if collision else "")
    inertial = ""
    if mass is not None:
        ixx = mass * (size[1] ** 2 + size[2] ** 2) / 12
        iyy = mass * (size[0] ** 2 + size[2] ** 2) / 12
        izz = mass * (size[0] ** 2 + size[1] ** 2) / 12
        inertial = (f"<inertial><mass>{mass:.6g}</mass><inertia><ixx>{ixx:.6g}</ixx><iyy>{iyy:.6g}</iyy>"
                    f"<izz>{izz:.6g}</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>")
    c = fmt(*color)
    tr = f"<transparency>{1.0 - alpha:.3g}</transparency>" if alpha < 1.0 else ""
    return (f"<link name='{name}'><pose>{fmt(*pose)}</pose>{inertial}{col}"
            f"<visual name='{name}_vis'><geometry><box><size>{sz}</size></box></geometry>"
            f"<material><ambient>{c} {alpha}</ambient><diffuse>{c} {alpha}</diffuse></material>{tr}</visual></link>")


def table_links(p: dict, name: str, t: dict) -> str:
    """Links of one table: a top slab whose top face is at table_top_z, an apron of four boards under its edges and
    four legs down to the floor (table_geometry in lab_params.yaml). Every part has collision."""
    g = p["table_geometry"]
    top, h = p["table_top_z"], p["table_height"]
    cx, cy = t["center_xy"]
    sx, sy = t["size_xy"]
    tt, leg, inset = g["top_thickness"], g["leg_size"], g["leg_inset"]
    ah, at = g["apron_height"], g["apron_thickness"]
    wood, metal = tuple(g["top_color"]), tuple(g["frame_color"])
    links = [_box_link(f"{name}_top", (sx, sy, tt), (cx, cy, top - tt / 2, 0, 0, 0), wood)]
    # leg centres, inset from the top's edges
    lx, ly = sx / 2 - inset - leg / 2, sy / 2 - inset - leg / 2
    leg_h = h - tt
    for i, (dx, dy) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        links.append(_box_link(f"{name}_leg{i + 1}", (leg, leg, leg_h),
                               (cx + dx * lx, cy + dy * ly, top - tt - leg_h / 2, 0, 0, 0), metal))
    # apron boards between the legs, flush with the legs' outer faces
    z = top - tt - ah / 2
    ox, oy = lx + leg / 2 - at / 2, ly + leg / 2 - at / 2
    for k, (pos, size) in enumerate((((cx, cy + oy), (2 * lx, at, ah)), ((cx, cy - oy), (2 * lx, at, ah)),
                                     ((cx + ox, cy), (at, 2 * ly, ah)), ((cx - ox, cy), (at, 2 * ly, ah)))):
        links.append(_box_link(f"{name}_apron{k + 1}", size, (*pos, z, 0, 0, 0), metal))
    return "".join(links)


def _static_model(name, links_xml):
    return f"<model name='{name}'><static>true</static>{links_xml}</model>"


def marker_outer_side(p: dict) -> float:
    """Printed side incl. the white border: the tag size is the black square of `black_cells` cells."""
    mk = p["marker"]
    return mk["size"] * mk["total_cells"] / mk["black_cells"]


def tag_texture_name(p: dict, tag_id: int) -> str:
    return f"{p['marker']['family']}_{tag_id:05d}.png"


def write_tag_textures(p: dict, out_dir: str) -> list[str]:
    """PNG of each reference tag: the black-bordered code from OpenCV's AprilTag dictionary plus the white border,
    upscaled without interpolation."""
    import cv2
    import numpy as np
    mk = p["marker"]
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mk["opencv_dictionary"]))
    border = (mk["total_cells"] - mk["black_cells"]) // 2
    paths = []
    for tag_id in mk["ids"]:
        code = cv2.aruco.drawMarker(dic, int(tag_id), mk["black_cells"])
        img = np.pad(code, border, constant_values=255)
        img = np.kron(img, np.ones((mk["texture_px_per_cell"],) * 2, dtype=np.uint8))
        path = os.path.join(out_dir, tag_texture_name(p, tag_id))
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        paths.append(path)
    return paths


def build_world_sdf(p: dict, n_ref: int, flavor: str = "fortress", tag_dir: str | None = None) -> str:
    fl = FLAVORS[flavor]
    if n_ref < 0 or n_ref > len(p["reference_points"]):
        raise ValueError(f"n_ref must be in 0..{len(p['reference_points'])}")
    top = p["table_top_z"]
    h = p["table_height"]
    plugins = []
    for sysname, extra in (("physics", ""), ("user-commands", ""), ("scene-broadcaster", ""), ("contact", ""),
                           ("sensors", f"<render_engine>{p['render']['engine']}</render_engine>")):
        fn, cls = fl["sys"](sysname)
        plugins.append(f"<plugin filename='{fn}' name='{cls}'>{extra}</plugin>")

    models = []
    # floor
    models.append(
        "<model name='floor'><static>true</static><link name='floor'>"
        f"<pose>0 0 {top - h:.6g} 0 0 0</pose>"
        "<collision name='c'><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry></collision>"
        "<visual name='v'><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>"
        "<material><ambient>0.6 0.6 0.6 1</ambient><diffuse>0.6 0.6 0.6 1</diffuse></material></visual>"
        "</link></model>")
    # tables: top slab, apron (frame under the top) and four legs; the top face stays at table_top_z
    for name, t in p["tables"].items():
        models.append(_static_model(name, table_links(p, name, t)))
    # keep-out boxes (collision on, translucent)
    for name, k in p.get("keepout_boxes", {}).items():
        models.append(_static_model(name, _box_link(name, k["size"], (*k["center"], 0, 0, 0), (0.9, 0.1, 0.1),
                                                    alpha=0.35)))
    # room walls (collision on, opaque light grey)
    for name, wl in p.get("walls", {}).items():
        models.append(_static_model(name, _box_link(name, wl["size"], (*wl["center"], 0, 0, 0), (0.85, 0.85, 0.82))))
    # workspace outline: four thin visual-only strips
    (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
    w, th = 0.004, 0.0005
    zs = top + th / 2
    strips = [
        ("ws_south", ((x1 - x0) + w, w, th), ((x0 + x1) / 2, y0, zs)),
        ("ws_north", ((x1 - x0) + w, w, th), ((x0 + x1) / 2, y1, zs)),
        ("ws_west", (w, (y1 - y0) + w, th), (x0, (y0 + y1) / 2, zs)),
        ("ws_east", (w, (y1 - y0) + w, th), (x1, (y0 + y1) / 2, zs)),
    ]
    models.append(_static_model("workspace_outline", "".join(
        _box_link(n, s, (*c, 0, 0, 0), (0.1, 0.7, 0.1), collision=False) for n, s, c in strips)))
    # goal marker
    gx, gy = p["goal_xy"]
    models.append(
        "<model name='goal_marker'><static>true</static><link name='goal'>"
        f"<pose>{fmt(gx, gy, top + th / 2, 0, 0, 0)}</pose>"
        f"<visual name='v'><geometry><cylinder><radius>{p['goal_marker_radius']:g}</radius><length>{th}</length></cylinder></geometry>"
        "<material><ambient>0.1 0.2 0.9 1</ambient><diffuse>0.1 0.2 0.9 1</diffuse></material></visual>"
        "</link></model>")
    # reference-point fiducials: AprilTags lying flat, centred on p_ref,k (texture from write_tag_textures).
    # marker.elevation > 0: the tag is held that far above the table top, horizontal, over the same xy,
    # visual only (no collision: a thin overhang from outside the table that cubes and the Actor pass under)
    mk = p["marker"]
    side, mt = marker_outer_side(p), mk["thickness"]
    elev = float(mk.get("elevation", 0.0))
    for i, rp in enumerate(p["reference_points"][:n_ref], start=1):
        rx, ry = rp["xy"]
        tex = os.path.join(tag_dir or ".", tag_texture_name(p, mk["ids"][i - 1]))
        models.append(
            f"<model name='ref_point_{i}'><static>true</static><link name='tag'>"
            f"<pose>{fmt(rx, ry, top + elev + mt / 2, 0, 0, 0)}</pose>"
            + ("" if elev > 0 else
               f"<collision name='c'><geometry><box><size>{fmt(side, side, mt)}</size></box></geometry></collision>")
            +
            f"<visual name='v'><pose>{fmt(0, 0, mt / 2 + mk['texture_lift'], 0, 0, 0)}</pose>"
            f"<geometry><plane><normal>0 0 1</normal><size>{fmt(side, side)}</size></plane></geometry>"
            "<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>"
            f"<pbr><metal><albedo_map>{tex}</albedo_map><roughness>1</roughness><metalness>0</metalness></metal></pbr>"
            "</material></visual></link></model>")

    light = ("<light type='directional' name='sun'><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose>"
             "<diffuse>0.9 0.9 0.9 1</diffuse><specular>0.2 0.2 0.2 1</specular>"
             "<direction>-0.3 0.2 -0.9</direction></light>")
    return ("<?xml version='1.0'?>\n<sdf version='1.9'>\n"
            f"<world name='{p['world_name']}'>\n"
            f"<physics name='fixed_step' type='ignored'><max_step_size>{p['sim']['physics_step']:g}</max_step_size>"
            f"<real_time_factor>{p['sim']['real_time_factor']:g}</real_time_factor></physics>\n"
            + "\n".join(plugins) + "\n"
            "<scene><ambient>0.5 0.5 0.5 1</ambient><background>0.8 0.8 0.8 1</background>"
            "<shadows>false</shadows></scene>\n"
            + light + "\n" + "\n".join(models) + "\n</world>\n</sdf>\n")


def cube_sdf(p: dict, name: str, color=None) -> str:
    c = p["objects"]["cube"]
    a, m, mu = c["edge"], c["mass"], c["friction"]
    color = c["color"] if color is None else color
    i = m * a * a / 6
    col = fmt(*color)
    return ("<?xml version='1.0'?><sdf version='1.9'>"
            f"<model name='{name}'><link name='link'>"
            f"<inertial><mass>{m:.6g}</mass><inertia><ixx>{i:.6g}</ixx><iyy>{i:.6g}</iyy><izz>{i:.6g}</izz>"
            "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
            f"<collision name='c'><geometry><box><size>{fmt(a, a, a)}</size></box></geometry>"
            f"<surface><friction><ode><mu>{mu:.6g}</mu><mu2>{mu:.6g}</mu2></ode></friction></surface></collision>"
            f"<visual name='v'><geometry><box><size>{fmt(a, a, a)}</size></box></geometry>"
            f"<material><ambient>{col} 1</ambient><diffuse>{col} 1</diffuse></material></visual>"
            "</link></model></sdf>")


# ------------------------------------------------------------------ robots URDF


def run_xacro(robot: dict, init_file: str, controllers: str) -> str:
    from ament_index_python.packages import get_package_share_directory
    xacro_file = os.path.join(get_package_share_directory("ur_description"), "urdf", "ur.urdf.xacro")
    pref = robot["prefix"]
    cmd = ["xacro", xacro_file, f"name:={pref.rstrip('_')}", f"ur_type:={robot['ur_type']}", f"tf_prefix:={pref}",
           f"prefix:={pref}",  # older ur_description releases used 'prefix'
           "sim_ignition:=true", f"simulation_controllers:={controllers}", f"initial_positions_file:={init_file}",
           "safety_limits:=true"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"xacro failed for {pref}: {' '.join(cmd)}")
    return res.stdout


def _find_ros2_control_plugin(root: ET.Element) -> ET.Element:
    for gz in root.findall("gazebo"):
        for pl in gz.findall("plugin"):
            if "ros2_control" in (pl.get("filename", "") + pl.get("name", "")):
                return pl
    raise RuntimeError("no ros2_control gazebo plugin in the xacro output (was sim_ignition:=true accepted?)")


def _hardware_plugin_name(root: ET.Element) -> str:
    for rc in root.findall("ros2_control"):
        hw = rc.find("hardware/plugin")
        if hw is not None and hw.text:
            return hw.text.strip()
    raise RuntimeError("no ros2_control hardware plugin in the xacro output")


def _sub(parent, tag, **attrib):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrib.items()})


def _origin(parent, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    return _sub(parent, "origin", xyz=fmt(*xyz), rpy=fmt(*rpy))


def _box_geom(parent, size):
    g = _sub(parent, "geometry")
    _sub(g, "box", size=fmt(*size))


def _inertial(link, mass, size, xyz=(0, 0, 0)):
    ine = _sub(link, "inertial")
    _origin(ine, xyz)
    _sub(ine, "mass", value=f"{mass:.6g}")
    sx, sy, sz = size
    _sub(ine, "inertia", ixx=f"{mass * (sy * sy + sz * sz) / 12:.6g}", ixy="0", ixz="0",
         iyy=f"{mass * (sx * sx + sz * sz) / 12:.6g}", iyz="0", izz=f"{mass * (sx * sx + sy * sy) / 12:.6g}")


def _box_link_urdf(root, name, size, xyz, rgba, mass, collision=True):
    link = _sub(root, "link", name=name)
    vis = _sub(link, "visual")
    _origin(vis, xyz)
    _box_geom(vis, size)
    mat = _sub(vis, "material", name=f"{name}_mat")
    _sub(mat, "color", rgba=fmt(*rgba))
    if collision:
        col = _sub(link, "collision")
        _origin(col, xyz)
        _box_geom(col, size)
    _inertial(link, mass, size, xyz)
    return link


def _fixed(root, name, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    j = _sub(root, "joint", name=name, type="fixed")
    _origin(j, xyz, rpy)
    _sub(j, "parent", link=parent)
    _sub(j, "child", link=child)
    return j


def add_helper_camera(root: ET.Element, p: dict, prefix: str, flavor: str) -> None:
    c = p["helper_camera"]
    xyz = [a + b for a, b in zip(c["mount_nominal_xyz"], c["mount_correction_xyz"])]  # true mount
    rpy = camera_link_rpy(c["optical_axis_in_tool0"], c["image_x_in_tool0"])
    body = c["body_size"]
    cam = f"{prefix}camera_link"
    # camera_link: x = optical axis; the housing is long along the image x axis (= -y of camera_link)
    _box_link_urdf(root, cam, (body[2], body[0], body[1]), (0, 0, 0), (0.15, 0.15, 0.15, 1), c["body_mass"])
    _fixed(root, f"{prefix}tool0-camera", f"{prefix}{c['parent_link']}", cam, xyz, rpy)
    opt = f"{prefix}camera_optical_frame"
    _sub(root, "link", name=opt)
    _fixed(root, f"{prefix}camera-optical", cam, opt, (0, 0, 0), (-math.pi / 2, 0, -math.pi / 2))

    w, h = c["width"], c["height"]
    hfov = 2 * math.atan(w / (2 * c["fx"]))
    gz = _sub(root, "gazebo", reference=cam)
    s = _sub(gz, "sensor", name=f"{prefix}d415", type="rgbd_camera")
    _sub(s, "always_on").text = "1"
    _sub(s, "update_rate").text = f"{c['sim_update_rate']:g}"
    _sub(s, "visualize").text = "false"
    _sub(s, "topic").text = f"{prefix.rstrip('_')}/camera"
    _sub(s, FLAVORS[flavor]["frame_tag"]).text = opt
    camel = _sub(s, "camera", name="d415")
    _sub(camel, "horizontal_fov").text = f"{hfov:.9g}"
    img = _sub(camel, "image")
    _sub(img, "width").text = str(w)
    _sub(img, "height").text = str(h)
    _sub(img, "format").text = "R8G8B8"
    clip = _sub(camel, "clip")
    _sub(clip, "near").text = f"{c['color_near']:g}"
    _sub(clip, "far").text = f"{c['depth_far']:g}"
    dc = _sub(camel, "depth_camera")
    dclip = _sub(dc, "clip")
    _sub(dclip, "near").text = f"{c['depth_near']:g}"
    _sub(dclip, "far").text = f"{c['depth_far']:g}"
    lens = _sub(camel, "lens")
    intr = _sub(lens, "intrinsics")
    k = sim_intrinsics(c)
    for tag in ("fx", "fy", "cx", "cy"):
        _sub(intr, tag).text = f"{k[tag]:.9g}"
    _sub(intr, "s").text = "0"
    if c.get("color_noise_std", 0) > 0:
        nz = _sub(camel, "noise")
        _sub(nz, "type").text = "gaussian"
        _sub(nz, "mean").text = "0"
        _sub(nz, "stddev").text = f"{c['color_noise_std']:g}"


def _mesh_link(root, name, mesh_uri, scale, mass, com, inertia, rgba, mesh_rpy=(0.0, 0.0, 0.0), boxes=None):
    """A link with a mesh visual; its collision is the mesh, or the given boxes ([centre xyz, size xyz] in the mesh
    frame, turned by the yaw of mesh_rpy like the mesh)."""
    link = _sub(root, "link", name=name)
    for tag in ("visual", "collision"):
        if tag == "collision" and boxes:
            cy, sy = math.cos(mesh_rpy[2]), math.sin(mesh_rpy[2])
            for (bx, by, bz), size in boxes:
                el = _sub(link, tag)
                _origin(el, (cy * bx - sy * by, sy * bx + cy * by, bz), mesh_rpy)
                _box_geom(el, size)
            continue
        el = _sub(link, tag)
        _origin(el, (0, 0, 0), mesh_rpy)
        geo = _sub(el, "geometry")
        _sub(geo, "mesh", filename=mesh_uri, scale=fmt(scale, scale, scale))
        if tag == "visual":
            mat = _sub(el, "material", name=f"{name}_mat")
            _sub(mat, "color", rgba=fmt(*rgba))
    ine = _sub(link, "inertial")
    _origin(ine, com)
    _sub(ine, "mass", value=f"{mass:.6g}")
    ixx, iyy, izz = inertia
    _sub(ine, "inertia", ixx=f"{ixx:.6g}", iyy=f"{iyy:.6g}", izz=f"{izz:.6g}", ixy="0", ixz="0", iyz="0")
    return link


def sim_intrinsics(c: dict) -> dict:
    """Pinhole parameters of the RENDERED image, published as camera_info. Gazebo Fortress renders square pixels from
    horizontal_fov (fx) with the principal point at the pixel centre ((w-1)/2, (h-1)/2) and ignores the lens
    intrinsics for rendering; advertising the lab cx, cy instead biased every back-projection by 3.5 px in v
    (tags 2-6 mm, cubes 1.5-3 mm; P30 follow-up). With sim_intrinsics: lab, camera_info keeps the lab values."""
    if c.get("sim_intrinsics", "rendered") == "lab":
        return {k: c[k] for k in ("fx", "fy", "cx", "cy")}
    return {"fx": c["fx"], "fy": c["fx"], "cx": (c["width"] - 1) / 2, "cy": (c["height"] - 1) / 2}


def gripper_mesh_dir(p: dict) -> str:
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory(p["actor_gripper"]["description_package"]), "meshes")


def add_actor_gripper(root: ET.Element, p: dict, prefix: str, hw_plugin: str, mesh_dir: str | None = None) -> list[str]:
    """OnRobot 2FG7 from the public onrobot_2fg7_description (meshes, joint origin, limits, masses; values copied
    into lab_params.yaml actor_gripper). Joint value = distance of a finger from the gripper axis (m), as in that
    package; the two fingers are driven as two joints (no mimic) by actor_gripper_controller."""
    g = p["actor_gripper"]
    mesh_dir = mesh_dir or gripper_mesh_dir(p)
    sc = g["mesh_scale"]
    base = f"{prefix}gripper_base"
    _mesh_link(root, base, "file://" + os.path.join(mesh_dir, g["base_mesh"]), sc, g["base_mass"], g["base_com"],
               g["base_inertia"], (0.75, 0.75, 0.78, 1))
    _fixed(root, f"{prefix}tool0-gripper", f"{prefix}tool0", base)
    # massless TCP frames (MoveIt end effectors, TF for the skills): the old 2FG7 code's grasp and probe TCPs
    for tcp in ("grasp", "probe"):
        _sub(root, "link", name=f"{prefix}{tcp}_tcp")
        _fixed(root, f"{prefix}tool0-{tcp}_tcp", f"{prefix}tool0", f"{prefix}{tcp}_tcp",
               g.get(f"tcp_{tcp}_sim_xyz", g[f"tcp_{tcp}_xyz"]))   # simulation TCP if defined
    m = g["finger_limit_margin"]
    joints = []
    for side, ax, yaw in (("left", -1.0, 0.0), ("right", 1.0, math.pi)):
        fl = f"{prefix}finger_{side}"
        _mesh_link(root, fl, "file://" + os.path.join(mesh_dir, g["finger_mesh"]), sc, g["finger_mass"],
                   (0, 0, 0), g["finger_inertia"], (0.6, 0.6, 0.65, 1), (0, 0, g["finger_mount_yaw"]),
                   g.get("finger_collision_boxes"))
        jn = f"{prefix}finger_{side}_joint"
        j = _sub(root, "joint", name=jn, type="prismatic")
        _origin(j, (0, 0, g.get("finger_joint_z_sim", g["finger_joint_z"])), (0, 0, yaw))
        _sub(j, "parent", link=base)
        _sub(j, "child", link=fl)
        # the child frame is yawed by pi for the right finger, so both move along their own -x when the value grows
        _sub(j, "axis", xyz=fmt(-1.0, 0, 0))
        # limits a margin beyond closed/open: a finger held at its limit by gravity does not move in Gazebo
        _sub(j, "limit", lower=f"{g['closed'] - m:.6g}", upper=f"{g['open'] + m:.6g}",
             effort=f"{g.get('grasp_force_real', g['finger_effort']):.6g}", velocity=f"{g['finger_velocity']:.6g}")
        _sub(j, "dynamics", damping=f"{g['finger_damping']:.6g}", friction="0.0")
        joints.append(jn)
        # fingertip friction (rubber pads); sdformat applies mu1/mu2 to every collision of the link
        gzf = _sub(root, "gazebo", reference=fl)
        _sub(gzf, "mu1").text = f"{g['finger_friction']:.6g}"
        _sub(gzf, "mu2").text = f"{g['finger_friction']:.6g}"
        # contact sensor on the finger (probe contact detection); bridged to ROS by clair_lab.launch.py
        if "skills" in p:
            gz = _sub(root, "gazebo", reference=fl)
            s = _sub(gz, "sensor", name=f"{fl}_contact", type="contact")
            _sub(s, "always_on").text = "1"
            _sub(s, "update_rate").text = f"{g['contact_update_rate']:g}"
            _sub(s, "topic").text = p["skills"]["probe_contact_topic"].lstrip("/")
            con = _sub(s, "contact")
            # sdformat names a link's unnamed collisions <link>_collision, <link>_collision_1, ...
            nb = len(g.get("finger_collision_boxes") or [None])
            for k in range(nb):
                _sub(con, "collision").text = f"{fl}_collision" + (f"_{k}" if k else "")
            # Fortress takes the contact sensor topic from <contact><topic>; the sensor-level <topic> is ignored there
            _sub(con, "topic").text = p["skills"]["probe_contact_topic"].lstrip("/")
    # contact sensors on the Actor's arm links (Gate 3 collision log): contacts with anything but a cube
    # are collisions. The gripper base is lumped into wrist_3 by sdformat (fixed joint), with its collision renamed.
    if "skills" in p:
        topic = p["skills"]["arm_contact_topic"].lstrip("/")
        for ln in p["skills"]["arm_contact_links"]:
            gz = _sub(root, "gazebo", reference=f"{prefix}{ln}")
            s = _sub(gz, "sensor", name=f"{prefix}{ln}_contact", type="contact")
            _sub(s, "always_on").text = "1"
            _sub(s, "update_rate").text = f"{g['contact_update_rate']:g}"
            con = _sub(s, "contact")
            _sub(con, "collision").text = f"{prefix}{ln}_collision"
            if ln == "wrist_3_link":
                _sub(con, "collision").text = f"{prefix}wrist_3_link_fixed_joint_lump__{base}_collision_1"
            _sub(con, "topic").text = topic
    rc = _sub(root, "ros2_control", name=f"{prefix}gripper", type="system")
    hw = _sub(rc, "hardware")
    _sub(hw, "plugin").text = hw_plugin
    for jn in joints:
        je = _sub(rc, "joint", name=jn)
        _sub(je, "command_interface", name="position")
        st = _sub(je, "state_interface", name="position")
        _sub(st, "param", name="initial_value").text = f"{g['open']:.6g}"
        _sub(je, "state_interface", name="velocity")
    return joints


def merge_robot_urdfs(p: dict, urdf_by_role: dict[str, str], controllers_path: str, flavor: str) -> str:
    """One URDF from the per-arm xacro outputs: one 'world' link, both arms at their lab poses, one control plugin."""
    roles = {r["role"]: r for r in p["robots"].values()}
    helper, actor = roles["helper"], roles["actor"]
    out = ET.Element("robot", name="clair_lab")
    _sub(out, "link", name="world")
    seen_materials: set[str] = set()
    plugin = None
    hw_plugin = None
    for role in ("helper", "actor"):
        robot = roles[role]
        root = ET.fromstring(urdf_by_role[role])
        if plugin is None:
            plugin = copy.deepcopy(_find_ros2_control_plugin(root))
            hw_plugin = _hardware_plugin_name(root)
        for el in list(root):
            if el.tag == "link" and el.get("name") in ("world", "ground_plane"):
                continue
            if el.tag == "joint" and el.get("name") == "ground_plane_joint":
                continue
            if el.tag == "gazebo" and (el.find("plugin") is not None or el.get("reference") == "world"):
                continue
            if el.tag == "material":
                if el.get("name") in seen_materials:
                    continue
                seen_materials.add(el.get("name"))
            if el.tag == "joint" and el.find("parent") is not None and el.find("parent").get("link") == "world":
                org = el.find("origin")
                if org is None:
                    org = _sub(el, "origin")
                org.set("xyz", fmt(*robot["xyz"]))
                org.set("rpy", fmt(0, 0, base_link_yaw(p, robot)))
            out.append(el)
    add_helper_camera(out, p, helper["prefix"], flavor)
    add_actor_gripper(out, p, actor["prefix"], hw_plugin)
    # the single control plugin, pointed at our controllers file and a fixed controller manager name
    gz = _sub(out, "gazebo")
    params = plugin.find("parameters")
    if params is None:
        params = _sub(plugin, "parameters")
    params.text = controllers_path
    cm = plugin.find("controller_manager_node_name")
    if cm is not None:
        cm.text = "controller_manager"
    gz.append(plugin)
    _check_unique(out)
    ET.indent(out)
    return '<?xml version="1.0"?>\n' + ET.tostring(out, encoding="unicode") + "\n"


def _check_unique(root: ET.Element) -> None:
    for tag in ("link", "joint"):
        names = [e.get("name") for e in root.findall(tag)]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise RuntimeError(f"duplicate {tag} names after merge: {sorted(dup)}")


def controllers_yaml(p: dict, gripper_joints: list[str]) -> str:
    roles = {r["role"]: r for r in p["robots"].values()}
    cm = {"update_rate": p["control"]["update_rate"], "use_sim_time": True,
          "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"}}
    doc = {"controller_manager": {"ros__parameters": cm}}
    for role in ("helper", "actor"):
        pref = roles[role]["prefix"]
        name = f"{role}_joint_trajectory_controller"
        cm[name] = {"type": "joint_trajectory_controller/JointTrajectoryController"}
        joints = [pref + j for j in UR_JOINTS]
        cons = {"stopped_velocity_tolerance": 0.2, "goal_time": 0.0}
        cons.update({j: {"trajectory": 0.2, "goal": 0.1} for j in joints})  # ur_simulation_gz values
        doc[name] = {"ros__parameters": {
            "joints": joints, "command_interfaces": ["position"], "state_interfaces": ["position", "velocity"],
            "state_publish_rate": 100.0, "action_monitor_rate": 20.0, "allow_partial_joints_goal": False,
            "constraints": cons}}
    cm["actor_gripper_controller"] = {"type": "joint_trajectory_controller/JointTrajectoryController"}
    doc["actor_gripper_controller"] = {"ros__parameters": {
        "joints": gripper_joints, "command_interfaces": ["position"], "state_interfaces": ["position", "velocity"],
        "state_publish_rate": 50.0, "action_monitor_rate": 20.0, "allow_partial_joints_goal": False}}
    return yaml.safe_dump(doc, sort_keys=False)


def initial_positions_yaml(robot: dict) -> str:
    return yaml.safe_dump({j: float(q) for j, q in zip(UR_JOINTS, robot["initial_joints"])}, sort_keys=False)


def generate(out_dir: str, params_path: str | None = None, flavor: str = "fortress",
             urdf_in: dict[str, str] | None = None) -> dict[str, str]:
    p = load_params(params_path)
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    write_tag_textures(p, out_dir)
    for k in range(1, len(p["reference_points"]) + 1):
        path = os.path.join(out_dir, f"clair_lab_ref{k}.sdf")
        with open(path, "w", encoding="utf-8") as f:
            f.write(build_world_sdf(p, k, flavor, tag_dir=os.path.abspath(out_dir)))
        paths[f"world_ref{k}"] = path
    controllers = os.path.join(out_dir, "controllers.yaml")
    roles = {r["role"]: r for r in p["robots"].values()}
    urdfs = {}
    for role, robot in roles.items():
        init = os.path.join(out_dir, f"initial_positions_{role}.yaml")
        with open(init, "w", encoding="utf-8") as f:
            f.write(initial_positions_yaml(robot))
        urdfs[role] = urdf_in[role] if urdf_in else run_xacro(robot, init, controllers)
    gripper_joints = [f"{roles['actor']['prefix']}finger_{s}_joint" for s in ("left", "right")]
    urdf = merge_robot_urdfs(p, urdfs, controllers, flavor)
    paths["urdf"] = os.path.join(out_dir, "clair_lab_robots.urdf")
    with open(paths["urdf"], "w", encoding="utf-8") as f:
        f.write(urdf)
    with open(controllers, "w", encoding="utf-8") as f:
        f.write(controllers_yaml(p, gripper_joints))
    paths["controllers"] = controllers
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/tmp/clair_lab_gen")
    ap.add_argument("--params", default=None)
    ap.add_argument("--flavor", choices=sorted(FLAVORS), default="fortress")
    ap.add_argument("--urdf-in-helper", default=None, help="pre-expanded helper URDF (tests only)")
    ap.add_argument("--urdf-in-actor", default=None, help="pre-expanded actor URDF (tests only)")
    a = ap.parse_args(argv)
    urdf_in = None
    if a.urdf_in_helper or a.urdf_in_actor:
        with open(a.urdf_in_helper) as fh, open(a.urdf_in_actor) as fa:
            urdf_in = {"helper": fh.read(), "actor": fa.read()}
    for k, v in generate(a.out, a.params, a.flavor, urdf_in).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

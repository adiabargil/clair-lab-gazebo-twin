#!/usr/bin/env python3
"""Top view of the CLAIR lab twin, drawn from lab_params.yaml (no ROS, no Gazebo needed).

    python3 src/clair_lab_gazebo/scripts/plot_layout.py --out docs/images/lab_layout_top_view.png

Draws the tables, walls, workspace, AprilTag reference points, goal, both robot bases, the Helper arm seen from
above (joints from the same kinematics) and the view of the Helper's
wrist camera at its start configuration: the camera's viewing pyramid seen from above (light) and the part of the
table it sees (darker). The camera pose comes from the nominal UR5e kinematics (DH parameters of ur_description) and
the camera mount of lab_params.yaml; it agrees with the TF of the running twin to well below a millimetre.
Needs numpy, pyyaml and matplotlib.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

PARAMS = Path(__file__).resolve().parents[1] / "config" / "lab_params.yaml"

# UR5e nominal DH parameters (ur_description, config/ur5e/default_kinematics.yaml)
UR5E_DH = {"d": [0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996],
           "a": [0.0, -0.425, -0.3922, 0.0, 0.0, 0.0],
           "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]}


def ur_fk(q) -> np.ndarray:
    """4x4 pose of tool0 (flange) in the UR controller base frame."""
    return ur_frames(q)[-1]


def ur_frames(q) -> list[np.ndarray]:
    """4x4 poses of the base and of the DH frames 1..6 (frame 6 = tool0) in the UR controller base frame."""
    t = np.eye(4)
    frames = [t]
    for i, qi in enumerate(q):
        ct, st = math.cos(qi), math.sin(qi)
        ca, sa = math.cos(UR5E_DH["alpha"][i]), math.sin(UR5E_DH["alpha"][i])
        a, d = UR5E_DH["a"][i], UR5E_DH["d"][i]
        t = t @ np.array([[ct, -st * ca, st * sa, a * ct],
                          [st, ct * ca, -ct * sa, a * st],
                          [0.0, sa, ca, d],
                          [0.0, 0.0, 0.0, 1.0]])
        frames.append(t)
    return frames


def arm_polyline(t_base: np.ndarray, q) -> np.ndarray:
    """Planar points of the arm's skeleton in world: base, shoulder, elbow, wrist 1, wrist 2, wrist 3, tool0.
    The DH frames skip the shoulder and elbow offsets along the joint axes, which are added here so that the drawn
    links follow the real arm (ur_description: shoulder offset 0.138 m, elbow offset -0.131 m, UR5e)."""
    f = [t_base @ m for m in ur_frames(q)]
    pts = [f[0][:3, 3], f[1][:3, 3]]
    sh_off, el_off = 0.138, -0.131
    pts.append(f[1][:3, 3] + sh_off * f[1][:3, 2])                       # shoulder, upper-arm side
    pts.append(f[2][:3, 3] + sh_off * f[1][:3, 2])                       # elbow, upper-arm side
    pts.append(f[2][:3, 3] + (sh_off + el_off) * f[1][:3, 2])            # elbow, forearm side
    pts.append(f[3][:3, 3])                                              # wrist 1
    pts += [f[4][:3, 3], f[5][:3, 3], f[6][:3, 3]]                       # wrist 2, wrist 3, tool0
    return np.array(pts)


def base_pose(robot: dict) -> np.ndarray:
    """UR controller base frame in world (lab_params pose convention ur_base)."""
    c, s = math.cos(robot["yaw"]), math.sin(robot["yaw"])
    t = np.eye(4)
    t[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    t[:3, 3] = robot["xyz"]
    return t


def camera_pose(p: dict, q) -> tuple[np.ndarray, np.ndarray]:
    """Camera optical centre and rotation (columns: image x, image y, optical axis) in world."""
    helper = next(r for r in p["robots"].values() if r["role"] == "helper")
    cam = p["helper_camera"]
    t = base_pose(helper) @ ur_fk(q)
    mount = np.add(cam["mount_nominal_xyz"], cam["mount_correction_xyz"])
    z = np.asarray(cam["optical_axis_in_tool0"], float)
    x = np.asarray(cam["image_x_in_tool0"], float)
    r_tool = np.column_stack([x, np.cross(z, x), z])
    return t[:3, :3] @ mount + t[:3, 3], t[:3, :3] @ r_tool


def ground_corners(p: dict, centre: np.ndarray, rot: np.ndarray) -> list[np.ndarray]:
    """Where the rays through the four image corners meet the table plane (rendered intrinsics)."""
    c = p["helper_camera"]
    fx, cx, cy = c["fx"], (c["width"] - 1) / 2, (c["height"] - 1) / 2
    out = []
    for u, v in [(0, 0), (c["width"], 0), (c["width"], c["height"]), (0, c["height"])]:
        d = rot @ np.array([(u - cx) / fx, (v - cy) / fx, 1.0])
        if d[2] >= 0:
            raise ValueError("an image corner looks at or above the horizon; the footprint is unbounded")
        s = (p["table_top_z"] - centre[2]) / d[2]
        out.append(centre + s * d)
    return out


def hit_x_guess(centre, rot, p) -> float:
    """x where the optical axis meets the table (decides on which side of a wall the seen area lies)."""
    s = (p["table_top_z"] - centre[2]) / rot[2, 2]
    return float(centre[0] + s * rot[0, 2])


def clip_to_box(poly: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a convex polygon to an axis-aligned box."""
    out = [tuple(q) for q in poly]
    for axis, lim, keep_above in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        inside = (lambda q: q[axis] >= lim) if keep_above else (lambda q: q[axis] <= lim)
        src, out = out, []
        for i, cur in enumerate(src):
            prev = src[i - 1]
            if inside(cur) != inside(prev):
                t = (lim - prev[axis]) / (cur[axis] - prev[axis])
                out.append(tuple(prev[k] + t * (cur[k] - prev[k]) for k in range(2)))
            if inside(cur):
                out.append(cur)
    return np.array(out)


def convex_hull(pts: np.ndarray) -> np.ndarray:
    pts = sorted(map(tuple, pts))

    def half(seq):
        h = []
        for q in seq:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=str(PARAMS))
    ap.add_argument("--out", default="lab_layout_top_view.png")
    ap.add_argument("--cubes", default="", help='cubes on the table, "x1,y1;x2,y2" (world, m), numbered on the map')
    ap.add_argument("--inset", default="", help="a Helper camera image taken with these cubes (small framed panel "
                                                "below the Helper table, cube numbers projected into it)")
    a = ap.parse_args(argv)
    p = yaml.safe_load(open(a.params, encoding="utf-8"))

    xlim, ylim = (-1.5, 1.05), (-2.0, 0.5)
    fig, ax = plt.subplots(figsize=(9.5, 9.5))

    tables = {}
    for name, t in p["tables"].items():
        (x, y), (w, h) = t["center_xy"], t["size_xy"]
        tables[name] = Rectangle((x - w / 2, y - h / 2), w, h, fc="#e8dcc8", ec="#8a7350", lw=1.2, zorder=1)
        ax.add_patch(tables[name])
        ax.text(x, y + h / 2 - 0.05, name, ha="center", va="top", fontsize=10, color="#5b4a33")
    for name, wl in p["walls"].items():
        (x, y, _), (w, h, _) = wl["center"], wl["size"]
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#555", ec="#555", zorder=6))
        ax.annotate(name, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8, color="#444")

    # camera at the Helper's start configuration
    helper = next(r for r in p["robots"].values() if r["role"] == "helper")
    centre, rot = camera_pose(p, helper["initial_joints"])
    corners = ground_corners(p, centre, rot)
    foot = np.array([c[:2] for c in corners])
    # What the image really holds of the table: the footprint cut at the edges of table2 and at wall2_1 (the room
    # wall in front of the table's far edge; beyond it the image shows the wall, not the floor plane).
    t2 = p["tables"]["table2"]
    bx0, by0 = np.subtract(t2["center_xy"], np.divide(t2["size_xy"], 2))
    bx1, by1 = np.add(t2["center_xy"], np.divide(t2["size_xy"], 2))
    for wl in p["walls"].values():
        (wx, wy, _), (ww, wh, _) = wl["center"], wl["size"]
        if ww < wh and by0 < wy < by1 and bx0 < wx < bx1:          # a wall across table2 along y
            bx0 = max(bx0, wx + ww / 2) if wx < hit_x_guess(centre, rot, p) else bx0
            bx1 = min(bx1, wx - ww / 2) if wx > hit_x_guess(centre, rot, p) else bx1
    seen_poly = clip_to_box(foot, bx0, bx1, by0, by1)
    cone = convex_hull(np.vstack([seen_poly, centre[:2]]))
    ax.add_patch(Polygon(cone, closed=True, fc="#f2c46d", ec="#b07a10", ls="--", lw=0.8, alpha=0.22, zorder=2,
                         label="rays from the camera to the table area it sees (from above)"))
    ax.add_patch(Polygon(seen_poly, closed=True, fc="#e6a52e", ec="#b07a10", alpha=0.5, lw=1.0, zorder=3,
                         label="table area in the camera image"))
    axis = rot[:, 2]
    s = (p["table_top_z"] - centre[2]) / axis[2]
    hit = centre + s * axis
    ax.annotate("", xy=hit[:2], xytext=centre[:2], zorder=8,
                arrowprops=dict(arrowstyle="-|>", color="#8a4b00", lw=1.8))
    arm = arm_polyline(base_pose(helper), helper["initial_joints"])
    ax.plot(arm[:, 0], arm[:, 1], color="#5f6b7a", lw=9, solid_capstyle="round", solid_joinstyle="round",
            alpha=0.9, zorder=8)
    ax.plot(arm[1:-1, 0], arm[1:-1, 1], "o", ms=6, mfc="#d9dde3", mec="#3d4450", zorder=8.5)
    ax.plot([arm[-1, 0], centre[0]], [arm[-1, 1], centre[1]], color="#5f6b7a", lw=4, zorder=8)
    ax.annotate("Helper arm at its start configuration\n(seen from above)", arm[2, :2], xytext=(14, -2),
                textcoords="offset points", fontsize=8.5, color="#3d4450", va="top", zorder=9)
    ax.plot(*centre[:2], marker="s", ms=9, color="#8a4b00", zorder=9)
    ax.annotate(f"Helper camera (D415), z = {centre[2]:.2f} m\narrow: optical axis to the table",
                centre[:2], xytext=(12, -4), textcoords="offset points", fontsize=9, color="#8a4b00", va="top")

    ws = p["workspace"]
    ax.add_patch(Rectangle((ws["x"][0], ws["y"][0]), ws["x"][1] - ws["x"][0], ws["y"][1] - ws["y"][0],
                           fill=False, ec="green", lw=2.2, zorder=7))
    ax.text(ws["x"][0] + 0.01, ws["y"][1] - 0.02, "workspace", color="green", fontsize=11, va="top", zorder=7)
    for k, rp in enumerate(p["reference_points"], 1):
        side = p["marker"]["size"] * p["marker"]["total_cells"] / p["marker"]["black_cells"]
        ax.add_patch(Rectangle((rp["xy"][0] - side / 2, rp["xy"][1] - side / 2), side, side, color="black", zorder=8))
        # label outside the workspace: below the lower corner, above the upper one
        below = rp["xy"][1] <= sum(ws["y"]) / 2
        ax.annotate(f"p_ref,{k} (tag {p['marker']['ids'][k - 1]})", rp["xy"], xytext=(-10 if below else 8, -14 if below else 10), ha="right" if below else "left",
                    textcoords="offset points", fontsize=9, zorder=8, va="top" if below else "bottom")
    ax.plot(*p["goal_xy"], "o", color="blue", ms=9, zorder=8)
    ax.annotate("goal", p["goal_xy"], xytext=(8, 0), textcoords="offset points", color="blue", fontsize=10)

    for name, r in p["robots"].items():
        b = base_pose(r)
        ax.add_patch(Circle(b[:2, 3], 0.075, fc="#bbb", ec="black", zorder=8))
        ax.annotate("", xy=b[:2, 3] + 0.22 * b[:2, 0], xytext=b[:2, 3],
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2), zorder=9)
        label = f"{r['role'].capitalize()} {name}"
        up = r["role"] == "helper"   # the Helper's arm reaches down the map: label above its base
        ax.annotate(label + "\n(arrow: UR base x)", b[:2, 3], xytext=(0, 34 if up else -38), textcoords="offset points",
                    ha="center", va="bottom" if up else "top", fontsize=9, zorder=9)
        if r["role"] == "actor":
            tool = (b @ ur_fk(r["initial_joints"]))[:3, 3]
            ax.plot(*tool[:2], "s", color="m", ms=7, zorder=9)
            ax.annotate(f"Actor tool0 at start, z = {tool[2]:.2f} m", tool[:2], xytext=(8, -2),
                        textcoords="offset points", color="m", fontsize=8.5, va="top")

    cubes = [tuple(map(float, c.split(","))) for c in a.cubes.split(";") if c.strip()]
    edge = p["objects"]["cube"]["edge"]
    for k, (x, y) in enumerate(cubes, 1):
        ax.add_patch(Rectangle((x - edge / 2, y - edge / 2), edge, edge, fc="#d98c33", ec="#6b3f0e", zorder=9))
        ax.annotate(str(k), (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9, weight="bold",
                    color="#6b3f0e", zorder=9)
    if a.inset:
        img = plt.imread(a.inset)
        h, w = img.shape[:2]
        # small framed panel in the free area below the Helper's table, tied to the camera by a leader line
        x0, x1, ytop = -0.02, 0.98, -1.02
        y0 = ytop - (x1 - x0) * h / w
        ins = ax.inset_axes([x0, y0, x1 - x0, ytop - y0], transform=ax.transData, zorder=10)
        ax.add_patch(Rectangle((x0 - 0.02, y0 - 0.02), x1 - x0 + 0.04, ytop - y0 + 0.13, fc="white", ec="#8a4b00",
                               lw=2.0, zorder=9.5))
        ax.text((x0 + x1) / 2, ytop + 0.055, "Helper camera image (Gazebo)", ha="center", va="center", fontsize=9.5,
                weight="bold", color="#8a4b00", zorder=10)
        ax.annotate("", xy=(x0 + 0.1, ytop + 0.11), xytext=centre[:2], zorder=9,
                    arrowprops=dict(arrowstyle="-|>", color="#8a4b00", lw=1.2, ls=(0, (4, 3)),
                                    connectionstyle="arc3,rad=0.3"))
        ins.imshow(img)
        ins.set_xticks([])
        ins.set_yticks([])
        cam = p["helper_camera"]
        fx, cx, cy = cam["fx"], (cam["width"] - 1) / 2, (cam["height"] - 1) / 2
        for k, (x, y) in enumerate(cubes, 1):
            q = rot.T @ (np.array([x, y, p["table_top_z"] + edge]) - centre)
            u, v = fx * q[0] / q[2] + cx, fx * q[1] / q[2] + cy
            ins.annotate(str(k), (u * w / cam["width"], v * h / cam["height"]), xytext=(0, 11),
                         textcoords="offset points", ha="center", fontsize=7.5, weight="bold", color="white",
                         bbox=dict(boxstyle="circle,pad=0.15", fc="#6b3f0e", ec="none"))
        for side in ins.spines.values():
            side.set_edgecolor("#8a4b00")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x world [m] (origin = Helper UR controller base)")
    ax.set_ylabel("y world [m]")
    ax.set_title("CLAIR lab twin, top view (Helper at its start configuration)")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(f"camera centre {np.round(centre, 4).tolist()}, optical axis {np.round(rot[:, 2], 4).tolist()}, "
          f"axis meets the table at {np.round(hit[:2], 3).tolist()}; wrote {a.out}")


if __name__ == "__main__":
    main()

"""Spawn 4 cm cubes on table 2 of the running CLAIR lab world.

  spawn_objects --xy "-0.70,-0.80;-0.62,-0.95"      explicit positions (world, m)
  spawn_objects --m 2 --seed 3                      M positions uniform in the workspace with the lab spacing
                                                    (a simple sampler for testing; the experiments take positions
                                                    from the core episode, Episode.true_positions)
Cubes are named cube_1 .. cube_M and placed resting on the table top (z = table_top_z + edge / 2).
"""

from __future__ import annotations

import argparse
import os
import random
import sys

from clair_lab_gazebo import generate as gen
from clair_lab_gazebo import gz_world


def parse_xy(text: str) -> list[tuple[float, float]]:
    out = []
    for item in text.split(";"):
        item = item.strip()
        if item:
            x, y = (float(v) for v in item.split(","))
            out.append((x, y))
    return out


def sample_xy(p: dict, m: int, seed: int, max_tries: int = 10000) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
    d = p["min_object_spacing"]
    for _ in range(max_tries):
        pts = [(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(m)]
        if all((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 >= d * d for i, a in enumerate(pts) for b in pts[i + 1:]):
            return pts
    raise RuntimeError("no spaced sample found")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xy", default="")
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world", default=None)
    ap.add_argument("--params", default=None)
    ap.add_argument("--gen-dir", default="/tmp/clair_lab_gen",
                    help="where the cube SDF is written; Gazebo reads it after the create call returns, so it stays")
    a, _ = ap.parse_known_args(argv)  # ignore --ros-args added by launch
    p = gen.load_params(a.params)
    pts = parse_xy(a.xy) if a.xy else sample_xy(p, a.m, a.seed)
    (x0, x1), (y0, y1) = p["workspace"]["x"], p["workspace"]["y"]
    z = p["table_top_z"] + p["objects"]["cube"]["edge"] / 2 + p["objects"]["cube"]["spawn_clearance"]
    world = a.world or p["world_name"]
    rc = 0
    os.makedirs(a.gen_dir, exist_ok=True)
    sdf = os.path.join(a.gen_dir, "cube.sdf")
    with open(sdf, "w", encoding="utf-8") as f:
        f.write(gen.cube_sdf(p, "cube"))
    for k, (x, y) in enumerate(pts, start=1):
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            print(f"warning: cube_{k} at ({x:.3f}, {y:.3f}) is outside the workspace", file=sys.stderr)
        name = f"cube_{k}"
        try:
            gz_world.spawn_model(world, name, sdf, x, y, z, int(p["world_node"]["gz_timeout_ms"]))
            print(f"{name}: ({x:.4f}, {y:.4f}, {z:.4f}) spawned")
        except gz_world.GzError as e:
            print(f"{name}: {e}", file=sys.stderr)
            rc = 1
    sys.exit(rc)


if __name__ == "__main__":
    main()

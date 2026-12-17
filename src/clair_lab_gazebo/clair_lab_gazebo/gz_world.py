"""Thin wrappers around the Gazebo (Fortress) command line for the twin: model poses, remove, spawn.

Gazebo services are called through `ign service` and poses read from one `/world/<w>/pose/info` message with
`ign topic`, so no Gazebo Python bindings are needed. Measured on an 8-core VM: about 0.1 s per pose snapshot and 0.3 s per
create or remove.
"""

from __future__ import annotations

import re
import subprocess

CUBE_RE = re.compile(r"^cube_\d+$")


class GzError(RuntimeError):
    pass


def _run(cmd: list[str], timeout_s: float) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise GzError(f"timeout after {timeout_s:.0f} s: {' '.join(cmd[:4])}") from e
    if r.returncode != 0:
        raise GzError(f"{' '.join(cmd[:4])} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def parse_pose_v(text: str) -> dict[str, tuple[float, ...]]:
    """Pose_V text format -> {name: (x, y, z, qx, qy, qz, qw)}. Fields equal to 0 are omitted by protobuf."""
    out: dict[str, tuple[float, ...]] = {}
    name, block, vals = None, None, None
    depth = 0
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("pose {"):
            name, vals, depth = None, {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}, 1
            continue
        if vals is None:
            continue
        if line.endswith("{"):
            depth += 1
            block = line[:-1].strip()
            if block == "orientation":
                vals["orientation"] = [0.0, 0.0, 0.0, 0.0]   # present: missing components are 0
            continue
        if line == "}":
            depth -= 1
            if depth == 0:
                if name is not None:
                    out[name] = tuple(vals["position"]) + tuple(vals["orientation"])
                vals = None
            block = None
            continue
        if ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            if k == "name" and depth == 1:
                name = v.strip('"')
            elif block in ("position", "orientation") and k in "xyzw":
                vals[block]["xyzw".index(k)] = float(v)
    return out


def poses(world: str, timeout_s: float = 10.0) -> dict[str, tuple[float, ...]]:
    return parse_pose_v(_run(["ign", "topic", "-e", "-n", "1", "-t", f"/world/{world}/pose/info"], timeout_s))


def cube_poses(world: str, timeout_s: float = 10.0) -> dict[str, tuple[float, ...]]:
    return {k: v for k, v in poses(world, timeout_s).items() if CUBE_RE.match(k)}


def _service(world: str, name: str, reqtype: str, req: str, timeout_ms: int) -> None:
    out = _run(["ign", "service", "-s", f"/world/{world}/{name}", "--reqtype", reqtype, "--reptype",
                "ignition.msgs.Boolean", "--timeout", str(timeout_ms), "--req", req], timeout_ms / 1000 + 5)
    if "data: true" not in out:
        raise GzError(f"/world/{world}/{name} returned {out.strip()!r} for {req!r}")


def remove_model(world: str, name: str, timeout_ms: int = 5000) -> None:
    _service(world, "remove", "ignition.msgs.Entity", f'name: "{name}" type: MODEL', timeout_ms)


def spawn_model(world: str, name: str, sdf_file: str, x: float, y: float, z: float, timeout_ms: int = 5000,
                yaw: float = 0.0) -> None:
    import math
    qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
    req = (f'sdf_filename: "{sdf_file}" name: "{name}" allow_renaming: false '
           f"pose: {{position: {{x: {x:.9g}, y: {y:.9g}, z: {z:.9g}}} orientation: {{z: {qz:.9g}, w: {qw:.9g}}}}}")
    _service(world, "create", "ignition.msgs.EntityFactory", req, timeout_ms)

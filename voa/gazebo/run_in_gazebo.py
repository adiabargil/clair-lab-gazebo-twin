"""Play the cells of a VOA experiment config in the Gazebo lab twin, with the core's planners, beliefs and episode
sampling unchanged. The twin must be running (twin_ctl.sh start) on ROS_DOMAIN_ID 42 + K.

    source /opt/ros/humble/setup.bash && source install/setup.bash        # from the repository root
    export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1
    voa/gazebo/twin_ctl.sh start /tmp/twin_logs 0
    python3 voa/gazebo/run_in_gazebo.py --units quickstart_greedy --n-seeds 3 --agents none aware \
        --levels St0.03y0 --out runs/gz_quickstart

Backends: `calibrated` (default) brings the twin's Helper sensing to the core's sensor model (detector bias map and
tag offsets in config/gazebo_calibrated.yaml), so a Gazebo episode differs from the geometric episode of the same
seed only by the twin's physics and residual sensing error. `physical` uses every observation as the twin reports it.

Order: unit by unit; inside a unit seed by seed over every cell. Output per unit: <unit>.jsonl (the core's episode
lines), <unit>_timing.jsonl and <unit>_events.jsonl (the physical outcomes per step). Files are only appended to; a
resumed run skips every (cell, seed) whose last line is valid. An episode that ends invalid for an infrastructure
reason (a reset that failed twice, a service that is not available or timed out) restarts the twin and is played
again, at most --max-replays times.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

INFRA = ("reset failed twice", "not available", "timed out", "after reset the world holds", "after reset a cube is",
         "remove_cube:")
MISMATCH = ("belief_depleted:", "zero_likelihood:")


def is_infra(reason: str) -> bool:
    return any(k in reason for k in INFRA)


def git_head(path: Path) -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(path), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD") or "unknown", "dirty": bool(run("status", "--porcelain"))}


def restart_twin(out: Path, k: int, log) -> None:
    ctl = HERE / "twin_ctl.sh"
    for attempt in range(3):
        log(f"twin restart (attempt {attempt + 1})")
        subprocess.run([str(ctl), "stop", str(out / "twin_logs"), str(k)], check=False)
        r = subprocess.run([str(ctl), "start", str(out / "twin_logs"), str(k)], capture_output=True, text=True)
        log(f"twin start: {r.stdout.strip()[-200:]}")
        if r.returncode == 0:
            return
    raise SystemExit("the twin did not come up after 3 restarts")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=("calibrated", "physical"), default="calibrated")
    ap.add_argument("--config", default=None, help="experiment config (default: the example config)")
    ap.add_argument("--units", required=True, nargs="+", help="unit names, played in this order")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--agents", nargs="+", default=None, help="keep only these agents")
    ap.add_argument("--n-objects", nargs="+", type=int, default=None)
    ap.add_argument("--levels", nargs="+", default=None, help="keep only these deviation levels (none always kept)")
    ap.add_argument("--max-replays", type=int, default=2)
    ap.add_argument("--restart-every", type=int, default=50,
                    help="restart the twin after this many episodes (the skills node grows slowly over hours)")
    ap.add_argument("--instance", type=int, default=0, help="twin instance K (twin_ctl.sh); ROS_DOMAIN_ID must be 42 + K")
    a = ap.parse_args(argv)

    import yaml
    from voa_core.belief.base import BeliefDepletedError
    from voa_core.config import CONFIG_DIR, REPO_ROOT, load_experiment, load_lab, with_overrides
    from voa_core.experiments.batch import build_units
    from voa_core.experiments.runner import belief_factory_for, episode_lines, make_policy
    from clair_lab_voa_bridge.calibrated import GazeboCalibratedBackend
    from clair_lab_voa_bridge.physical import GazeboBackend
    from clair_lab_voa_bridge.ros_client import Ros
    Backend = GazeboCalibratedBackend if a.backend == "calibrated" else GazeboBackend

    cfg_path = Path(a.config) if a.config else CONFIG_DIR / "experiments" / "example_voa.yaml"
    exp = load_experiment(cfg_path)
    lab = load_lab()
    units = build_units(exp, None, a.units, str(cfg_path))
    for u in units:
        if a.agents:
            u.cells = [c for c in u.cells if c.agent in a.agents]
        if a.n_objects:
            u.cells = [c for c in u.cells if c.n_objects in a.n_objects]
        if a.levels:
            u.cells = [c for c in u.cells if c.level is None or c.level in a.levels]
    gz_cfg = yaml.safe_load(open(HERE / "config" / f"gazebo_{a.backend}.yaml"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(out / f"run_{a.instance}.log", "a") as f:
            f.write(line + "\n")

    params_path = os.environ.get("CLAIR_LAB_PARAMS") or str(
        REPO_ROOT.parent / "src" / "clair_lab_gazebo" / "config" / "lab_params.yaml")
    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "config": str(cfg_path), "units": a.units,
            "n_seeds": a.n_seeds, "git": git_head(REPO_ROOT), "gazebo_settings": gz_cfg, "backend": a.backend,
            "lab_params_path": params_path, "lab_params": yaml.safe_load(open(params_path)),
            "cells": {u.name: [c.name for c in u.cells] for u in units},
            "seeds": {u.name: list(u.seeds[: a.n_seeds]) for u in units},
            "instance": a.instance, "ros_domain_id": os.environ.get("ROS_DOMAIN_ID")}
    with open(out / f"meta_{a.instance}_{time.strftime('%Y%m%d_%H%M%S')}.json", "w") as f:
        json.dump(meta, f, indent=1)

    ros = Ros()
    n_since_restart = 0
    for u in units:
        uexp = with_overrides(u.exp, {"batch.world_backend": "gazebo_ros2"})
        lines_p, timing_p, events_p = (out / f"{u.name}{s}.jsonl" for s in ("", "_timing", "_events"))
        last = {}
        if lines_p.exists():
            for ln in lines_p.read_text().splitlines():
                d = json.loads(ln)
                if d.get("invalid") is None or (d["condition"], d["seed"]) not in last:
                    last[(d["condition"], d["seed"])] = d
        # final: valid lines, and model mismatches (never played again: a replay would select on the outcome)
        done = {k for k, d in last.items() if "invalid" not in d or str(d["invalid"]).startswith(MISMATCH)}
        built = {}
        seeds = u.seeds[: a.n_seeds]
        todo = sum((c.cond.name, s) not in done for c in u.cells for s in seeds)
        log(f"unit {u.name}: {len(u.cells)} cells x {len(seeds)} seeds, {todo} episodes to play")
        for s in seeds:
            for cell in u.cells:
                cond = cell.cond
                if (cond.name, s) in done:
                    continue
                if n_since_restart >= a.restart_every > 0:
                    restart_twin(out, a.instance, log)
                    n_since_restart = 0
                n_since_restart += 1
                if cond.name not in built:
                    built[cond.name] = (Backend(lab, uexp, ros, gz_cfg), belief_factory_for(cond, lab, uexp),
                                        make_policy(cond.planner, lab, uexp))
                env, factory, policy = built[cond.name]
                for replay in range(a.max_replays + 1):
                    t0 = time.monotonic()
                    try:
                        line, timing = episode_lines(lab, uexp, cond, env, factory, policy, None, s)
                    except (BeliefDepletedError, ValueError) as e:
                        # the twin produced an observation history the agent's model cannot explain (e.g. a cube
                        # pushed by a probe); recorded as such
                        if isinstance(e, ValueError) and "zero likelihood" not in str(e):
                            raise
                        kind = "belief_depleted" if isinstance(e, BeliefDepletedError) else "zero_likelihood"
                        line = json.dumps({"condition": cond.name, **cond.as_dict(), "seed": int(s),
                                           "invalid": f"{kind}: {e}"}, sort_keys=True)
                        timing = json.dumps({"condition": cond.name, "seed": int(s)}, sort_keys=True)
                    d = json.loads(line)
                    with open(lines_p, "a") as f:
                        f.write(line + "\n")
                    with open(timing_p, "a") as f:
                        f.write(timing + "\n")
                    with open(events_p, "a") as f:
                        f.write(json.dumps({"condition": cond.name, "replay": replay, **env.gz_log}) + "\n")
                    log(f"{u.name} {cond.name} seed {s}: " + (f"invalid ({d['invalid']})" if "invalid" in d else
                        f"return {d['return']:.1f}, steps {d['steps']}, delivered {d['delivered']}") +
                        f", {time.monotonic() - t0:.0f} s")
                    if "invalid" in d and is_infra(str(d["invalid"])) and replay < a.max_replays:
                        restart_twin(out, a.instance, log)
                        continue
                    break
    ros.shutdown()
    log("done")


if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    main()

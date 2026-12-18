"""The multi-process batch runner behind `scripts/run_experiment.py` (design note spec 09 2e, change E).

A batch is a list of run units (one subdirectory each, its own resolved config with task.horizon = the unit horizon).
A unit holds cells (one `Condition` each) and one seed list shared by all its cells (pairing). A job is (unit, cell,
chunk of consecutive seeds): 1 seed for POMCP, 5 for greedy. Jobs go longest-first to one `fork` pool; each worker
caches the per-cell objects (env, belief factory, policy) of its last 2 cells. The manager owns every file: a per-cell
reorder buffer writes the lines strictly in seed order, so the files equal those of `run_condition` byte for byte,
whatever the worker count or the order in which jobs finish. Resume is idempotent (the seeds already in a file are
kept, a broken tail line is dropped, only the missing seeds are queued).

Nothing here draws from a random stream: every episode is fully determined by (config, condition, seed).
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from voa_core.config import (
    REPO_ROOT, ConfigError, ExperimentConfig, LabConfig, aware_levels, batch_cell_planner, with_overrides,
)

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
CHUNK = {"greedy": 5, "pomcp": 1}
PROGRESS_EVERY_S = 30.0
MEM_PAUSE_GB, MEM_RESUME_GB, MEM_SHRINK_GB = 1.5, 2.5, 0.8

# Nominal CPU-s per episode (SPEC v2 6.1 unit averages), used for ordering and the ETA until the timing probe
# (a timing estimates file) replaces them. Key: (policy, M, H); "none" runs at 0.8 x.
_NOMINAL_H20 = {("greedy", 1): 0.62, ("greedy", 2): 0.62, ("pomcp", 1): 7.3, ("pomcp", 2): 15.6}
_H_FACTOR = {"greedy": {5: 0.6, 10: 0.8, 20: 1.0, 40: 1.6}, "pomcp": {5: 0.35, 10: 0.65, 20: 1.0, 40: 2.6}}


# ---------------------------------------------------------------- units, cells, manifest


@dataclass(frozen=True)
class Cell:
    agent: str  # none | trusting | aware | oracle | check_info | check_info_n2 | check_info_same2 (legacy: any)
    planner: str  # code cell string (batch_cell_planner)
    n_objects: int
    sigma: float
    level: str | None  # St..y.. label; None for the no-help agent
    obj_prefix: str = "M"

    @property
    def cond(self):
        from voa_core.experiments.runner import Condition
        return Condition(self.n_objects, self.sigma, self.planner, deviation=self.level, obj_prefix=self.obj_prefix)

    @property
    def name(self) -> str:
        return self.cond.name


@dataclass
class Unit:
    name: str
    batch: str
    policy: str
    horizon: int
    exp: ExperimentConfig  # resolved: task.horizon = horizon
    seeds: tuple[int, ...]
    cells: list[Cell]
    sets: dict = field(default_factory=dict)  # overrides applied to the config (recorded)
    config_path: str = ""


def class_key(policy: str, agent: str, m: int, h: int) -> str:
    return f"{policy}|{agent}|M{m}|H{h}"


def estimate_s(policy: str, agent: str, m: int, h: int, estimates: dict | None = None) -> float:
    """CPU-s per episode of a runtime class: the timing-probe value if present, else the nominal table."""
    if estimates and class_key(policy, agent, m, h) in estimates:
        return float(estimates[class_key(policy, agent, m, h)])
    base = _NOMINAL_H20.get((policy, min(m, 2)), 1.0) * _H_FACTOR.get(policy, {}).get(h, h / 20.0)
    return base * (0.8 if agent == "none" else 1.0)


def build_units(exp: ExperimentConfig, batch: str | None, unit_names=None, config_path: str = "") -> list[Unit]:
    """Spec 09 2e: one Unit per `batch.grids` entry of `batch` (or the named units); cells in grid order:
    for M, for sigma, for agent, for level (the no-help agent once per (M, sigma))."""
    from voa_core.experiments.v2_registry import V2_PLANNERS
    if exp.batch is None:
        raise ConfigError("run_batch needs a config with a `batch` section (config 09); use --legacy-cells otherwise")
    grids = exp.batch.grids
    names = list(unit_names) if unit_names else [n for n, g in grids.items() if batch is None or g.batch == batch]
    units = []
    for name in names:
        if name not in grids:
            raise ConfigError(f"unknown unit {name!r}")
        g = grids[name]
        if g.enabled_by is not None and not getattr(exp.batch, g.enabled_by):
            continue
        levels = list(aware_levels(exp.aware)) if g.levels == ("all",) else list(g.levels)
        cells = []
        for m in g.n_objects:
            for s in g.sigma:
                for a in g.agents:
                    planner = batch_cell_planner(a, g.policy)
                    if planner not in V2_PLANNERS:
                        raise ConfigError(f"{name}: {planner!r} is not a v2 planner (removed in spec 09)")
                    for lv in ([None] if a == "none" else levels):
                        cells.append(Cell(a, planner, int(m), float(s), lv, "M"))
        uexp = with_overrides(exp, {"task.horizon": g.horizon}) if g.horizon != exp.task.horizon else exp
        seeds = tuple(exp.base_seed + i for i in range(g.n_seeds))
        units.append(Unit(name, g.batch, g.policy, g.horizon, uexp, seeds, cells, {"task.horizon": g.horizon},
                          config_path))
    return units


def legacy_units(spec: list[dict], load) -> list[Unit]:
    """`--legacy-cells`: explicit cells under a legacy config, labelled `N` (byte identity with the old runs).
    Entry: {"name", "config", "stage": "aware"|"voa"|"A"|"B", "grid", "policy", "seeds": [first, count],
    "cells": [{"planner", "n", "sigma", "level"}], "set": {...}}."""
    from voa_core.config import load_experiment
    units = []
    for u in spec:
        exp = load_experiment(REPO_ROOT / u["config"])
        sets = dict(u.get("set", {}))
        if u.get("stage") == "aware":
            sets.setdefault("task.horizon", exp.aware.grids[u["grid"]].horizon)
        elif u.get("stage") == "voa":
            sets.setdefault("task.horizon", exp.assist.grids[u["grid"]].horizon)
        sets = {k: v for k, v in sets.items() if not (k == "task.horizon" and v == exp.task.horizon)}
        if sets:
            exp = with_overrides(exp, sets)
        first, count = u["seeds"]
        cells = [Cell(c.get("agent", c["planner"].split("-")[0]), c["planner"], int(c["n"]), float(c["sigma"]),
                      c.get("level"), "N") for c in u["cells"]]
        units.append(Unit(u["name"], u.get("batch", "legacy"), u.get("policy", cells[0].planner.split("-")[-1]),
                          exp.task.horizon, exp, tuple(range(first, first + count)), cells, sets, u["config"]))
    return units


def manifest(units: list[Unit], estimates: dict | None = None) -> dict:
    out = {"units": [], "n_cells": 0, "n_episodes": 0, "est_cpu_s": 0.0}
    for u in units:
        est = sum(estimate_s(u.policy, c.agent, c.n_objects, u.horizon, estimates) for c in u.cells) * len(u.seeds)
        out["units"].append({
            "name": u.name, "batch": u.batch, "policy": u.policy, "horizon": u.horizon, "config": u.config_path,
            "seeds": [u.seeds[0], len(u.seeds)], "n_cells": len(u.cells), "n_episodes": len(u.cells) * len(u.seeds),
            "est_cpu_s": round(est, 1), "sets": u.sets,
            "cells": [{"name": c.name, "agent": c.agent, "planner": c.planner, "n_objects": c.n_objects,
                       "sigma": c.sigma, "level": c.level} for c in u.cells]})
        out["n_cells"] += len(u.cells)
        out["n_episodes"] += len(u.cells) * len(u.seeds)
        out["est_cpu_s"] += est
    out["est_cpu_s"] = round(out["est_cpu_s"], 1)
    return out


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- jobs and their order


@dataclass(frozen=True)
class Job:
    unit: str
    cell: int  # index into unit.cells
    seeds: tuple[int, ...]
    est_s: float  # estimated CPU-s per episode
    cell_name: str


def order_jobs(jobs: list[Job]) -> list[Job]:
    """Longest-first: estimated CPU-s per episode descending; ties by unit name, cell name, first seed."""
    return sorted(jobs, key=lambda j: (-j.est_s, j.unit, j.cell_name, j.seeds[0]))


def chunks(seeds, size: int):
    seeds = list(seeds)
    return [tuple(seeds[i:i + size]) for i in range(0, len(seeds), size)]


# ---------------------------------------------------------------- worker side

_BW: dict = {}


def _init_batch_worker(lab: LabConfig, units: dict[str, Unit]) -> None:
    for v in THREAD_VARS:
        os.environ[v] = "1"
    _BW.update(lab=lab, units=units, cache=collections.OrderedDict())


def _cell_objects(unit_name: str, cell_idx: int):
    """Per-cell (env, belief factory, policy, chooser), LRU cache of 2 cells per worker."""
    from voa_core.experiments.backend import make_backend
    from voa_core.experiments.runner import belief_factory_for, make_policy
    key = (unit_name, cell_idx)
    cache = _BW["cache"]
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    lab, unit = _BW["lab"], _BW["units"][unit_name]
    cond = unit.cells[cell_idx].cond
    if cond.assisted and unit.exp.assist is None:
        raise ValueError(f"{cond.name}: assisted planners need an `assist` section")
    obj = (cond, make_backend(lab, unit.exp), belief_factory_for(cond, lab, unit.exp),
           make_policy(cond.planner, lab, unit.exp))
    cache[key] = obj
    while len(cache) > 2:
        cache.popitem(last=False)
    return obj


def _batch_job(job: Job):
    from voa_core.experiments.runner import episode_lines
    t0 = time.process_time()
    try:
        cond, env, factory, policy = _cell_objects(job.unit, job.cell)
        unit = _BW["units"][job.unit]
        out = [(s, *episode_lines(_BW["lab"], unit.exp, cond, env, factory, policy, None, s)) for s in job.seeds]
        return "ok", job, out, time.process_time() - t0, os.getpid()
    except Exception:
        return "fail", job, traceback.format_exc(), time.process_time() - t0, os.getpid()


# ---------------------------------------------------------------- manager side


def _done_and_truncate(path: Path, tpath: Path, seeds: tuple[int, ...]) -> int:
    """Resume (as run_condition): keep the seed prefix already written, drop a truncated tail line."""
    from voa_core.experiments.runner import _done_seeds
    done = _done_seeds(path)
    if done != list(seeds[: len(done)]):
        raise RuntimeError(f"{path} holds seeds {done[:5]}... that do not match the unit's seed list")
    if path.exists():
        lines = path.read_text().splitlines()[: len(done)]
        path.write_text("".join(line + "\n" for line in lines))
        tl = tpath.read_text().splitlines()[: len(done)] if tpath.exists() else []
        tpath.write_text("".join(line + "\n" for line in tl))
    return len(done)


class _CellWriter:
    """Reorder buffer of one cell: lines are appended strictly in seed order."""

    def __init__(self, path: Path, tpath: Path, seeds: tuple[int, ...], start: int):
        self.path, self.tpath, self.seeds, self.next = path, tpath, seeds, start
        self.buf: dict[int, tuple[str, str]] = {}

    def add(self, rows) -> int:
        for s, line, tline in rows:
            if self.seeds.index(s) >= self.next:
                self.buf[s] = (line, tline)
        lines, tlines = [], []
        while self.next < len(self.seeds) and self.seeds[self.next] in self.buf:
            line, tline = self.buf.pop(self.seeds[self.next])
            lines.append(line + "\n")
            tlines.append(tline + "\n")
            self.next += 1
        if lines:
            with open(self.path, "a") as f:
                f.write("".join(lines))
                f.flush()
            with open(self.tpath, "a") as f:
                f.write("".join(tlines))
        return len(lines)

    @property
    def complete(self) -> bool:
        return self.next == len(self.seeds)


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("inf")


def _rss_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def git_info() -> dict:
    def run(*a):
        return subprocess.check_output(["git", *a], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    info = {}
    try:
        info["commit"] = run("rev-parse", "HEAD")
        info["dirty"] = bool(run("status", "--porcelain", "--untracked-files=no"))
        info["describe"] = run("describe", "--always", "--dirty", "--tags")
    except Exception:
        info.update(commit="unknown", dirty=None, describe=None)
    try:
        info["tag"] = run("describe", "--tags", "--exact-match")
    except Exception:
        info["tag"] = None
    return info


def _versions() -> dict:
    import numpy
    import scipy
    v = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}
    try:
        from importlib.metadata import version
        v["pomdp_py"] = version("pomdp-py")
    except Exception:
        v["pomdp_py"] = None
    return v


@dataclass
class BatchResult:
    status: str  # "done" | "stopped" (job limit) | "failed"
    episodes_written: int
    failures: int


def run_units(lab: LabConfig, units: list[Unit], out: Path, workers: int, *, config_files=(), estimates=None,
              max_jobs: int | None = None, allow_dirty: bool = False, argv=None, log=print) -> BatchResult:
    """Run every missing episode of `units` into `out/<unit>/`. `max_jobs` stops after that many finished jobs
    (tests: a simulated kill). Refuses a dirty tree unless `allow_dirty`; the commit and the dirty flag are recorded."""
    from voa_core.experiments.backend import backend_name
    out = Path(out)
    git = git_info()
    if git.get("dirty") and not allow_dirty:
        raise SystemExit("run_experiment: the git tree is dirty; commit first or drop --require-clean")
    backends = {backend_name(u.exp) for u in units}
    if "gazebo_ros2" in backends and workers > 1:
        raise SystemExit("run_batch: the gazebo_ros2 backend runs with --workers 1 only (K7)")
    out.mkdir(parents=True, exist_ok=True)
    man = manifest(units, estimates)
    man_text = json.dumps(man, indent=1, sort_keys=True)
    (out / "manifest.json").write_text(man_text)
    man_sha = sha256_text(man_text)
    (out / "manifest.sha256").write_text(man_sha + "\n")

    # run_meta: one entry per invocation
    meta_path = out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    entry = {"git": git, "versions": _versions(), "hostname": socket.gethostname(), "nproc": os.cpu_count(),
             "threads": {v: os.environ.get(v) for v in THREAD_VARS}, "workers": workers,
             "backend": sorted(backends)[0] if len(backends) == 1 else sorted(backends),
             "config_sha256": {str(p): sha256_file(p) for p in config_files},
             "manifest_sha256": man_sha, "seeds": {u.name: [u.seeds[0], len(u.seeds)] for u in units},
             "argv": list(argv if argv is not None else sys.argv),
             "started": datetime.datetime.now().isoformat(timespec="seconds")}
    meta["runs"].append(entry)
    meta_path.write_text(json.dumps(meta, indent=2))

    # per unit: resolved config, writers, missing seeds
    writers: dict[tuple[str, int], _CellWriter] = {}
    jobs: list[Job] = []
    total = done_at_start = 0
    by_name = {u.name: u for u in units}
    for u in units:
        ud = out / u.name
        ud.mkdir(exist_ok=True)
        (ud / "resolved_config.json").write_text(json.dumps(
            {"lab": dataclasses.asdict(lab), "experiment": dataclasses.asdict(u.exp), "overrides": u.sets,
             "config_path": u.config_path, "unit": u.name, "horizon": u.horizon}, indent=2, default=list))
        for i, c in enumerate(u.cells):
            name = c.name
            path, tpath = ud / f"{name}.jsonl", ud / f"{name}_timing.jsonl"
            start = _done_and_truncate(path, tpath, u.seeds)
            writers[(u.name, i)] = _CellWriter(path, tpath, u.seeds, start)
            total += len(u.seeds)
            done_at_start += start
            est = estimate_s(u.policy, c.agent, c.n_objects, u.horizon, estimates)
            for ch in chunks(u.seeds[start:], CHUNK.get(u.policy, 1)):
                jobs.append(Job(u.name, i, ch, est, name))
    queue = collections.deque(order_jobs(jobs))
    log(f"run_batch: {len(units)} units, {len(writers)} cells, {total} episodes ({done_at_start} already done), "
        f"{len(queue)} jobs, {workers} workers -> {out}")

    state = {"t0": time.time(), "written": 0, "cpu_done": 0.0, "est_done": 0.0, "jobs_done": 0, "failures": 0,
             "events": [], "class_cpu": collections.defaultdict(lambda: [0.0, 0]), "paused": False}
    est_left = sum(j.est_s * len(j.seeds) for j in queue)
    retried: set = set()
    n_workers = max(1, workers)

    def new_pool(n):
        return mp.get_context("fork").Pool(n, initializer=_init_batch_worker, initargs=(lab, by_name))

    pool = new_pool(n_workers)
    inflight: dict[int, tuple[Job, object]] = {}
    seq = 0
    last_progress = 0.0
    status = "running"

    def write_progress(final=False):
        now = time.time()
        el = now - state["t0"]
        util = state["cpu_done"] / (el * n_workers) if el > 0 else 0.0
        ratio = state["cpu_done"] / state["est_done"] if state["est_done"] > 0 else 1.0
        rem = sum(j.est_s * len(j.seeds) for j in queue) + sum(j.est_s * len(j.seeds) for j, _ in inflight.values())
        eta = rem * ratio / (n_workers * util) if util > 0 else None
        pids = [p.pid for p in getattr(pool, "_pool", [])] if pool is not None else []
        rss = {str(p): _rss_mb(p) for p in pids}
        per_unit = {}
        for u in units:
            d = sum(writers[(u.name, i)].next for i in range(len(u.cells)))
            per_unit[u.name] = {"done": d, "total": len(u.cells) * len(u.seeds),
                                "cells_done": sum(writers[(u.name, i)].complete for i in range(len(u.cells))),
                                "cells": len(u.cells)}
        prog = {"start": datetime.datetime.fromtimestamp(state["t0"]).isoformat(timespec="seconds"),
                "now": datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds"), "elapsed_s": round(el),
                "episodes_done": done_at_start + state["written"], "episodes_total": total,
                "cells_done": sum(w.complete for w in writers.values()), "cells_total": len(writers),
                "units": per_unit, "jobs_left": len(queue) + len(inflight), "workers": n_workers,
                "cpu_s_per_episode": {k: round(v[0] / v[1], 3) for k, v in sorted(state["class_cpu"].items()) if v[1]},
                "utilisation": round(util, 3), "measured_over_estimated": round(ratio, 3),
                "eta_s": None if eta is None else round(eta), "rss_mb": rss,
                "rss_total_mb": round(sum(v for v in rss.values() if v), 1),
                "mem_available_gb": round(mem_available_gb(), 2), "loadavg": list(os.getloadavg()),
                "failures": state["failures"], "paused": state["paused"], "events": state["events"][-20:],
                "final": final, "status": status}
        (out / "progress.json").write_text(json.dumps(prog, indent=1))
        eta_txt = "?" if eta is None else str(datetime.timedelta(seconds=int(eta)))
        lines = [f"{prog['now']}  elapsed {datetime.timedelta(seconds=int(el))}  ETA {eta_txt}  status {status}",
                 f"episodes {prog['episodes_done']}/{total}  cells {prog['cells_done']}/{len(writers)}  "
                 f"jobs left {prog['jobs_left']}  workers {n_workers}  util {util:.2f}  meas/est {ratio:.2f}",
                 f"mem avail {prog['mem_available_gb']} GB  rss total {prog['rss_total_mb']} MB  load {prog['loadavg']}"
                 f"  failures {state['failures']}  paused {state['paused']}"]
        lines += [f"  {k}: {v['done']}/{v['total']} ep, {v['cells_done']}/{v['cells']} cells" for k, v in per_unit.items()]
        (out / "progress.txt").write_text("\n".join(lines) + "\n")

    def event(msg):
        state["events"].append(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}")
        with open(out / "events.log", "a") as f:
            f.write(state["events"][-1] + "\n")
        log(msg)

    try:
        while queue or inflight:
            # memory guard
            mem = mem_available_gb()
            if mem < MEM_SHRINK_GB and n_workers > 1:
                event(f"MemAvailable {mem:.2f} GB < {MEM_SHRINK_GB}: restarting the pool with {n_workers - 1} workers")
                pool.terminate()
                pool.join()
                for j, _ in sorted(inflight.values(), key=lambda t: t[0].est_s):
                    queue.appendleft(j)
                inflight.clear()
                n_workers -= 1
                pool = new_pool(n_workers)
            if not state["paused"] and mem < MEM_PAUSE_GB:
                state["paused"] = True
                event(f"MemAvailable {mem:.2f} GB < {MEM_PAUSE_GB}: dispatch paused")
            elif state["paused"] and mem > MEM_RESUME_GB:
                state["paused"] = False
                event(f"MemAvailable {mem:.2f} GB > {MEM_RESUME_GB}: dispatch resumed")
            # dispatch
            while queue and not state["paused"] and len(inflight) < 2 * n_workers:
                j = queue.popleft()
                inflight[seq] = (j, pool.apply_async(_batch_job, (j,)))
                seq += 1
            # collect
            finished = [k for k, (_, r) in inflight.items() if r.ready()]
            for k in finished:
                j, r = inflight.pop(k)
                kind, job, payload, cpu, pid = r.get()
                if kind == "fail":
                    state["failures"] += 1
                    with open(out / "failures.jsonl", "a") as f:
                        f.write(json.dumps({"unit": job.unit, "cell": job.cell_name, "seeds": list(job.seeds),
                                            "pid": pid, "traceback": payload}) + "\n")
                    key = (job.unit, job.cell, job.seeds)
                    if key in retried:
                        status = "failed"
                        event(f"job {job.cell_name} seeds {job.seeds} failed twice: stopping the batch")
                        raise _Stop()
                    retried.add(key)
                    event(f"job {job.cell_name} seeds {job.seeds} failed; retrying once")
                    queue.appendleft(job)
                    continue
                w = writers[(job.unit, job.cell)]
                state["written"] += w.add(payload)
                state["cpu_done"] += cpu
                state["est_done"] += job.est_s * len(job.seeds)
                u = by_name[job.unit]
                c = u.cells[job.cell]
                cc = state["class_cpu"][class_key(u.policy, c.agent, c.n_objects, u.horizon)]
                cc[0] += cpu
                cc[1] += len(job.seeds)
                state["jobs_done"] += 1
                if max_jobs is not None and state["jobs_done"] >= max_jobs:
                    status = "stopped"
                    raise _Stop()
            if time.time() - last_progress >= PROGRESS_EVERY_S:
                write_progress()
                last_progress = time.time()
            if not finished:
                time.sleep(0.02)
        status = "done"
    except _Stop:
        pass
    finally:
        if status == "running":  # an unexpected exception (e.g. KeyboardInterrupt) is propagating
            status = "interrupted"
        if status == "done":
            pool.close()
        else:
            pool.terminate()
        pool.join()
        pool = None
        entry["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        entry["status"] = status
        meta_path.write_text(json.dumps(meta, indent=2))
        write_progress(final=True)
    if status == "done":
        assert all(w.complete for w in writers.values()), "batch ended with incomplete cells"
    del est_left
    return BatchResult(status, state["written"], state["failures"])


class _Stop(Exception):
    pass


__all__ = ["Cell", "Job", "Unit", "build_units", "chunks", "estimate_s", "legacy_units", "manifest", "order_jobs",
           "run_units"]

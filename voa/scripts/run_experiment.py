"""Run the units (grids) of a VOA experiment config with one pool of worker processes.

Usage (from voa/):
    python scripts/run_experiment.py --units quickstart_greedy --out runs/quickstart --workers 4
    python scripts/run_experiment.py --config config/experiments/example_voa.yaml --batch A --out runs/a --dry-run
    ... [--set key=value ...]       dotted config overrides (YAML values), recorded in the run
    ... [--seeds FIRST COUNT]       run a subset of seeds
    ... [--agents ...] [--n-objects ...] [--levels ...]   keep only these cells
    ... [--require-clean]           refuse to run on a git tree with uncommitted changes

Output: <out>/<unit>/<cell>.jsonl (one JSON line per episode), resolved_config.json, manifest.json and run_meta.json
(git commit, versions, seeds). Reruns into the same --out resume where they stopped. Same seed and config give
identical results. Summarise with scripts/summarize.py.
"""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy is imported anywhere
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

from voa_core.config import CONFIG_DIR, load_experiment, load_lab, with_overrides  # noqa: E402
from voa_core.experiments.batch import build_units, manifest, run_units  # noqa: E402

DEFAULT_CONFIG = CONFIG_DIR / "experiments" / "example_voa.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--batch", default=None, help="run every unit of this batch letter (A or B)")
    ap.add_argument("--units", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dry-run", action="store_true", help="print the cells and episode counts, run nothing")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seeds", nargs=2, type=int, default=None, metavar=("FIRST", "COUNT"))
    ap.add_argument("--agents", nargs="+", default=None)
    ap.add_argument("--n-objects", nargs="+", type=int, default=None)
    ap.add_argument("--levels", nargs="+", default=None, help="deviation levels to keep (agent none always kept)")
    ap.add_argument("--require-clean", action="store_true")
    args = ap.parse_args(argv)
    if args.batch is None and args.units is None:
        raise SystemExit("give --units NAME ... or --batch A|B (see the grids of the config)")
    lab = load_lab()
    cfg = Path(args.config)
    exp = load_experiment(cfg)
    if args.set:
        exp = with_overrides(exp, {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in args.set)})
    units = build_units(exp, args.batch, args.units, config_path=str(cfg))
    for u in units:
        if args.agents:
            u.cells = [c for c in u.cells if c.agent in args.agents]
        if args.n_objects:
            u.cells = [c for c in u.cells if c.n_objects in args.n_objects]
        if args.levels:
            u.cells = [c for c in u.cells if c.level is None or c.level in args.levels]
        if args.seeds:
            u.seeds = tuple(range(args.seeds[0], args.seeds[0] + args.seeds[1]))
    units = [u for u in units if u.cells]
    if args.dry_run:
        m = manifest(units, None)
        for u in m["units"]:
            print(f"{u['name']:24s} {u['policy']:6s} H{u['horizon']:<3d} cells {u['n_cells']:4d} "
                  f"episodes {u['n_episodes']:7d} est {u['est_cpu_s'] / 3600:7.2f} CPU-h")
        print(f"TOTAL cells {m['n_cells']} episodes {m['n_episodes']} est {m['est_cpu_s'] / 3600:.2f} CPU-h = "
              f"{m['est_cpu_s'] / 3600 / args.workers:.2f} h wall on {args.workers} workers")
        return 0
    config_files = [cfg, CONFIG_DIR / "experiments" / "base.yaml", CONFIG_DIR / "lab.yaml"]
    res = run_units(lab, units, Path(args.out), args.workers, config_files=config_files,
                    allow_dirty=not args.require_clean, argv=sys.argv)
    print(f"run_experiment: {res.status}, {res.episodes_written} episodes written, {res.failures} failures")
    return {"done": 0, "stopped": 3, "failed": 2}[res.status]


if __name__ == "__main__":
    sys.exit(main())

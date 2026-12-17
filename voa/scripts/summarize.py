"""Summarise a run of scripts/run_experiment.py: mean return, success rate and empirical VOA per cell.

Usage (from voa/):
    python scripts/summarize.py runs/quickstart [--csv summary.csv]

For every unit and every (M, sigma), the agent `none` (the Actor alone) is the baseline. The empirical VOA of an
assisted cell is the mean over seeds of (return of the agent - return of `none` on the same seed); the two runs share
their worlds (common random numbers), so the difference is paired. The 95 % interval is the normal approximation of
the paired mean.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def load_cell(path: Path) -> dict[int, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ep = json.loads(line)
                out[ep["seed"]] = ep
    return out


def agent_of(planner: str) -> str:
    return planner.split("-")[0] if "-" in planner else "none"


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def summarize(run_dir: Path) -> list[dict]:
    rows = []
    for unit in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        cells = {}
        for f in sorted(unit.glob("*.jsonl")):
            if f.name.endswith("_timing.jsonl"):
                continue
            eps = load_cell(f)
            if eps:
                cells[f.stem] = eps
        base = defaultdict(dict)
        for name, eps in cells.items():
            ep = next(iter(eps.values()))
            if agent_of(ep["planner"]) == "none":
                base[(ep["n_objects"], ep["sigma"])] = eps
        for name, eps in cells.items():
            ep = next(iter(eps.values()))
            agent = agent_of(ep["planner"])
            seeds = sorted(eps)
            ret, _ = mean_ci([eps[s]["return"] for s in seeds])
            succ = sum(bool(eps[s]["success"]) for s in seeds) / len(seeds)
            row = {"unit": unit.name, "M": ep["n_objects"], "sigma": ep["sigma"], "agent": agent,
                   "level": ep.get("deviation_level") or "", "n": len(seeds), "mean_return": round(ret, 3),
                   "success_rate": round(succ, 3), "voa": "", "voa_ci95": ""}
            b = base.get((ep["n_objects"], ep["sigma"]))
            if agent != "none" and b:
                common = [s for s in seeds if s in b]
                if common:
                    v, ci = mean_ci([eps[s]["return"] - b[s]["return"] for s in common])
                    row["voa"], row["voa_ci95"] = round(v, 3), round(ci, 3)
            rows.append(row)
    order = {"none": 0, "trusting": 1, "aware": 2, "check_info": 3, "check_info_n2": 4, "oracle": 5}
    def lvl(name: str):  # "St0.03y1" -> (0.03, 1.0); other labels sort after, by name
        try:
            t, y = name[2:].split("y")
            return (0, float(t), float(y), "")
        except ValueError:
            return (1, 0.0, 0.0, name)
    rows.sort(key=lambda r: (r["unit"], r["M"], r["sigma"], r["level"] != "", lvl(r["level"]), order.get(r["agent"], 9)))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    rows = summarize(Path(a.run_dir))
    if not rows:
        print(f"no episodes under {a.run_dir}")
        return 1
    hdr = f"{'unit':20s} {'M':>2s} {'level':10s} {'agent':14s} {'n':>4s} {'return':>8s} {'success':>8s} {'VOA':>8s} {'+-95%':>7s}"
    print(hdr)
    for r in rows:
        print(f"{r['unit']:20s} {r['M']:2d} {r['level'] or '-':10s} {r['agent']:14s} {r['n']:4d} {r['mean_return']:8.2f} "
              f"{r['success_rate']:8.2f} {str(r['voa']):>8s} {str(r['voa_ci95']):>7s}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

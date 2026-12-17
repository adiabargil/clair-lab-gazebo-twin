"""Empirical VOA of an assisted run over a baseline run, paired by seed (src/voa_core/analysis/voa.py).

Usage:
    python scripts/compute_voa.py --assisted results/<dir> --baseline results/<dir> [--out voa.csv]

Conditions are matched by (n_objects, sigma, belief); an assisted condition (with a deviation level) is matched
with the baseline condition of the same (n_objects, sigma, belief). Each pair must have the same seed list and the same worlds
(common random numbers), or the script stops with an error. Bootstrap settings come from the experiment config.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from voa_core.analysis.metrics import write_csv
from voa_core.analysis.voa import voa_table
from voa_core.config import CONFIG_DIR, load_experiment


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assisted", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--config", default=str(CONFIG_DIR / "experiments" / "base.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--assisted-planner", default=None, help="only this planner's files in --assisted")
    ap.add_argument("--baseline-planner", default=None, help="only this planner's files in --baseline")
    args = ap.parse_args(argv)
    m = load_experiment(args.config).metrics
    rows = voa_table(Path(args.assisted), Path(args.baseline), m.bootstrap_resamples, m.ci_level, m.bootstrap_seed,
                     args.assisted_planner, args.baseline_planner)
    if not rows:
        raise SystemExit("no condition is present in both runs")
    for r in rows:
        gross = (f" gross {r['voa_return_gross_mean']:+.1f} [{r['voa_return_gross_lo']:+.1f}, "
                 f"{r['voa_return_gross_hi']:+.1f}]") if "voa_return_gross_mean" in r else ""
        print(f"N={r['n_objects']} sigma={r['sigma']:.2f} D={r['deviation_level'] or '-'} {r['assisted_planner']} vs "
              f"{r['baseline_planner']} (n={r['n']}):{gross} net {r['voa_return_mean']:+.1f} [{r['voa_return_lo']:+.1f}, "
              f"{r['voa_return_hi']:+.1f}], net per object {r['voa_return_per_object_mean']:+.1f}")
    if args.out:
        write_csv(rows, Path(args.out))
        print(args.out)
    return rows


if __name__ == "__main__":
    main()

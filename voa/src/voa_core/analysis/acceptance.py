"""Spec 01 section 12 acceptance checks, evaluated on summary rows (from `metrics.summarize` or summary.csv).

Each check returns a list of `CheckResult`. A trend check compares consecutive levels of one factor (sigma or N)
with the others held fixed. It reports two things per pair:
- `strict`: the point means move in the required direction;
- `ok`: the means move in the required direction, **or** the two CIs overlap (no significant reversal).
A check passes when every pair is `ok`. Pairs that are `ok` but not `strict` are listed, so a tie at a ceiling
(e.g. senses at the horizon) is visible in the report instead of hidden.

Check 2b (N trend) uses `return_per_object` (spec 13d, D12), because `r_deliver` is paid per object and raw return
grows with N by construction. Raw return is still in the summary rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    pairs: list[dict] = field(default_factory=list)


def _f(r: dict, k: str) -> float:
    return float(r[k])


def _pair(lo_row: dict, hi_row: dict, metric: str, direction: int) -> dict:
    """direction +1: metric must grow from lo_row to hi_row; -1: must shrink."""
    a, b = _f(lo_row, f"{metric}_mean"), _f(hi_row, f"{metric}_mean")
    strict = (b - a) * direction > 0
    overlap = not (_f(lo_row, f"{metric}_hi") < _f(hi_row, f"{metric}_lo")
                   or _f(hi_row, f"{metric}_hi") < _f(lo_row, f"{metric}_lo"))
    return {"from": lo_row["condition"], "to": hi_row["condition"], "metric": metric, "a": a, "b": b,
            "strict": strict, "ok": strict or overlap}


def trend_check(rows: list[dict], factor: str, metric: str, direction: int, name: str) -> CheckResult:
    """Monotone trend of `metric` along `factor` ("sigma" or "n_objects"), for every fixed (planner, belief, other)."""
    other = "n_objects" if factor == "sigma" else "sigma"
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["planner"], r["belief"], float(r[other])), []).append(r)
    pairs = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: float(r[factor]))
        pairs += [_pair(g[i], g[i + 1], metric, direction) for i in range(len(g) - 1)]
    passed = bool(pairs) and all(p["ok"] for p in pairs)
    ties = [f"{p['from']}->{p['to']}" for p in pairs if p["ok"] and not p["strict"]]
    fails = [f"{p['from']}->{p['to']} ({p['a']:.2f}->{p['b']:.2f})" for p in pairs if not p["ok"]]
    detail = f"{sum(p['strict'] for p in pairs)}/{len(pairs)} strict"
    if ties:
        detail += f"; within CI (not strict): {', '.join(ties)}"
    if fails:
        detail += f"; significant reversals: {', '.join(fails)}"
    return CheckResult(name, passed, detail, pairs)


def check_1(rows: list[dict], min_delivery: float) -> CheckResult:
    """N = 1, sigma = 0.02: delivery >= min_delivery (`metrics.accept_min_delivery`, spec 12.1)."""
    rs = [r for r in rows if int(r["n_objects"]) == 1 and abs(float(r["sigma"]) - 0.02) < 1e-9]
    if not rs:
        return CheckResult("1 delivery at N=1, sigma=0.02", False, "no such condition")
    det = "; ".join(f"{r['condition']}: delivery {_f(r, 'delivery_fraction_mean'):.3f}, senses "
                    f"{_f(r, 'n_senses_mean'):.2f}" for r in rs)
    return CheckResult("1 delivery at N=1, sigma=0.02", all(_f(r, "delivery_fraction_mean") >= min_delivery for r in rs), det)


def check_2a(rows: list[dict]) -> list[CheckResult]:
    return [trend_check(rows, "sigma", "n_senses", +1, "2a senses grow with sigma"),
            trend_check(rows, "sigma", "return", -1, "2a return falls with sigma")]


def check_2b(rows: list[dict]) -> list[CheckResult]:
    """N trend (spec 13d, D12): senses grow and return per object falls as N grows."""
    return [trend_check(rows, "n_objects", "n_senses", +1, "2b senses grow with N"),
            trend_check(rows, "n_objects", "return_per_object", -1, "2b return/N falls with N")]


def check_3(particle_rows: list[dict], factored_rows: list[dict],
            metrics=("delivery_fraction", "return", "n_senses", "belief_err", "belief_mass_true")) -> CheckResult:
    """ParticleBelief and FactoredMaskedBelief agree: each mean lies inside the other's CI, per sigma."""
    bad, n = [], 0
    for p in particle_rows:
        f = next((r for r in factored_rows if float(r["sigma"]) == float(p["sigma"])
                  and int(r["n_objects"]) == int(p["n_objects"])), None)
        if f is None:
            continue
        for m in metrics:
            n += 1
            pm, fm = _f(p, f"{m}_mean"), _f(f, f"{m}_mean")
            if not (_f(f, f"{m}_lo") <= pm <= _f(f, f"{m}_hi") and _f(p, f"{m}_lo") <= fm <= _f(p, f"{m}_hi")):
                bad.append(f"sigma {p['sigma']} {m}: {pm:.3f} vs {fm:.3f}")
    return CheckResult("3 particle vs factored agree", n > 0 and not bad,
                       f"{n - len(bad)}/{n} metrics agree" + (f"; disagree: {'; '.join(bad)}" if bad else ""))


def format_results(results: list[CheckResult]) -> str:
    return "\n".join(f"| {r.name} | {'PASS' if r.passed else 'FAIL'} | {r.detail} |" for r in results)

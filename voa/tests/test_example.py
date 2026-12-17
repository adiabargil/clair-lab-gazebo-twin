"""The example experiment: its grids build, a tiny run is deterministic, and the summary computes a paired VOA."""

import json
import sys
from pathlib import Path

from voa_core.config import CONFIG_DIR, load_experiment
from voa_core.experiments.batch import build_units, run_units

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CFG = CONFIG_DIR / "experiments" / "example_voa.yaml"


def test_grids_build():
    units = {u.name: u for u in build_units(load_experiment(CFG), None, None, config_path=str(CFG))}
    assert set(units) == {"quickstart_greedy", "quickstart_pomcp", "full_greedy_H10"}
    q = units["quickstart_greedy"]
    assert len(q.seeds) == 20 and q.seeds[0] == 20000
    assert len(q.cells) == 2 * (1 + 4 * 4)   # M in {1, 2}: none + 4 agents x 4 levels


def _tiny(lab, out):
    u = build_units(load_experiment(CFG), None, ["quickstart_greedy"], config_path=str(CFG))[0]
    u.cells = [c for c in u.cells if c.n_objects == 1 and c.agent in ("none", "aware") and c.level in (None, "St0.03y0")]
    u.seeds = u.seeds[:3]
    res = run_units(lab, [u], out, 1, allow_dirty=True, log=lambda *a: None)
    assert res.status == "done" and res.episodes_written == 6
    return {p.name: p.read_bytes() for p in sorted((out / u.name).glob("*.jsonl")) if "_timing" not in p.name}


def test_tiny_run_is_deterministic_and_summarises(lab, tmp_path):
    a, b = _tiny(lab, tmp_path / "a"), _tiny(lab, tmp_path / "b")
    assert a == b and len(a) == 2
    sys.path.insert(0, str(SCRIPTS))
    import summarize
    rows = summarize.summarize(tmp_path / "a")
    aware = [r for r in rows if r["agent"] == "aware"]
    none = [r for r in rows if r["agent"] == "none"]
    assert len(aware) == 1 and len(none) == 1 and aware[0]["voa"] != ""
    ep = [json.loads(line) for line in a[next(k for k in a if "aware" in k)].decode().splitlines()]
    assert [e["seed"] for e in ep] == [20000, 20001, 20002]

# VOA add-on: Value of Assistance under calibration uncertainty

Optional. Nothing in the ROS packages of this repository depends on it.

A pure-Python decision core (numpy, scipy, pomdp-py; it never imports ROS) for the tabletop task of the CLAIR lab
twin. The **Actor** must deliver M cubes to a goal; it knows each cube position only as a Gaussian prior and can
*probe* a point by touch or *pick and place*. The **Helper** can answer a *query* with a camera detection of the
cubes, but the transform between the two robots may be off by an unknown planar deviation D, so the Helper reports
`D · p` instead of `p`. The question is how much the Helper's help is worth (its Value of Assistance) to an Actor
that does or does not model D.

| Agent | What it does with the Helper's detection |
|---|---|
| `none` | no assistance: the Actor alone (baseline) |
| `trusting` | takes it at face value (ignores D) |
| `aware` | keeps a particle belief over D and discounts the detection by it |
| `check_info`, `check_info_n2` | aware agent that first measures one or two known reference points (AprilTags) to learn D |
| `oracle` | knows D exactly (upper bound) |

Planners: `greedy` (one-step lookahead over the belief) and `pomcp` (Monte Carlo tree search, pomdp-py). The empirical
VOA of an agent is the mean over seeds of its return minus the return of `none` on the same seed (common random
numbers), following Goshen and Keren (CoRL 2025).

Code comments cite the design notes the core was developed against (for example `spec 02 6.3`, decisions `D18`,
changes `E6`); those notes are not part of this repository, and every rule they set is implemented and tested here.

## Layout

| Path | What |
|---|---|
| `src/voa_core/world` | episode sampling (cube priors, true positions, deviation) |
| `src/voa_core/sensing` | probe and grasp models, Helper detection model, deviation and reference-point check |
| `src/voa_core/belief` | particle and factored beliefs over cube positions; joint belief over D |
| `src/voa_core/policies` | greedy and POMCP planners, the assisted plans of each agent |
| `src/voa_core/experiments` | geometric environment, episode runner, seeding, multi-process batch runner |
| `src/voa_core/analysis` | metrics and empirical VOA |
| `config/lab.yaml` | lab geometry (kept equal to the twin's `lab_params.yaml`, checked by `tests/test_twin_sync.py`) |
| `config/experiments/base.yaml` | world, task, reward, beliefs and planner settings |
| `config/experiments/example_voa.yaml` | the example experiment (three grids, no results shipped) |
| `scripts/run_experiment.py`, `scripts/summarize.py` | run grids; print mean return, success rate and paired VOA |
| `gazebo/` | backends that play the core's episodes in the Gazebo twin through the skills services |

## Install and run

```bash
./setup.sh --voa          # from the repository root: voa/.venv with the versions in requirements-lock.txt
# or, without ROS:  python3 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt && .venv/bin/pip install --no-deps -e .
cd voa
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_experiment.py --units quickstart_greedy --out runs/quickstart --workers 4
.venv/bin/python scripts/summarize.py runs/quickstart
```

`quickstart_greedy` plays 680 episodes (M = 1 and 2 cubes, 20 seeds, four deviation levels) in about a minute on
6 cores. `quickstart_pomcp` runs the POMCP planner, and `full_greedy_H10` the full grid of agents and levels
(`--dry-run` prints the size and a CPU-time estimate). Deviation levels are written `St<translation std, m>y<yaw std,
deg>`, e.g. `St0.03y0`. Every episode has an explicit seed; a run writes its resolved config, the git commit and the
seeds next to its results, and the same seed and config give byte-identical output with the pinned versions.

## In Gazebo

The geometric environment can be replaced by the twin: `gazebo/run_in_gazebo.py` builds the same episodes (same seeds,
priors and planners) and executes every probe, pick and place, detection and reference measurement through the skills
of the twin. Two backends:

- `calibrated` (default): the twin's detector bias and tag offsets, measured once with D = 0, are removed
  (`gazebo/config/gazebo_calibrated.yaml`), so a Gazebo episode differs from the geometric one only by physics and the
  residual sensing error.
- `physical`: every observation exactly as the twin reports it.

```bash
voa/gazebo/twin_ctl.sh start /tmp/twin_logs 0
voa/gazebo/run_in_gazebo.sh --units quickstart_greedy --n-seeds 2 --agents none aware --levels St0.03y0 \
    --out runs/gz_quickstart
voa/gazebo/twin_ctl.sh stop /tmp/twin_logs 0
```

A Gazebo episode takes one to a few minutes (motion planning, physics and rendering on the CPU).

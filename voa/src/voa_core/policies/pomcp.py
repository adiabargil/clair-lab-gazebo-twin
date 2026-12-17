"""The `pomcp` policy (spec 01, section 9, stage B): POMCP from pomdp_py on the same model as GeometricEnv.

Design
------
Domain classes. `PState` = (remaining object positions, robot_xy, steps_left, last_grasp_success). The last flag
exists only so that the grasp observation can be a function of the next state, as pomdp_py's ObservationModel
requires. A state is terminal when no object remains or steps_left == 0; terminal states are absorbing, give
reward 0 and emit `NO_OBS` under the dummy action `NOOP` (pomdp_py rollouts run to max_depth without a terminal test).
`PAction` wraps Sense / PickAndPlace; `PObs` wraps SenseObs / GraspObs. Transition, observation and reward use the
same sensing functions and reward rule as GeometricEnv (tested in tests/test_pomcp.py on random state/action pairs).

Beliefs. At every real decision the root particles are drawn from the Actor's ParticleBelief
(`pomcp.belief_particles` joint configurations, by weight), so POMCP is re-seeded at every step from the
reinvigorated filter; the search tree is not reused across steps. Inside the tree, the belief at a history h is the
root particle set filtered by replaying h with `replay_step` (the same Bayes update as the filter, so it honours
probe noise). Node beliefs are cached per history. If a history has zero weight under the root particles, the
belief of its longest supported prefix is used (documented approximation).

Candidate actions (spec 13a.5, old PolicyModel). At a node: the `n_objects_for_actions` alive slots with the largest
positional variance; for each, `points_per_object` samples of its marginal; the ML point is the sample with the most
mass in the greedy box. Sense candidates: the ML point plus `sense_actions_per_object - 1` random samples, kept only if
at least `min_dist_from_previous` from every earlier action point (real and tree history). One PickAndPlace at each
ML point (picks are not distance-filtered, see DECISIONS_PENDING D9). With `pick_candidates: all` (D15) every other
alive slot also gets one PickAndPlace at its ML point: the focused slots are the *most uncertain* ones, so without it a
slot just localized by a hit gets no grasp candidate at N > n_objects_for_actions. The list is never empty: if every
sense was filtered out, the picks remain.

Rollout policy: `greedy` (spec 9) evaluated on the node belief of the rollout history (the same filtered particles).

Randomness: one numpy Generator (from the episode's "policy" stream) feeds candidate sampling and rollouts, and
Python's `random` (used inside pomdp_py) is re-seeded from it before every search, so episodes are reproducible.
"""

from __future__ import annotations

import random

import numpy as np
import pomdp_py

from voa_core.belief import ParticleBelief
from voa_core.belief.model import belief_model, replay_step
from voa_core.config import ExperimentConfig, LabConfig, actor_start_xy, object_geometry, resolve_exploration_const
from voa_core.experiments.env import GraspObs, PickAndPlace, Sense, SenseObs
from voa_core.policies.greedy import GreedyPolicy, best_grasp_point, box_scores
from voa_core.sensing import grasp_outcome, probe_outcome

# ---------------------------------------------------------------- domain classes


class PState(pomdp_py.State):
    def __init__(self, positions, robot_xy, steps_left, last_grasp_success=False):
        # positions taken from another PState are already a tuple of float tuples: reuse them (speed only)
        self.positions = positions if type(positions) is tuple else tuple(tuple(float(v) for v in p) for p in positions)
        self.robot_xy = (float(robot_xy[0]), float(robot_xy[1]))
        self.steps_left = int(steps_left)
        self.last_grasp_success = bool(last_grasp_success)
        self._key = (self.positions, self.robot_xy, self.steps_left, self.last_grasp_success)

    @property
    def terminal(self) -> bool:
        return len(self.positions) == 0 or self.steps_left <= 0

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, PState) and self._key == other._key

    def __repr__(self):
        return f"PState({self._key})"


class PAction(pomdp_py.Action):
    def __init__(self, kind: str, x: float = 0.0, y: float = 0.0):
        self.kind, self.x, self.y = kind, float(x), float(y)
        self._key = (kind, self.x, self.y)

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, PAction) and self._key == other._key

    def __repr__(self):
        return f"PAction{self._key}"

    def to_env(self):
        if self.kind == "Sense":
            return Sense(self.x, self.y)
        if self.kind == "PickAndPlace":
            return PickAndPlace(self.x, self.y)
        raise ValueError("NOOP has no environment action")

    @staticmethod
    def from_env(a) -> "PAction":
        return PAction(type(a).__name__, a.x, a.y)


NOOP = PAction("Noop")


class PObs(pomdp_py.Observation):
    def __init__(self, kind: str, value: bool):
        self.kind, self.value = kind, bool(value)
        self._key = (kind, self.value)

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, PObs) and self._key == other._key

    def __repr__(self):
        return f"PObs{self._key}"

    def to_env(self):
        if self.kind == "Sense":
            return SenseObs(self.value)
        if self.kind == "PickAndPlace":
            return GraspObs(self.value)
        raise ValueError("NO_OBS has no environment observation")

    @staticmethod
    def from_env(o) -> "PObs":
        return PObs("Sense", o.occupied) if isinstance(o, SenseObs) else PObs("PickAndPlace", o.success)


NO_OBS = PObs("None", False)

# ---------------------------------------------------------------- models (must match GeometricEnv)


class TransitionModel(pomdp_py.TransitionModel):
    def __init__(self, lab: LabConfig, exp: ExperimentConfig):
        self.goal = (float(lab.goal_xy[0]), float(lab.goal_xy[1]))
        self.tol = object_geometry(lab, exp).grasp_tol_half

    def sample(self, state: PState, action: PAction) -> PState:
        if state.terminal or action.kind == "Noop":
            return state
        if action.kind == "Sense":
            return PState(state.positions, (action.x, action.y), state.steps_left - 1, False)
        ok, j = grasp_outcome(np.array(state.positions), action.x, action.y, self.tol)
        if ok:
            rest = state.positions[:j] + state.positions[j + 1:]
            return PState(rest, self.goal, state.steps_left - 1, True)
        return PState(state.positions, (action.x, action.y), state.steps_left - 1, False)


class ObservationModel(pomdp_py.ObservationModel):
    def __init__(self, lab: LabConfig, exp: ExperimentConfig, rng: np.random.Generator):
        o = exp.observation
        self.footprint = object_geometry(lab, exp).footprint_half_extents
        self.noise = (o.p_false_pos, o.p_false_neg, o.probe_pos_std)
        self.rng = rng

    def sample(self, next_state: PState, action: PAction) -> PObs:
        if action.kind == "Noop":
            return NO_OBS
        if action.kind == "Sense":
            p = np.array(next_state.positions).reshape(-1, 2)
            return PObs("Sense", probe_outcome(p, action.x, action.y, self.footprint, *self.noise, self.rng))
        return PObs("PickAndPlace", next_state.last_grasp_success)


class RewardModel(pomdp_py.RewardModel):
    def __init__(self, exp: ExperimentConfig):
        self.r = exp.reward

    def breakdown(self, state: PState, action: PAction, next_state: PState) -> dict:
        r = self.r
        br = {"deliver": 0.0, "fail_grasp": 0.0, "timeout": 0.0, "probe": 0.0, "manip": 0.0}
        if state.terminal or action.kind == "Noop":
            return br
        if action.kind == "Sense":
            br["probe"] = -r.c_probe
        else:
            br["manip"] = -r.c_manip
            if next_state.last_grasp_success:
                br["deliver"] = r.r_deliver
            else:
                br["fail_grasp"] = -r.c_fail_grasp
        if next_state.terminal and len(next_state.positions) > 0:
            br["timeout"] = -r.c_timeout * len(next_state.positions)
        return br

    def sample(self, state, action, next_state) -> float:
        return float(sum(self.breakdown(state, action, next_state).values()))


# ---------------------------------------------------------------- node beliefs, candidates, rollout

_MAX_NODE_CACHE = 20000  # entries; a memory bound, not a model parameter (entries are recomputed on demand)


class _NodeBeliefs:
    """Root particles filtered by tree histories. Values: (alive (K, N), w (K,) unnormalized) or None if empty."""

    def __init__(self, model, pos, alive):
        self.model = model
        self.pos = pos
        self.root = (alive, np.ones(len(pos)))
        self.cache: dict = {(): self.root}
        self.views: dict = {}  # history -> ParticleBelief view (normalized weights), dropped with the cache
        self.empty: set = set()  # histories with zero weight under the root particles (diagnostics only)

    def get(self, history: tuple):
        """Belief at `history` (tuple of (PAction, PObs)); falls back to the longest supported prefix."""
        h = tuple(history)
        if h in self.cache:
            v = self.cache[h]
            return v if v is not None else self.get(h[:-1])
        parent = self.get(h[:-1])
        a, o = h[-1]
        if a.kind == "Noop":
            v = parent
        else:
            alive, lik = replay_step(self.model, self.pos, parent[0], a.to_env(), o.to_env())
            w = parent[1] * lik
            v = (alive, w) if w.sum() > 0 else None
            if v is None:
                self.empty.add(h)
        if len(self.cache) >= _MAX_NODE_CACHE:  # bound memory: rollout histories are many and short-lived
            self.cache = {(): self.root}
            self.views = {}
        self.cache[h] = v
        return v if v is not None else parent

    def support(self, history) -> tuple[int, bool]:
        """(number of root particles with weight > 0 at `history` or its fallback prefix, whether it fell back)."""
        h = tuple(history)
        alive_w = self.get(h)
        fell_back = any(h[:k] in self.empty for k in range(1, len(h) + 1))
        return int(np.count_nonzero(alive_w[1])), fell_back

    def view(self, history) -> ParticleBelief:
        """A ParticleBelief view (no copy of positions) of the node belief, for the greedy scoring code."""
        h = tuple(history)
        b = self.views.get(h)
        if b is not None and h in self.cache:
            return b
        alive, w = self.get(h)
        b = object.__new__(ParticleBelief)
        b.pos, b.alive, b.w = self.pos, alive, w / w.sum()
        b.n_objects, b.n_particles = self.pos.shape[1], len(self.pos)
        self.views[h] = b
        return b


class PolicyModel(pomdp_py.RolloutPolicy):
    """Belief-driven candidate actions (13a.5) and the greedy rollout. Bound to one decision via `bind`."""

    def __init__(self, lab: LabConfig, exp: ExperimentConfig):
        self.cfg = exp.pomcp.action_sampling
        self.greedy_cfg = exp.greedy
        self.ws = lab.workspace
        self.greedy = GreedyPolicy(exp.greedy, lab.workspace)
        self.nodes: _NodeBeliefs | None = None
        self.prev_points: list = []
        self.prev_senses: list = []
        self.rng: np.random.Generator | None = None
        self._cand_cache: dict = {}
        self.diag: dict | None = None  # set by PomcpPolicy when diagnostics are on (never changes decisions)
        self._last_rollout = None

    def bind(self, nodes: _NodeBeliefs, prev_points, prev_senses, rng):
        self.nodes, self.prev_points, self.prev_senses, self.rng = nodes, list(prev_points), list(prev_senses), rng
        self._cand_cache = {}
        self._last_rollout = None

    def _points_in(self, history, kinds=("Sense", "PickAndPlace")):
        return [(a.x, a.y) for a, _ in history if a.kind in kinds]

    def candidates(self, history) -> list[PAction]:
        h = tuple(history)
        if h in self._cand_cache:
            return self._cand_cache[h]
        b = self.nodes.view(h)
        c = self.cfg
        slots = b.alive_slots()
        var = []
        for j in slots:
            wa = b.w * b.alive[:, j]
            wa = wa / wa.sum()
            m = wa @ b.pos[:, j]
            var.append(float(wa @ np.sum((b.pos[:, j] - m) ** 2, axis=1)))
        order = [slots[i] for i in np.argsort(-np.array(var), kind="stable")][: c.n_objects_for_actions]
        prev = np.array(self.prev_points + self._points_in(h)).reshape(-1, 2)
        senses, picks = [], []
        for j in order:
            pts = b.marginal_samples(j, c.points_per_object, self.rng)
            sc = box_scores(b, j, pts, self.greedy_cfg.box_half_width)
            ml = pts[int(np.argmax(sc))]
            picks.append(PAction("PickAndPlace", *ml))
            extra = pts[self.rng.choice(len(pts), size=c.sense_actions_per_object - 1, replace=False)] \
                if c.sense_actions_per_object > 1 else np.zeros((0, 2))
            for p in [ml, *extra]:
                if len(prev) == 0 or np.min(np.linalg.norm(prev - p, axis=1)) >= c.min_dist_from_previous:
                    senses.append(PAction("Sense", *p))
        if c.pick_candidates == "all":  # spec 13d/D15: also a pick at the ML point of every other alive slot
            for j in slots:
                if j in order:
                    continue
                pts = b.marginal_samples(j, c.points_per_object, self.rng)
                sc = box_scores(b, j, pts, self.greedy_cfg.box_half_width)
                picks.append(PAction("PickAndPlace", *pts[int(np.argmax(sc))]))
        acts = list(dict.fromkeys(senses + picks))  # de-duplicate, keep order
        self._cand_cache[h] = acts
        return acts

    # pomdp_py interface
    def get_all_actions(self, state=None, history=None):
        if state is not None and state.terminal:
            return [NOOP]
        return self.candidates(history or ())

    def rollout(self, state, history=None):
        h = tuple(history or ())
        if self.diag is not None:  # a rollout start is a call whose history does not extend the previous call's
            last = self._last_rollout
            if not (last is not None and len(h) == len(last) + 1 and h[:-1] == last):
                n, fb = self.nodes.support(h)
                self.diag["rollout_starts"].append((len(h), n, fb))
            self._last_rollout = h
        if state.terminal:
            return NOOP
        b = self.nodes.view(h)
        (score, _, p), cands = best_grasp_point(b, self.greedy_cfg, self.rng)
        if score > self.greedy_cfg.threshold or (state.steps_left == 1 and self.greedy_cfg.grasp_on_last_step):
            return PAction("PickAndPlace", *p)
        self.greedy.rng = self.rng
        self.greedy.sensed = [np.array(q) for q in self.prev_senses + self._points_in(h, ("Sense",))]
        q = self.greedy._nudge(p)
        if q is None:
            q = next((c[2] for c in cands if self.greedy._too_close(c[2]) is None), p)
        return PAction("Sense", *q)

    def sample(self, state, history=None):
        acts = self.get_all_actions(state, history)
        return acts[int(self.rng.integers(len(acts)))]


# ---------------------------------------------------------------- the policy


class PomcpPolicy:
    name = "pomcp"

    def __init__(self, lab: LabConfig, exp: ExperimentConfig, diagnostics: bool = False):
        self.lab, self.exp = lab, exp
        self.diagnostics = diagnostics  # per-decision search statistics in self.last_diag (read-only, no RNG use)
        self.last_diag: dict | None = None
        self.model = belief_model(lab, exp)
        self.transition = TransitionModel(lab, exp)
        self.reward = RewardModel(exp)
        self.policy_model = PolicyModel(lab, exp)
        self.last_info: dict = {}

    def reset(self, obs0, rng: np.random.Generator) -> None:
        self.rng = rng
        self.start_xy = tuple(obs0.robot_xy) if obs0 is not None else actor_start_xy(self.lab, self.exp)

    def _robot_xy(self, history):
        xy = self.start_xy
        for a, o in history:
            xy = tuple(self.lab.goal_xy) if isinstance(o, GraspObs) and o.success else (a.x, a.y)
        return xy

    def act(self, belief, steps_left: int):
        p = self.exp.pomcp
        k = p.belief_particles
        if isinstance(belief, ParticleBelief):
            pos, alive = belief.sample_weighted_particles(k, self.rng)
        else:  # a belief without joint particles: independent joint samples of the remaining objects
            pos = belief.sample(k, self.rng)
            alive = np.ones(pos.shape[:2], dtype=bool)
        history = list(getattr(belief, "history", []))
        robot_xy = self._robot_xy(history)
        states = [PState(pos[i][alive[i]], robot_xy, steps_left) for i in range(k)]
        nodes = _NodeBeliefs(self.model, pos, alive)
        prev_points = [(a.x, a.y) for a, _ in history]
        prev_senses = [(a.x, a.y) for a, _ in history if isinstance(a, Sense)]
        self.policy_model.bind(nodes, prev_points, prev_senses, self.rng)
        self.policy_model.diag = {"rollout_starts": []} if self.diagnostics else None
        obs_model = ObservationModel(self.lab, self.exp, self.rng)
        agent = pomdp_py.Agent(pomdp_py.Particles(states), self.policy_model, self.transition, obs_model, self.reward)
        kwargs = dict(max_depth=p.max_depth, planning_time=-1.0, num_sims=p.num_sims,
                      discount_factor=self.exp.reward.gamma, rollout_policy=self.policy_model, show_progress=False)
        c = resolve_exploration_const(self.exp)
        if c is not None:
            kwargs["exploration_const"] = c
        planner = pomdp_py.POMCP(**kwargs)
        random.seed(int(self.rng.integers(2**31)))
        action = planner.plan(agent)
        root = agent.tree
        children = {repr(a): (root[a].num_visits, float(root[a].value)) for a in root.children} if root is not None else {}
        self.last_info = {"n_candidates": len(children), "root_value": float(root.value) if root is not None else None,
                          "chosen_visits": children.get(repr(action), (0, 0.0))[0],
                          "node_beliefs": len(nodes.cache)}
        if self.diagnostics:
            self.last_diag = self._diagnose(root, nodes, history, action, steps_left)
        return action.to_env()

    def _diagnose(self, root, nodes: _NodeBeliefs, real_history, action, steps_left) -> dict:
        """Search statistics for one decision (Phase 3 of prompt 06): root visits, candidates, node support by depth."""
        kids = [(a, root[a].num_visits, float(root[a].value)) for a in root.children] if root is not None else []
        senses = [(a.x, a.y) for a, _, _ in kids if a.kind == "Sense"]
        sense_d = (float(np.min(np.linalg.norm(np.array(senses)[:, None] - np.array(senses)[None], axis=-1)
                                + np.eye(len(senses)) * 1e9)) if len(senses) > 1 else None)
        total = sum(v for _, v, _ in kids) or 1
        by_depth: dict = {}
        stack = [(root, ())] if root is not None else []
        while stack:  # walk every VNode of the tree; depth = number of tree steps below the root
            vnode, h = stack.pop()
            n, fb = nodes.support(h)
            by_depth.setdefault(len(h), []).append((n, fb, vnode.num_visits))
            for a, q in vnode.children.items():
                for o, child in q.children.items():
                    if child is not None:
                        stack.append((child, h + ((a, o),)))
        depth_stats = {d: {"nodes": len(v), "support_mean": float(np.mean([x[0] for x in v])),
                           "support_min": int(min(x[0] for x in v)),
                           "frac_fallback": float(np.mean([x[1] for x in v])),
                           "visits": int(sum(x[2] for x in v))} for d, v in sorted(by_depth.items())}
        rs = self.policy_model.diag["rollout_starts"]
        k = len(nodes.pos)
        return {
            "steps_left": steps_left, "chosen": [action.kind, action.x, action.y],
            "root_children": [[a.kind, a.x, a.y, n, v] for a, n, v in kids],
            "n_candidates": len(kids), "min_sense_candidate_dist": sense_d,
            "share_visits_sense": sum(v for a, v, _ in kids if a.kind == "Sense") / total,
            "share_visits_pick": sum(v for a, v, _ in kids if a.kind == "PickAndPlace") / total,
            "depth": depth_stats,
            "n_rollouts": len(rs),
            "frac_rollout_fallback": float(np.mean([r[2] for r in rs])) if rs else None,
            "frac_rollout_support_lt_1pct": float(np.mean([r[1] < 0.01 * k for r in rs])) if rs else None,
            "frac_rollout_support_lt_10": float(np.mean([r[1] < 10 for r in rs])) if rs else None,
            "rollout_support_mean": float(np.mean([r[1] for r in rs])) if rs else None,
        }

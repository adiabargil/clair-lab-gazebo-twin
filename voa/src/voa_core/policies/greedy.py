"""The `greedy` policy (spec 01, section 9 and 13a.5): Stage A validation planner.

For every alive slot j: draw `n_samples_per_object` points from its marginal and score each point by the
belief mass of slot j inside the (2 * box_half_width)^2 box around it. Take the best (slot, point) overall.
- If the best mass is above `threshold`, or this is the last step and `grasp_on_last_step` is set:
  PickAndPlace at that point.
- Otherwise Sense at that point, nudged to be at least `min_sense_separation` from every previously sensed point.

The policy reads only the belief and the step count (never ground truth). Its random draws come from the
rng given at reset (the episode's "policy" stream).
"""

from __future__ import annotations

import numpy as np

from voa_core.belief import Belief, ParticleBelief
from voa_core.config import GreedyConfig, Workspace
from voa_core.experiments.env import Action, PickAndPlace, Sense

_NUDGE_ITERS = 20  # bound on the nudge loop (an iteration count, not a physical constant)


def box_scores(belief: Belief, j: int, pts: np.ndarray, half: float) -> np.ndarray:
    """Mass of slot j in the square box of half width `half` around each point."""
    if isinstance(belief, ParticleBelief):
        return belief.mass_in_boxes(j, pts, half)
    return np.array([belief.mass_in_box(j, x - half, x + half, y - half, y + half) for x, y in pts])


class _Candidates:
    """(score, slot, point) candidates in descending score order, built lazily from arrays (iterable, indexable)."""

    def __init__(self, scores, slots, pts):
        self.order = np.argsort(-scores, kind="stable")  # stable: ties keep sampling order
        self.scores, self.slots, self.pts = scores, slots, pts

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        k = self.order[i]
        return float(self.scores[k]), int(self.slots[k]), self.pts[k]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def best_grasp_point(belief: Belief, cfg: GreedyConfig, rng: np.random.Generator):
    """(score, slot, point) of the best sampled point over all alive slots, and all candidates sorted by score."""
    scores, slots, pts = [], [], []
    for j in belief.alive_slots():
        p = belief.marginal_samples(j, cfg.n_samples_per_object, rng)
        scores.append(np.asarray(box_scores(belief, j, p, cfg.box_half_width), dtype=float))
        slots.append(np.full(len(p), j))
        pts.append(p)
    if not scores:
        raise ValueError("greedy: no alive object in the belief")
    cands = _Candidates(np.concatenate(scores), np.concatenate(slots), np.concatenate(pts))
    return cands[0], cands


class GreedyPolicy:
    name = "greedy"

    def __init__(self, cfg: GreedyConfig, workspace: Workspace):
        self.cfg = cfg
        self.ws = workspace
        self.sensed: list[np.ndarray] = []
        self.rng: np.random.Generator | None = None
        self.last_info: dict = {}

    def reset(self, obs0, rng: np.random.Generator) -> None:
        self.sensed = []
        self.rng = rng

    def _too_close(self, p: np.ndarray) -> np.ndarray | None:
        """The nearest previously sensed point closer than min_sense_separation, or None."""
        if not self.sensed:
            return None
        s = np.array(self.sensed)
        d = np.linalg.norm(s - p, axis=1)
        k = int(np.argmin(d))
        return s[k] if d[k] < self.cfg.min_sense_separation else None

    def _nudge(self, p: np.ndarray) -> np.ndarray | None:
        sep = self.cfg.min_sense_separation
        p = p.copy()
        for _ in range(_NUDGE_ITERS):
            q = self._too_close(p)
            if q is None:
                return p
            v = p - q
            n = np.linalg.norm(v)
            if n == 0:
                ang = self.rng.uniform(0, 2 * np.pi)
                v, n = np.array([np.cos(ang), np.sin(ang)]), 1.0
            p = q + v / n * sep * (1 + 1e-6)
            p = np.array([np.clip(p[0], *self.ws.x), np.clip(p[1], *self.ws.y)])
        return p if self._too_close(p) is None else None

    def act(self, belief: Belief, steps_left: int) -> Action:
        (score, j, p), cands = best_grasp_point(belief, self.cfg, self.rng)
        last = steps_left == 1
        self.last_info = {"best_mass": score, "slot": j}
        if score > self.cfg.threshold or (last and self.cfg.grasp_on_last_step):
            return PickAndPlace(float(p[0]), float(p[1]))
        q = self._nudge(p)
        if q is None:  # nudging got stuck (e.g. in a corner): take the best candidate that is far enough
            q = next((c[2] for c in cands if self._too_close(c[2]) is None), None)
            if q is None:
                # Every candidate is within min_sense_separation of a sensed point (all the mass sits in a patch that
                # is already densely probed, e.g. after a trusted query, D23). Last resort: the candidate farthest
                # from the sensed points. Only reached where the policy used to raise, so other runs are unchanged.
                s = np.array(self.sensed)
                pts = np.array([c[2] for c in cands])
                gap = np.min(np.linalg.norm(pts[:, None, :] - s[None, :, :], axis=2), axis=1)
                q = pts[int(np.argmax(gap))]
                self.last_info["separation_relaxed"] = float(gap.max())
        self.sensed.append(np.array(q, dtype=float))
        return Sense(float(q[0]), float(q[1]))

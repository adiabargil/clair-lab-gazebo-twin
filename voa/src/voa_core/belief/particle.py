"""ParticleBelief: a particle filter over the joint configuration of all objects (spec 01, section 8.1).

Data:
- `pos`   (N_p, N, 2): one joint configuration per particle. Positions never move; the objects are static.
- `alive` (N_p, N) bool: which slots are still on the table in that particle. Every particle has exactly
  `n_remaining` alive slots, because every grasp success removes one slot in every particle.
- `w`     (N_p,): normalized weights.
- `history`: every (action, obs) so far. Reinvigoration replays it on fresh prior draws.

Update: `replay_step` (belief/model.py) gives each particle's likelihood; weights are multiplied by it.
Deterministic sensing gives 0/1 likelihoods, so weights only ever get zeroed and the ESS falls quickly.

Reinvigoration (when ESS < ess_threshold_frac * N_p, or when all weight is gone):
1. systematic resampling to equal weights;
2. fresh joint draws: duplicate copies are replaced by fresh draws from the prior (drop points, sigma,
   truncation and spacing), accepted by exact rejection against the full history (accept with probability
   L(history) / L_max, which is "consistent with every observation" in the deterministic case).
   Draws come in batches of `reinvig_batch`, up to `reinvig_max_draws` per reinvigoration. When the cap is
   hit, the remaining duplicates are kept and `stats["cap_hits"]` is increased.
3. Gibbs rejuvenation (`rejuv_sweeps` sweeps over the slots, `rejuv_tries` tries per slot): slot j of every
   particle is re-drawn from its own prior and accepted if the whole configuration stays consistent with the
   history (same exact rejection test). The first accepted try is an exact draw from p(x_j | x_-j, history);
   if all tries fail the slot is kept. Both cases leave the posterior invariant, so this is a valid MCMC move.
   Why: the joint acceptance rate in step 2 is a product over objects and collapses for N > 1 after a few
   hits (measured 0.2% at N = 2 after two hits and a grasp), while the per-slot rate stays at the
   single-object level.
   Noisy likelihoods (p_fp, p_fn or probe_pos_std > 0; spec 13d, D3): the move is Metropolis-Hastings with the
   slot prior as the proposal, so the prior terms cancel and a proposal x' is accepted with probability
   min(1, 1[spacing(x')] L(history | x') / L(history | x)). Exactly `rejuv_tries` MH steps are run per slot (no
   early stop: stopping at the first acceptance biases MH, because the rejection probability depends on the
   current x_j). The 0/1 path above stays as is: there every current particle has L = 1, so the MH rule reduces
   to "accept iff consistent" and the rejection probability does not depend on x_j, which makes the early stop valid.
   The pairwise spacing constraint (>= min_spacing) is part of the target in every move: prior joint draws
   (`sample_prior`), Gibbs/MH moves and the depletion repair all reject configurations that violate it.
"""

from __future__ import annotations

import copy as _copy
import logging

import numpy as np

from voa_core.belief.base import Belief, BeliefDepletedError
from voa_core.belief.model import (
    BeliefModel, max_step_likelihood, pairwise_min_distance, replay_history, replay_step, sample_prior,
)
from voa_core.world.episode import _truncated_normal
from voa_core.experiments.env import Action, GraspObs, Obs, Sense

log = logging.getLogger(__name__)


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(w)
    u = (rng.uniform() + np.arange(n)) / n
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, u, side="right").clip(0, n - 1)


def _choice_p(p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Same draws and result as rng.choice(len(p), size=n, p=p) (numpy's own algorithm for replace=True: one
    rng.random(n) call against the normalized cumulative sum), without its per-call validation overhead."""
    cdf = p.cumsum()
    cdf /= cdf[-1]
    return cdf.searchsorted(rng.random(n), side="right")


class ParticleBelief(Belief):
    def __init__(
        self, model: BeliefModel, drop_points: np.ndarray, sigma: float, n_particles: int,
        ess_threshold_frac: float, reinvig_batch: int, reinvig_max_draws: int, rejuv_sweeps: int,
        rejuv_tries: int, rng: np.random.Generator,
    ):
        self.model = model
        self.drop_points = np.array(drop_points, dtype=float)
        self.sigma = float(sigma)
        self.n_objects = len(self.drop_points)
        self.n_particles = int(n_particles)
        self.ess_threshold_frac = float(ess_threshold_frac)
        self.reinvig_batch = int(reinvig_batch)
        self.reinvig_max_draws = int(reinvig_max_draws)
        self.rejuv_sweeps = int(rejuv_sweeps)
        self.rejuv_tries = int(rejuv_tries)
        self.rng = rng
        self.history: list[tuple[Action, Obs]] = []
        self._n_delivered = 0
        self.stats = {"reinvigorations": 0, "cap_hits": 0, "prior_draws": 0, "fresh_accepted": 0, "gibbs_moves": 0}
        # prompt 21: event counters for the reporting script. Kept apart from `stats` so the default logs stay byte-identical;
        # the runner writes them to the episode log only when VOA_LOG_COUNTERS=1.
        self.event_counts: dict[str, int] = {}
        # Spec 02: observations absorbed into the "prior" (the Helper image taken at t = 0, before any probe).
        # base_sampler(m, rng) -> exact draws of prior x base_lik; base_lik(pos) -> their likelihood factor.
        self.base_sampler = None
        self.base_lik = None
        self.fallback_events: list[dict] = []  # spec 02 T4: camera evidence dropped on depletion
        pos, _ = self._draw_consistent(self.n_particles)
        if len(pos) < self.n_particles:
            raise BeliefDepletedError(
                f"prior sampling found {len(pos)} of {self.n_particles} spaced configurations within the cap")
        self.pos = pos
        self.alive = np.ones((self.n_particles, self.n_objects), dtype=bool)
        self.w = np.full(self.n_particles, 1.0 / self.n_particles)

    # ------------------------------------------------------------ queries

    @property
    def n_remaining(self) -> int:
        return self.n_objects - self._n_delivered

    def ess(self) -> float:
        return float(1.0 / np.sum(self.w ** 2))

    def alive_prob(self, j: int) -> float:
        return float(np.sum(self.w * self.alive[:, j]))

    def alive_slots(self, min_prob: float = 0.0) -> list[int]:
        if min_prob == 0.0:  # vectorized: a sum of non-negative terms is > 0 iff some term is > 0
            return [int(j) for j in np.nonzero(np.any(self.alive & (self.w > 0)[:, None], axis=0))[0]]
        return super().alive_slots(min_prob)

    def mass_in_box(self, j: int, xmin: float, xmax: float, ymin: float, ymax: float) -> float:
        p = self.pos[:, j]
        inside = (p[:, 0] >= xmin) & (p[:, 0] <= xmax) & (p[:, 1] >= ymin) & (p[:, 1] <= ymax)
        return float(np.sum(self.w * (inside & self.alive[:, j])))

    def mass_in_boxes(self, j: int, centers: np.ndarray, half: float) -> np.ndarray:
        """Vectorized mass_in_box for square boxes of half width `half` around each of centers (K, 2)."""
        p = self.pos[:, j]
        wa = self.w * self.alive[:, j]
        keep = wa > 0
        p, wa = p[keep], wa[keep]
        inside = (np.abs(p[None, :, 0] - centers[:, None, 0]) <= half) & (np.abs(p[None, :, 1] - centers[:, None, 1]) <= half)
        return inside.astype(float) @ wa

    def mean(self, j: int) -> np.ndarray:
        wa = self.w * self.alive[:, j]
        s = wa.sum()
        if s <= 0:
            return np.full(2, np.nan)
        return (wa[:, None] * self.pos[:, j]).sum(axis=0) / s

    def marginal_samples(self, j: int, n: int, rng: np.random.Generator) -> np.ndarray:
        wa = self.w * self.alive[:, j]
        s = wa.sum()
        if s <= 0:
            raise ValueError(f"slot {j} is delivered in every particle")
        return self.pos[_choice_p(wa / s, n, rng), j].copy()

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(self.n_particles, size=n, p=self.w)
        return self.pos[idx][self.alive[idx]].reshape(n, self.n_remaining, 2)

    def sample_weighted_particles(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """n particles drawn by weight, as (pos (n, N, 2), alive (n, N)), for planners that replay histories."""
        idx = rng.choice(self.n_particles, size=n, p=self.w)
        return self.pos[idx].copy(), self.alive[idx].copy()

    def copy(self) -> "ParticleBelief":
        new = _copy.copy(self)
        new.pos, new.alive, new.w = self.pos.copy(), self.alive.copy(), self.w.copy()
        new.history = list(self.history)
        new.stats = dict(self.stats)
        new.event_counts = dict(self.event_counts)
        new.fallback_events = list(self.fallback_events)
        new.rng = _copy.deepcopy(self.rng)
        return new

    # ------------------------------------------------------------ update

    def update(self, action: Action, obs: Obs) -> None:
        self.alive, lik = replay_step(self.model, self.pos, self.alive, action, obs)
        self.history.append((action, obs))
        if isinstance(obs, GraspObs) and obs.success:
            self._n_delivered += 1
        w = self.w * lik
        total = w.sum()
        if total <= 0:
            log.info("all particle weight lost after %r -> %r; reinvigorating from the prior", action, obs)
            self._reinvigorate(depleted=True)
            return
        self.w = w / total
        if self.ess() < self.ess_threshold_frac * self.n_particles:
            self._reinvigorate(depleted=False)

    def _lmax(self) -> float:
        return float(np.prod([max_step_likelihood(self.model, o) for _, o in self.history])) if self.history else 1.0

    def _consistent(self, cand: np.ndarray, lmax: float) -> tuple[np.ndarray, np.ndarray]:
        """Replay the history on cand (M, N, 2). Returns (alive, accepted) for exact rejection sampling."""
        alive, lik = replay_history(self.model, cand, self.history)
        if self.model.deterministic:
            return alive, lik > 0
        return alive, self.rng.uniform(size=len(cand)) * lmax < lik

    def _redraw_slot(self, pos: np.ndarray, j: int) -> np.ndarray:
        """A copy of pos (M, N, 2) with slot j re-drawn from its own prior (truncated Gaussian around mu_j)."""
        ws = self.model.workspace
        cand = pos.copy()
        mu = np.broadcast_to(self.drop_points[j], (len(pos), 2))
        cand[:, j, 0] = _truncated_normal(np.ascontiguousarray(mu[:, 0]), self.sigma, ws.x[0], ws.x[1], self.rng)
        cand[:, j, 1] = _truncated_normal(np.ascontiguousarray(mu[:, 1]), self.sigma, ws.y[0], ws.y[1], self.rng)
        return cand

    def _full_lik(self, pos):
        alive, lik = replay_history(self.model, pos, self.history)
        if self.base_lik is not None:
            lik = lik * self.base_lik(pos)
        return alive, lik

    def _mh_sweeps(self) -> None:
        """Noisy-likelihood rejuvenation: per-slot MH with the slot prior as proposal (module docstring, step 3)."""
        _, cur = self._full_lik(self.pos)
        for _ in range(self.rejuv_sweeps):
            for j in range(self.n_objects):
                for _t in range(self.rejuv_tries):
                    cand = self._redraw_slot(self.pos, j)
                    ok = pairwise_min_distance(cand) >= self.model.min_spacing
                    alive, lik = self._full_lik(cand)
                    # accept with probability min(1, lik / cur); cur == 0 accepts any lik > 0
                    acc = ok & (self.rng.uniform(size=len(cand)) * cur < lik)
                    self.pos[acc], self.alive[acc], cur[acc] = cand[acc], alive[acc], lik[acc]
                    self.stats["gibbs_moves"] += int(acc.sum())

    def _gibbs_sweeps(self) -> None:
        """Per-slot prior-proposal rejuvenation (see module docstring, step 3)."""
        if not self.history:
            return
        if not self.model.deterministic or self.base_lik is not None:
            self._mh_sweeps()
            return
        lmax = self._lmax()
        ws = self.model.workspace
        for _ in range(self.rejuv_sweeps):
            for j in range(self.n_objects):
                todo = np.arange(self.n_particles)
                for _t in range(self.rejuv_tries):
                    cand = self.pos[todo].copy()
                    mu = np.broadcast_to(self.drop_points[j], (len(todo), 2))
                    cand[:, j, 0] = _truncated_normal(np.ascontiguousarray(mu[:, 0]), self.sigma, ws.x[0], ws.x[1], self.rng)
                    cand[:, j, 1] = _truncated_normal(np.ascontiguousarray(mu[:, 1]), self.sigma, ws.y[0], ws.y[1], self.rng)
                    ok = pairwise_min_distance(cand) >= self.model.min_spacing
                    alive, acc = self._consistent(cand, lmax)
                    acc &= ok
                    hit = todo[acc]
                    self.pos[hit], self.alive[hit] = cand[acc], alive[acc]
                    self.stats["gibbs_moves"] += int(acc.sum())
                    todo = todo[~acc]
                    if len(todo) == 0:
                        break

    def _repair(self) -> tuple[np.ndarray, np.ndarray]:
        """Depletion fallback: re-draw one slot of each current particle from its prior (rejuv_tries tries per slot)
        and keep the configurations that become consistent with the history. Only a proposal: Gibbs moves follow."""
        lmax = self._lmax()
        ws = self.model.workspace
        found_pos, found_alive = [], []
        for j in range(self.n_objects):
            for _t in range(self.rejuv_tries):
                cand = self.pos.copy()
                mu = np.broadcast_to(self.drop_points[j], (self.n_particles, 2))
                cand[:, j, 0] = _truncated_normal(np.ascontiguousarray(mu[:, 0]), self.sigma, ws.x[0], ws.x[1], self.rng)
                cand[:, j, 1] = _truncated_normal(np.ascontiguousarray(mu[:, 1]), self.sigma, ws.y[0], ws.y[1], self.rng)
                alive, acc = self._consistent(cand, lmax)
                acc &= pairwise_min_distance(cand) >= self.model.min_spacing
                if acc.any():
                    found_pos.append(cand[acc])
                    found_alive.append(alive[acc])
        if not found_pos:
            found_pos, found_alive = self._contact_guided_repair(lmax)
        if not found_pos:
            return np.zeros((0, self.n_objects, 2)), np.zeros((0, self.n_objects), dtype=bool)
        log.info("depletion repaired by single-slot re-draws")
        return np.concatenate(found_pos)[: self.n_particles], np.concatenate(found_alive)[: self.n_particles]

    def _contact_guided_repair(self, lmax: float) -> tuple[list, list]:
        """D25: second repair stage, used only when the single-slot prior re-draws find nothing (e.g. two slots each
        pinned to a few mm by contact / no-contact probes under a wide prior). Each slot is kept or, with probability
        1/2, re-drawn uniformly in the footprint box around a random contact probe; the configurations consistent with
        the history and the spacing are kept. Only a proposal, as the single-slot repair: Gibbs/MH moves follow.

        Note (design decision D25, 2026-11-18): this is a proposal **without an MH correction**. The kept configurations are
        consistent with the history but are not reweighted by target / proposal density, so the repaired set is exact
        only after the following Gibbs/MH moves have mixed it. Reached in 1 of 17,600 episodes of the prompt 07 grid."""
        contacts = np.array([(a.x, a.y) for a, o in self.history if isinstance(a, Sense) and o.occupied], dtype=float)
        if len(contacts) == 0:
            return [], []
        ws, (hx, hy) = self.model.workspace, self.model.footprint_half
        found_pos, found_alive = [], []
        for _t in range(self.rejuv_tries):
            cand = self.pos.copy()
            for j in range(self.n_objects):
                redraw = self.rng.uniform(size=self.n_particles) < 0.5
                c = contacts[self.rng.integers(0, len(contacts), size=self.n_particles)]
                new = c + self.rng.uniform(-1.0, 1.0, size=(self.n_particles, 2)) * (hx, hy)
                cand[redraw, j] = new[redraw]
            inside = ((cand[..., 0] >= ws.x[0]) & (cand[..., 0] <= ws.x[1])
                      & (cand[..., 1] >= ws.y[0]) & (cand[..., 1] <= ws.y[1])).all(axis=1)
            alive, acc = self._consistent(cand, lmax)
            acc &= inside & (pairwise_min_distance(cand) >= self.model.min_spacing)
            if acc.any():
                found_pos.append(cand[acc])
                found_alive.append(alive[acc])
        if found_pos:
            self.stats["contact_repairs"] = self.stats.get("contact_repairs", 0) + 1
        return found_pos, found_alive

    def _draw_consistent(self, need: int) -> tuple[np.ndarray, np.ndarray]:
        """Up to `need` exact posterior draws (prior + rejection on the history). Returns (pos, alive)."""
        lmax = self._lmax()
        got_pos, got_alive, n_got, draws = [], [], 0, 0
        while n_got < need and draws < self.reinvig_max_draws:
            m = min(self.reinvig_batch, self.reinvig_max_draws - draws)
            if self.base_sampler is not None:
                cand = self.base_sampler(m, self.rng)
            else:
                cand, _ = sample_prior(self.model, self.drop_points, self.sigma, m, self.rng)
            draws += m
            if len(cand) == 0:
                continue
            alive, acc = self._consistent(cand, lmax)
            if acc.any():
                got_pos.append(cand[acc])
                got_alive.append(alive[acc])
                n_got += int(acc.sum())
        self.stats["prior_draws"] += draws
        if n_got == 0:
            return np.zeros((0, self.n_objects, 2)), np.zeros((0, self.n_objects), dtype=bool)
        pos = np.concatenate(got_pos)[:need]
        alive = np.concatenate(got_alive)[:need]
        return pos, alive

    def condition_on_query(self, obs, cam, assumed_deviation, association: str, max_draws: int) -> None:
        """Condition this fresh belief on the Helper image at t = 0 under the assumed deviation (spec 02, section 8)."""
        from voa_core.sensing.camera import condition_particle_belief_on_query
        condition_particle_belief_on_query(self, obs, cam, assumed_deviation, association, max_draws)

    def _drop_camera_evidence(self) -> None:
        """Spec 02 T4: from now on this is the no_assist belief conditioned on the probe and grasp history."""
        self.fallback_events.append({"step": len(self.history), "n_remaining": self.n_remaining,
                                     "n_objects": self.n_objects})
        log.info("camera evidence dropped after %d steps (T4 fallback)", len(self.history))
        self.base_sampler = None
        self.base_lik = None

    def _reinvigorate(self, depleted: bool) -> None:
        self.stats["reinvigorations"] += 1
        if depleted:
            self.event_counts["depleted_reinvigorations"] = self.event_counts.get("depleted_reinvigorations", 0) + 1
            pos, alive = self._draw_consistent(self.n_particles)
            if len(pos) == 0 and self.base_lik is not None:
                # T4: every weight is 0 and the post-query sampler finds no configuration consistent with the probe
                # and grasp history within reinvig_max_draws. Drop the camera evidence and redo it as no_assist. The
                # single-slot repair is not used while the camera evidence is in the belief (spec 02, section 8).
                self._drop_camera_evidence()
                pos, alive = self._draw_consistent(self.n_particles)
            if len(pos) == 0:
                self.event_counts["depletion_repairs"] = self.event_counts.get("depletion_repairs", 0) + 1
                pos, alive = self._repair()
            if len(pos) == 0:
                raise BeliefDepletedError(
                    f"no configuration consistent with the {len(self.history)}-step history in "
                    f"{self.reinvig_max_draws} prior draws")
            if len(pos) < self.n_particles:
                self.stats["cap_hits"] += 1
                log.info("joint-draw cap hit (depleted): %d of %d particles; Gibbs moves follow", len(pos), self.n_particles)
                idx = self.rng.choice(len(pos), size=self.n_particles - len(pos))
                pos, alive = np.concatenate([pos, pos[idx]]), np.concatenate([alive, alive[idx]])
            self.stats["fresh_accepted"] += len(pos)
            self.pos, self.alive = pos, alive
        else:
            idx = systematic_resample(self.w, self.rng)
            self.pos, self.alive = self.pos[idx], self.alive[idx]
            dup = np.zeros(self.n_particles, dtype=bool)
            dup[1:] = idx[1:] == idx[:-1]  # idx is sorted: every copy after the first is a duplicate
            need = int(dup.sum())
            if need > 0:
                fresh_pos, fresh_alive = self._draw_consistent(need)
                k = len(fresh_pos)
                if k < need:
                    self.stats["cap_hits"] += 1
                    log.info("joint-draw cap hit: %d of %d duplicates replaced; Gibbs moves follow", k, need)
                slots = np.nonzero(dup)[0][:k]
                self.pos[slots], self.alive[slots] = fresh_pos, fresh_alive
                self.stats["fresh_accepted"] += k
        self.w = np.full(self.n_particles, 1.0 / self.n_particles)
        self._gibbs_sweeps()

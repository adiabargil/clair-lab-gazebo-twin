"""Belief representations (particle filter, factored masked reference) behind one interface."""

from voa_core.belief.base import Belief, BeliefDepletedError
from voa_core.belief.factored import FactoredMaskedBelief
from voa_core.belief.model import BeliefModel, belief_model, replay_history, replay_step
from voa_core.belief.particle import ParticleBelief


def make_belief(kind: str, lab, exp, drop_points, sigma, rng) -> Belief:
    """Build a belief from config. kind is 'particle' or 'factored'."""
    model = belief_model(lab, exp)
    if kind == "particle":
        b = exp.belief
        return ParticleBelief(model, drop_points, sigma, b.n_particles, b.ess_threshold_frac,
                              b.reinvig_batch, b.reinvig_max_draws, b.rejuv_sweeps, b.rejuv_tries, rng)
    if kind == "factored":
        return FactoredMaskedBelief(model, drop_points, sigma, exp.factored_belief.no_update_margin)
    raise ValueError(f"unknown belief kind {kind!r}")


__all__ = [
    "Belief", "BeliefDepletedError", "BeliefModel", "FactoredMaskedBelief", "ParticleBelief",
    "belief_model", "make_belief", "replay_history", "replay_step",
]

"""The belief interface shared by ParticleBelief and FactoredMaskedBelief (spec 01, section 8).

Object identity. Objects are exchangeable in the observation model, but not in the prior: slot j is
"the object dropped at drop point mu_j". Every belief keeps the N slots of the episode for its whole
life. A successful grasp marks one slot as delivered ("dead"). Which slot that was is itself uncertain
in ParticleBelief, so each slot j has a probability `alive_prob(j)` of still being on the table.
All per-object queries take a slot index j in [0, n_objects):

- `mass_in_box(j, ...)` is P(slot j is alive and inside the box): the grasp-relevant mass.
- `mean(j)` and `marginal_samples(j, ...)` are conditional on slot j being alive.

`n_remaining` is known exactly (the Actor observes every grasp outcome).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from voa_core.experiments.env import Action, Obs


class BeliefDepletedError(RuntimeError):
    """Raised when no configuration consistent with the observation history can be found."""


class Belief(ABC):
    n_objects: int  # number of slots (objects at the start of the episode)

    @property
    @abstractmethod
    def n_remaining(self) -> int: ...

    @abstractmethod
    def alive_prob(self, j: int) -> float:
        """P(slot j is still on the table)."""

    @abstractmethod
    def update(self, action: Action, obs: Obs) -> None: ...

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n joint configurations of the remaining objects, shape (n, n_remaining, 2)."""

    @abstractmethod
    def marginal_samples(self, j: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """n positions of slot j given that it is alive, shape (n, 2)."""

    @abstractmethod
    def mass_in_box(self, j: int, xmin: float, xmax: float, ymin: float, ymax: float) -> float:
        """P(slot j alive and inside [xmin, xmax] x [ymin, ymax])."""

    @abstractmethod
    def mean(self, j: int) -> np.ndarray:
        """E[position of slot j | slot j alive], shape (2,). NaN if the slot is surely delivered."""

    @abstractmethod
    def copy(self) -> "Belief": ...

    def alive_slots(self, min_prob: float = 0.0) -> list[int]:
        return [j for j in range(self.n_objects) if self.alive_prob(j) > min_prob]

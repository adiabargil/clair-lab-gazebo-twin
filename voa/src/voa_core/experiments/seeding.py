"""Seed handling. One integer seed per episode; independent named random streams are derived from it.

There is no global RNG anywhere in the package: every random draw goes through a Generator made here.
"""

from __future__ import annotations

import numpy as np

# Stream ids are part of the reproducibility contract: never renumber an existing stream.
# 4, 5: spec 02 section 4; 6 (check noise), 7 (calib residual), 8 (adaptive planner's simulations): spec 03
STREAMS = {"world": 0, "sensing": 1, "policy": 2, "belief": 3, "deviation": 4, "camera": 5, "check": 6, "calib": 7,
           "adaptive": 8, "sequence": 9, "jump": 10}  # 9: spec 04 F6 (disturbance times and draws of a sequence)
# 10: spec 05 (single-task jump indicator and calibration residual)


def stream_rng(seed: int, stream: str) -> np.random.Generator:
    """An independent Generator for `stream` of episode `seed`.

    Separate streams keep common random numbers intact: e.g. the true object positions of an episode
    do not change when the sensing noise or the policy changes.
    """
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    return np.random.default_rng([seed, STREAMS[stream]])

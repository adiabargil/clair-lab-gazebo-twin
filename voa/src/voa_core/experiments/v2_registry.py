"""Spec 09 (2g): the agents, plans and planner strings of the VOA batch, and the removed (quarantined) plans.

Removed features stay in the repository for history (spec 09 0.3) but are unreachable from a config with a `batch`
section: config validation, `execute_pre_task` and `run_batch` refuse every string outside `V2_PLANNERS`.
"""

from __future__ import annotations

from voa_core.config import AWARE_PLANS

# aware-agent plans: q (aware), k1q (check_info), k2q (check_info_n2), control kkq (check_info_same2)
V2_AGENT_PLANS = ("aware", "check_info", "check_info_n2", "check_info_same2")
V2_POLICIES = ("greedy", "pomcp")
V2_PLANNERS = frozenset(V2_POLICIES) | frozenset(
    f"{a}-{p}" for a in ("trusting", "oracle") + V2_AGENT_PLANS for p in V2_POLICIES)
REMOVED = frozenset(AWARE_PLANS) - frozenset(V2_AGENT_PLANS)


def is_v2_planner(planner: str) -> bool:
    return planner in V2_PLANNERS

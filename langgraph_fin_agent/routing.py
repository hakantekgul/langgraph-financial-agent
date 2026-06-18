"""
Supervisor routing helpers — kept separate so they can be tested without
instantiating any LLM clients.
"""
from __future__ import annotations

from typing import Sequence

MEMBERS = ["Financial_Data_Agent", "Web_Research_Agent", "Output_Summarizing_Agent"]


def escalation_route(proposed_next: str, messages: Sequence) -> str | None:
    """
    Return an override route if the supervisor is about to re-route to the same
    agent that just finished its turn (a failure loop).

    Priority order: first untried data-gathering agent → FINISH.
    Output_Summarizing_Agent is excluded as an alternative because it is a
    synthesis step, not a data-gathering fallback.

    Returns None when no override is needed.
    """
    if proposed_next not in MEMBERS:
        return None
    agent_msgs = [m for m in messages if getattr(m, "name", None) in MEMBERS]
    if not agent_msgs or agent_msgs[-1].name != proposed_next:
        return None
    used = {m.name for m in agent_msgs}
    for alt in MEMBERS:
        if alt not in used and alt != "Output_Summarizing_Agent":
            return alt
    return "FINISH"

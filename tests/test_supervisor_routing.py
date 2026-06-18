"""
Tests for the supervisor failure-loop guard introduced to fix the issue where
the Supervisor kept re-routing to Financial_Data_Agent after it reported failure.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from langgraph_fin_agent.routing import MEMBERS, escalation_route

# RouteResponse is defined in graph.py which instantiates an LLM at module
# level.  To avoid needing OpenAI credentials in unit tests, we recreate the
# minimal Pydantic model here rather than importing it.
from typing import Literal
from pydantic import BaseModel

OPTIONS = ("FINISH",) + tuple(MEMBERS)


class RouteResponse(BaseModel):
    next: Literal[OPTIONS]  # type: ignore[valid-type]


def ai(name, content="some response"):
    return AIMessage(content=content, name=name)


def human(content="What are the top rising stocks?"):
    return HumanMessage(content=content)


# ---------------------------------------------------------------------------
# escalation_route unit tests (pure logic, no LLM calls)
# ---------------------------------------------------------------------------


class TestEscalationRoute:
    def test_triggers_when_same_agent_proposed_after_its_turn(self):
        """Core bug: Financial_Data_Agent just ran, LLM proposes it again."""
        messages = [human(), ai("Financial_Data_Agent", "I could not retrieve data.")]
        result = escalation_route("Financial_Data_Agent", messages)
        assert result == "Web_Research_Agent"

    def test_escalates_to_finish_when_all_data_agents_used(self):
        """Both data agents have run; no data-gathering alternative remains."""
        messages = [
            human(),
            ai("Financial_Data_Agent", "I could not retrieve data."),
            ai("Web_Research_Agent", "I could not find anything online."),
        ]
        result = escalation_route("Web_Research_Agent", messages)
        assert result == "FINISH"

    def test_no_override_when_different_agent_proposed(self):
        """Routing to a different agent after Financial_Data_Agent ran is fine."""
        messages = [human(), ai("Financial_Data_Agent", "Here is the data.")]
        result = escalation_route("Web_Research_Agent", messages)
        assert result is None

    def test_no_override_for_finish(self):
        """FINISH is not a member agent; guard should leave it alone."""
        messages = [human(), ai("Financial_Data_Agent", "Here is the data.")]
        result = escalation_route("FINISH", messages)
        assert result is None

    def test_no_override_when_no_agent_messages(self):
        """No agent has spoken yet — nothing to guard against."""
        messages = [human()]
        result = escalation_route("Financial_Data_Agent", messages)
        assert result is None

    def test_no_override_when_last_agent_differs(self):
        """
        Financial_Data_Agent ran, then Web_Research_Agent ran.
        Routing to Financial_Data_Agent again is permitted by the guard
        (Web_Research_Agent was last, not Financial_Data_Agent).
        """
        messages = [
            human(),
            ai("Financial_Data_Agent", "Partial data."),
            ai("Web_Research_Agent", "Web context."),
        ]
        result = escalation_route("Financial_Data_Agent", messages)
        assert result is None

    def test_output_summarizing_agent_not_used_as_alternative(self):
        """Output_Summarizing_Agent is a synthesis step, not a data fallback."""
        messages = [
            human(),
            ai("Financial_Data_Agent", "failure"),
            ai("Web_Research_Agent", "failure"),
        ]
        # Proposed: Web_Research_Agent (last one) → should FINISH, not go to summarizer
        result = escalation_route("Web_Research_Agent", messages)
        assert result == "FINISH"

    def test_all_members_in_members_list(self):
        """Sanity check that MEMBERS contains the expected agent names."""
        assert "Financial_Data_Agent" in MEMBERS
        assert "Web_Research_Agent" in MEMBERS
        assert "Output_Summarizing_Agent" in MEMBERS

    def test_route_response_accepts_override_values(self):
        """RouteResponse should accept the values escalation_route can return."""
        assert RouteResponse(next="Web_Research_Agent").next == "Web_Research_Agent"
        assert RouteResponse(next="FINISH").next == "FINISH"

"""Guardrail tests for the Web_Research_Agent system prompt.

Regression coverage for the production issue where the Web_Research_Agent
terminated without ever calling `read_webpage` and answered from stale LLM
memory instead (e.g. traces 89868bcf1eb3267b4e058892397c9e1c and
af24bf5291a5f280e465d6074941f4fa). The prompt is the contract that keeps the
agent grounded, so we lock in the requirements that a) at least one
`read_webpage` call is mandatory and b) the agent knows how to construct a URL
when the user query doesn't include one.
"""

from langgraph_fin_agent.graph import (
    WEB_RESEARCH_SYSTEM_PROMPT,
    WEB_RESEARCH_TOOLS,
)
from langgraph_fin_agent.tools import read_webpage


def test_web_research_prompt_requires_read_webpage_call():
    prompt = WEB_RESEARCH_SYSTEM_PROMPT.lower()
    assert "read_webpage" in prompt
    assert "must" in prompt
    # The prompt must spell out that calling read_webpage is non-optional
    # before producing a final answer — this is the exact failure mode the
    # production traces exhibited.
    assert "at least once" in prompt or "at least one" in prompt


def test_web_research_prompt_forbids_answering_from_memory():
    prompt = WEB_RESEARCH_SYSTEM_PROMPT.lower()
    # The agent must be explicitly told not to fall back to pre-training
    # knowledge when fetches fail or no URL is provided.
    assert "memory" in prompt or "prior knowledge" in prompt


def test_web_research_prompt_handles_missing_url():
    prompt = WEB_RESEARCH_SYSTEM_PROMPT.lower()
    # When the user query contains no URL (e.g. "how old is apple?"), the
    # prompt must instruct the agent to construct one rather than give up
    # and answer from memory.
    assert "search" in prompt
    assert any(host in prompt for host in ("wikipedia", "duckduckgo"))


def test_web_research_tools_expose_read_webpage():
    # If `read_webpage` is ever dropped from the tool list, the prompt's
    # mandate becomes impossible to satisfy.
    assert read_webpage in WEB_RESEARCH_TOOLS

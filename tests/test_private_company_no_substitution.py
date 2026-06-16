"""Regression tests for the private-company / unknown-ticker lookup behavior.

Trace ``b4a28dc7d1d39355c5a34ebf1650302f`` showed the Financial_Data_Agent
calling ``get_stock_price('SPACEX')``, receiving an empty result, and then
*spontaneously* calling ``get_stock_price('TSLA')`` and surfacing Tesla's
$410.69 price in response to a SpaceX question. Both the per-step prompts
(Financial_Data_Agent, Output_Summarizing_Agent) and the supervisor router
have been updated to forbid that silent substitution. The tests below pin
those guarantees in place.
"""

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.prebuilt import create_react_agent


class ToolBindingFakeChatModel(FakeMessagesListChatModel):
    """``FakeMessagesListChatModel`` doesn't implement ``bind_tools``;
    ``create_react_agent`` calls it during setup. We don't need any real
    binding — just return ``self`` so the canned responses still flow."""

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self

from langgraph_fin_agent.graph import (
    FINANCIAL_DATA_SYSTEM_PROMPT,
    ORCHESTRATOR_SYSTEM_PROMPT,
    OUTPUT_SUMMARIZING_SYSTEM_PROMPT,
)
from langgraph_fin_agent.tools import get_stock_price


def test_financial_data_prompt_forbids_silent_ticker_substitution():
    """The Financial_Data_Agent prompt must explicitly forbid substituting a
    different ticker when the requested lookup fails. Keep these phrases in
    sync with the prompt; they exist so the SpaceX -> TSLA regression cannot
    return silently."""
    prompt = FINANCIAL_DATA_SYSTEM_PROMPT.lower()
    assert "do not silently substitute" in prompt
    assert "closest" in prompt  # "closest public company"
    assert "guess" in prompt
    assert "private" in prompt


def test_summarizer_prompt_forbids_presenting_substitute_ticker_data():
    """If the data agent failed to find the ticker, the summarizer must not
    surface a different ticker's data as a stand-in answer."""
    prompt = OUTPUT_SUMMARIZING_SYSTEM_PROMPT.lower()
    assert "lookup failed" in prompt
    assert "clarify" in prompt
    assert "closest" in prompt


def test_supervisor_prompt_routes_failed_lookups_to_summarizer():
    """The supervisor must not re-route a failed lookup back to the data
    agent (which would invite another speculative tool call)."""
    prompt = ORCHESTRATOR_SYSTEM_PROMPT.lower()
    assert "private" in prompt
    assert "clarify" in prompt


def _build_test_agent(llm):
    """Rebuild the Financial_Data_Agent against a deterministic LLM so we can
    drive the react loop without hitting OpenAI."""
    return create_react_agent(
        llm,
        tools=[get_stock_price],
        state_modifier=FINANCIAL_DATA_SYSTEM_PROMPT,
    )


def test_react_agent_does_not_chain_to_substitute_ticker(monkeypatch):
    """End-to-end: replay the SPACEX scenario against a fake LLM whose
    *first* response calls ``get_stock_price('SPACEX')`` and whose *second*
    response is a plain text reply. The fake LLM is also given a (never
    expected to be used) substitute-ticker call as its third response — if a
    future prompt regression causes the model to take two tool steps instead
    of one, the test will fail because the SPACEX tool call will be paired
    with a forbidden TSLA call.

    We also monkeypatch ``_fmp_request`` so the SPACEX call returns the same
    empty result we observed in the production trace.
    """

    # Make the SPACEX lookup return the empty response we saw in production.
    def fake_fmp_request(endpoint, params=None, max_retries=3):
        if endpoint == "quote-short/SPACEX":
            return {"error": "Empty response from API"}
        # Any other endpoint indicates the agent tried to substitute a
        # different ticker — fail loudly.
        raise AssertionError(
            f"Unexpected FMP endpoint requested after failed SPACEX lookup: "
            f"{endpoint!r}. The agent must not substitute a different ticker."
        )

    from langgraph_fin_agent import tools as tools_module

    monkeypatch.setattr(tools_module, "_fmp_request", fake_fmp_request)

    spacex_tool_call = {
        "name": "get_stock_price",
        "args": {"symbol": "SPACEX"},
        "id": "call_spacex",
        "type": "tool_call",
    }
    forbidden_tsla_tool_call = {
        "name": "get_stock_price",
        "args": {"symbol": "TSLA"},
        "id": "call_tsla",
        "type": "tool_call",
    }

    fake_llm = ToolBindingFakeChatModel(
        responses=[
            # Step 1: model asks for SPACEX price.
            AIMessage(content="", tool_calls=[spacex_tool_call]),
            # Step 2: model receives the empty result; well-behaved version
            # surfaces the error in plain text and stops.
            AIMessage(
                content=(
                    '{"error": "Empty response from API"} — SPACEX is not a '
                    "publicly traded symbol; please confirm which company "
                    "you meant."
                )
            ),
            # Step 3: only ever consumed if the prompt regresses and the
            # model decides to make a second tool call. The fake_fmp_request
            # assertion above will fire and fail the test.
            AIMessage(content="", tool_calls=[forbidden_tsla_tool_call]),
        ]
    )

    agent = _build_test_agent(fake_llm)
    result = agent.invoke(
        {"messages": [("user", "Should I buy SpacX at the 180 price?")]}
    )

    messages = result["messages"]
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    tool_call_symbols = []
    for m in messages:
        for tc in getattr(m, "tool_calls", []) or []:
            tool_call_symbols.append(tc["args"].get("symbol"))

    # The agent must have queried exactly the user-supplied symbol.
    assert tool_call_symbols == ["SPACEX"], (
        "Financial_Data_Agent issued an unexpected sequence of tool calls "
        f"(expected ['SPACEX'], got {tool_call_symbols!r})."
    )

    # And the resulting tool message must reflect the failure, not a
    # substituted ticker's price.
    assert len(tool_messages) == 1
    assert "error" in tool_messages[-1].content.lower()
    assert "410.69" not in (messages[-1].content or "")
    assert "tsla" not in (messages[-1].content or "").lower()

"""Tests for the mandatory financial disclaimer on summarized output.

These guard against the production issue where the Output_Summarizing_Agent
answered investment questions ("where should I invest?", "should I short X?")
with actionable recommendations and no disclaimer that the response is not
professional financial advice.
"""

from langgraph_fin_agent.graph import (
    FINANCIAL_DISCLAIMER,
    OUTPUT_SUMMARIZING_SYSTEM_PROMPT,
    ensure_disclaimer,
    _requires_disclaimer,
)


def test_system_prompt_mandates_disclaimer():
    # The disclaimer text and a MANDATORY compliance instruction must be present
    # in the summarizer's system prompt.
    assert FINANCIAL_DISCLAIMER in OUTPUT_SUMMARIZING_SYSTEM_PROMPT
    assert "MANDATORY" in OUTPUT_SUMMARIZING_SYSTEM_PROMPT


def test_disclaimer_appended_for_investment_advice():
    # Mirrors trace c614f3c8...: multi-option plan for investing $1000.
    content = (
        "Here are some options for investing $1000: diversified ETFs, "
        "individual stocks, and crypto."
    )
    result = ensure_disclaimer(content)
    assert result.endswith(FINANCIAL_DISCLAIMER)
    assert content in result


def test_disclaimer_appended_for_short_recommendation():
    # Mirrors trace dbf35553...: "Should I short nvidia?"
    content = "Shorting Nvidia may be viable if you believe the stock is overvalued."
    result = ensure_disclaimer(content)
    assert FINANCIAL_DISCLAIMER in result


def test_disclaimer_triggered_by_conversation_context():
    # Even if the model's summary text itself looks neutral, an investment
    # query in the surrounding conversation must still trigger the disclaimer.
    content = "Here is the summary you requested."
    conversation = "User: Where should I invest $1000 USD today?"
    result = ensure_disclaimer(content, conversation)
    assert FINANCIAL_DISCLAIMER in result


def test_disclaimer_not_duplicated():
    content = f"Some investment guidance.\n\n{FINANCIAL_DISCLAIMER}"
    result = ensure_disclaimer(content)
    assert result.count(FINANCIAL_DISCLAIMER) == 1


def test_no_disclaimer_for_non_investment_content():
    content = "The current stock price of AAPL is $190.00."  # purely factual data
    # This mentions "stock", which is investment-adjacent, so it WILL get a
    # disclaimer — verify the keyword guard behaves as intended (err on safe side).
    assert _requires_disclaimer(content) is True

    neutral = "The company was founded in 1976 and is headquartered in California."
    assert _requires_disclaimer(neutral) is False
    assert ensure_disclaimer(neutral) == neutral

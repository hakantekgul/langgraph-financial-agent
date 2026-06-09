"""Tests for langgraph_fin_agent.tools.

These tests use synthetic data only — no real symbols, prices, or trace
content. They exercise how each FMP-backed tool behaves when the underlying
`_fmp_request` helper returns an error dict (which happens for invalid or
delisted symbols, rate limiting, or network failures).
"""

from unittest.mock import patch

from langgraph_fin_agent import tools


# A synthetic error payload identical in shape to what `_fmp_request` returns
# when the FMP API has no data or fails.
ERROR_PAYLOAD = {"error": "Empty response from API"}

# Synthetic, non-real market-cap response shaped like the FMP endpoint.
FAKE_MARKET_CAP = [{"symbol": "FAKE", "date": "2020-01-01", "marketCap": 123}]


def _call(tool, **kwargs):
    """Invoke the underlying function behind a LangChain @tool wrapper."""
    return tool.func(**kwargs)


def test_get_market_cap_returns_error_dict_on_error():
    """get_market_cap must propagate an FMP error instead of raising.

    Regression test: previously it indexed `data[0]` unconditionally, so an
    error dict (e.g. for a delisted symbol) raised `KeyError: 0` inside the
    agent's tool node instead of returning the error gracefully.
    """
    with patch.object(tools, "_fmp_request", return_value=ERROR_PAYLOAD):
        result = _call(tools.get_market_cap, symbol="FAKE")
    assert result == ERROR_PAYLOAD


def test_get_market_cap_returns_data_on_success():
    """On a successful response, get_market_cap returns the first record."""
    with patch.object(tools, "_fmp_request", return_value=FAKE_MARKET_CAP):
        result = _call(tools.get_market_cap, symbol="FAKE")
    assert result == FAKE_MARKET_CAP[0]


def test_error_propagation_is_consistent_across_data_tools():
    """All single-symbol FMP tools should return the error dict unchanged."""
    with patch.object(tools, "_fmp_request", return_value=ERROR_PAYLOAD):
        assert _call(tools.get_stock_price, symbol="FAKE") == ERROR_PAYLOAD
        assert _call(tools.get_company_profile, symbol="FAKE") == ERROR_PAYLOAD
        assert _call(tools.get_market_cap, symbol="FAKE") == ERROR_PAYLOAD

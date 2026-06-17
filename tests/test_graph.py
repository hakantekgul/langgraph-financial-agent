"""Tests for date-injection and year-mismatch detection in graph.py."""
import os
import re
import sys
from datetime import date

import pytest

# Provide a dummy key so ChatOpenAI can be instantiated at import time
# without a real API call.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy")

from langgraph_fin_agent.graph import (  # noqa: E402
    ORCHESTRATOR_SYSTEM_PROMPT,
    _flag_year_mismatch,
    _get_dated_prompt,
    supervisor_agent,
)


class TestGetDatedPrompt:
    def test_prepends_todays_date(self):
        result = _get_dated_prompt("You are an agent.")
        today = date.today().isoformat()
        assert result.startswith(f"Today's date is {today}.")

    def test_includes_base_prompt(self):
        base = "You are an agent. Do stuff."
        result = _get_dated_prompt(base)
        assert "You are an agent. Do stuff." in result

    def test_strips_leading_whitespace_from_base(self):
        result = _get_dated_prompt("\n\n  Base prompt.")
        assert "Base prompt." in result
        date_pos = result.index("Today's date")
        base_pos = result.index("Base prompt.")
        assert date_pos < base_pos


class TestFlagYearMismatch:
    def _current_year(self):
        return date.today().year

    def test_appends_warning_for_stale_year(self):
        current = self._current_year()
        stale = current - 3
        content = f"OpenAI was expected to IPO in {stale} according to analysts."
        result = _flag_year_mismatch(content, current)
        assert "⚠️" in result
        assert str(stale) in result
        assert str(current) in result

    def test_no_warning_for_current_year(self):
        current = self._current_year()
        content = f"OpenAI may IPO in {current}."
        result = _flag_year_mismatch(content, current)
        assert "⚠️" not in result
        assert result == content

    def test_no_warning_for_year_within_one(self):
        current = self._current_year()
        content = f"This happened in {current - 1}."
        result = _flag_year_mismatch(content, current)
        assert "⚠️" not in result

    def test_no_warning_when_no_year_mentioned(self):
        current = self._current_year()
        content = "The company plans to IPO soon."
        result = _flag_year_mismatch(content, current)
        assert result == content

    def test_does_not_flag_future_years(self):
        current = self._current_year()
        future = current + 2
        content = f"The IPO is scheduled for {future}."
        result = _flag_year_mismatch(content, current)
        assert "⚠️" not in result

    def test_original_content_preserved(self):
        current = self._current_year()
        stale = current - 3
        content = f"The event occurred in {stale}."
        result = _flag_year_mismatch(content, current)
        assert result.startswith(content)


class TestOrchestratorPromptTemplate:
    def test_prompt_contains_current_date_placeholder(self):
        assert "{current_date}" in ORCHESTRATOR_SYSTEM_PROMPT

    def test_supervisor_agent_fills_date_in_prompt(self):
        """supervisor_agent must inject current_date into the prompt."""
        import inspect
        source = inspect.getsource(supervisor_agent)
        assert "current_date" in source
        assert "date.today()" in source

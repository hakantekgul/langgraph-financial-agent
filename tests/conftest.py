"""Test-suite-wide fixtures.

``langgraph_fin_agent.graph`` instantiates ``ChatOpenAI`` at import time,
which requires an API key. Tests don't actually hit OpenAI, but we still
need to satisfy that constructor, so we plant a dummy key before any test
collection happens.
"""

import os

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")

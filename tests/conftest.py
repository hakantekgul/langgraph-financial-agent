"""Pytest configuration for langgraph_fin_agent tests.

`langgraph_fin_agent.graph` instantiates `ChatOpenAI` at import time, which
requires an OpenAI API key even when the test only inspects module-level
constants. Provide a harmless placeholder so prompt-level tests can run
without network access or a real key.
"""

import os

os.environ.setdefault("OPENAI_API_KEY", "test-placeholder-not-a-real-key")

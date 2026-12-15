"""Pytest configuration and global fixtures for ARGUS test suite."""

import pytest
from app.core.credentials import reset_credential_pool
from app.core.pool import reset_llm_pool
from app.core.session import reset_session_manager


@pytest.fixture(autouse=True)
def reset_pool_between_tests(monkeypatch):
    """Ensure every test executes with a clean, isolated LLM pool, credential pool, and session state."""
    # Prevent developer .env aliases from leaking into unit tests that delete LLM_PROVIDER
    monkeypatch.delenv("DEFAULT_LLM_PROVIDER", raising=False)
    reset_llm_pool()
    reset_session_manager()
    reset_credential_pool()
    yield
    reset_llm_pool()
    reset_session_manager()
    reset_credential_pool()

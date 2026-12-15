"""Phase 7 Test Suite: Multi-Key Credential Management, Quota Groups, and Cooldown Isolation."""

from __future__ import annotations

import json
import pytest

from app.core.credential_manager import (
    Credential,
    CredentialManager,
    CredentialStatus,
    QuotaGroup,
    SelectionStrategy,
    get_credential_manager,
    mask_key,
    reset_credential_manager,
)
from app.core.llm import _TransientError


@pytest.fixture
def isolated_cm():
    # Instantiate fresh CredentialManager with no auto-loaded environment variables
    cm = CredentialManager(load_env=False)
    return cm


def test_mask_key_redacts_secret_values():
    assert mask_key("sk-ant-1234567890abcdef") == "...cdef"
    assert mask_key("short") == "***"
    assert mask_key("") == "***"


def test_multi_key_registration_and_round_robin_rotation(isolated_cm):
    k1 = isolated_cm.register_credential("gemini", api_key="gemini-secret-key-1111")
    k2 = isolated_cm.register_credential("gemini", api_key="gemini-secret-key-2222")

    assert "...1111" in k1.key_id
    assert "...2222" in k2.key_id

    # Round robin
    c1 = isolated_cm.get_credential("gemini", strategy=SelectionStrategy.ROUND_ROBIN)
    c2 = isolated_cm.get_credential("gemini", strategy=SelectionStrategy.ROUND_ROBIN)
    c3 = isolated_cm.get_credential("gemini", strategy=SelectionStrategy.ROUND_ROBIN)

    assert c1.api_key == "gemini-secret-key-1111"
    assert c2.api_key == "gemini-secret-key-2222"
    assert c3.api_key == "gemini-secret-key-1111"


def test_selection_strategy_lru_and_capacity(isolated_cm):
    k1 = isolated_cm.register_credential("groq", api_key="groq-key-alpha-aaaa")
    k2 = isolated_cm.register_credential("groq", api_key="groq-key-beta-bbbb")

    # Mark k1 as used later than k2
    k1.last_used_at = 100.0
    k2.last_used_at = 10.0

    # LRU should choose k2
    lru_chosen = isolated_cm.get_credential("groq", strategy=SelectionStrategy.LEAST_RECENTLY_USED)
    assert lru_chosen.key_id == k2.key_id

    # Capacity: give k2 high active concurrency
    k2.active_concurrency = 5
    k1.active_concurrency = 1
    cap_chosen = isolated_cm.get_credential("groq", strategy=SelectionStrategy.AVAILABLE_CAPACITY)
    assert cap_chosen.key_id == k1.key_id


def test_explicit_credential_selection(isolated_cm):
    k1 = isolated_cm.register_credential("gemini", api_key="gemini-key-1-1234", key_id="gemini_pinned_key")
    k2 = isolated_cm.register_credential("gemini", api_key="gemini-key-2-5678", key_id="gemini_other_key")

    chosen = isolated_cm.get_credential("gemini", explicit_key_id="gemini_pinned_key")
    assert chosen is not None
    assert chosen.key_id == "gemini_pinned_key"
    assert chosen.api_key == "gemini-key-1-1234"


def test_credential_cooldown_isolation_on_rate_limit(isolated_cm):
    k1 = isolated_cm.register_credential("groq", api_key="groq-one-1111")
    k2 = isolated_cm.register_credential("groq", api_key="groq-two-2222")

    # Fail k1 with 429
    isolated_cm.report_failure(k1, _TransientError("429 Too Many Requests", retry_after=45.0), retry_after=45.0)

    # k1 in cooldown
    in_cd_1, rem1, _ = k1.is_in_cooldown()
    assert in_cd_1 is True
    assert rem1 > 0.0

    # k2 healthy
    in_cd_2, _, _ = k2.is_in_cooldown()
    assert in_cd_2 is False

    # Scheduler skips k1 and serves k2
    chosen = isolated_cm.get_credential("groq")
    assert chosen.key_id == k2.key_id


def test_shared_quota_group_cooldown_enforcement(isolated_cm):
    """Mandatory Quota Compliance: Account-wide quota exhaustion trips the shared quota group."""
    qg = isolated_cm.register_quota_group("org_shared_account", provider="gemini", max_concurrency=6, rpm_limit=30)
    k1 = isolated_cm.register_credential("gemini", api_key="key-a-1111", quota_group_id="org_shared_account")
    k2 = isolated_cm.register_credential("gemini", api_key="key-b-2222", quota_group_id="org_shared_account")

    # Simulate account quota exhaustion error on key 1
    quota_err = RuntimeError("429 Resource has been exhausted: check your account quota")
    isolated_cm.report_failure(k1, quota_err, retry_after=60.0)

    # Both keys belong to org_shared_account, which should now be in cooldown
    assert qg.is_in_cooldown()[0] is True

    # Scheduler refuses to return any key from this exhausted quota group
    chosen = isolated_cm.get_credential("gemini")
    assert chosen is None


def test_quarantine_on_auth_failure(isolated_cm):
    """HTTP 401/403 errors quarantine the credential so it is disabled from rotation."""
    k = isolated_cm.register_credential("gemini", api_key="bad-gemini-key-9999")
    auth_err = RuntimeError("401 Unauthorized: Invalid API key")

    isolated_cm.report_failure(k, auth_err)

    assert k.status == CredentialStatus.QUARANTINED
    avail, _, reason = k.is_available()
    assert avail is False
    assert "quarantined" in reason.lower()

    # Scheduler does not pick quarantined credential
    assert isolated_cm.get_credential("gemini") is None


def test_status_report_redacts_all_secrets(isolated_cm):
    isolated_cm.register_credential("gemini", api_key="super-secret-key-987654321")
    status = isolated_cm.get_status()

    serialized = json.dumps(status)
    assert "super-secret" not in serialized
    assert "987654321" not in serialized
    assert "api_key" not in serialized
    assert "...4321" in serialized

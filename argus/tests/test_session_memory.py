"""Tests for Step 1: In-Memory Session Memory and Workspace Isolation."""

from __future__ import annotations

import pytest

from app.core.session import SessionManager, get_session_manager, reset_session_manager
from app.models.research import Claim, Evidence, ResearchQuestion, Source
from app.models.session import AgentWorkspace, CanonicalEvidenceStore, ResearchSession


def test_session_creation_with_workspaces():
    """SessionManager creates a session with isolated workspaces for all 5 roles."""
    manager = get_session_manager()
    session = manager.create_session("What are the mechanisms of prime editing?", domain="Genomics")

    assert session.id is not None
    assert session.question_text == "What are the mechanisms of prime editing?"
    assert session.domain == "Genomics"

    # Verify standard workspaces exist
    for role in ("planner", "gemini", "groq", "verifier", "writer"):
        ws = session.get_workspace(role)
        assert isinstance(ws, AgentWorkspace)
        assert ws.role == role


def test_private_workspace_isolation():
    """Notes and unverified candidates in one workspace are NOT visible in others."""
    manager = get_session_manager()
    session = manager.create_session("Quantum computing algorithms")

    gemini_ws = session.get_workspace("gemini")
    groq_ws = session.get_workspace("groq")

    # Gemini records an internal working note and an unverified guess
    gemini_ws.add_note("Shor's Algorithm Analysis", "Preliminary reading on order-finding")
    candidate_id = gemini_ws.record_candidate_claim("Shor's algorithm achieves exponential speedup.")

    # Groq workspace must NOT have Gemini's note or candidate
    assert len(gemini_ws.working_notes) == 1
    assert len(gemini_ws.unverified_candidates) == 1
    assert len(groq_ws.working_notes) == 0
    assert len(groq_ws.unverified_candidates) == 0

    # The canonical shared evidence store must NOT contain the unverified guess
    assert len(session.shared_evidence.claims) == 0


def test_canonical_shared_evidence_store_integrity():
    """Canonical store requires source before evidence, and evidence before claim."""
    store = CanonicalEvidenceStore()

    src = Source(title="Nature Paper", url="https://nature.com/prime-edit", page_text="Prime editing mediates search-and-replace.")
    ev = Evidence(source_id=src.id, quote="Prime editing mediates search-and-replace.")
    claim = Claim(claim_text="Prime editing performs targeted search-and-replace editing.", evidence_ids=[ev.id])

    # 1. Publishing evidence before its source must raise ValueError
    with pytest.raises(ValueError, match="not registered"):
        store.publish_evidence(ev)

    # 2. Register source, then publish evidence succeeds
    store.publish_source(src)
    store.publish_evidence(ev)
    assert ev.id in store.evidence

    # 3. Publishing claim referencing unregistered evidence must raise ValueError
    unregistered_ev = Evidence(source_id=src.id, quote="Other quote")
    bad_claim = Claim(claim_text="Unregistered", evidence_ids=[unregistered_ev.id])
    with pytest.raises(ValueError, match="not registered in canonical store"):
        store.publish_claim(bad_claim)

    # 4. Publishing valid claim succeeds
    store.publish_claim(claim)
    assert claim.id in store.claims

    # 5. Export to ResearchResult
    res = store.to_research_result(plan_id="plan-123")
    assert len(res.sources) == 1
    assert len(res.evidence) == 1
    assert len(res.claims) == 1


def test_session_manager_lifecycle_and_in_memory_persistence():
    """SessionManager retrieves, lists, deletes, and clears sessions in memory."""
    manager = get_session_manager()
    s1 = manager.create_session("Topic 1")
    s2 = manager.create_session("Topic 2")

    assert manager.get_session(s1.id) is s1
    assert len(manager.list_sessions()) == 2

    # Delete s1
    deleted = manager.delete_session(s1.id)
    assert deleted is True
    assert manager.get_session(s1.id) is None
    assert len(manager.list_sessions()) == 1

    # Reset clears all
    reset_session_manager()
    assert len(manager.list_sessions()) == 0

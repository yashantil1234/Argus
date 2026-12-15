"""Phase 7 Test Suite: Session Memory Architecture and Workspace Isolation."""

from __future__ import annotations

import threading
import pytest

from app.core.session_manager import (
    AgentWorkspace,
    CanonicalEvidenceStore,
    ResearchSession,
    get_session_manager,
    reset_session_manager,
)
from app.models.research import Claim, Evidence, ResearchQuestion, Source


@pytest.fixture(autouse=True)
def clean_sessions():
    reset_session_manager()
    yield
    reset_session_manager()


def test_unique_sessions_for_separate_jobs():
    manager = get_session_manager()
    s1 = manager.create_session("Quantum supremacy", session_id="job-1")
    s2 = manager.create_session("CRISPR fidelity", session_id="job-2")

    assert s1.id == "job-1"
    assert s2.id == "job-2"
    assert s1.id != s2.id
    assert s1.question_text == "Quantum supremacy"
    assert s2.question_text == "CRISPR fidelity"
    assert len(manager.list_sessions()) == 2


def test_workspaces_for_all_nine_phase7_roles():
    manager = get_session_manager()
    session = manager.create_session("Mechanisms of aging")

    expected_roles = [
        "planner",
        "coordinator",
        "researcher",
        "gemini",
        "groq",
        "merger",
        "reviewer",
        "verifier",
        "writer",
    ]
    for role in expected_roles:
        ws = session.get_workspace(role)
        assert isinstance(ws, AgentWorkspace)
        assert ws.role == role
        assert ws.agent_identity == role


def test_agent_workspace_isolation_and_no_overwrite():
    manager = get_session_manager()
    session = manager.create_session("Synthetic biology")

    planner_ws = session.get_workspace("planner")
    gemini_ws = session.get_workspace("gemini")
    groq_ws = session.get_workspace("groq")

    planner_ws.add_note("Decomposition", "Focus on metabolic pathways")
    gemini_ws.record_candidate_claim("Candidate pathway A has 85% yield")
    groq_ws.add_note("Literature", "Reviewed 5 papers on E. coli chassis")

    assert len(planner_ws.working_notes) == 1
    assert len(planner_ws.unverified_candidates) == 0

    assert len(gemini_ws.unverified_candidates) == 1
    assert len(gemini_ws.working_notes) == 0

    assert len(groq_ws.working_notes) == 1
    assert len(groq_ws.unverified_candidates) == 0

    # Ensure canonical evidence store is completely empty of unverified candidate claims
    assert len(session.shared_evidence.claims) == 0


def test_canonical_evidence_store_enforces_provenance_chain():
    store = CanonicalEvidenceStore()
    src = Source(title="Science Journal", url="https://science.org/123", page_text="Enzyme catalysis rate doubled.")
    ev = Evidence(source_id=src.id, quote="Enzyme catalysis rate doubled.")
    claim = Claim(claim_text="The engineered enzyme doubles catalysis speed.", evidence_ids=[ev.id])

    # Cannot publish evidence before source is registered
    with pytest.raises(ValueError, match="not registered"):
        store.publish_evidence(ev)

    # Register source, then publish evidence succeeds
    store.publish_source(src)
    store.publish_evidence(ev)

    # Cannot publish claim referencing unknown evidence
    fake_ev = Evidence(source_id=src.id, quote="Unregistered quote")
    bad_claim = Claim(claim_text="Fake claim", evidence_ids=[fake_ev.id])
    with pytest.raises(ValueError, match="not registered in canonical store"):
        store.publish_claim(bad_claim)

    # Valid claim succeeds
    store.publish_claim(claim)
    assert claim.id in store.claims


def test_concurrent_session_access_is_thread_safe():
    manager = get_session_manager()
    session = manager.create_session("Concurrent test topic", session_id="concurrent-job")

    def worker_notes(role: str, count: int):
        ws = session.get_workspace(role)
        for i in range(count):
            ws.add_note(f"Note {i}", f"Content from {role}")

    threads = [
        threading.Thread(target=worker_notes, args=(f"role_{i}", 50))
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for i in range(5):
        ws = session.get_workspace(f"role_{i}")
        assert len(ws.working_notes) == 50


def test_session_lifecycle_reset_clears_memory():
    manager = get_session_manager()
    s = manager.create_session("Ephemeral Topic")
    assert manager.get_session(s.id) is not None

    reset_session_manager()
    assert manager.get_session(s.id) is None
    assert len(manager.list_sessions()) == 0

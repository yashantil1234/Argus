"""Unit tests for the 4-tier Architecture Extensions:
  1. Session memory (ResearchSession with planner, gemini, groq, verifier, writer workspaces).
  2. Multi-model routing (deterministic Gemini vs Groq assignment, max 4 workers).
  3. Shared evidence & cross-review (controlled canonical store, attribution, advisory reviews).
  4. Credential pool (multi-key rotation, per-credential cooldown, quota isolation).
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from app.agents.cross_model_review import CrossModelReviewer
from app.agents.parallel_coordinator import ParallelResearchCoordinator
from app.core.credentials import CredentialPool, get_credential_pool, reset_credential_pool
from app.core.llm import LLMResponse, _TransientError, ask_llm_with_meta
from app.core.pool import get_llm_pool
from app.core.session import SessionManager, get_session_manager, reset_session_manager
from app.models.research import (
    Claim,
    Evidence,
    ResearchPlan,
    ResearchQuestion,
    ResearchResult,
    ReviewOutcome,
    ReviewStatus,
    Source,
)
from app.models.session import AgentWorkspace, CanonicalEvidenceStore, ResearchSession


# =============================================================================
# 1. Session Memory Tests
# =============================================================================

class TestSessionMemory:
    def test_session_has_dedicated_workspaces_for_each_role(self):
        """ResearchSession provides dedicated workspaces for planner, gemini, groq, verifier, writer."""
        sm = get_session_manager()
        session = sm.create_session("CRISPR specificity mechanisms", domain="Biology")

        assert session.id is not None
        assert session.question_text == "CRISPR specificity mechanisms"

        expected_roles = ["planner", "gemini", "groq", "verifier", "writer"]
        for role in expected_roles:
            ws = session.get_workspace(role)
            assert isinstance(ws, AgentWorkspace)
            assert ws.role == role

    def test_private_working_notes_and_guesses_isolated_from_shared_store(self):
        """Working notes and candidate guesses stay in private workspace and don't leak to shared evidence."""
        sm = get_session_manager()
        session = sm.create_session("Gene drive safety")

        planner_ws = session.get_workspace("planner")
        gemini_ws = session.get_workspace("gemini")
        groq_ws = session.get_workspace("groq")

        # Planner drafts hypotheses
        planner_ws.add_note("Decomposition", "Decompose into drive kinetics and resistance mutations.")

        # Gemini has an unverified guess
        cid = gemini_ws.record_candidate_claim("Resistance mutations will appear in 100% of populations within 5 generations.")

        # Verify isolation
        assert len(planner_ws.working_notes) == 1
        assert len(gemini_ws.unverified_candidates) == 1
        assert len(groq_ws.working_notes) == 0
        assert len(groq_ws.unverified_candidates) == 0

        # Canonical shared store MUST NOT contain the unverified guess
        assert len(session.shared_evidence.claims) == 0

    def test_in_memory_ephemeral_nature_documented_and_cleared_on_reset(self):
        """Sessions exist in memory and reset_session_manager() completely clears them."""
        sm = get_session_manager()
        s = sm.create_session("Temporary session")
        assert sm.get_session(s.id) is not None

        reset_session_manager()
        assert sm.get_session(s.id) is None
        assert len(sm.list_sessions()) == 0


# =============================================================================
# 2. Multi-Model Routing Tests
# =============================================================================

class TestMultiModelRouting:
    def test_explicit_provider_selection_routes_without_environment_mutation(self, monkeypatch):
        """Passing provider='groq' routes to Groq without modifying global LLM_PROVIDER."""
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        mock_groq_client = MagicMock()
        mock_groq_client.provider_name.return_value = "groq"
        mock_groq_client.complete_with_meta.return_value = LLMResponse(
            text="Groq response", provider="groq", model="llama-3.3-70b-versatile"
        )

        with patch("app.core.llm._build_client", return_value=mock_groq_client):
            resp = ask_llm_with_meta("Hello", provider="groq")

        assert resp.text == "Groq response"
        assert resp.provider == "groq"
        # Environment remains untouched
        assert __import__("os").environ.get("LLM_PROVIDER") == "gemini"

    def test_deterministic_task_distribution_between_gemini_and_groq(self):
        """Subtasks are assigned deterministically between Gemini and Groq, with at most 4 workers."""
        plan = ResearchPlan(topic="Epigenetics")
        sources = [
            (Source(title=f"Source {i}"), f"Text {i}")
            for i in range(1, 6)
        ]

        coordinator = ParallelResearchCoordinator()
        # Coordinator bounds workers to at most 4
        assert coordinator.max_workers <= 4
        assert coordinator.providers == ["gemini", "groq"]

        def mock_extract(plan, source_text, source):
            ev = Evidence(source_id=source.id, quote=source.title)
            cl = Claim(claim_text=f"Fact from {source.title}", evidence_ids=[ev.id])
            return ResearchResult(research_plan_id=plan.id, sources=[source], evidence=[ev], claims=[cl])

        with patch.object(coordinator.researcher, "extract", side_effect=mock_extract):
            result = coordinator.execute_subtasks(plan, sources)

        # 5 tasks distributed round-robin: [gemini, groq, gemini, groq, gemini]
        assigned_providers = [t.assigned_provider for t in result.tasks]
        assert assigned_providers == ["gemini", "groq", "gemini", "groq", "gemini"]


# =============================================================================
# 3. Shared Evidence & Cross-Review Tests
# =============================================================================

class TestSharedEvidenceAndCrossReview:
    def test_source_backed_evidence_promoted_to_session_store_with_attribution(self):
        """Worker findings are published to canonical shared store while preserving task attribution."""
        sm = get_session_manager()
        session = sm.create_session("DNA repair")
        plan = ResearchPlan(topic="DNA repair")

        src = Source(title="Homologous Recombination", page_text="BRCA2 mediates RAD51 loading onto ssDNA.")
        sources = [(src, src.page_text)]

        coordinator = ParallelResearchCoordinator()

        def mock_extract(plan, source_text, source):
            ev = Evidence(source_id=source.id, quote="BRCA2 mediates RAD51 loading onto ssDNA.")
            cl = Claim(claim_text="BRCA2 loads RAD51.", evidence_ids=[ev.id])
            return ResearchResult(research_plan_id=plan.id, sources=[source], evidence=[ev], claims=[cl])

        with patch.object(coordinator.researcher, "extract", side_effect=mock_extract):
            coordinator.execute_subtasks(plan, sources, session=session)

        # Published to canonical store
        assert src.id in session.shared_evidence.sources
        assert len(session.shared_evidence.evidence) == 1
        assert len(session.shared_evidence.claims) == 1

        # Attribution preserved
        claim = list(session.shared_evidence.claims.values())[0]
        assert len(claim.contributor_task_ids) >= 1

    def test_cross_model_review_is_advisory_diagnostic_never_evidence(self):
        """Cross-model review outcomes are stored as diagnostic reviews and never as empirical evidence."""
        sm = get_session_manager()
        session = sm.create_session("CRISPR fidelity")

        src = Source(title="Base Editing Study", page_text="Adenine base editors convert A*T to G*C.")
        ev = Evidence(source_id=src.id, quote="Adenine base editors convert A*T to G*C.")
        claim = Claim(claim_text="ABEs enable A*T to G*C transitions.", evidence_ids=[ev.id], contributor_task_ids=["task-1"])

        result = ResearchResult(
            research_plan_id="plan-1",
            sources=[src],
            evidence=[ev],
            claims=[claim],
        )

        mock_review_json = json.dumps({
            "outcome": "supports",
            "rationale": "Direct quote substantiates the transition direction."
        })
        mock_response = LLMResponse(
            text=mock_review_json,
            provider="groq",
            model="llama-3.3-70b-versatile",
            requested_provider="groq",
        )

        reviewer = CrossModelReviewer(providers=["gemini", "groq"], max_reviews=1)
        with patch("app.agents.cross_model_review.ask_llm_with_meta", return_value=mock_response):
            reviews = reviewer.review(result, session=session)

        assert len(reviews) == 1
        assert reviews[0].outcome == ReviewOutcome.SUPPORTS
        assert reviews[0].status == ReviewStatus.COMPLETED

        # The review is attached to session.cross_model_reviews
        assert len(session.cross_model_reviews) == 1
        assert session.cross_model_reviews[0].outcome == ReviewOutcome.SUPPORTS

        # Crucially: The review outcome is NOT treated as an evidence quote in the canonical store
        assert len(session.shared_evidence.evidence) == 0


# =============================================================================
# 4. Credential Pool Tests
# =============================================================================

class TestCredentialPool:
    def test_multi_key_registration_and_rotation(self):
        """CredentialPool registers multiple keys per provider and rotates round-robin."""
        pool = CredentialPool(load_env=False)
        # Register two keys for Gemini
        k1 = pool.register_credential("gemini", api_key="gemini-key-alpha-1234")
        k2 = pool.register_credential("gemini", api_key="gemini-key-beta-5678")

        # Key secrets are masked in key_id
        assert "...1234" in k1.key_id
        assert "...5678" in k2.key_id

        # Round robin rotation
        c1 = pool.get_credential("gemini")
        c2 = pool.get_credential("gemini")
        c3 = pool.get_credential("gemini")

        assert c1.api_key == "gemini-key-alpha-1234"
        assert c2.api_key == "gemini-key-beta-5678"
        assert c3.api_key == "gemini-key-alpha-1234"

    def test_credential_cooldown_isolation(self):
        """When one credential encounters a rate limit (429), only that key enters cooldown."""
        pool = CredentialPool(load_env=False)
        k1 = pool.register_credential("groq", api_key="groq-key-one-9999")
        k2 = pool.register_credential("groq", api_key="groq-key-two-8888")

        # Trip cooldown on key 1 only
        pool.report_failure(k1, _TransientError("429 rate limit", retry_after=60.0), retry_after=60.0)

        # k1 is in cooldown
        in_cd, rem, _ = k1.is_in_cooldown()
        assert in_cd is True
        assert rem > 0.0

        # k2 is NOT in cooldown
        in_cd_2, _, _ = k2.is_in_cooldown()
        assert in_cd_2 is False

        # get_credential returns k2 immediately (bypassing k1)
        active_cred = pool.get_credential("groq")
        assert active_cred is not None
        assert active_cred.api_key == "groq-key-two-8888"

    def test_credential_pool_status_redacts_secrets(self):
        """get_status() never exposes raw API keys."""
        pool = CredentialPool(load_env=False)
        pool.register_credential("gemini", api_key="super-secret-gemini-key-1234")

        status = pool.get_status()
        assert "gemini" in status
        gemini_creds = status["gemini"]
        assert len(gemini_creds) >= 1

        for c in gemini_creds:
            assert "super-secret" not in json.dumps(c)
            assert "api_key" not in c
            assert "key_id" in c

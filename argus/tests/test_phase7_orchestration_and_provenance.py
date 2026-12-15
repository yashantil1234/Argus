"""Phase 7 Test Suite: Multi-Agent Orchestration, Task Attribution, and Provenance."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
import pytest

from app.agents.cross_model_review import CrossModelReviewer
from app.agents.evidence_merger import merge_research_results
from app.agents.parallel_coordinator import ParallelResearchCoordinator
from app.core.session_manager import get_session_manager, reset_session_manager
from app.core.llm import LLMResponse
from app.models.research import (
    Claim,
    CrossModelReview,
    Evidence,
    ModelInvocation,
    Report,
    ResearchPlan,
    ResearchQuestion,
    ResearchResult,
    ResearchTask,
    ReviewOutcome,
    ReviewStatus,
    Source,
    SourceType,
    TaskStatus,
    TaskType,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
)


@pytest.fixture(autouse=True)
def clean_sessions():
    reset_session_manager()
    yield
    reset_session_manager()


def test_research_task_lifecycle_and_types():
    task = ResearchTask(
        task_type=TaskType.DOCUMENT_EXTRACTION,
        index=1,
        assigned_agent="gemini_worker",
        assigned_provider="gemini",
        assigned_model="gemini-2.5-flash",
    )
    assert task.status == TaskStatus.PENDING
    assert task.task_type == TaskType.DOCUMENT_EXTRACTION
    assert task.task_id == task.id

    # Transition to ASSIGNED -> RUNNING -> COMPLETED
    task.status = TaskStatus.ASSIGNED
    assert task.status == TaskStatus.ASSIGNED

    task.status = TaskStatus.RUNNING
    assert task.status == TaskStatus.RUNNING

    task.status = TaskStatus.COMPLETED
    assert task.status == TaskStatus.COMPLETED


def test_model_invocation_attribution():
    inv = ModelInvocation(
        session_id="session-123",
        task_id="task-456",
        agent_id="groq_worker",
        requested_provider="groq",
        requested_model="llama-3.3-70b-versatile",
        actual_provider="groq",
        actual_model="llama-3.3-70b-versatile",
        credential_id="groq_key_1_...1234",
        quota_group_id="groq_shared_quota",
        latency_s=0.85,
        fallback_used=False,
    )
    assert inv.requested_provider == "groq"
    assert inv.credential_id == "groq_key_1_...1234"
    assert inv.quota_group_id == "groq_shared_quota"
    assert inv.fallback_used is False


def test_coordinator_routing_policies():
    plan = ResearchPlan(topic="Epigenetics", key_questions=["Q1", "Q2"])
    src1 = Source(title="Paper 1")
    src2 = Source(title="Paper 2")
    sources = [(src1, "text1"), (src2, "text2")]

    def mock_extract(self, plan, source_text, source):
        ev = Evidence(source_id=source.id, quote=source.title)
        cl = Claim(claim_text=f"Fact from {source.title}", evidence_ids=[ev.id])
        self.last_invocation = LLMResponse(
            text="{}",
            provider=self.provider or "gemini",
            model="default",
            requested_provider=self.provider,
            credential_id=f"{self.provider}_key_1_...1234",
        )
        return ResearchResult(research_plan_id=plan.id, sources=[source], evidence=[ev], claims=[cl])

    # 1. Round Robin
    coord_rr = ParallelResearchCoordinator(providers=["gemini", "groq"], routing_policy="round_robin")
    with patch("app.agents.parallel_coordinator.Researcher.extract", mock_extract):
        res_rr = coord_rr.execute_subtasks(plan, sources)
    assert [t.assigned_provider for t in res_rr.tasks] == ["gemini", "groq"]

    # 2. Provider Preference (prefer groq)
    coord_pref = ParallelResearchCoordinator(providers=["gemini", "groq"])
    with patch("app.agents.parallel_coordinator.Researcher.extract", mock_extract):
        res_pref = coord_pref.execute_subtasks(plan, sources, routing_policy="provider_preference", preferred_provider="groq")
    assert [t.assigned_provider for t in res_pref.tasks] == ["groq", "groq"]

    # 3. Explicit provider
    with patch("app.agents.parallel_coordinator.Researcher.extract", mock_extract):
        res_exp = coord_pref.execute_subtasks(plan, sources, routing_policy="explicit", preferred_provider="gemini")
    assert [t.assigned_provider for t in res_exp.tasks] == ["gemini", "gemini"]


def test_coordinator_supports_partial_failure():
    plan = ResearchPlan(topic="Targeted oncology")
    src1 = Source(title="Good Source")
    src2 = Source(title="Faulty Source")
    sources = [(src1, "text1"), (src2, "text2")]

    def mock_extract(self, plan, source_text, source):
        if "Faulty" in source.title:
            raise RuntimeError("Extraction connection error")
        ev = Evidence(source_id=source.id, quote="Valid extract")
        cl = Claim(claim_text="Valid claim", evidence_ids=[ev.id])
        return ResearchResult(research_plan_id=plan.id, sources=[source], evidence=[ev], claims=[cl])

    coord = ParallelResearchCoordinator(providers=["gemini", "groq"])
    with patch("app.agents.parallel_coordinator.Researcher.extract", mock_extract):
        res = coord.execute_subtasks(plan, sources)

    # 1 task completed, 1 failed
    assert len(res.tasks) == 2
    statuses = {t.source_title: t.status for t in res.tasks}
    assert statuses["Good Source"] == TaskStatus.COMPLETED
    assert statuses["Faulty Source"] == TaskStatus.FAILED

    # Result still contains findings from the good source
    assert len(res.claims) == 1
    assert len(res.evidence) == 1


def test_cross_model_review_is_strictly_advisory_never_verification():
    src = Source(title="Cell Paper", page_text="Base editors convert targeted nucleotides.")
    ev = Evidence(source_id=src.id, quote="Base editors convert targeted nucleotides.")
    cl = Claim(claim_text="Base editors perform targeted conversions.", evidence_ids=[ev.id], contributor_task_ids=["task-1"])
    research = ResearchResult(research_plan_id="plan-1", sources=[src], evidence=[ev], claims=[cl])

    session = get_session_manager().create_session("Base editing fidelity")

    reviewer = CrossModelReviewer(providers=["gemini", "groq"], max_reviews=1)
    mock_resp = LLMResponse(
        text=json.dumps({
            "outcome": "supports",
            "rationale": "Direct quote confirms the mechanism.",
            "issue_type": "none",
            "recommended_action": "accept_for_verification",
        }),
        provider="groq",
        model="llama-3.3-70b-versatile",
    )

    with patch("app.agents.cross_model_review.ask_llm_with_meta", return_value=mock_resp):
        reviews = reviewer.review(research, session=session)

    assert len(reviews) == 1
    r = reviews[0]
    assert r.outcome == ReviewOutcome.SUPPORTS
    assert r.status == ReviewStatus.COMPLETED
    assert r.recommended_action == "accept_for_verification"

    # Crucial guarantee: Reviewer NEVER marks claim as verified
    assert not hasattr(cl, "verification_status") or cl.verification_status != VerificationStatus.VERIFIED
    # Review is not injected into the canonical evidence store as an empirical quote
    assert len(session.shared_evidence.evidence) == 0


def test_cross_model_reviewer_failure_is_non_fatal():
    src = Source(title="Nature Paper")
    ev = Evidence(source_id=src.id, quote="Data")
    cl = Claim(claim_text="Claim", evidence_ids=[ev.id], contributor_task_ids=["task-1"])
    research = ResearchResult(research_plan_id="plan-1", sources=[src], evidence=[ev], claims=[cl])

    reviewer = CrossModelReviewer(providers=["gemini", "groq"], max_reviews=1)
    with patch("app.agents.cross_model_review.ask_llm_with_meta", side_effect=RuntimeError("LLM timeout")):
        reviews = reviewer.review(research)

    assert len(reviews) == 1
    assert reviews[0].status == ReviewStatus.FAILED
    assert reviews[0].error_code == "RuntimeError"


def test_evidence_merger_preserves_task_attribution_and_hashes():
    plan_id = "plan-attribution-test"
    src = Source(title="Genomics Study", page_text="Prime editing search-and-replace.")
    ev = Evidence(source_id=src.id, quote="Prime editing search-and-replace.")
    cl = Claim(claim_text="Prime editing functions by search-and-replace.", evidence_ids=[ev.id], contributor_task_ids=["t1"])
    res1 = ResearchResult(research_plan_id=plan_id, sources=[src], evidence=[ev], claims=[cl])

    # Second worker found the same claim from another task
    cl2 = Claim(claim_text="Prime editing functions by search-and-replace.", evidence_ids=[ev.id], contributor_task_ids=["t2"])
    res2 = ResearchResult(research_plan_id=plan_id, sources=[src], evidence=[ev], claims=[cl2])

    merged = merge_research_results([res1, res2], plan_id=plan_id)

    assert len(merged.claims) == 1
    # Both contributing task IDs preserved
    assert set(merged.claims[0].contributor_task_ids) == {"t1", "t2"}
    assert merged.sources[0].content_hash is not None

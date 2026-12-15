"""Mocked regression coverage for explicit multi-provider routing and advisory review."""
import json
from unittest.mock import patch

from app.agents.cross_model_review import CrossModelReviewer
from app.agents.parallel_coordinator import ParallelResearchCoordinator
from app.core.llm import LLMResponse, ask_llm_with_meta
from app.models.research import Claim, Evidence, ResearchPlan, ResearchResult, ReviewStatus, Source


def test_explicit_provider_is_forwarded_without_changing_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    seen = {}
    def fake_call(**kwargs):
        seen.update(kwargs)
        return LLMResponse(text="ok", provider="groq", model="chosen", requested_provider="groq", requested_model="chosen")
    with patch("app.core.llm._call_with_fallback", side_effect=fake_call):
        response = ask_llm_with_meta("hello", provider="groq", model="chosen")
    assert seen["primary_provider"] == "groq"
    assert response.provider == "groq"
    assert "LLM_PROVIDER" in __import__("os").environ and __import__("os").environ["LLM_PROVIDER"] == "gemini"


def test_routing_is_deterministic_and_preserves_task_contributors():
    plan = ResearchPlan(topic="topic")
    sources = [(Source(title="one"), "one"), (Source(title="two"), "two")]
    coordinator = ParallelResearchCoordinator(max_workers=4, providers=["gemini", "groq"], provider_models={"gemini": "g", "groq": "r"})
    def fake_extract(self, plan, source_text, source):
        ev = Evidence(source_id=source.id, quote=source.title)
        claim = Claim(claim_text=source.title, evidence_ids=[ev.id])
        self.last_invocation = LLMResponse(text="", provider=self.provider or "", model=self.model or "", requested_provider=self.provider, requested_model=self.model)
        return ResearchResult(research_plan_id=plan.id, sources=[source], evidence=[ev], claims=[claim])
    with patch("app.agents.parallel_coordinator.Researcher.extract", fake_extract):
        result = coordinator.execute_subtasks(plan, sources)
    assert [task.assigned_provider for task in result.tasks] == ["gemini", "groq"]
    assert all(claim.contributor_task_ids for claim in result.claims)
    assert all(task.status.value == "completed" for task in result.tasks)


def test_cross_review_is_advisory_and_not_verification():
    source = Source(title="source")
    evidence = Evidence(source_id=source.id, quote="quoted support")
    claim = Claim(claim_text="claim", evidence_ids=[evidence.id], contributor_task_ids=[])
    research = ResearchResult(research_plan_id="plan", sources=[source], evidence=[evidence], claims=[claim])
    response = LLMResponse(text=json.dumps({"outcome": "supports", "rationale": "The quote supports it."}), provider="groq", model="r", requested_provider="groq")
    with patch("app.agents.cross_model_review.ask_llm_with_meta", return_value=response):
        reviews = CrossModelReviewer(["gemini", "groq"], max_reviews=1).review(research)
    assert reviews[0].status == ReviewStatus.COMPLETED
    assert reviews[0].outcome.value == "supports"
    assert not hasattr(claim, "verification_status")

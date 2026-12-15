"""Optional advisory cross-model review; never substitutes evidence verification."""
from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from app.core.llm import ask_llm_with_meta
from app.core.json_parser import extract_json_object, JSONExtractionError
from app.models.research import Claim, CrossModelReview, Evidence, ModelInvocation, ResearchResult, ReviewOutcome, ReviewStatus


class CrossModelReviewer:
    def __init__(self, providers: list[str], max_reviews: int = 2) -> None:
        self.providers = list(dict.fromkeys(providers))
        self.max_reviews = max(0, min(max_reviews, 8))

    def review(self, research: ResearchResult, session: Optional[Any] = None) -> list[CrossModelReview]:
        evidence_by_id = {item.id: item for item in research.evidence}
        tasks_by_id = {item.id: item for item in research.tasks}
        selected = sorted(research.claims, key=lambda claim: (claim.confidence, claim.id))[:self.max_reviews]
        reviews: list[CrossModelReview] = []
        for index, claim in enumerate(selected):
            producer_task_id = claim.contributor_task_ids[0] if len(claim.contributor_task_ids) == 1 else None
            producer = tasks_by_id.get(producer_task_id) if producer_task_id else None
            alternatives = [provider for provider in self.providers if provider != (producer.assigned_provider if producer else None)]
            record = CrossModelReview(
                claim_id=claim.id,
                session_id=getattr(session, "id", None),
                evidence_ids=list(claim.evidence_ids),
                supporting_evidence_ids=list(claim.evidence_ids),
                research_task_id=producer_task_id,
                related_task_ids=list(claim.contributor_task_ids),
                producer_provider=producer.assigned_provider if producer else None,
                producer_model=producer.assigned_model if producer else None,
                selection_reason="lowest-confidence claims first",
            )
            if not alternatives:
                reviews.append(record)
                continue
            requested_provider = alternatives[index % len(alternatives)]
            record.reviewer_provider = requested_provider
            evidence = [evidence_by_id[eid] for eid in claim.evidence_ids if eid in evidence_by_id]
            try:
                response = ask_llm_with_meta(
                    self._prompt(claim, evidence),
                    role="reviewer",
                    provider=requested_provider,
                    json_mode=True,
                )
                record.reviewer_model = response.model
                token_usage = None
                if response.prompt_tokens is not None or response.completion_tokens is not None:
                    token_usage = {
                        "prompt_tokens": response.prompt_tokens,
                        "completion_tokens": response.completion_tokens,
                        "total_tokens": response.total_tokens,
                        "finish_reason": response.finish_reason,
                    }
                record.invocation = ModelInvocation(
                    session_id=record.session_id,
                    task_id=producer_task_id,
                    agent_id="cross_model_reviewer",
                    requested_provider=response.requested_provider or requested_provider,
                    requested_model=response.requested_model,
                    actual_provider=str(response.provider),
                    actual_model=response.model,
                    credential_id=response.credential_id,
                    quota_group_id=response.quota_group_id,
                    token_usage=token_usage,
                    fallback_used=response.fallback_used,
                    fallback_from=response.fallback_from,
                    retry_count=response.retries_attempted,
                    latency_s=response.latency_s,
                    status="completed" if not response.truncated else "truncated",
                )
                if response.truncated:
                    raise JSONExtractionError("Reviewer LLM output was truncated (finish_reason=length).")
                outcome, rationale, issue_type, rec_action = self._parse(response.text)
                record.outcome = outcome
                record.rationale = rationale
                record.review_comment = rationale
                record.issue_type = issue_type
                record.recommended_action = rec_action
                record.status = ReviewStatus.COMPLETED
            except Exception as exc:
                record.status, record.error_code = ReviewStatus.FAILED, type(exc).__name__
            reviews.append(record)

        if session is not None and hasattr(session, "cross_model_reviews"):
            session.cross_model_reviews.extend(reviews)
            if hasattr(session, "get_workspace"):
                rev_ws = session.get_workspace("reviewer")
                for r in reviews:
                    rev_ws.add_note(
                        title=f"Review for Claim {r.claim_id[:8]}",
                        content=r.rationale or f"Outcome: {r.outcome}",
                        outcome=str(r.outcome),
                        status=str(r.status),
                    )

        return reviews

    @staticmethod
    def _prompt(claim: Claim, evidence: list[Evidence]) -> str:
        quotes = "\n".join(f"[evidence:{item.id}] {item.quote}" for item in evidence)
        return f'''Assess only whether the cited source evidence supports this claim. Do not use outside knowledge and do not treat this as final verification. Return JSON only: {{"outcome":"supports|challenges|mixed|inconclusive","rationale":"brief explanation","issue_type":"none|contradiction|missing_evidence|weak_relevance","recommended_action":"accept_for_verification|request_more_evidence|flag_for_human_review"}}.\nClaim: {claim.claim_text}\nCited evidence:\n{quotes}'''

    @staticmethod
    def _parse(raw: str) -> tuple[ReviewOutcome, str, str, str]:
        json_str = extract_json_object(raw)
        data = json.loads(json_str)
        out_raw = str(data.get("outcome", "inconclusive")).lower().strip()
        # Map to valid ReviewOutcome enum
        try:
            outcome = ReviewOutcome(out_raw)
        except ValueError:
            outcome = ReviewOutcome.INCONCLUSIVE
        rationale = str(data.get("rationale", "")).strip()
        issue_type = str(data.get("issue_type", "none")).strip()
        rec_action = str(data.get("recommended_action", "accept_for_verification")).strip()
        return outcome, rationale, issue_type, rec_action

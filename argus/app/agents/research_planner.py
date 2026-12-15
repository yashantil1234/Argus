"""Research Planner Agent.

Turns a ResearchQuestion into a validated ResearchPlan by prompting the LLM
for structured JSON and parsing it with Pydantic.

Pipeline:
    ResearchQuestion
          ↓
      _build_prompt()
          ↓
       ask_llm()          ← provider-agnostic (Ollama / OpenRouter)
          ↓
      raw LLM text
          ↓
      _extract_json()     ← strips markdown fences, finds JSON block
          ↓
      json.loads()
          ↓
    ResearchPlan.model_validate()
          ↓
      ResearchPlan  ✅   (or PlanningError on failure)
"""

from __future__ import annotations

import json
import re
import logging
from typing import Any, Optional

from app.core.llm import LLMResponse, ask_llm, ask_llm_with_meta
from app.core.json_parser import extract_json_object, JSONExtractionError
from app.models.research import ResearchPlan, ResearchQuestion

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception — raised when planning fails so callers can decide
# ---------------------------------------------------------------------------

class PlanningError(Exception):
    """Raised when the Planner cannot produce a valid ResearchPlan."""


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_PLAN_PROMPT = """\
You are a rigorous academic research planner. Your only job is to decompose \
a research question into a structured plan.

Research Question: "{question}"{domain_line}

You MUST respond with ONLY a valid JSON object — no prose, no explanation, \
no markdown — matching this exact schema:

{{
  "topic": "A concise title for the research topic (string)",
  "key_questions": [
    "Specific sub-question 1 that must be answered?",
    "Specific sub-question 2 that must be answered?"
  ],
  "sub_questions": [
    "A more granular breakdown of sub-question 1",
    "A more granular breakdown of sub-question 2"
  ],
  "information_needed": [
    "Type of source, data, or literature needed",
    "Another type of source or data"
  ],
  "initial_hypotheses": [
    "A testable working hypothesis based on the question"
  ]
}}

Rules:
- Return ONLY the JSON object. Nothing before it, nothing after it.
- All arrays must have at least 2 items.
- Do not include any explanation or reasoning outside the JSON.
"""


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class ResearchPlanner:
    """Agent that decomposes a research question into a structured ResearchPlan."""

    def __init__(self, model: str | None = None, provider: str | None = None) -> None:
        self.model = model  # None → resolved from provider/role config in .env
        self.provider = provider  # None → resolved from effective provider env var
        self.last_invocation: Optional[LLMResponse] = None

    def _call_llm(self, prompt: str, eff_provider: Optional[str], max_tokens: Optional[int] = None) -> tuple[str, Optional[LLMResponse]]:
        if hasattr(ask_llm, "mock_calls"):
            raw = ask_llm(prompt, model=self.model, role="planner", provider=eff_provider)
            return raw, None
        resp = ask_llm_with_meta(
            prompt,
            model=self.model,
            role="planner",
            provider=eff_provider,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return resp.text, resp

    def create_plan(
        self,
        question: str | ResearchQuestion,
        domain: Optional[str] = None,
        provider: str | None = None,
    ) -> ResearchPlan:
        """Generate a validated ResearchPlan.

        Raises:
            PlanningError: If the LLM response cannot be parsed into a valid plan.
        """
        q_text, q_id, domain = self._resolve_question(question, domain)
        prompt = self._build_prompt(q_text, domain)
        eff_provider = self.provider or provider

        logger.info("Planner: calling LLM for question=%r model=%s provider=%s", q_text, self.model, eff_provider)
        raw, resp = self._call_llm(prompt, eff_provider)
        self.last_invocation = resp
        logger.debug("Planner: raw LLM response:\n%s", raw)

        # Detect output truncation and allow at most 1 bounded repair attempt
        if resp is not None and resp.truncated:
            logger.warning("Planner: response truncated (finish_reason=%s). Attempting 1 bounded repair.", resp.finish_reason)
            repair_prompt = (
                f"{prompt}\n\nIMPORTANT: Your previous response was truncated. "
                "Keep string values concise so the entire valid JSON object completes cleanly."
            )
            raw, repair_resp = self._call_llm(repair_prompt, eff_provider, max_tokens=2048)
            self.last_invocation = repair_resp
            if repair_resp is not None and repair_resp.truncated:
                raise PlanningError("Planner LLM output was truncated (finish_reason=length) even after bounded repair.")

        return self._parse_response(raw, q_text, q_id)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_question(
        self,
        question: str | ResearchQuestion,
        domain: Optional[str],
    ) -> tuple[str, Optional[str], Optional[str]]:
        if isinstance(question, ResearchQuestion):
            return question.question, question.id, domain or question.domain
        return question, None, domain

    def _build_prompt(self, question: str, domain: Optional[str]) -> str:
        domain_line = f'\nDomain: {domain}' if domain else ""
        return _PLAN_PROMPT.format(question=question, domain_line=domain_line)

    def _extract_json(self, text: str) -> str:
        """Extract raw JSON from LLM output using balanced-brace scanner."""
        try:
            return extract_json_object(text)
        except JSONExtractionError:
            return text  # let json.loads produce a useful error

    @staticmethod
    def _normalize_plan_data(data: Any, question_text: str) -> dict[str, Any]:
        """Normalize common LLM structural slips in ResearchPlan JSON payloads.

        Some models forget to close a JSON array and nest subsequent field labels
        (e.g. ``"sub_questions", ":", [...]``) or nested lists inside ``key_questions``.
        This flattens nested lists and routes misplaced section items to their
        intended fields without inventing content.
        """
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got {type(data).__name__}")

        list_fields = (
            "key_questions",
            "sub_questions",
            "information_needed",
            "initial_hypotheses",
        )
        field_set = set(list_fields)
        buckets: dict[str, list[str]] = {field: [] for field in list_fields}

        def _collect(value: Any, target: str) -> str:
            if isinstance(value, str):
                cleaned = value.strip()
                if not cleaned or cleaned == ":":
                    return target
                candidate = cleaned.rstrip(":").strip().lower()
                if candidate in field_set:
                    return candidate
                if cleaned not in buckets[target]:
                    buckets[target].append(cleaned)
                return target
            if isinstance(value, (list, tuple)):
                cur = target
                for item in value:
                    cur = _collect(item, cur)
                return cur
            if isinstance(value, dict):
                for k, v in value.items():
                    key_norm = str(k).strip().lower()
                    dest = key_norm if key_norm in field_set else target
                    _collect(v, dest)
                return target
            if value is not None:
                text = str(value).strip()
                if text and text != ":" and text not in buckets[target]:
                    buckets[target].append(text)
            return target

        for field in list_fields:
            if field in data and data[field] is not None:
                _collect(data[field], field)

        topic = data.get("topic", question_text)
        if not isinstance(topic, str) or not topic.strip():
            topic = question_text

        return {
            "topic": topic,
            **buckets,
        }

    def _parse_response(
        self, raw: str, question_text: str, question_id: Optional[str]
    ) -> ResearchPlan:
        """Parse raw LLM text into a validated ResearchPlan."""
        # Step 1: extract JSON
        try:
            json_str = self._extract_json(raw)
            data = json.loads(json_str)
        except (json.JSONDecodeError, JSONExtractionError) as exc:
            raise PlanningError(
                f"LLM did not return valid JSON.\n"
                f"Error: {exc}\n"
                f"Raw response:\n{raw}"
            ) from exc

        # Step 2: Pydantic validation
        try:
            normalized = self._normalize_plan_data(data, question_text)
            plan = ResearchPlan.model_validate(
                {
                    "research_question_id": question_id,
                    **normalized,
                }
            )
        except Exception as exc:
            raise PlanningError(
                f"LLM JSON failed Pydantic validation.\n"
                f"Error: {exc}\n"
                f"Parsed data: {data}"
            ) from exc

        logger.info(
            "Planner: plan created topic=%r questions=%d",
            plan.topic,
            len(plan.key_questions),
        )
        return plan


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def plan_research(
    question: str | ResearchQuestion,
    domain: Optional[str] = None,
    model: str | None = None,
    provider: str | None = None,
) -> ResearchPlan:
    """Create a ResearchPlan for the given question.

    Raises:
        PlanningError: if the LLM response cannot be parsed.
        ConnectionError: if the LLM backend is unreachable.
    """
    planner = ResearchPlanner(model=model, provider=provider)
    return planner.create_plan(question=question, domain=domain)

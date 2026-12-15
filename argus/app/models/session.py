"""Session memory data contracts for ARGUS research jobs.

Architectural Guarantees:
  1. Private Agent Workspaces:
     - Planner, Gemini, Groq, Verifier, and Writer each own an isolated workspace.
     - Preliminary thoughts, scratchpads, and unverified candidate claims remain
       strictly contained within the agent's private workspace.
  2. Canonical Shared Evidence Store:
     - Only source-backed evidence (verbatim quotes) and validated claims can be
       promoted to the canonical shared store.
     - Prevents one agent's unevidenced guess from contaminating another agent's
       reasoning or becoming accepted as fact.
  3. Ephemeral In-Memory Lifecycle:
     - All session memory is held in-memory for the duration of the process.
     - Sessions disappear after a server or system restart (stateless by design).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.research import (
    Claim,
    CrossModelReview,
    Evidence,
    Report,
    ResearchPlan,
    ResearchQuestion,
    ResearchResult,
    ResearchTask,
    Source,
    VerificationReport,
)


class AgentWorkspace(BaseModel):
    """Isolated private working space for an individual agent/model role."""

    model_config = ConfigDict(from_attributes=True)

    role: str  # e.g., "planner", "coordinator", "gemini", "groq", "verifier", "writer"
    agent_identity: Optional[str] = None
    assigned_tasks: List[str] = Field(default_factory=list)
    current_status: str = "idle"
    working_notes: List[Dict[str, Any]] = Field(default_factory=list)
    unverified_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    findings_awaiting_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    completed_work: List[Dict[str, Any]] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    relevant_evidence_references: List[str] = Field(default_factory=list)
    model_attribution: Dict[str, Any] = Field(default_factory=dict)
    errors_and_retries: List[Dict[str, Any]] = Field(default_factory=list)
    scratchpad: Dict[str, Any] = Field(default_factory=dict)
    invocations: List[Dict[str, Any]] = Field(default_factory=list)

    def add_note(self, title: str, content: str, **metadata: Any) -> None:
        """Record an internal working note with a UTC timestamp."""
        note = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "title": title,
            "content": content,
            "metadata": metadata,
        }
        self.working_notes.append(note)

    def record_candidate_claim(self, claim_text: str, source_url: Optional[str] = None, **details: Any) -> str:
        """Store a preliminary, unverified claim in private scratch space."""
        candidate_id = str(uuid.uuid4())
        candidate = {
            "id": candidate_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "claim_text": claim_text,
            "source_url": source_url,
            "details": details,
            "verified": False,
        }
        self.unverified_candidates.append(candidate)
        self.findings_awaiting_evidence.append(candidate)
        return candidate_id

    def record_completed_task(self, task_id: str, summary: str, **details: Any) -> None:
        self.completed_work.append({
            "task_id": task_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
            "details": details,
        })
        if task_id not in self.assigned_tasks:
            self.assigned_tasks.append(task_id)

    def record_error(self, task_id: Optional[str], error: str, error_class: Optional[str] = None, retry_count: int = 0) -> None:
        self.errors_and_retries.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task_id": task_id,
            "error": error,
            "error_class": error_class,
            "retry_count": retry_count,
        })


class CanonicalEvidenceStore(BaseModel):
    """Controlled, shared store for verified, source-backed evidence and claims.

    Only empirical sources, verbatim evidence quotes, and evidence-backed claims
    are stored here. Agent hypotheses or model opinions cannot be directly
    injected into this store.
    """

    model_config = ConfigDict(from_attributes=True)

    sources: Dict[str, Source] = Field(default_factory=dict)
    evidence: Dict[str, Evidence] = Field(default_factory=dict)
    claims: Dict[str, Claim] = Field(default_factory=dict)
    published_reports: List[Report] = Field(default_factory=list)

    def publish_source(self, source: Source) -> None:
        """Register a source in the canonical store."""
        if source.id not in self.sources:
            self.sources[source.id] = source

    def publish_evidence(self, ev: Evidence) -> None:
        """Register an evidence extract in the canonical store."""
        if ev.source_id not in self.sources:
            raise ValueError(f"Cannot publish evidence {ev.id}: source {ev.source_id} not registered.")
        if ev.id not in self.evidence:
            self.evidence[ev.id] = ev

    def publish_claim(self, claim: Claim) -> None:
        """Register a factual claim backed by registered evidence."""
        # Ensure all referenced evidence IDs exist
        for eid in claim.evidence_ids:
            if eid not in self.evidence:
                raise ValueError(f"Cannot publish claim {claim.id}: evidence {eid} not registered in canonical store.")
        if claim.id not in self.claims:
            self.claims[claim.id] = claim

    def get_verified_claims(self) -> List[Claim]:
        """Return all claims backed by at least one piece of verbatim evidence."""
        return [
            cl for cl in self.claims.values()
            if any(
                eid in self.evidence and self.evidence[eid].is_verbatim
                for eid in cl.evidence_ids
            )
        ]

    def to_research_result(self, plan_id: str) -> ResearchResult:
        """Export canonical store contents as a ResearchResult artifact."""
        return ResearchResult(
            research_plan_id=plan_id,
            sources=list(self.sources.values()),
            evidence=list(self.evidence.values()),
            claims=list(self.claims.values()),
        )


class ResearchSession(BaseModel):
    """In-memory research session owned by a specific research job.

    NOTE: This session is stored entirely in memory. It disappears after
    a server or process restart.
    """

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: Optional[str] = None
    job_id: Optional[str] = None
    question: Optional[ResearchQuestion] = None
    question_text: str = ""
    research_question: Optional[str] = None
    domain: Optional[str] = None
    plan: Optional[ResearchPlan] = None
    research_plan: Optional[ResearchPlan] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "active"  # "active", "completed", "failed", "cancelled"

    task_ids: List[str] = Field(default_factory=list)
    completed_task_ids: List[str] = Field(default_factory=list)
    unresolved_questions: List[str] = Field(default_factory=list)
    shared_evidence_ids: List[str] = Field(default_factory=list)

    # Private workspaces per agent/role
    workspaces: Dict[str, AgentWorkspace] = Field(default_factory=dict)
    agent_workspaces: Optional[Dict[str, AgentWorkspace]] = None

    execution_events: List[Dict[str, Any]] = Field(default_factory=list)
    session_metadata: Dict[str, Any] = Field(default_factory=dict)

    # Canonical shared store (shared across agents, strictly controlled)
    shared_evidence: CanonicalEvidenceStore = Field(default_factory=CanonicalEvidenceStore)

    # Cross-model advisory reviews
    cross_model_reviews: List[CrossModelReview] = Field(default_factory=list)

    # Verification report
    verification_report: Optional[VerificationReport] = None

    # Final report
    final_report: Optional[Report] = None

    # Resumable pipeline checkpoints (persisted to SQLite session store)
    current_stage: str = "queued"
    discovered_sources: List[Dict[str, Any]] = Field(default_factory=list)
    research_result: Optional[ResearchResult] = None

    def get_workspace(self, role: str) -> AgentWorkspace:
        """Retrieve or create an isolated private workspace for an agent role."""
        role_key = role.lower().strip()
        if role_key not in self.workspaces:
            self.workspaces[role_key] = AgentWorkspace(role=role_key, agent_identity=role_key)
        return self.workspaces[role_key]

    def record_touch(self) -> None:
        """Update last modified timestamp."""
        self.updated_at = datetime.now(timezone.utc)

    def record_event(self, stage: str, message: str, **data: Any) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "message": message,
            "data": data,
        }
        self.execution_events.append(event)
        self.record_touch()

    def register_task(self, task: ResearchTask) -> None:
        if task.id not in self.task_ids:
            self.task_ids.append(task.id)
        task.session_id = self.id
        self.record_touch()

    def complete_task(self, task_id: str) -> None:
        if task_id not in self.completed_task_ids:
            self.completed_task_ids.append(task_id)
        self.record_touch()

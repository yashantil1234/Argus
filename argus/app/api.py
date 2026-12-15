"""Small HTTP API for running the existing ARGUS pipeline locally.

Jobs are deliberately in memory: this keeps the first web integration simple
and means a server restart discards job history.  The research pipeline itself
remains unchanged and continues to use the shared LLM pool.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator

from app.agents.parallel_coordinator import ParallelResearchCoordinator
from app.agents.cross_model_review import CrossModelReviewer
from app.agents.research_planner import ResearchPlanner
from app.agents.verifier import Verifier
from app.agents.writer import ResearchWriter
from app.core.credential_manager import get_credential_manager
from app.core.provider_registry import get_provider_registry
from app.core.session_manager import ResearchSession, get_session_manager
from app.core.session_store import get_session_store
from app.ingestion import ingest
from app.models.research import ModelInvocation, ResearchQuestion, ResearchResult, Source, SourceType
from app.core.llm import LLMResponse, _get_effective_provider, _resolve_model
from app.tools.web_search import fetch_page_content, search_web

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="argus-job")
_jobs: dict[str, "ResearchJob"] = {}
_jobs_lock = threading.RLock()
_upload_root = Path(__file__).resolve().parents[2] / "data" / "uploads"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".html", ".htm"}


def _get_default_routing_providers() -> list[str]:
    effective = _get_effective_provider()
    if effective in {"gemini", "groq"}:
        secondary = "gemini" if effective == "groq" else "groq"
        return [effective, secondary]
    return ["groq", "gemini"]


class RoutingConfig(BaseModel):
    strategy: str = "task_routing"
    providers: list[str] = Field(default_factory=_get_default_routing_providers)
    max_workers: int = Field(default=4, ge=1, le=4)
    cross_model_review: bool = True
    max_reviews: int = Field(default=1, ge=0, le=8)
    preferred_provider: str | None = None
    preferred_model: str | None = None
    routing_policy: str = "round_robin"
    stage_providers: dict[str, str] = Field(default_factory=dict)
    stage_models: dict[str, str] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def validate_providers(cls, value: list[str]) -> list[str]:
        normalized = list(dict.fromkeys(item.lower().strip() for item in value))
        if not normalized or any(item not in {"gemini", "groq"} for item in normalized):
            raise ValueError("Only Gemini and Groq routing providers are allowed.")
        return normalized

    @field_validator("stage_providers")
    @classmethod
    def validate_stage_providers(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for stage, prov in value.items():
            p = prov.lower().strip()
            if p not in {"gemini", "groq"}:
                raise ValueError(f"Unsupported routing provider {prov!r} for stage {stage!r}.")
            cleaned[stage.lower().strip()] = p
        return cleaned


class ResearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=4000)
    domain: str | None = Field(default=None, max_length=200)
    max_web_sources: int = Field(default=2, ge=0, le=8)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)


@dataclass
class ResearchJob:
    id: str
    question: str
    domain: str | None
    max_web_sources: int
    routing: RoutingConfig
    upload_paths: list[Path] = field(default_factory=list)
    status: Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"] = "queued"
    current_stage: str = "queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel_requested: bool = False

    def event(self, stage: str, message: str, **data: Any) -> None:
        self.updated_at = time.time()
        self.current_stage = stage
        self.events.append({"timestamp": self.updated_at, "stage": stage, "message": message, "data": data})

    def public(self, include_result: bool = False) -> dict[str, Any]:
        payload = {
            "id": self.id, "session_id": self.id, "question": self.question, "domain": self.domain,
            "status": self.status, "current_stage": self.current_stage,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "events": self.events, "error": self.error,
        }
        if include_result and self.result is not None:
            payload["result"] = self.result
        return payload

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "current_stage": self.current_stage,
            "question": self.question,
            "domain": self.domain,
            "max_web_sources": self.max_web_sources,
            "routing": self.routing.model_dump(mode="json"),
            "events": self.events,
            "result": self.result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "ResearchJob":
        return cls(
            id=record["id"],
            question=record["question"],
            domain=record.get("domain"),
            max_web_sources=int(record.get("max_web_sources", 2)),
            routing=RoutingConfig.model_validate(record["routing"]),
            status=record["status"],
            current_stage=record.get("current_stage", "queued"),
            created_at=float(record["created_at"]),
            updated_at=float(record["updated_at"]),
            events=list(record.get("events", [])),
            result=record.get("result"),
            error=record.get("error"),
            cancel_requested=bool(record.get("cancel_requested", False)),
        )


def _persist(job: ResearchJob, session: Optional[ResearchSession] = None) -> None:
    """Persist current job and optional session checkpoint to SQLite."""
    try:
        store = get_session_store()
        store.save_job(job.to_record())
        if session is not None:
            session.current_stage = job.current_stage
            session.record_touch()
            store.save_session(session)
    except Exception:
        logger.exception("Failed to persist checkpoint for session %s", job.id)


def _dump(model: Any) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _allowed_upload(filename: str | None) -> bool:
    """Return whether a browser-supplied upload name has an accepted extension."""
    return Path(filename or "").suffix.lower() in ALLOWED_EXTENSIONS


def _make_job(request: ResearchRequest, uploads: list[Path] | None = None) -> ResearchJob:
    job = ResearchJob(id=str(uuid.uuid4()), question=request.question.strip(), domain=request.domain, max_web_sources=request.max_web_sources, routing=request.routing, upload_paths=uploads or [])
    job.event("queued", "Research job queued")
    with _jobs_lock:
        _jobs[job.id] = job
    _persist(job)
    _executor.submit(_run_job, job)
    return job


def _cancelled(job: ResearchJob) -> bool:
    if job.cancel_requested:
        job.status = "cancelled"
        job.event("cancelled", "Research cancellation requested; no further stages will run")
        return True
    return False


def _record_stage_invocation(
    session: Any,
    role: str,
    task_id: str,
    resp: Optional[LLMResponse],
    requested_provider: Optional[str] = None,
    requested_model: Optional[str] = None,
) -> None:
    """Persist structured ModelInvocation provenance into the stage's session workspace."""
    if session is None or resp is None or not hasattr(session, "get_workspace"):
        return
    token_usage = None
    if resp.prompt_tokens is not None or resp.completion_tokens is not None:
        token_usage = {
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
            "finish_reason": resp.finish_reason,
        }
    inv = ModelInvocation(
        session_id=session.id,
        task_id=task_id,
        agent_id=role,
        requested_provider=resp.requested_provider or requested_provider,
        requested_model=resp.requested_model or requested_model,
        actual_provider=str(resp.provider),
        actual_model=resp.model,
        credential_id=resp.credential_id,
        quota_group_id=resp.quota_group_id,
        token_usage=token_usage,
        fallback_used=resp.fallback_used,
        fallback_from=resp.fallback_from,
        retry_count=resp.retries_attempted,
        latency_s=resp.latency_s,
        status="completed" if not resp.truncated else "truncated",
    )
    session.get_workspace(role).invocations.append(inv.model_dump(mode="json"))


def _resolve_stage_routing(routing: RoutingConfig, stage: str, default_index: int = 0) -> tuple[str, Optional[str]]:
    """Resolve provider and optional explicit model for a pipeline stage from RoutingConfig."""
    stage_key = stage.lower().strip()
    provider = (
        routing.stage_providers.get(stage_key)
        or routing.preferred_provider
        or routing.providers[min(default_index, len(routing.providers) - 1)]
    )
    model = routing.stage_models.get(stage_key)
    if not model and routing.preferred_model and routing.preferred_provider == provider:
        model = routing.preferred_model
    return provider, model


def _run_job(job: ResearchJob, resume_session: Optional[ResearchSession] = None) -> None:
    """Execute the existing pipeline in a background worker with SQLite stage checkpoints."""
    job.status = "running"
    session_mgr = get_session_manager()
    if resume_session is not None:
        session = session_mgr.register_session(resume_session)
        session.status = "active"
        session.job_id = job.id
    else:
        session = session_mgr.create_session(question=job.question, session_id=job.id, domain=job.domain)
        session.job_id = job.id
    _persist(job, session)

    try:
        question = session.question or ResearchQuestion(question=job.question, domain=job.domain)
        session.question = question

        # Stage 1: Planning
        if session.plan is not None:
            plan = session.plan
            job.event("planning", "Resumed with existing research plan", resumed=True)
        else:
            planner_provider, planner_model = _resolve_stage_routing(job.routing, "planner", default_index=0)
            job.event("planning", "Generating research plan", provider=planner_provider)
            planner = ResearchPlanner(model=planner_model, provider=planner_provider)
            plan = planner.create_plan(question)
            _record_stage_invocation(session, "planner", f"planner_{job.id[:8]}", planner.last_invocation, planner_provider, planner_model)
            session.plan = plan
            session.research_plan = plan
            _persist(job, session)
        if _cancelled(job):
            session.status = "cancelled"
            _persist(job, session)
            return

        # Stage 2: Discovery
        sources_with_text: list[tuple[Source, str]] = []
        if session.discovered_sources:
            for item in session.discovered_sources:
                sources_with_text.append((Source.model_validate(item["source"]), item["text"]))
            job.event("discovery", "Resumed with existing discovered sources", source_count=len(sources_with_text), resumed=True)
        else:
            job.event("discovery", "Collecting candidate sources")
            for path in job.upload_paths:
                ingested = ingest(path, title=path.stem, url=f"upload://{path.name}")
                if ingested.full_text.strip():
                    sources_with_text.append((ingested.source, ingested.full_text))
            seen_urls: set[str] = set()
            for query in (plan.key_questions or [plan.topic]):
                if len(sources_with_text) >= len(job.upload_paths) + job.max_web_sources:
                    break
                for candidate in search_web(query, max_results=2):
                    url = candidate.get("url", "")
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    text = fetch_page_content(url) or candidate.get("snippet", "")
                    if len(text.strip()) >= 50:
                        sources_with_text.append((Source(url=url, title=candidate.get("title", "Web source"), source_type=SourceType.WEB, page_text=text), text))
                    if len(sources_with_text) >= len(job.upload_paths) + job.max_web_sources:
                        break
            session.discovered_sources = [
                {"source": src.model_dump(mode="json"), "text": txt}
                for src, txt in sources_with_text
            ]
            job.event("discovery", "Source collection complete", source_count=len(sources_with_text), uploaded_count=len(job.upload_paths))
            _persist(job, session)
        if _cancelled(job):
            session.status = "cancelled"
            _persist(job, session)
            return

        # Stage 3: Research & Merge
        if session.research_result is not None:
            research = session.research_result
            job.event("research", "Resumed with existing merged research evidence", source_count=len(research.sources), evidence_count=len(research.evidence), claim_count=len(research.claims), resumed=True)
        else:
            worker_limit = job.routing.max_workers
            job.event("research", "Extracting evidence with parallel research workers", worker_count=min(len(sources_with_text), worker_limit))
            provider_models = {
                provider: (
                    job.routing.preferred_model
                    if (job.routing.preferred_model and job.routing.preferred_provider == provider)
                    else _resolve_model(provider, role="researcher")
                )
                for provider in job.routing.providers
            }
            coordinator = ParallelResearchCoordinator(
                max_workers=worker_limit,
                providers=job.routing.providers,
                provider_models=provider_models,
                routing_policy=job.routing.routing_policy,
            )
            research = coordinator.execute_subtasks(
                plan,
                sources_with_text,
                session=session,
                routing_policy=job.routing.routing_policy,
                preferred_provider=job.routing.preferred_provider,
            )
            session.research_result = research
            job.event("merge", "Evidence merged and deduplicated", source_count=len(research.sources), evidence_count=len(research.evidence), claim_count=len(research.claims))
            _persist(job, session)
        if _cancelled(job):
            session.status = "cancelled"
            _persist(job, session)
            return

        # Stage 4: Cross-Model Review
        if job.routing.cross_model_review:
            if research.cross_model_reviews:
                job.event("review", "Resumed with existing cross-model review", review_count=len(research.cross_model_reviews), resumed=True)
            else:
                job.event("review", "Running advisory cross-model review", review_limit=job.routing.max_reviews)
                research.cross_model_reviews = CrossModelReviewer(job.routing.providers, job.routing.max_reviews).review(research, session=session)
                session.research_result = research
                job.event("review", "Cross-model review complete", review_count=len(research.cross_model_reviews))
                _persist(job, session)

        # Stage 5: Verification
        if session.verification_report is not None:
            verification = session.verification_report
            job.event("verification", "Resumed with existing verification report", verified_count=verification.verified_count, rejected_count=verification.rejected_count, uncertain_count=verification.uncertain_count, resumed=True)
        else:
            verifier_provider, verifier_model = _resolve_stage_routing(
                job.routing, "verifier", default_index=len(job.routing.providers) - 1
            )
            job.event("verification", "Independently verifying extracted claims", provider=verifier_provider)
            verification_workers = min(4, max(1, len(research.claims)))
            verifier = Verifier(model=verifier_model, provider=verifier_provider)
            verification = verifier.verify_research_result(research, max_workers=verification_workers)
            for idx, v_inv in enumerate(verifier.last_invocations, start=1):
                _record_stage_invocation(session, "verifier", f"verifier_{job.id[:8]}_{idx:02d}", v_inv, verifier_provider, verifier_model)
            session.verification_report = verification
            job.event("verification", "Verification complete", verified_count=verification.verified_count, rejected_count=verification.rejected_count, uncertain_count=verification.uncertain_count)
            _persist(job, session)
        if _cancelled(job):
            session.status = "cancelled"
            _persist(job, session)
            return

        # Stage 6: Writing
        if session.final_report is not None:
            report = session.final_report
        else:
            writer_provider, writer_model = _resolve_stage_routing(job.routing, "writer", default_index=0)
            job.event("writing", "Generating grounded final report", provider=writer_provider)
            writer = ResearchWriter(model=writer_model, provider=writer_provider)
            report = writer.write_report(question, research, verification, plan)
            _record_stage_invocation(session, "writer", f"writer_{job.id[:8]}", writer.last_invocation, writer_provider, writer_model)
            session.final_report = report

        job.result = {
            "session_id": session.id,
            "question": _dump(question),
            "plan": _dump(plan),
            "research": _dump(research),
            "verification": _dump(verification),
            "report": _dump(report),
        }
        job.status = "completed"
        session.status = "completed"
        job.event("completed", "Research report is ready")
        _persist(job, session)
    except Exception as exc:
        logger.exception("Research job %s failed (%s)", job.id, type(exc).__name__)
        # Keep details out of the browser; server logs retain the exception context.
        job.status = "failed"
        session.status = "failed"
        job.error = "Research could not be completed. Check the configured LLM provider and server logs."
        job.event("failed", "The pipeline stopped before a report could be produced", error_type=type(exc).__name__)
        _persist(job, session)
    finally:
        for path in job.upload_paths:
            path.unlink(missing_ok=True)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "argus"}


@router.get("/config/public")
def public_config() -> dict[str, Any]:
    cred_mgr = get_credential_manager()
    cred_status = cred_mgr.get_status()
    cred_counts = {p: len(items) for p, items in cred_status.items()}
    configured = [
        {
            "provider": provider,
            "model": _resolve_model(provider),
            "configured": cred_mgr.has_credentials(provider)
            or bool(os.getenv(f"{provider.upper()}_API_KEYS"))
            or bool(os.getenv(f"{provider.upper()}_API_KEY"))
            or (provider == "gemini" and bool(os.getenv("GOOGLE_API_KEY"))),
        }
        for provider in ("gemini", "groq")
    ]
    effective_provider = _get_effective_provider()
    effective_model = _resolve_model(effective_provider)
    return {
        "provider": effective_provider,
        "model": effective_model,
        "parallel_workers": 4,
        "routing": {
            "strategy": "task_routing",
            "providers": configured,
            "max_workers": 4,
            "max_reviews": 1,
            "supported_policies": ["round_robin", "provider_preference", "capacity_aware", "capability_based", "explicit"],
        },
        "credentials": {
            "configured_counts": cred_counts,
        },
        "upload": {"max_bytes": MAX_UPLOAD_BYTES, "extensions": sorted(ALLOWED_EXTENSIONS)},
    }


@router.post("/research", status_code=202)
def start_research(request: ResearchRequest) -> dict[str, Any]:
    return _make_job(request).public()


@router.post("/research/upload", status_code=202)
async def start_research_with_uploads(
    question: str = Form(...), domain: str | None = Form(None), max_web_sources: int = Form(2), cross_model_review: bool = Form(True), files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    try:
        request = ResearchRequest(question=question, domain=domain, max_web_sources=max_web_sources, routing=RoutingConfig(cross_model_review=cross_model_review))
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Invalid research request") from exc
    _upload_root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    try:
        for upload in files:
            suffix = Path(upload.filename or "").suffix.lower()
            if not _allowed_upload(upload.filename):
                raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix or 'unknown'}")
            target = _upload_root / f"{uuid.uuid4()}{suffix}"
            with target.open("wb") as output:
                written = 0
                while chunk := await upload.read(1024 * 1024):
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 10 MB limit")
                    output.write(chunk)
            paths.append(target)
    except Exception:
        for path in paths:
            path.unlink(missing_ok=True)
        raise
    return _make_job(request, paths).public()


def _get_job(job_id: str) -> ResearchJob:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is not None:
        return job
    record = get_session_store().load_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Research job not found")
    restored = ResearchJob.from_record(record)
    with _jobs_lock:
        _jobs[job_id] = restored
    return restored


def _get_session_with_fallback(session_id: str) -> Optional[ResearchSession]:
    session = get_session_manager().get_session(session_id)
    if session is not None:
        return session
    restored = get_session_store().load_session(session_id)
    if restored is not None:
        get_session_manager().register_session(restored)
    return restored


@router.get("/research/{job_id}")
def research_status(job_id: str) -> dict[str, Any]:
    return _get_job(job_id).public(include_result=True)


@router.get("/research/{job_id}/report")
def research_report(job_id: str) -> dict[str, Any]:
    job = _get_job(job_id)
    if job.status != "completed" or job.result is None:
        raise HTTPException(status_code=409, detail="Research report is not ready")
    return job.result


@router.post("/research/{job_id}/cancel")
def cancel_research(job_id: str) -> dict[str, Any]:
    job = _get_job(job_id)
    if job.status in {"completed", "failed", "cancelled"}:
        return job.public()
    job.cancel_requested = True
    job.event("cancelling", "Cancellation will take effect between pipeline stages")
    _persist(job)
    return job.public()


@router.post("/research/{session_id}/resume", status_code=202)
def resume_research(session_id: str) -> dict[str, Any]:
    """Resume an interrupted, failed, or cancelled research session by unique session_id."""
    job = _get_job(session_id)
    if job.status == "completed":
        return job.public(include_result=True)
    if job.status in {"queued", "running"}:
        return job.public()

    session = _get_session_with_fallback(session_id)
    job.status = "queued"
    job.error = None
    job.cancel_requested = False
    job.event("resumed", "Resuming research session from last saved checkpoint", from_stage=job.current_stage)
    _persist(job, session)
    _executor.submit(_run_job, job, session)
    return job.public()


@router.get("/sessions")
def list_sessions(limit: int = 50) -> dict[str, Any]:
    """List persisted research sessions ordered by most recently updated."""
    clamped = max(1, min(limit, 200))
    return {"sessions": get_session_store().list_sessions(limit=clamped)}


@router.get("/research/{job_id}/session")
def research_session(job_id: str) -> dict[str, Any]:
    session = _get_session_with_fallback(job_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Research session not found")
    return {
        "session_id": session.id,
        "job_id": session.job_id,
        "status": session.status,
        "current_stage": session.current_stage,
        "question": session.question_text,
        "domain": session.domain,
        "task_count": len(session.task_ids),
        "completed_task_count": len(session.completed_task_ids),
        "workspaces": list(session.workspaces.keys()),
        "reviews_count": len(session.cross_model_reviews),
        "shared_evidence_count": len(session.shared_evidence.evidence),
        "shared_claims_count": len(session.shared_evidence.claims),
    }

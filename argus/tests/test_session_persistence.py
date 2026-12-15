"""Tests for SQLite session/job persistence and resumable pipelines by session_id."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import api
from app.core.session import get_session_manager, reset_session_manager
from app.core.session_store import SQLiteSessionStore, reset_session_store, set_session_store
from app.models.research import (
    Claim,
    Evidence,
    Report,
    ResearchPlan,
    ResearchQuestion,
    ResearchResult,
    Source,
    SourceType,
    VerificationReport,
)
from app.models.session import ResearchSession
from app.server import app


@pytest.fixture
def temp_store(tmp_path):
    db_file = tmp_path / "test_argus.db"
    store = SQLiteSessionStore(db_path=db_file)
    set_session_store(store)
    reset_session_manager()
    with api._jobs_lock:
        api._jobs.clear()
    yield store
    with api._jobs_lock:
        api._jobs.clear()
    reset_session_manager()
    reset_session_store()


def test_sqlite_store_roundtrip_session_and_job(temp_store):
    session = ResearchSession(
        id="sess-123",
        job_id="sess-123",
        question=ResearchQuestion(id="sess-123", question="How do batteries degrade?"),
        question_text="How do batteries degrade?",
        domain="energy",
        status="failed",
        current_stage="research",
    )
    session.get_workspace("planner").add_note("Plan note", "Checked initial queries")
    temp_store.save_session(session)

    job = api.ResearchJob(
        id="sess-123",
        question="How do batteries degrade?",
        domain="energy",
        max_web_sources=2,
        routing=api.RoutingConfig(),
        status="failed",
        current_stage="research",
        error="Temporary failure",
    )
    job.event("research", "Research done")
    temp_store.save_job(job.to_record())

    loaded_session = temp_store.load_session("sess-123")
    assert loaded_session is not None
    assert loaded_session.id == "sess-123"
    assert loaded_session.current_stage == "research"
    assert loaded_session.get_workspace("planner").working_notes[0]["title"] == "Plan note"

    loaded_job = temp_store.load_job("sess-123")
    assert loaded_job is not None
    assert loaded_job["status"] == "failed"
    assert loaded_job["current_stage"] == "research"

    listed = temp_store.list_sessions()
    assert len(listed) == 1
    assert listed[0]["session_id"] == "sess-123"


def test_mark_interrupted_jobs_only_updates_unfinished(temp_store):
    for sid, status in [("s-run", "running"), ("s-q", "queued"), ("s-done", "completed")]:
        sess = ResearchSession(id=sid, job_id=sid, question_text="Q", status="active" if status != "completed" else "completed")
        temp_store.save_session(sess)
        job = api.ResearchJob(id=sid, question="Q?", domain=None, max_web_sources=1, routing=api.RoutingConfig(), status=status)
        temp_store.save_job(job.to_record())

    changed = temp_store.mark_interrupted_jobs()
    assert changed == 2
    assert temp_store.load_job("s-run")["status"] == "interrupted"
    assert temp_store.load_job("s-q")["status"] == "interrupted"
    assert temp_store.load_job("s-done")["status"] == "completed"


def test_resume_session_after_restart_skips_completed_stages(temp_store):
    sid = "resume-sess-001"
    question = ResearchQuestion(id=sid, question="What causes aurora borealis?")
    plan = ResearchPlan(
        research_question_id=sid,
        topic="Aurora borealis",
        key_questions=["How does solar wind interact with the magnetosphere?"],
    )
    src = Source(id="src-1", url="https://example.com/aurora", title="Aurora Science", source_type=SourceType.WEB)
    ev = Evidence(id="ev-1", source_id="src-1", quote="Charged solar particles collide with atmospheric gases.", is_verbatim=True)
    claim = Claim(id="cl-1", claim_text="Solar wind particles excite atmospheric gases to produce auroras.", evidence_ids=["ev-1"])
    research_res = ResearchResult(research_plan_id=sid, sources=[src], evidence=[ev], claims=[claim])

    # Pre-populate SQLite as if server crashed/failed right after research & merge
    saved_session = ResearchSession(
        id=sid,
        job_id=sid,
        question=question,
        question_text=question.question,
        status="interrupted",
        current_stage="merge",
        plan=plan,
        research_plan=plan,
        discovered_sources=[{"source": src.model_dump(mode="json"), "text": "Charged solar particles collide with atmospheric gases."}],
        research_result=research_res,
    )
    temp_store.save_session(saved_session)

    saved_job = api.ResearchJob(
        id=sid,
        question=question.question,
        domain=None,
        max_web_sources=1,
        routing=api.RoutingConfig(cross_model_review=False),
        status="interrupted",
        current_stage="merge",
    )
    temp_store.save_job(saved_job.to_record())

    # Simulate cold start: nothing in memory
    assert sid not in api._jobs
    assert get_session_manager().get_session(sid) is None

    mock_verification = VerificationReport(
        research_result_id=research_res.id,
        total_claims=1,
        verified_count=1,
        rejected_count=0,
        uncertain_count=0,
    )
    mock_report = Report(
        research_question_id=sid,
        content="# Aurora Borealis Report\nSolar wind particles excite atmospheric gases.",
        claim_ids=["cl-1"],
        source_ids=["src-1"],
    )

    # 1. Status & session lookup work across restart from SQLite
    resp_list = api.list_sessions()
    assert resp_list["sessions"][0]["session_id"] == sid

    resp_sess = api.research_session(sid)
    assert resp_sess["current_stage"] == "merge"

    # 2. Resume skips planner, discovery, and coordinator, and runs verifier + writer
    with patch("app.api.ResearchPlanner") as mock_planner_cls, \
         patch("app.api.ParallelResearchCoordinator") as mock_coord_cls, \
         patch("app.api.Verifier") as mock_verifier_cls, \
         patch("app.api.ResearchWriter") as mock_writer_cls:
        mock_verifier_inst = MagicMock()
        mock_verifier_inst.last_invocations = []
        mock_verifier_inst.verify_research_result.return_value = mock_verification
        mock_verifier_cls.return_value = mock_verifier_inst

        mock_writer_inst = MagicMock()
        mock_writer_inst.last_invocation = None
        mock_writer_inst.write_report.return_value = mock_report
        mock_writer_cls.return_value = mock_writer_inst

        resume_resp = api.resume_research(sid)
        assert resume_resp["status"] in {"queued", "running"}

        # Wait briefly for background thread completion
        for _ in range(50):
            status_resp = api.research_status(sid)
            if status_resp["status"] == "completed":
                break
            time.sleep(0.05)

        final_data = api.research_status(sid)
        assert final_data["status"] == "completed"
        assert "Aurora Borealis Report" in final_data["result"]["report"]["content"]

        mock_planner_cls.assert_not_called()
        mock_coord_cls.assert_not_called()
        mock_verifier_inst.verify_research_result.assert_called_once()
        mock_writer_inst.write_report.assert_called_once()

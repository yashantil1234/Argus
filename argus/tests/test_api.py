"""API handler contract tests without a live provider or background worker."""
import pytest
from pydantic import ValidationError

from app import api


def _prevent_background_execution(monkeypatch):
    monkeypatch.setattr(api._executor, "submit", lambda *args, **kwargs: None)


def test_health_and_public_config_do_not_expose_secrets():
    assert api.health()["status"] == "ok"
    body = api.public_config()
    assert "provider" in body
    assert "key" not in " ".join(body).lower()


def test_research_request_is_validated_and_creates_stable_job(monkeypatch):
    _prevent_background_execution(monkeypatch)
    with pytest.raises(ValidationError):
        api.ResearchRequest(question="no")
    job = api.start_research(api.ResearchRequest(question="What evidence supports this question?"))
    assert job["id"]
    assert api.research_status(job["id"])["id"] == job["id"]


def test_upload_rejects_unsupported_file_type(monkeypatch):
    _prevent_background_execution(monkeypatch)
    assert api._allowed_upload("document.pdf")
    assert api._allowed_upload("notes.HTML")
    assert not api._allowed_upload("unsafe.exe")

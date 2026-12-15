"""In-Memory Session Manager for ARGUS Research Sessions.

IMPORTANT LIFECYCLE NOTICE:
  All session memory is maintained strictly in-memory during process runtime.
  Sessions and workspace scratchpads DISAPPEAR upon server or system restart.
  Permanent research artifacts (reports, datasets, benchmark results) should
  be persisted explicitly to disk.

Key Features:
  1. Isolated Workspaces: Separate private memory spaces for planner, gemini,
     groq, verifier, and writer.
  2. Canonical Shared Evidence: Controlled store for source-backed findings.
  3. Thread-Safe Session Management: Safe across concurrent workers and API endpoints.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Optional, Union

from app.models.research import ResearchQuestion
from app.models.session import AgentWorkspace, CanonicalEvidenceStore, ResearchSession

logger = logging.getLogger(__name__)


class SessionManager:
    """Thread-safe in-memory registry of active ResearchSession instances."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, ResearchSession] = {}

    def create_session(
        self,
        question: Union[ResearchQuestion, str],
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
    ) -> ResearchSession:
        """Create and register a new ResearchSession.

        Initializes standard workspaces for:
          - 'planner': Planning notes, hypotheses, and queries
          - 'gemini': Gemini worker private scratchpad and candidate extractions
          - 'groq': Groq worker private scratchpad and candidate extractions
          - 'verifier': Verification notes, check logs, and audit records
          - 'writer': Report synthesis outline and draft sections
        """
        if isinstance(question, ResearchQuestion):
            q_obj = question
            q_text = question.question
            q_domain = question.domain or domain
        else:
            q_text = str(question).strip()
            q_domain = domain
            q_obj = ResearchQuestion(question=q_text, domain=q_domain)

        with self._lock:
            sid = session_id or str(q_obj.id)
            session = ResearchSession(
                id=sid,
                question=q_obj,
                question_text=q_text,
                domain=q_domain,
            )
            # Pre-initialize standard workspaces
            for role in (
                "planner",
                "coordinator",
                "researcher",
                "gemini",
                "groq",
                "merger",
                "reviewer",
                "verifier",
                "writer",
            ):
                session.get_workspace(role)

            self._sessions[session.id] = session
            logger.info("[SessionManager] Created in-memory session '%s' (topic: %s)", session.id, q_text[:50])
            return session

    def get_session(self, session_id: str) -> Optional[ResearchSession]:
        """Retrieve an active research session by ID."""
        with self._lock:
            return self._sessions.get(session_id)

    def register_session(self, session: ResearchSession) -> ResearchSession:
        """Register an existing or restored ResearchSession in memory."""
        with self._lock:
            self._sessions[session.id] = session
            return session

    def list_sessions(self) -> List[ResearchSession]:
        """Return a snapshot list of all active sessions."""
        with self._lock:
            return list(self._sessions.values())

    def delete_session(self, session_id: str) -> bool:
        """Remove a session from memory."""
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                logger.info("[SessionManager] Deleted session '%s'", session_id)
                return True
            return False

    def clear_all(self) -> None:
        """Clear all active sessions (used primarily in test teardown)."""
        with self._lock:
            self._sessions.clear()


# ---------------------------------------------------------------------------
# Global Singleton Accessor
# ---------------------------------------------------------------------------

_GLOBAL_SESSION_MANAGER: Optional[SessionManager] = None
_GLOBAL_SESSION_LOCK = threading.Lock()


def get_session_manager() -> SessionManager:
    """Retrieve the global SessionManager singleton."""
    global _GLOBAL_SESSION_MANAGER
    if _GLOBAL_SESSION_MANAGER is None:
        with _GLOBAL_SESSION_LOCK:
            if _GLOBAL_SESSION_MANAGER is None:
                _GLOBAL_SESSION_MANAGER = SessionManager()
    return _GLOBAL_SESSION_MANAGER


def reset_session_manager() -> None:
    """Reset the global SessionManager (clearing all in-memory sessions)."""
    global _GLOBAL_SESSION_MANAGER
    if _GLOBAL_SESSION_MANAGER is not None:
        _GLOBAL_SESSION_MANAGER.clear_all()

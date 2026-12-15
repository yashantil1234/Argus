"""Session Manager module for ARGUS Research Sessions (Phase 7).

Provides unified access to ResearchSession lifecycle and agent workspaces.
"""

from __future__ import annotations

from app.core.session import (
    SessionManager,
    get_session_manager,
    reset_session_manager,
)
from app.models.session import (
    AgentWorkspace,
    CanonicalEvidenceStore,
    ResearchSession,
)

__all__ = [
    "SessionManager",
    "get_session_manager",
    "reset_session_manager",
    "ResearchSession",
    "AgentWorkspace",
    "CanonicalEvidenceStore",
]

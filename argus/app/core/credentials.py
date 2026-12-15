"""Credential Pool module (re-exported from credential_manager for backwards compatibility)."""

from __future__ import annotations

from app.core.credential_manager import (
    Credential,
    CredentialManager,
    CredentialPool,
    CredentialStatus,
    QuotaGroup,
    SelectionStrategy,
    get_credential_manager,
    get_credential_pool,
    mask_key,
    reset_credential_manager,
    reset_credential_pool,
)

__all__ = [
    "Credential",
    "CredentialManager",
    "CredentialPool",
    "CredentialStatus",
    "QuotaGroup",
    "SelectionStrategy",
    "get_credential_manager",
    "get_credential_pool",
    "reset_credential_manager",
    "reset_credential_pool",
    "mask_key",
]

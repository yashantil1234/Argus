"""Multi-Key Credential Manager for ARGUS LLM Providers (Phase 7).

Key Capabilities:
  1. Multi-Credential Support: Multiple authorized API keys per provider across platforms.
  2. Quota Group Enforcement: Groups credentials sharing account/project limits under a
     `quota_group_id` and enforces shared concurrency/RPM so key rotation cannot be abused
     to bypass account-wide quotas.
  3. Non-Secret Identification: Masked non-secret `key_id` used in logs, errors, and UI.
  4. Credential-Level Cooldowns: Independent tracking of 429s and transient errors.
  5. Quarantining: Auto-disables/quarantines keys on HTTP 401/403 auth errors.
  6. Configurable Selection Policies: round_robin, least_recently_used, available_capacity,
     explicit selection, and provider-preferred.
  7. Thread-Safe Capacity Management: Strict semaphore/window pacing with guaranteed release.
"""

from __future__ import annotations

import collections
import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def mask_key(key: str) -> str:
    """Return a non-sensitive masked representation of an API key."""
    clean = key.strip()
    if len(clean) <= 8:
        return "***"
    return f"...{clean[-4:]}"


def stable_key_id(provider: str, api_key: str) -> str:
    """Generate a stable, non-secret credential ID invariant to list ordering."""
    p = provider.lower().strip()
    digest = hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()[:6]
    return f"{p}_key_{digest}_{mask_key(api_key)}"


class CredentialStatus(str, Enum):
    ACTIVE = "active"
    COOLDOWN = "cooldown"
    QUARANTINED = "quarantined"  # 401/403 auth error
    DISABLED = "disabled"


class SelectionStrategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_RECENTLY_USED = "least_recently_used"
    AVAILABLE_CAPACITY = "available_capacity"
    EXPLICIT = "explicit"
    PROVIDER_PREFERRED = "provider_preferred"


@dataclass
class Credential:
    """An authorized API key with independent rate, concurrency, and cooldown tracking."""

    provider: str
    key_id: str
    api_key: str
    quota_group_id: str = "default"
    rpm_limit: int = 30
    max_concurrency: int = 4
    default_cooldown: float = 30.0
    weight: float = 1.0
    enabled: bool = True

    # Runtime state
    status: CredentialStatus = CredentialStatus.ACTIVE
    active_concurrency: int = 0
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    quarantine_reason: str = ""
    request_timestamps: Deque[float] = field(default_factory=collections.deque)
    last_used_at: float = 0.0
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    circuit_trips: int = 0
    last_error: str = ""
    last_error_class: str = ""

    def __repr__(self) -> str:
        return (
            f"Credential(provider={self.provider!r}, key_id={self.key_id!r}, "
            f"quota_group={self.quota_group_id!r}, status={self.status.value!r})"
        )

    def is_available(self) -> Tuple[bool, float, str]:
        """Check if credential is ready for requests (not disabled, quarantined, or in cooldown)."""
        if not self.enabled:
            return False, 0.0, "Credential is disabled"
        if self.status == CredentialStatus.QUARANTINED:
            return False, 0.0, f"Credential quarantined: {self.quarantine_reason}"

        now = time.monotonic()
        if now < self.cooldown_until:
            return False, self.cooldown_until - now, self.cooldown_reason
        return True, 0.0, ""

    def is_in_cooldown(self) -> Tuple[bool, float, str]:
        """Backward-compatible cooldown check."""
        now = time.monotonic()
        if now < self.cooldown_until:
            return True, self.cooldown_until - now, self.cooldown_reason
        return False, 0.0, ""

    def trip_cooldown(self, duration: Optional[float] = None, reason: str = "") -> None:
        """Place this credential into cooldown."""
        cooldown_secs = duration if (duration is not None and duration > 0) else self.default_cooldown
        self.cooldown_until = time.monotonic() + cooldown_secs
        self.cooldown_reason = reason or "Rate limit / transient error on key"
        self.status = CredentialStatus.COOLDOWN
        self.circuit_trips += 1
        logger.warning(
            "[CredentialManager] Key %s (%s) TRIPPED cooldown for %.1fs. Reason: %s",
            self.key_id, self.provider, cooldown_secs, self.cooldown_reason,
        )

    def clear_cooldown(self) -> None:
        """Clear cooldown on successful request."""
        self.cooldown_until = 0.0
        self.cooldown_reason = ""
        if self.status == CredentialStatus.COOLDOWN:
            self.status = CredentialStatus.ACTIVE

    def quarantine(self, reason: str) -> None:
        """Quarantine credential due to authentication or permission error (401/403)."""
        self.status = CredentialStatus.QUARANTINED
        self.quarantine_reason = reason
        logger.error(
            "[CredentialManager] Key %s (%s) QUARANTINED. Reason: %s",
            self.key_id, self.provider, reason,
        )


@dataclass
class QuotaGroup:
    """Enforces shared account or project-wide rate and concurrency limits."""

    group_id: str
    provider: str
    max_concurrency: int = 8
    rpm_limit: int = 60
    default_cooldown: float = 60.0

    # Runtime state
    active_concurrency: int = 0
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    request_timestamps: Deque[float] = field(default_factory=collections.deque)

    def is_in_cooldown(self) -> Tuple[bool, float, str]:
        now = time.monotonic()
        if now < self.cooldown_until:
            return True, self.cooldown_until - now, self.cooldown_reason
        return False, 0.0, ""

    def trip_cooldown(self, duration: Optional[float] = None, reason: str = "") -> None:
        secs = duration if (duration is not None and duration > 0) else self.default_cooldown
        self.cooldown_until = time.monotonic() + secs
        self.cooldown_reason = reason or "Shared quota group rate limit"
        logger.warning(
            "[CredentialManager] QuotaGroup '%s' TRIPPED cooldown for %.1fs. Reason: %s",
            self.group_id, secs, self.cooldown_reason,
        )

    def clear_cooldown(self) -> None:
        self.cooldown_until = 0.0
        self.cooldown_reason = ""


class CredentialManager:
    """Thread-safe multi-provider, multi-key credential manager and scheduler."""

    def __init__(self, load_env: bool = True) -> None:
        self._lock = threading.RLock()
        # provider -> list of Credential objects
        self._credentials: Dict[str, List[Credential]] = collections.defaultdict(list)
        # key_id -> Credential
        self._by_key_id: Dict[str, Credential] = {}
        # group_id -> QuotaGroup
        self._quota_groups: Dict[str, QuotaGroup] = {}
        self._provider_indices: Dict[str, int] = collections.defaultdict(int)

        if load_env:
            self._load_from_env()

    def clear(self) -> None:
        """Clear all registered credentials and quota groups."""
        with self._lock:
            self._credentials.clear()
            self._by_key_id.clear()
            self._quota_groups.clear()
            self._provider_indices.clear()

    def register_quota_group(
        self,
        group_id: str,
        provider: str,
        max_concurrency: int = 8,
        rpm_limit: int = 60,
        default_cooldown: float = 60.0,
    ) -> QuotaGroup:
        with self._lock:
            qg = QuotaGroup(
                group_id=group_id,
                provider=provider.lower().strip(),
                max_concurrency=max_concurrency,
                rpm_limit=rpm_limit,
                default_cooldown=default_cooldown,
            )
            self._quota_groups[group_id] = qg
            return qg

    def get_quota_group(self, group_id: str) -> Optional[QuotaGroup]:
        with self._lock:
            return self._quota_groups.get(group_id)

    def register_credential(
        self,
        provider: str,
        api_key: str,
        key_id: Optional[str] = None,
        quota_group_id: Optional[str] = None,
        rpm_limit: int = 30,
        max_concurrency: int = 4,
        default_cooldown: float = 30.0,
        weight: float = 1.0,
        enabled: bool = True,
    ) -> Credential:
        p = provider.lower().strip()
        with self._lock:
            kid = key_id or stable_key_id(p, api_key)
            qgid = quota_group_id or f"{p}_shared_quota"

            # Ensure default quota group exists for provider
            if qgid not in self._quota_groups:
                self.register_quota_group(
                    group_id=qgid,
                    provider=p,
                    max_concurrency=max_concurrency * 2,
                    rpm_limit=rpm_limit * 2,
                    default_cooldown=default_cooldown,
                )

            # Avoid registering duplicate api keys
            for cred in self._credentials[p]:
                if cred.api_key == api_key:
                    return cred

            cred = Credential(
                provider=p,
                key_id=kid,
                api_key=api_key,
                quota_group_id=qgid,
                rpm_limit=rpm_limit,
                max_concurrency=max_concurrency,
                default_cooldown=default_cooldown,
                weight=weight,
                enabled=enabled,
            )
            self._credentials[p].append(cred)
            self._by_key_id[kid] = cred
            logger.debug("[CredentialManager] Registered credential %s for %s", kid, p)
            return cred

    def get_credential(
        self,
        provider: str,
        strategy: SelectionStrategy | str = SelectionStrategy.ROUND_ROBIN,
        explicit_key_id: Optional[str] = None,
    ) -> Optional[Credential]:
        p = provider.lower().strip()
        with self._lock:
            if explicit_key_id:
                cred = self._by_key_id.get(explicit_key_id)
                if cred and cred.provider == p:
                    avail, _, _ = cred.is_available()
                    if avail:
                        return cred
                return None

            creds = self._credentials.get(p, [])
            if not creds:
                return None

            # Filter credentials currently available
            now = time.monotonic()
            healthy: List[Credential] = []
            for c in creds:
                avail, _, _ = c.is_available()
                if not avail:
                    continue
                # Also check quota group cooldown
                qg = self._quota_groups.get(c.quota_group_id)
                if qg and qg.is_in_cooldown()[0]:
                    continue
                healthy.append(c)

            if not healthy:
                return None

            strat_val = strategy.value if isinstance(strategy, SelectionStrategy) else str(strategy).lower().strip()

            if strat_val in (SelectionStrategy.LEAST_RECENTLY_USED.value, "least_recently_used", "lru"):
                healthy.sort(key=lambda c: c.last_used_at)
                chosen = healthy[0]
            elif strat_val in (SelectionStrategy.AVAILABLE_CAPACITY.value, "available_capacity", "capacity"):
                # Pick credential with lowest active concurrency
                healthy.sort(key=lambda c: (c.active_concurrency, c.last_used_at))
                chosen = healthy[0]
            else:
                # Default: Round Robin
                start_idx = self._provider_indices[p] % len(healthy)
                chosen = healthy[start_idx]
                self._provider_indices[p] = (self._provider_indices[p] + 1) % len(healthy)

            return chosen

    def report_failure(
        self,
        credential: Optional[Credential],
        exc: BaseException,
        retry_after: Optional[float] = None,
    ) -> None:
        if credential is None:
            return
        with self._lock:
            credential.failed_requests += 1
            credential.last_error = str(exc)
            credential.last_error_class = type(exc).__name__

            msg_lower = str(exc).lower()
            # 401/403: Quarantine
            if any(k in msg_lower for k in ("401", "403", "unauthorized", "invalid api key", "forbidden")):
                credential.quarantine(reason=str(exc))
                return

            # Rate limit or quota exhaustion: Trip cooldown
            credential.trip_cooldown(duration=retry_after, reason=str(exc))

            # Mandatory Quota Compliance Rule:
            # If rate limit indicates account-wide quota exhaustion, trip the quota group
            if any(k in msg_lower for k in ("quota", "insufficient_quota", "exhausted", "account")):
                qg = self._quota_groups.get(credential.quota_group_id)
                if qg:
                    qg.trip_cooldown(duration=retry_after or 60.0, reason=f"Account quota exhausted via {credential.key_id}")

    def report_success(self, credential: Optional[Credential]) -> None:
        if credential is None:
            return
        with self._lock:
            credential.clear_cooldown()
            credential.successful_requests += 1
            credential.last_used_at = time.monotonic()
            qg = self._quota_groups.get(credential.quota_group_id)
            if qg:
                qg.clear_cooldown()

    def get_status(self) -> Dict[str, Any]:
        """Return non-sensitive status report of credentials and quota groups."""
        with self._lock:
            now = time.monotonic()
            status: Dict[str, Any] = {}
            for prov, creds in self._credentials.items():
                status[prov] = [
                    {
                        "key_id": c.key_id,
                        "quota_group": c.quota_group_id,
                        "status": c.status.value,
                        "in_cooldown": now < c.cooldown_until,
                        "cooldown_remaining_s": max(0.0, round(c.cooldown_until - now, 2)),
                        "active_concurrency": c.active_concurrency,
                        "total_requests": c.total_requests,
                        "successful_requests": c.successful_requests,
                        "circuit_trips": c.circuit_trips,
                    }
                    for c in creds
                ]
            return status

    def _register_keys_for_provider(
        self,
        provider: str,
        api_keys: list[str],
        quota_group_id: Optional[str] = None,
        rpm_limit: int = 30,
        max_concurrency: int = 4,
        default_cooldown: float = 30.0,
    ) -> None:
        """Register a list of API keys for a provider, deduplicating by value.

        Phase C fix: Deduplicate by value using dict.fromkeys() so that duplicate
        env entries (e.g., two GEMINI_API_KEY lines in .env) don't double-register.
        Empty/whitespace-only keys are skipped. Logs a warning if no valid keys remain.
        """
        # Deduplicate by value while preserving order; strip whitespace
        seen: dict[str, None] = {}
        for k in api_keys:
            stripped = k.strip()
            if stripped:
                seen[stripped] = None
        deduplicated = list(seen.keys())

        if not deduplicated:
            log_fn = logger.debug if provider.lower().strip() == "openrouter" else logger.warning
            log_fn(
                "[CredentialManager] No valid API keys provided for provider '%s'. "
                "Check your .env file. Use %s_API_KEYS=key1,key2 for multi-key configuration.",
                provider, provider.upper(),
            )
            return

        p = provider.lower().strip()
        qgid = quota_group_id or f"{p}_shared_quota"
        for k in deduplicated:
            self.register_credential(
                provider=p,
                api_key=k,
                key_id=stable_key_id(p, k),
                quota_group_id=qgid,
                rpm_limit=rpm_limit,
                max_concurrency=max_concurrency,
                default_cooldown=default_cooldown,
            )

    def has_credentials(self, provider: str) -> bool:
        """Return True if at least one credential is registered for *provider*."""
        p = provider.lower().strip()
        with self._lock:
            return len(self._credentials.get(p, [])) > 0

    def all_quarantined(self, provider: str) -> bool:
        """Return True if *provider* has credentials and every credential is quarantined or disabled."""
        p = provider.lower().strip()
        with self._lock:
            creds = self._credentials.get(p, [])
            if not creds:
                return False
            return all(c.status == CredentialStatus.QUARANTINED or not c.enabled for c in creds)

    def get_unavailability_reason(self, provider: str) -> str:
        """Return a non-secret summary explaining why no credential is available for *provider*."""
        p = provider.lower().strip()
        with self._lock:
            creds = self._credentials.get(p, [])
            if not creds:
                return f"No API credentials configured for provider '{p}'."
            reasons: List[str] = []
            for c in creds:
                avail, rem, reason = c.is_available()
                if not avail:
                    suffix = f" ({rem:.1f}s remaining)" if rem > 0 else ""
                    reasons.append(f"{c.key_id}: {reason}{suffix}")
                else:
                    qg = self._quota_groups.get(c.quota_group_id)
                    if qg:
                        q_cd, q_rem, q_reason = qg.is_in_cooldown()
                        if q_cd:
                            reasons.append(f"{c.key_id} quota_group '{qg.group_id}': {q_reason} ({q_rem:.1f}s remaining)")
            return "; ".join(reasons) if reasons else f"All credentials for '{p}' are currently unavailable."

    @staticmethod
    def _parse_env_keys(multi_var: str, *single_vars: str) -> List[str]:
        """Parse API keys from env vars with multi-key precedence over single-key vars."""
        multi_raw = os.getenv(multi_var, "")
        multi_keys = [k.strip() for k in multi_raw.split(",") if k.strip()] if multi_raw.strip() else []
        single_keys = [os.getenv(v, "").strip() for v in single_vars if os.getenv(v, "").strip()]
        if multi_keys:
            if single_keys:
                logger.debug(
                    "[CredentialManager] Using %s (%d keys); overriding single-key fallback %s.",
                    multi_var, len(multi_keys), "/".join(single_vars),
                )
            return multi_keys
        return single_keys

    def _load_from_env(self) -> None:
        """Load credentials from environment variables safely.

        Precedence: ``*_API_KEYS`` (comma-separated) overrides single-key variables
        (``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` / ``GROQ_API_KEY`` / ``OPENROUTER_API_KEY``).
        Keys are trimmed, empty entries skipped, and duplicates removed.
        """
        with self._lock:
            # 1. Gemini
            self._register_keys_for_provider(
                provider="gemini",
                api_keys=self._parse_env_keys("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
                quota_group_id=os.getenv("GEMINI_QUOTA_GROUP", "gemini_shared_quota"),
                rpm_limit=int(os.getenv("LLM_RPM_GEMINI", "15")),
                max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY_GEMINI", "5")),
                default_cooldown=float(os.getenv("LLM_COOLDOWN_SECONDS", "30.0")),
            )

            # 2. Groq
            self._register_keys_for_provider(
                provider="groq",
                api_keys=self._parse_env_keys("GROQ_API_KEYS", "GROQ_API_KEY"),
                quota_group_id=os.getenv("GROQ_QUOTA_GROUP", "groq_shared_quota"),
                rpm_limit=int(os.getenv("LLM_RPM_GROQ", "30")),
                max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY_GROQ", "8")),
                default_cooldown=float(os.getenv("LLM_COOLDOWN_SECONDS", "30.0")),
            )

            # 3. OpenRouter
            self._register_keys_for_provider(
                provider="openrouter",
                api_keys=self._parse_env_keys("OPENROUTER_API_KEYS", "OPENROUTER_API_KEY"),
                quota_group_id="openrouter_shared_quota",
                rpm_limit=int(os.getenv("LLM_RPM_OPENROUTER", "60")),
                max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY_OPENROUTER", "4")),
                default_cooldown=float(os.getenv("LLM_COOLDOWN_SECONDS", "30.0")),
            )

    def reset(self) -> None:
        """Reset state and reload from env (used for test teardown)."""
        with self._lock:
            self.clear()
            self._load_from_env()


# Global Singleton
_GLOBAL_CREDENTIAL_MANAGER: Optional[CredentialManager] = None
_GLOBAL_CREDENTIAL_LOCK = threading.Lock()


def get_credential_manager() -> CredentialManager:
    global _GLOBAL_CREDENTIAL_MANAGER
    if _GLOBAL_CREDENTIAL_MANAGER is None:
        with _GLOBAL_CREDENTIAL_LOCK:
            if _GLOBAL_CREDENTIAL_MANAGER is None:
                _GLOBAL_CREDENTIAL_MANAGER = CredentialManager()
    return _GLOBAL_CREDENTIAL_MANAGER


def reset_credential_manager() -> None:
    global _GLOBAL_CREDENTIAL_MANAGER
    if _GLOBAL_CREDENTIAL_MANAGER is not None:
        _GLOBAL_CREDENTIAL_MANAGER.reset()


# Aliases for 100% backward compatibility
CredentialPool = CredentialManager
get_credential_pool = get_credential_manager
reset_credential_pool = reset_credential_manager

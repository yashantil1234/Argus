"""LLM abstraction layer for ARGUS.

Provides a unified ``ask_llm()`` / ``ask_llm_with_meta()`` interface that routes
to the configured backend. Switch providers by setting ``LLM_PROVIDER`` in .env —
agents never change.

Supported Providers:
    - Groq (groq.com)         ← Fast inference, generous free tier (default cloud alternative)
    - Google Gemini            ← Google Gemini API via official OpenAI-compatible endpoint
    - Ollama                   ← Local offline inference (default offline fallback)
    - OpenRouter               ← Optional legacy cloud aggregator
    - xAI Grok                 ← Optional legacy cloud endpoint

Architecture:
    ask_llm(prompt, model=None, role=None)
        └── ask_llm_with_meta()
                ├── Optional Disk Cache (LLM_CACHE=true / ARGUS_CACHE_DIR)
                ├── _execute_with_retry()  ← Retries transient errors (429/503/timeout) with backoff
                └── _call_with_fallback()  ← Falls back to LLM_FALLBACK_PROVIDER only after retries exhaust
                        ├── OpenAICompatibleClient
                        │       ├── GroqClient
                        │       ├── GeminiClient
                        │       ├── OpenRouterClient
                        │       └── GrokClient (legacy xAI)
                        └── OllamaClient (native REST / options control)

Fallback Policy:
    1. Primary provider is attempted with exponential backoff (honoring Retry-After).
    2. If primary encounters transient errors (429 rate limit, 503, network timeout)
       and retries are exhausted, fallback provider is attempted.
    3. Authentication errors (401, invalid API keys) FAIL FAST — never trigger fallback.
    4. STRICT_LLM=true disables fallback — mandatory for scientific benchmark runs.

Provenance Tracking:
    LLMResponse records: text, provider, model, model_version, prompt_tokens,
    completion_tokens, total_tokens, temperature, latency_s, fallback_used,
    fallback_from, and retries_attempted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment, misc]

_PACKAGE_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
if _PACKAGE_ENV_FILE.exists():
    load_dotenv(_PACKAGE_ENV_FILE)
else:
    load_dotenv()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider Enum
# ---------------------------------------------------------------------------

class LLMProvider(str, Enum):
    GROQ = "groq"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"
    GROK = "grok"  # legacy xAI alias


# ---------------------------------------------------------------------------
# Effective Provider Resolution (Phase B)
# ---------------------------------------------------------------------------

def _get_effective_provider() -> str:
    """Resolve the active LLM provider from environment variables.

    Resolution priority:
      1. ``LLM_PROVIDER`` (canonical env var)
      2. ``DEFAULT_LLM_PROVIDER`` (backward-compatible alias)
      3. Default: ``ollama`` (offline local default when neither is configured)

    Rules:
      - If BOTH are set with DIFFERENT values: logs a WARNING and uses LLM_PROVIDER.
      - Validates against ProviderRegistry and LLMProvider.
      - Never silently falls back to ollama when an invalid/unsupported provider is given.
    """
    llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    default_provider = os.getenv("DEFAULT_LLM_PROVIDER", "").strip().lower()

    from app.core.provider_registry import get_provider_registry
    registry = get_provider_registry()
    valid_providers = set(registry.list_supported_provider_names()) | {item.value for item in LLMProvider}

    if llm_provider and default_provider:
        if llm_provider != default_provider:
            logger.warning(
                "Both LLM_PROVIDER=%r and DEFAULT_LLM_PROVIDER=%r are set with conflicting values. "
                "Using LLM_PROVIDER=%r.",
                llm_provider, default_provider, llm_provider,
            )
        provider = llm_provider
    elif llm_provider:
        provider = llm_provider
    elif default_provider:
        provider = default_provider
    else:
        provider = LLMProvider.OLLAMA.value

    if provider not in valid_providers or not registry.is_valid_provider(provider):
        raise ValueError(
            f"Unsupported LLM provider {provider!r}. "
            f"Valid values: {', '.join(sorted(valid_providers))}"
        )
    return provider


# ---------------------------------------------------------------------------
# Token Budget Configuration (Phase H)
# ---------------------------------------------------------------------------

_TOKEN_BUDGETS: dict[str, int] = {
    "planner": 2048,
    "researcher": 3072,
    "reviewer": 1536,
    "verifier": 1536,
    "writer": 4096,
    "default": 2048,
}


def _get_token_budget(role: Optional[str]) -> int:
    """Return the token budget for the given agent role.

    Checks the environment variable ``ARGUS_MAX_TOKENS_<ROLE>`` first,
    then falls back to the hard-coded budget table.
    """
    role_key = (role or "default").lower().strip()
    budget_env = os.getenv(f"ARGUS_MAX_TOKENS_{role_key.upper()}", "").strip()
    if budget_env.isdigit() and int(budget_env) > 0:
        return int(budget_env)
    return _TOKEN_BUDGETS.get(role_key, _TOKEN_BUDGETS["default"])


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class LLMError(RuntimeError):
    """Raised when all configured LLM providers fail."""


class _AuthError(RuntimeError):
    """Internal: invalid API key or permission denied — must NOT trigger fallback."""


class _InvalidModelError(ValueError):
    """Internal: requested model ID is invalid/unsupported for the provider."""


class _TransientError(RuntimeError):
    """Internal: network/timeout/rate-limit error — may trigger retry/fallback."""

    def __init__(self, message: str, retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class _QuotaExhaustedError(_TransientError):
    """Internal: hard account/billing quota exhaustion (skip sleep retries, trip group)."""


class LLMConnectionError(ConnectionError, _TransientError):
    """Connection error to an LLM provider."""


class LLMTimeoutError(TimeoutError, _TransientError):
    """Timeout error from an LLM provider."""


# ---------------------------------------------------------------------------
# Provenance & Response Dataclass
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """Rich response containing text and full provenance metadata."""

    text: str
    provider: str
    model: str
    fallback_used: bool = False
    fallback_from: Optional[str] = None
    latency_s: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    model_version: Optional[str] = None
    temperature: Optional[float] = None
    retries_attempted: int = 0
    requested_provider: Optional[str] = None
    requested_model: Optional[str] = None
    credential_id: Optional[str] = None
    quota_group_id: Optional[str] = None
    finish_reason: Optional[str] = None
    truncated: bool = False


# ---------------------------------------------------------------------------
# Abstract Base Client
# ---------------------------------------------------------------------------

class BaseLLMClient(ABC):
    """Common interface for all LLM backends."""

    @abstractmethod
    def complete(self, prompt: str, model: str) -> str:
        """Send *prompt* to the LLM and return the text response."""
        ...

    def complete_with_meta(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Return full LLMResponse with text and available metadata."""
        t0 = time.monotonic()
        text = self.complete(prompt, model)
        latency = time.monotonic() - t0
        return LLMResponse(
            text=text,
            provider=self.provider_name(),
            model=model,
            latency_s=latency,
            temperature=temperature,
        )

    def provider_name(self) -> str:
        return type(self).__name__


# ---------------------------------------------------------------------------
# Generic OpenAI-Compatible Client
# Powers Groq, Gemini, OpenRouter, and xAI
# ---------------------------------------------------------------------------

class OpenAICompatibleClient(BaseLLMClient):
    """Generic client for any service exposing an OpenAI-compatible REST API.

    Unifies Groq, Gemini, OpenRouter, and xAI Grok under a single codebase.
    """

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        base_url: str,
        auth_env_hint: str = "",
        timeout: float = 120.0,
    ) -> None:
        self._provider = provider_name.value if isinstance(provider_name, Enum) else str(provider_name)
        self.base_url = base_url.rstrip("/")
        self.auth_env_hint = auth_env_hint
        self.timeout = timeout

        if not api_key:
            raise _AuthError(
                f"{auth_env_hint} is not set. Add it to your .env file to use the {provider_name} backend."
            )
        if OpenAI is None:
            raise ImportError(
                "The `openai` package is not installed. Run: pip install openai"
            )
        # Use standard httpx.Client with gzip/deflate when OpenAI is live (avoids httpx2 Brotli/timeout bugs)
        if hasattr(OpenAI, "mock_calls"):
            self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        else:
            http_client = httpx.Client(
                headers={"Accept-Encoding": "gzip, deflate"},
                timeout=self.timeout,
            )
            self._client = OpenAI(api_key=api_key, base_url=self.base_url, http_client=http_client)

    def provider_name(self) -> str:
        return self._provider

    def list_available_models(self) -> list[str]:
        """Query provider's live /models endpoint to verify supported model IDs."""
        try:
            page = self._client.models.list()
            return sorted(m.id for m in getattr(page, "data", []))
        except Exception as exc:
            logger.debug("[%s] Failed to fetch live models: %s", self._provider, exc)
            return []

    def complete(self, prompt: str, model: str) -> str:
        return self.complete_with_meta(prompt, model).text

    def complete_with_meta(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        response_format: Optional[dict[str, Any]] = None,
    ) -> LLMResponse:
        t0 = time.monotonic()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": self.timeout,
            }
            if response_format is not None:
                kwargs["response_format"] = response_format

            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                if response_format is not None and "json_validate_failed" in str(exc).lower():
                    logger.warning(
                        "[%s] Provider rejected strict response_format for model '%s' (%s). Retrying without response_format.",
                        self._provider, model, exc,
                    )
                    kwargs.pop("response_format", None)
                    response = self._client.chat.completions.create(**kwargs)
                else:
                    raise
            latency = time.monotonic() - t0
            choice = response.choices[0]
            text = choice.message.content or ""
            finish_reason = getattr(choice, "finish_reason", None)
            truncated = str(finish_reason).lower() == "length" if finish_reason is not None else False

            p_tokens: Optional[int] = None
            c_tokens: Optional[int] = None
            t_tokens: Optional[int] = None
            if getattr(response, "usage", None):
                p_tokens = getattr(response.usage, "prompt_tokens", None)
                c_tokens = getattr(response.usage, "completion_tokens", None)
                t_tokens = getattr(response.usage, "total_tokens", None)

            m_version = getattr(response, "model", model)

            return LLMResponse(
                text=text,
                provider=self._provider,
                model=model,
                model_version=m_version,
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=t_tokens,
                temperature=temperature,
                latency_s=latency,
                finish_reason=finish_reason,
                truncated=truncated,
            )
        except Exception as exc:
            self._handle_exception(exc)

    def _handle_exception(self, exc: Exception) -> None:
        """Categorize OpenAI-compatible errors into auth, invalid-model, transient, or fatal."""
        msg = str(exc)
        lowered = msg.lower()

        # Check for authentication or permission issues (fail fast)
        if any(kw in lowered for kw in (
            "unauthorized", "invalid api key", "authentication", "permission denied",
            "401", "403", "forbidden"
        )):
            raise _AuthError(
                f"{self._provider.upper()} authentication failed. Check {self.auth_env_hint}. Detail: {msg}"
            ) from exc

        # Check for invalid/unsupported model errors (fail fast, never retry)
        if any(kw in lowered for kw in (
            "model_not_found", "model not found", "does not exist", "unknown model",
            "unsupported model", "not found for api version", "is not found for api"
        )):
            raise _InvalidModelError(
                f"{self._provider.upper()} invalid or unsupported model. Detail: {msg}"
            ) from exc

        # Check for hard account/billing quota exhaustion (transient for fallback, skip sleep retries)
        if _is_quota_exhausted(exc):
            retry_delay = _extract_retry_delay(exc)
            raise _QuotaExhaustedError(
                f"{self._provider.upper()} account quota exhausted: {msg}",
                retry_after=retry_delay,
            ) from exc

        # Check for rate limits (429) and extract Retry-After if available
        if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
            retry_delay = _extract_retry_delay(exc)
            raise _TransientError(
                f"{self._provider.upper()} rate limit exceeded: {msg}",
                retry_after=retry_delay,
            ) from exc

        # Check for transient operational errors (500, 502, 503, 504, timeout, connection)
        if any(kw in lowered for kw in (
            "timeout", "timed out", "connection", "connect", "500", "502", "503", "504", "unavailable"
        )):
            raise _TransientError(
                f"{self._provider.upper()} transient service error: {msg}"
            ) from exc

        # Unrecognized error
        raise RuntimeError(f"{self._provider.upper()} request failed: {msg}") from exc


# ---------------------------------------------------------------------------
# Specialized Provider Clients
# ---------------------------------------------------------------------------

class GroqClient(OpenAICompatibleClient):
    """Calls Groq Cloud API via its OpenAI-compatible endpoint.

    Free tier available with no credit card required at https://console.groq.com/
    Fastest inference speed with high rate limits for open-weight models.
    """

    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None) -> None:
        key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        url = (base_url or os.getenv("GROQ_BASE_URL", self.DEFAULT_BASE_URL)).strip()
        super().__init__(
            provider_name=LLMProvider.GROQ,
            api_key=key,
            base_url=url,
            auth_env_hint="GROQ_API_KEY",
        )


class GeminiClient(OpenAICompatibleClient):
    """Calls Google Gemini API via its official OpenAI-compatible endpoint.

    Official endpoint: https://generativelanguage.googleapis.com/v1beta/openai/
    Accepts GEMINI_API_KEY or GOOGLE_API_KEY from https://aistudio.google.com/apikey
    """

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None) -> None:
        key = (api_key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()
        url = (base_url or os.getenv("GEMINI_BASE_URL", self.DEFAULT_BASE_URL)).strip()
        super().__init__(
            provider_name=LLMProvider.GEMINI,
            api_key=key,
            base_url=url,
            auth_env_hint="GEMINI_API_KEY (or GOOGLE_API_KEY)",
        )


class OpenRouterClient(OpenAICompatibleClient):
    """Calls OpenRouter API via its OpenAI-compatible endpoint.

    Retained for backward compatibility during migration.
    """

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self) -> None:
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        base_url = os.getenv("OPENROUTER_BASE_URL", self.DEFAULT_BASE_URL).strip()
        super().__init__(
            provider_name=LLMProvider.OPENROUTER,
            api_key=key,
            base_url=base_url,
            auth_env_hint="OPENROUTER_API_KEY",
        )


class GrokClient(OpenAICompatibleClient):
    """Calls xAI Grok API via its OpenAI-compatible endpoint (console.x.ai)."""

    DEFAULT_BASE_URL = "https://api.x.ai/v1"

    def __init__(self) -> None:
        key = os.getenv("XAI_API_KEY", "").strip()
        base_url = os.getenv("XAI_BASE_URL", self.DEFAULT_BASE_URL).strip()
        super().__init__(
            provider_name=LLMProvider.GROK,
            api_key=key,
            base_url=base_url,
            auth_env_hint="XAI_API_KEY",
        )


class OllamaClient(BaseLLMClient):
    """Calls a locally-running Ollama server via its native REST API."""

    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self.base_url = base_url.rstrip("/")

    def provider_name(self) -> str:
        return LLMProvider.OLLAMA.value

    def complete(self, prompt: str, model: str) -> str:
        return self.complete_with_meta(prompt, model).text

    def complete_with_meta(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        t0 = time.monotonic()
        try:
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": temperature},
                },
                timeout=httpx.Timeout(240.0, connect=15.0),
            )
            response.raise_for_status()
            latency = time.monotonic() - t0
            data = response.json()
            text = data.get("response", "")
            finish_reason = data.get("done_reason")
            truncated = str(finish_reason).lower() == "length" if finish_reason is not None else False

            p_tokens = data.get("prompt_eval_count")
            c_tokens = data.get("eval_count")
            t_tokens = (p_tokens + c_tokens) if (p_tokens is not None and c_tokens is not None) else None

            return LLMResponse(
                text=text,
                provider=LLMProvider.OLLAMA,
                model=model,
                model_version=model,
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=t_tokens,
                temperature=temperature,
                latency_s=latency,
                finish_reason=finish_reason,
                truncated=truncated,
            )
        except httpx.ConnectError:
            raise LLMConnectionError(
                f"Cannot reach Ollama at {self.base_url}. "
                "Make sure Ollama is running (`ollama serve`) and the model is pulled."
            ) from None
        except httpx.TimeoutException:
            raise LLMTimeoutError(
                f"Ollama request timed out after 240s for model '{model}' at {self.base_url}. "
                "Local CPU/GPU load may be high."
            ) from None
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc


# ---------------------------------------------------------------------------
# Model Resolution & Defaults
# ---------------------------------------------------------------------------

_PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    LLMProvider.GROQ: "openai/gpt-oss-20b",
    LLMProvider.GEMINI: "gemini-3.8-flash",
    LLMProvider.OLLAMA: "llama3.2:3b",
    LLMProvider.OPENROUTER: "mistralai/mistral-7b-instruct",
    LLMProvider.GROK: "grok-3-mini",
}

_PROVIDER_MODEL_ENVVARS: dict[str, str] = {
    LLMProvider.GROQ: "GROQ_MODEL",
    LLMProvider.GEMINI: "GEMINI_MODEL",
    LLMProvider.OLLAMA: "OLLAMA_MODEL",
    LLMProvider.OPENROUTER: "OPENROUTER_MODEL",
    LLMProvider.GROK: "XAI_MODEL",
}

_ROLE_ENVVARS: dict[str, str] = {
    "verifier": "VERIFIER_MODEL",
    "researcher": "RESEARCHER_MODEL",
    "planner": "PLANNER_MODEL",
    "writer": "WRITER_MODEL",
}

# ---------------------------------------------------------------------------
# Per-provider fallback model env vars (model-level fallback, same provider)
# When the primary model for a provider hits a 429/503, the pool retries with
# this model using the same API key before escalating to a different provider.
# ---------------------------------------------------------------------------

_PROVIDER_FALLBACK_MODEL_ENVVARS: dict[str, str] = {
    LLMProvider.GROQ:        "GROQ_FALLBACK_MODEL",
    LLMProvider.GEMINI:      "GEMINI_FALLBACK_MODEL",
    LLMProvider.OLLAMA:      "OLLAMA_FALLBACK_MODEL",
    LLMProvider.OPENROUTER:  "OPENROUTER_FALLBACK_MODEL",
}


def _resolve_fallback_model(provider: str, role: Optional[str] = None) -> Optional[str]:
    """Return the configured fallback model for *provider*, or None if not set.

    Resolution order:
      1. ``<PROVIDER>_FALLBACK_MODEL`` env var (e.g. ``GEMINI_FALLBACK_MODEL``).
      2. None — caller must decide whether to skip model fallback or escalate.

    The returned model is validated against the ProviderRegistry; if it is not
    compatible the value is ignored and None is returned (safe default).
    """
    p = provider.lower().strip()
    env_var = _PROVIDER_FALLBACK_MODEL_ENVVARS.get(p)
    if not env_var:
        return None
    val = os.getenv(env_var, "").strip()
    if not val:
        return None
    try:
        from app.core.provider_registry import get_provider_registry
        if get_provider_registry().is_model_compatible(p, val):
            return val
        logger.warning(
            "[LLM] %s=%r is not compatible with provider %r — model fallback disabled.",
            env_var, val, p,
        )
    except Exception:
        return val  # registry unavailable: trust the user's config
    return None


def _resolve_model(
    provider: str,
    explicit_model: Optional[str] = None,
    role: Optional[str] = None,
    for_fallback: bool = False,
) -> str:
    """Resolve the effective model ID for *provider*.

    Resolution Order:
        1. ``explicit_model`` argument passed at call time (skipped when for_fallback=True).
        2. Per-role env var (e.g. VERIFIER_MODEL, RESEARCHER_MODEL, PLANNER_MODEL).
        3. Provider-specific env var (e.g. GEMINI_MODEL, GROQ_MODEL, OLLAMA_MODEL).
        4. Legacy ``DEFAULT_LLM_MODEL`` (backward compatibility).
        5. Hard-coded provider default.

    Args:
        for_fallback: When True, skip the explicit_model priority and any cross-provider
            incompatible role/legacy overrides so the fallback provider resolves its OWN model.
    """
    from app.core.provider_registry import get_provider_registry
    registry = get_provider_registry()
    p = provider.lower().strip()

    if explicit_model and not for_fallback:
        if not registry.is_model_compatible(p, explicit_model):
            raise _InvalidModelError(
                f"Model {explicit_model!r} is incompatible with provider {p!r}."
            )
        return explicit_model

    if role:
        role_env = _ROLE_ENVVARS.get(role.lower().strip())
        if role_env:
            val = os.getenv(role_env, "").strip()
            if val:
                if registry.is_model_compatible(p, val):
                    return val
                if not for_fallback:
                    raise _InvalidModelError(
                        f"Configured {role_env}={val!r} is incompatible with provider {p!r}."
                    )

    provider_env = _PROVIDER_MODEL_ENVVARS.get(p, "")
    if provider_env:
        val = os.getenv(provider_env, "").strip()
        if val:
            if not registry.is_model_compatible(p, val):
                raise _InvalidModelError(
                    f"Configured {provider_env}={val!r} is incompatible with provider {p!r}."
                )
            return val

    legacy = os.getenv("DEFAULT_LLM_MODEL", "").strip()
    if legacy:
        if registry.is_model_compatible(p, legacy):
            return legacy
        if not for_fallback:
            raise _InvalidModelError(
                f"Configured DEFAULT_LLM_MODEL={legacy!r} is incompatible with provider {p!r}."
            )

    return _PROVIDER_DEFAULT_MODELS.get(p, "llama3.2:3b")


# ---------------------------------------------------------------------------
# Provider Factory
# ---------------------------------------------------------------------------

def _build_client(provider: str, api_key: Optional[str] = None) -> BaseLLMClient:
    """Instantiate a client for the requested provider."""
    p = provider.lower().strip()
    if p == LLMProvider.GROQ:
        return GroqClient(api_key=api_key)
    if p == LLMProvider.GEMINI:
        return GeminiClient(api_key=api_key)
    if p == LLMProvider.OLLAMA:
        return OllamaClient(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    if p == LLMProvider.OPENROUTER:
        return OpenRouterClient()
    if p == LLMProvider.GROK:
        return GrokClient()

    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider}'. "
        f"Valid values: {', '.join(p.value for p in LLMProvider)}"
    )


def _normalize_provider(provider: Optional[str]) -> Optional[str]:
    """Validate explicit provider selection against ProviderRegistry without changing global configuration."""
    if provider is None:
        return None
    normalized = provider.lower().strip()
    from app.core.provider_registry import get_provider_registry
    if not get_provider_registry().is_valid_provider(normalized) or normalized not in {item.value for item in LLMProvider}:
        raise ValueError(f"Unsupported provider '{provider}'.")
    return normalized


def get_llm_client(api_key: Optional[str] = None) -> BaseLLMClient:
    """Return the configured primary LLM backend via effective provider resolution and CredentialManager."""
    provider = _get_effective_provider()
    resolved_key = api_key
    if resolved_key is None and provider != LLMProvider.OLLAMA.value:
        from app.core.credential_manager import get_credential_manager
        cred_mgr = get_credential_manager()
        if cred_mgr.has_credentials(provider):
            cred = cred_mgr.get_credential(provider)
            if cred is None:
                reason = cred_mgr.get_unavailability_reason(provider)
                if cred_mgr.all_quarantined(provider):
                    raise _AuthError(f"All credentials for '{provider}' are quarantined: {reason}")
                raise _TransientError(f"No available credential for '{provider}': {reason}")
            resolved_key = cred.api_key
    return _build_client(provider, api_key=resolved_key)
# ---------------------------------------------------------------------------
# Disk Caching & Isolation Safeguards
# ---------------------------------------------------------------------------

def _get_cache_key(
    provider: str,
    model: str,
    temperature: float,
    prompt: str,
    role: Optional[str] = None,
) -> str:
    """Generate SHA-256 cache key including provider, model, role, temperature, and prompt."""
    key_str = f"{provider}:{model}:{role or 'none'}:{temperature:.2f}:{prompt}"
    return hashlib.sha256(key_str.encode("utf-8")).hexdigest()


def _is_cache_enabled() -> bool:
    """Determine if LLM disk caching is active."""
    cache_env = os.getenv("LLM_CACHE")
    custom_dir = os.getenv("ARGUS_CACHE_DIR", "").strip()
    if cache_env is not None and cache_env.lower().strip() in ("1", "true", "yes"):
        return True
    if cache_env is not None and cache_env.lower().strip() in ("0", "false", "no"):
        # If disabled by default in .env, custom test cache dirs still activate cache
        if custom_dir and custom_dir != "./data/cache/llm":
            return True
        return False
    return bool(custom_dir)


def _read_cache(cache_key: str, strict: bool = False) -> Optional[LLMResponse]:
    """Read cached response if caching is active and benchmark isolation is preserved."""
    # Disallow cache reads in strict benchmark mode to prevent cross-experiment contamination
    if strict and os.getenv("FORCE_BENCHMARK_CACHE", "false").lower() not in ("1", "true", "yes"):
        return None

    if not _is_cache_enabled():
        return None

    cache_dir = os.getenv("ARGUS_CACHE_DIR", "./data/cache/llm")
    path = Path(cache_dir) / f"{cache_key}.json"
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["latency_s"] = 0.0
            return LLMResponse(**data)
        except Exception:
            return None
    return None


def _write_cache(cache_key: str, resp: LLMResponse, strict: bool = False) -> None:
    """Persist response to disk cache if allowed."""
    if strict and os.getenv("FORCE_BENCHMARK_CACHE", "false").lower() not in ("1", "true", "yes"):
        return

    if not _is_cache_enabled():
        return

    try:
        cache_dir = os.getenv("ARGUS_CACHE_DIR", "./data/cache/llm")
        target_dir = Path(cache_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{cache_key}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(resp), f)
    except Exception as exc:
        logger.debug("Failed to write to LLM cache: %s", exc)


# ---------------------------------------------------------------------------
# Retry with Backoff & Fallback Policy
# ---------------------------------------------------------------------------

_TRANSIENT_TYPES = (_TransientError, ConnectionError, TimeoutError)
_AUTH_TYPES = (_AuthError,)


def _is_transient(exc: BaseException) -> bool:
    """Return True if *exc* represents a recoverable transient failure."""
    if isinstance(exc, (_AuthError, _InvalidModelError)):
        return False
    if isinstance(exc, _TRANSIENT_TYPES):
        return True
    msg = str(exc).lower()
    return any(kw in msg for kw in ("timeout", "connection", "429", "rate limit", "503", "unavailable"))


def _is_auth_failure(exc: BaseException) -> bool:
    """Return True if *exc* indicates an authentication or authorization failure."""
    if isinstance(exc, _AUTH_TYPES):
        return True
    msg = str(exc).lower()
    return any(kw in msg for kw in ("unauthorized", "invalid api key", "authentication", "401", "403"))


def _is_quota_exhausted(exc: BaseException) -> bool:
    """Return True if the error indicates hard quota exhaustion (unrecoverable by retries).

    Deliberately excludes bare 429 / TPM rate-limit errors that contain provider
    upsell URLs with the word "billing" in a path segment
    (e.g. ``https://…/settings/billing``).  Those are transient throttles and
    must be retried with backoff, not treated as permanent quota exhaustion.
    """
    msg = str(exc).lower()
    # Hard, billing-level exhaustion phrases — all require a human action to fix.
    _HARD_QUOTA_PHRASES = (
        "insufficient_quota",
        "exceeded your current quota",
        "quota exceeded",
        "quota_exceeded",
        "out of credits",
        "credit balance",
        "you have run out of",
        "account has been suspended",
        "payment required",
        "subscription expired",
    )
    if any(kw in msg for kw in _HARD_QUOTA_PHRASES):
        return True
    # "billing" appears in upsell URLs inside 429 TPM responses; only treat it
    # as quota exhaustion when it comes with an explicit exhaustion signal.
    if "billing" in msg and any(kw in msg for kw in ("run out", "insufficient", "suspended", "payment")):
        return True
    return False


def _extract_retry_delay(exc: BaseException) -> Optional[float]:
    """Extract retry delay seconds from exception headers or message."""
    delay = getattr(exc, "retry_after", None)
    if isinstance(delay, (int, float)) and delay > 0:
        return float(delay)

    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", {})
        ra = headers.get("retry-after")
        if ra:
            try:
                return float(ra)
            except ValueError:
                pass

    msg = str(exc)
    match = re.search(
        r"(?:try again in|retry after|retry-after|wait)\s*([0-9]+(?:\.[0-9]+)?)\s*s?",
        msg,
        re.IGNORECASE,
    )
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    return None


def _execute_with_retry(
    client: BaseLLMClient,
    prompt: str,
    model: str,
    temperature: float = 0.1,
    max_retries: int = 2,
    initial_backoff: float = 1.0,
    backoff_factor: float = 2.0,
    max_delay: float = 10.0,
    role: Optional[str] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[dict[str, Any]] = None,
) -> LLMResponse:
    """Execute LLM call, retrying transient errors (429/503/timeout) with backoff.

    Honors Retry-After headers if provided by the provider.
    Fails fast immediately on authentication errors, invalid model errors, or exhausted quotas.
    """
    last_exc: Optional[BaseException] = None
    retries = 0
    token_budget = max_tokens if (max_tokens is not None and max_tokens > 0) else _get_token_budget(role)

    for attempt in range(max_retries + 1):
        try:
            if hasattr(client, "complete_with_meta"):
                cwm_kwargs: dict[str, Any] = {
                    "temperature": temperature,
                    "max_tokens": token_budget,
                }
                if response_format is not None and isinstance(client, OpenAICompatibleClient):
                    cwm_kwargs["response_format"] = response_format
                res = client.complete_with_meta(prompt, model, **cwm_kwargs)
                if isinstance(res, LLMResponse):
                    resp = res
                else:
                    text = client.complete(prompt, model)
                    resp = LLMResponse(
                        text=str(text) if not isinstance(text, str) else text,
                        provider=client.provider_name() if hasattr(client, "provider_name") and callable(client.provider_name) else "client",
                        model=model,
                        temperature=temperature,
                    )
            else:
                text = client.complete(prompt, model)
                resp = LLMResponse(
                    text=str(text),
                    provider=client.provider_name() if hasattr(client, "provider_name") and callable(client.provider_name) else "client",
                    model=model,
                    temperature=temperature,
                )
            resp.retries_attempted = retries
            return resp
        except (_AuthError, _InvalidModelError):
            # Auth and invalid-model errors must fail immediately — no retry, no fallback
            raise
        except Exception as exc:
            last_exc = exc
            if not _is_transient(exc):
                # Non-transient errors (syntax error, model not found) fail fast
                raise

            # Differentiate transient throttling from permanent quota exhaustion
            if isinstance(exc, _QuotaExhaustedError) or _is_quota_exhausted(exc):
                logger.warning(
                    "[%s] Quota exhausted for model '%s'. Skipping sleep retries.",
                    client.provider_name(), model,
                )
                raise exc

            if attempt < max_retries:
                retries += 1
                delay = _extract_retry_delay(exc)
                if delay is None or delay <= 0:
                    delay = initial_backoff * (backoff_factor ** (attempt))
                delay = min(delay, max_delay)
                logger.warning(
                    "[%s] Transient rate limit/error on attempt %d/%d (%s). Retrying in %.2fs...",
                    client.provider_name(), attempt + 1, max_retries + 1, exc, delay,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "[%s] All %d retries exhausted for model '%s'. Last error: %s",
                    client.provider_name(), max_retries + 1, model, exc,
                )

    assert last_exc is not None
    raise last_exc


def _call_with_fallback(
    prompt: str,
    primary_provider: str,
    fallback_provider: Optional[str],
    model: Optional[str],
    role: Optional[str],
    strict: bool,
    temperature: float,
    explicit_provider: bool = False,
    credential_id: Optional[str] = None,
    max_tokens: Optional[int] = None,
    json_mode: bool = False,
) -> LLMResponse:
    """Execute the LLM request through the shared, quota-aware LLMPool."""
    from app.core.pool import get_llm_pool
    pool_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "primary_provider": primary_provider,
        "fallback_provider": fallback_provider,
        "model": model,
        "role": role,
        "strict": strict,
        "temperature": temperature,
        "explicit_provider": explicit_provider,
        "credential_id": credential_id,
    }
    if max_tokens is not None:
        pool_kwargs["max_tokens"] = max_tokens
    if json_mode:
        pool_kwargs["json_mode"] = True
    return get_llm_pool().execute(**pool_kwargs)


# ---------------------------------------------------------------------------
# Public Agent Interface
# ---------------------------------------------------------------------------

def ask_llm(
    prompt: str,
    model: Optional[str] = None,
    role: Optional[str] = None,
    temperature: float = 0.1,
    provider: Optional[str] = None,
    credential_id: Optional[str] = None,
    max_tokens: Optional[int] = None,
    json_mode: bool = False,
) -> str:
    """Send *prompt* to the active LLM backend and return the response text.

    Backward-compatible, provider-agnostic interface used by all agents.
    """
    return ask_llm_with_meta(
        prompt,
        model=model,
        role=role,
        temperature=temperature,
        provider=provider,
        credential_id=credential_id,
        max_tokens=max_tokens,
        json_mode=json_mode,
    ).text


def ask_llm_with_meta(
    prompt: str,
    model: Optional[str] = None,
    role: Optional[str] = None,
    temperature: float = 0.1,
    provider: Optional[str] = None,
    credential_id: Optional[str] = None,
    max_tokens: Optional[int] = None,
    json_mode: bool = False,
) -> LLMResponse:
    """Send *prompt* to the active LLM backend and return rich LLMResponse metadata.

    Records provider, model, tokens, latency, and fallback provenance.
    """
    primary_provider = _normalize_provider(provider) or _get_effective_provider()
    fallback_provider_raw = os.getenv("LLM_FALLBACK_PROVIDER", "").lower().strip()
    fallback_provider: Optional[str] = fallback_provider_raw or None
    strict = os.getenv("STRICT_LLM", "false").lower().strip() in ("1", "true", "yes")

    return _call_with_fallback(
        prompt=prompt,
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        model=model,
        role=role,
        strict=strict,
        temperature=temperature,
        explicit_provider=provider is not None,
        credential_id=credential_id,
        max_tokens=max_tokens,
        json_mode=json_mode,
    )


# ---------------------------------------------------------------------------
# Quick CLI Diagnostics
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    provider = _get_effective_provider()
    model_id = _resolve_model(provider)
    print(f"[ARGUS] LLM provider: {provider} | model: {model_id}")
    try:
        res = ask_llm_with_meta("In one sentence: what is retrieval-augmented generation?")
        print(f"[ARGUS] Response ({res.provider}/{res.model}): {res.text}")
        if res.fallback_used:
            print(f"[ARGUS] Fallback was used — primary was: {res.fallback_from}")
    except LLMError as err:
        print(f"[ARGUS] LLM unavailable: {err}", file=sys.stderr)
        sys.exit(1)

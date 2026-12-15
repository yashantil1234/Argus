"""Provider Registry and Capability Directory for ARGUS (Phase 7).

Maintains metadata, model catalogs, and capabilities across supported LLM platforms:
  - Google Gemini
  - Groq
  - Ollama
  - OpenRouter
  - xAI Grok
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class ProviderCapability(str, Enum):
    TEXT_GENERATION = "text_generation"
    STRUCTURED_OUTPUT = "structured_output"
    TOOL_CALLING = "tool_calling"
    VISION = "vision"
    STREAMING = "streaming"
    EMBEDDINGS = "embeddings"


@dataclass
class ModelInfo:
    """Metadata for a specific model ID."""

    model_id: str
    context_window: int = 8192
    supports_vision: bool = False
    supports_structured_output: bool = True
    supports_streaming: bool = True
    recommended_roles: List[str] = field(default_factory=lambda: ["researcher", "verifier", "planner", "writer"])


@dataclass
class ProviderDescriptor:
    """Descriptor exposing capabilities and model catalogs for an LLM provider."""

    name: str
    display_name: str
    default_model: str
    models: Dict[str, ModelInfo] = field(default_factory=dict)
    capabilities: List[ProviderCapability] = field(default_factory=list)
    api_key_env_vars: List[str] = field(default_factory=list)
    multi_key_env_var: Optional[str] = None
    default_base_url: Optional[str] = None
    is_local: bool = False
    default_max_concurrency: int = 4
    default_rpm: int = 30
    default_cooldown: float = 30.0

    def supports(self, capability: ProviderCapability) -> bool:
        return capability in self.capabilities

    def get_model_info(self, model_id: str) -> Optional[ModelInfo]:
        return self.models.get(model_id)

    def select_model_for_role(self, role: Optional[str] = None) -> str:
        if not role:
            return self.default_model
        r = role.lower().strip()
        for mid, minfo in self.models.items():
            if r in minfo.recommended_roles:
                return mid
        return self.default_model


class ProviderRegistry:
    """Thread-safe registry of all available LLM provider adapters and models."""

    def __init__(self) -> None:
        self._providers: Dict[str, ProviderDescriptor] = {}
        self._register_default_providers()

    def register_provider(self, descriptor: ProviderDescriptor) -> None:
        name = descriptor.name.lower().strip()
        self._providers[name] = descriptor
        logger.debug("[ProviderRegistry] Registered provider '%s'", name)

    def get_provider(self, name: str) -> Optional[ProviderDescriptor]:
        return self._providers.get(name.lower().strip())

    def list_providers(self) -> List[ProviderDescriptor]:
        return list(self._providers.values())

    def list_supported_provider_names(self) -> List[str]:
        return list(self._providers.keys())

    def get_capabilities(self, name: str) -> List[ProviderCapability]:
        prov = self.get_provider(name)
        return prov.capabilities if prov else []

    def is_valid_provider(self, name: str) -> bool:
        return self.get_provider(name) is not None

    def is_model_compatible(self, provider_name: str, model_id: str) -> bool:
        """Return False for obvious cross-provider model mismatches (e.g. gemini-* on groq)."""
        p = provider_name.lower().strip()
        m = model_id.lower().strip()
        if not m:
            return False
        prov = self.get_provider(p)
        if prov and m in {k.lower() for k in prov.models}:
            return True
        if p == "groq" and (m.startswith("gemini-") or m.startswith("grok-")):
            return False
        if p == "gemini" and (
            m.startswith("openai/") or m.startswith("llama-") or m.startswith("grok-") or m.startswith("mixtral-")
        ):
            return False
        if p == "grok" and (m.startswith("gemini-") or m.startswith("openai/")):
            return False
        return True

    def select_model(
        self,
        provider_name: str,
        role: Optional[str] = None,
        require_vision: bool = False,
    ) -> str:
        prov = self.get_provider(provider_name)
        if not prov:
            return "llama3.2:3b"
        if require_vision:
            for mid, info in prov.models.items():
                if info.supports_vision:
                    return mid
        return prov.select_model_for_role(role)

    def _register_default_providers(self) -> None:
        # 1. Google Gemini
        self.register_provider(
            ProviderDescriptor(
                name="gemini",
                display_name="Google Gemini",
                default_model="gemini-3.8-flash",
                capabilities=[
                    ProviderCapability.TEXT_GENERATION,
                    ProviderCapability.STRUCTURED_OUTPUT,
                    ProviderCapability.TOOL_CALLING,
                    ProviderCapability.VISION,
                    ProviderCapability.STREAMING,
                ],
                api_key_env_vars=["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                multi_key_env_var="GEMINI_API_KEYS",
                default_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                default_max_concurrency=5,
                default_rpm=15,
                default_cooldown=60.0,
                models={
                    "gemini-3.8-flash": ModelInfo(
                        model_id="gemini-3.8-flash",
                        context_window=1000000,
                        supports_vision=True,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "verifier", "planner", "writer", "reviewer"],
                    ),
                    "gemini-3.5-flash": ModelInfo(
                        model_id="gemini-3.5-flash",
                        context_window=1000000,
                        supports_vision=True,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "verifier", "planner", "writer", "reviewer"],
                    ),
                    "gemini-2.5-pro": ModelInfo(
                        model_id="gemini-2.5-pro",
                        context_window=2000000,
                        supports_vision=True,
                        supports_structured_output=True,
                        recommended_roles=["verifier", "writer", "reviewer"],
                    ),
                },
            )
        )

        # 2. Groq
        self.register_provider(
            ProviderDescriptor(
                name="groq",
                display_name="Groq Cloud",
                default_model="openai/gpt-oss-20b",
                capabilities=[
                    ProviderCapability.TEXT_GENERATION,
                    ProviderCapability.STRUCTURED_OUTPUT,
                    ProviderCapability.TOOL_CALLING,
                    ProviderCapability.STREAMING,
                ],
                api_key_env_vars=["GROQ_API_KEY"],
                multi_key_env_var="GROQ_API_KEYS",
                default_base_url="https://api.groq.com/openai/v1",
                default_max_concurrency=8,
                default_rpm=30,
                default_cooldown=30.0,
                models={
                    "openai/gpt-oss-20b": ModelInfo(
                        model_id="openai/gpt-oss-20b",
                        context_window=131072,
                        supports_vision=False,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "verifier", "planner", "writer", "reviewer"],
                    ),
                    "openai/gpt-oss-120b": ModelInfo(
                        model_id="openai/gpt-oss-120b",
                        context_window=131072,
                        supports_vision=False,
                        supports_structured_output=True,
                        recommended_roles=["verifier", "writer", "reviewer"],
                    ),
                },
            )
        )

        # 3. Ollama (local)
        self.register_provider(
            ProviderDescriptor(
                name="ollama",
                display_name="Ollama (Local)",
                default_model="llama3.2:3b",
                capabilities=[
                    ProviderCapability.TEXT_GENERATION,
                    ProviderCapability.STRUCTURED_OUTPUT,
                    ProviderCapability.STREAMING,
                ],
                api_key_env_vars=[],
                is_local=True,
                default_base_url="http://localhost:11434",
                default_max_concurrency=1,
                default_rpm=120,
                default_cooldown=10.0,
                models={
                    "llama3.2:3b": ModelInfo(
                        model_id="llama3.2:3b",
                        context_window=8192,
                        supports_vision=False,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "verifier", "planner", "writer"],
                    ),
                    "llama3.1:8b": ModelInfo(
                        model_id="llama3.1:8b",
                        context_window=32768,
                        supports_vision=False,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "verifier", "planner", "writer"],
                    ),
                },
            )
        )

        # 4. OpenRouter
        self.register_provider(
            ProviderDescriptor(
                name="openrouter",
                display_name="OpenRouter",
                default_model="mistralai/mistral-7b-instruct",
                capabilities=[
                    ProviderCapability.TEXT_GENERATION,
                    ProviderCapability.STRUCTURED_OUTPUT,
                    ProviderCapability.STREAMING,
                ],
                api_key_env_vars=["OPENROUTER_API_KEY"],
                multi_key_env_var="OPENROUTER_API_KEYS",
                default_base_url="https://openrouter.ai/api/v1",
                default_max_concurrency=4,
                default_rpm=60,
                default_cooldown=30.0,
                models={
                    "mistralai/mistral-7b-instruct": ModelInfo(
                        model_id="mistralai/mistral-7b-instruct",
                        context_window=32768,
                        supports_vision=False,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "planner"],
                    ),
                },
            )
        )

        # 5. xAI Grok (Legacy)
        self.register_provider(
            ProviderDescriptor(
                name="grok",
                display_name="xAI Grok",
                default_model="grok-3-mini",
                capabilities=[
                    ProviderCapability.TEXT_GENERATION,
                    ProviderCapability.STRUCTURED_OUTPUT,
                    ProviderCapability.STREAMING,
                ],
                api_key_env_vars=["XAI_API_KEY"],
                default_base_url="https://api.x.ai/v1",
                default_max_concurrency=4,
                default_rpm=30,
                default_cooldown=30.0,
                models={
                    "grok-3-mini": ModelInfo(
                        model_id="grok-3-mini",
                        context_window=131072,
                        supports_vision=False,
                        supports_structured_output=True,
                        recommended_roles=["researcher", "verifier", "planner"],
                    ),
                },
            )
        )


_GLOBAL_PROVIDER_REGISTRY: Optional[ProviderRegistry] = None


def get_provider_registry() -> ProviderRegistry:
    global _GLOBAL_PROVIDER_REGISTRY
    if _GLOBAL_PROVIDER_REGISTRY is None:
        _GLOBAL_PROVIDER_REGISTRY = ProviderRegistry()
    return _GLOBAL_PROVIDER_REGISTRY

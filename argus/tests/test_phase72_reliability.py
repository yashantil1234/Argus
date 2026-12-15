"""Phase 7.2 Test Suite: Runtime Config, Multi-Key Integrity, Fallback, Routing & Structured Output."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from app import api
from app.agents.cross_model_review import CrossModelReviewer
from app.agents.research_planner import PlanningError, ResearchPlanner
from app.agents.researcher import ExtractionError, Researcher
from app.agents.verifier import VerificationError, Verifier
from app.agents.writer import ResearchWriter
from app.core.credential_manager import (
    CredentialManager,
    CredentialStatus,
    SelectionStrategy,
    get_credential_manager,
    mask_key,
    reset_credential_manager,
    stable_key_id,
)
from app.core.json_parser import JSONExtractionError, extract_json_object, safe_parse
from app.core.llm import (
    BaseLLMClient,
    GeminiClient,
    GroqClient,
    LLMError,
    LLMResponse,
    OpenAICompatibleClient,
    _AuthError,
    _InvalidModelError,
    _QuotaExhaustedError,
    _TransientError,
    _get_effective_provider,
    _get_token_budget,
    _resolve_model,
    ask_llm_with_meta,
    get_llm_client,
)
from app.core.pool import get_llm_pool
from app.core.provider_registry import get_provider_registry
from app.core.session_manager import get_session_manager
from app.models.research import Claim, Evidence, ResearchPlan, ResearchResult, Source, VerificationReport


# =============================================================================
# Phase B: Default Provider Configuration
# =============================================================================

class TestPhaseBProviderConfig:
    def test_llm_provider_only(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.delenv("DEFAULT_LLM_PROVIDER", raising=False)
        assert _get_effective_provider() == "groq"

    def test_default_llm_provider_alias_only(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
        assert _get_effective_provider() == "gemini"

    def test_matching_provider_vars_no_warning(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
        import app.core.llm as llm_mod
        with patch.object(llm_mod.logger, "warning") as mock_warn:
            assert _get_effective_provider() == "gemini"
        mock_warn.assert_not_called()

    def test_conflicting_provider_vars_warns_and_prefers_canonical(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
        import app.core.llm as llm_mod
        with patch.object(llm_mod.logger, "warning") as mock_warn:
            assert _get_effective_provider() == "groq"
        mock_warn.assert_called_once()

    def test_neither_provider_set_defaults_to_ollama(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("DEFAULT_LLM_PROVIDER", raising=False)
        assert _get_effective_provider() == "ollama"

    def test_unsupported_provider_raises_value_error(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "invalid_cloud_xyz")
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            _get_effective_provider()

    def test_missing_credentials_raises_auth_error(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        reset_credential_manager()
        with pytest.raises(_AuthError, match="GEMINI_API_KEY"):
            get_llm_client()

    def test_public_config_reports_effective_provider_without_secrets(self, monkeypatch):
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        body = api.public_config()
        assert body["provider"] == "gemini"
        assert body["model"] == "gemini-3.8-flash"
        serialized = json.dumps(body).lower()
        assert "api_key" not in serialized


# =============================================================================
# Phase C: Multi-Key Credential Loading & No Bypass
# =============================================================================

class TestPhaseCMultiKeyCredentials:
    def test_single_and_multi_key_loading_with_cleanup(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEYS", " gem-k1-1111 , , gem-k2-2222 , gem-k1-1111 ,  ")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "  groq-single-9999  ")
        monkeypatch.delenv("GROQ_API_KEYS", raising=False)
        cm = CredentialManager(load_env=True)
        gem_creds = cm._credentials["gemini"]
        groq_creds = cm._credentials["groq"]
        assert [c.api_key for c in gem_creds] == ["gem-k1-1111", "gem-k2-2222"]
        assert [c.api_key for c in groq_creds] == ["groq-single-9999"]
        assert all("1111" not in c.api_key[:5] and c.key_id.endswith("...1111") or c.key_id.endswith("...2222") for c in gem_creds)

    def test_google_api_key_single_compat(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "google-compat-1234")
        cm = CredentialManager(load_env=True)
        assert [c.api_key for c in cm._credentials["gemini"]] == ["google-compat-1234"]

    def test_multi_key_precedence_over_single_key(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEYS", "multi-a-1111,multi-b-2222")
        monkeypatch.setenv("GEMINI_API_KEY", "single-c-3333")
        cm = CredentialManager(load_env=True)
        assert [c.api_key for c in cm._credentials["gemini"]] == ["multi-a-1111", "multi-b-2222"]

    def test_stable_key_id_invariant_to_order(self):
        id_a = stable_key_id("gemini", "secret-key-alpha-1234")
        id_b = stable_key_id("gemini", "secret-key-alpha-1234")
        assert id_a == id_b
        assert "secret-key-alpha" not in id_a
        assert id_a.endswith("...1234")

    def test_pool_does_not_bypass_credential_manager_when_all_keys_quarantined(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "groq")
        monkeypatch.setenv("GEMINI_API_KEYS", "bad-gem-1111")
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        reset_credential_manager()
        cm = get_credential_manager()
        cred = cm.get_credential("gemini")
        cm.report_failure(cred, _AuthError("401 Unauthorized"))

        with patch("app.core.llm._build_client") as mock_build:
            with pytest.raises(LLMError, match="quarantined|Authentication|401|unavailable"):
                ask_llm_with_meta("hello")
        mock_build.assert_not_called()

    def test_credential_level_429_does_not_trip_sibling_unless_account_quota(self):
        cm = CredentialManager(load_env=False)
        k1 = cm.register_credential("groq", "groq-k1-1111", quota_group_id="g1")
        k2 = cm.register_credential("groq", "groq-k2-2222", quota_group_id="g1")
        cm.report_failure(k1, _TransientError("429 Too Many Requests"), retry_after=30.0)
        assert cm.get_quota_group("g1").is_in_cooldown()[0] is False
        assert cm.get_credential("groq").key_id == k2.key_id


# =============================================================================
# Phase D & F: Fallback Execution, Model Resolution & Error Classification
# =============================================================================

class TestPhaseDFallbackAndModels:
    def test_fallback_resolves_target_provider_model_both_directions(self, monkeypatch):
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
        monkeypatch.setenv("PLANNER_MODEL", "gemini-3.8-flash")

        # Gemini -> Groq fallback must resolve Groq's model, NOT gemini-3.8-flash
        fb_groq = _resolve_model("groq", explicit_model="gemini-3.8-flash", role="planner", for_fallback=True)
        assert fb_groq == "openai/gpt-oss-20b"

        # Groq -> Gemini fallback must resolve Gemini's model, NOT openai/gpt-oss-20b
        monkeypatch.setenv("RESEARCHER_MODEL", "openai/gpt-oss-20b")
        fb_gem = _resolve_model("gemini", explicit_model="openai/gpt-oss-20b", role="researcher", for_fallback=True)
        assert fb_gem == "gemini-3.8-flash"

    def test_incompatible_explicit_model_raises(self):
        with pytest.raises(_InvalidModelError):
            _resolve_model("groq", explicit_model="gemini-3.8-flash")

    def test_registry_has_current_2026_models_only(self):
        reg = get_provider_registry()
        groq = reg.get_provider("groq")
        gem = reg.get_provider("gemini")
        assert groq.default_model == "openai/gpt-oss-20b"
        assert "llama-3.3-70b-versatile" not in groq.models
        assert "llama-3.1-8b-instant" not in groq.models
        assert gem.default_model == "gemini-3.8-flash"

    def test_gemini_to_groq_fallback_uses_groq_model_and_credential(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "groq")
        monkeypatch.setenv("GEMINI_API_KEYS", "gem-key-1111")
        monkeypatch.setenv("GROQ_API_KEYS", "groq-key-2222")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
        monkeypatch.setenv("STRICT_LLM", "false")
        reset_credential_manager()

        seen_calls = []

        def fake_build(provider, api_key=None):
            client = MagicMock(spec=BaseLLMClient)
            client.provider_name.return_value = provider
            if provider == "gemini":
                def fail_gem(prompt, model, **kw):
                    seen_calls.append((provider, model, api_key))
                    raise _QuotaExhaustedError("insufficient_quota: quota exceeded")
                client.complete_with_meta.side_effect = fail_gem
            else:
                def ok_groq(prompt, model, **kw):
                    seen_calls.append((provider, model, api_key))
                    return LLMResponse(text="fallback ok", provider="groq", model=model)
                client.complete_with_meta.side_effect = ok_groq
            return client

        with patch("app.core.llm._build_client", side_effect=fake_build):
            resp = ask_llm_with_meta("Test query", provider="gemini", model="gemini-3.8-flash", role="planner")

        assert resp.fallback_used is True
        assert resp.fallback_from == "gemini"
        assert resp.provider == "groq"
        assert resp.model == "openai/gpt-oss-20b"
        assert resp.requested_provider == "gemini"
        assert resp.requested_model == "gemini-3.8-flash"
        assert resp.credential_id and resp.credential_id.endswith("...2222")
        assert seen_calls == [
            ("gemini", "gemini-3.8-flash", "gem-key-1111"),
            ("groq", "openai/gpt-oss-20b", "groq-key-2222"),
        ]

    def test_fallback_credential_cooldown_blocks_bypass(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "groq")
        monkeypatch.setenv("GEMINI_API_KEYS", "gem-key-1111")
        monkeypatch.setenv("GROQ_API_KEYS", "groq-key-2222")
        monkeypatch.setenv("STRICT_LLM", "false")
        reset_credential_manager()
        cm = get_credential_manager()
        groq_cred = cm.get_credential("groq")
        cm.report_failure(groq_cred, _TransientError("429 Too Many Requests"), retry_after=60.0)

        get_llm_pool().trip_cooldown("gemini", duration=30.0, reason="429")
        with patch("app.core.llm._build_client") as mock_build:
            with pytest.raises(LLMError, match="no available credentials"):
                ask_llm_with_meta("hello")
        mock_build.assert_not_called()

    def test_groq_to_gemini_fallback_and_both_unavailable(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "groq")
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "gemini")
        monkeypatch.setenv("GEMINI_API_KEYS", "gem-key-1111")
        monkeypatch.setenv("GROQ_API_KEYS", "groq-key-2222")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
        monkeypatch.setenv("STRICT_LLM", "false")
        reset_credential_manager()

        def fake_build(provider, api_key=None):
            client = MagicMock(spec=BaseLLMClient)
            client.provider_name.return_value = provider
            if provider == "groq":
                client.complete_with_meta.side_effect = _TransientError("503 Service Unavailable")
            else:
                client.complete_with_meta.side_effect = lambda p, m, **kw: LLMResponse(
                    text="gemini fallback ok", provider="gemini", model=m
                )
            return client

        with patch("app.core.llm._build_client", side_effect=fake_build), patch("time.sleep"):
            resp = ask_llm_with_meta("Test groq->gemini", provider="groq", model="openai/gpt-oss-20b", role="verifier")
        assert resp.fallback_used is True
        assert resp.provider == "gemini"
        assert resp.model == "gemini-3.8-flash"
        assert resp.credential_id and resp.credential_id.endswith("...1111")

        # Now both providers in cooldown -> clear error
        get_llm_pool().trip_cooldown("gemini", duration=30.0, reason="429")
        with pytest.raises(LLMError, match="cooldown|unavailable"):
            ask_llm_with_meta("Test both down", provider="groq")

    def test_strict_mode_prevents_fallback_on_503(self, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "groq")
        monkeypatch.setenv("GEMINI_API_KEYS", "gem-key-1111")
        monkeypatch.setenv("STRICT_LLM", "true")
        reset_credential_manager()

        client = MagicMock(spec=BaseLLMClient)
        client.provider_name.return_value = "gemini"
        client.complete_with_meta.side_effect = _TransientError("503 Service Unavailable")
        with patch("app.core.llm._build_client", return_value=client), patch("time.sleep"):
            with pytest.raises(LLMError, match="STRICT_LLM=true"):
                ask_llm_with_meta("Strict test")


# =============================================================================
# Phase E: Pipeline-Wide Routing & Provenance
# =============================================================================

class TestPhaseEPipelineRouting:
    def test_stage_routing_and_full_mocked_pipeline(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEYS", "gem-pipe-1111")
        monkeypatch.setenv("GROQ_API_KEYS", "groq-pipe-2222")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
        reset_credential_manager()

        plan_json = json.dumps({
            "topic": "CRISPR specificity",
            "key_questions": ["How does Cas9 target DNA?"],
            "sub_questions": ["Role of PAM"],
            "information_needed": ["Papers"],
            "initial_hypotheses": ["PAM guides binding"],
        })
        extract_json = json.dumps({
            "evidence": [{"quote": "Cas9 recognizes NGG PAM sequences in target DNA.", "relevance": 0.95}],
            "claims": [{"claim_text": "Cas9 requires NGG PAM for DNA targeting.", "evidence_indices": [0], "confidence": 0.9}],
        })
        review_json = json.dumps({
            "outcome": "supports",
            "rationale": "The verbatim quote directly states NGG PAM recognition.",
            "issue_type": "none",
            "recommended_action": "accept_for_verification",
        })
        verify_json = json.dumps({
            "status": "VERIFIED",
            "confidence": 0.96,
            "reasoning": "Quote explicitly confirms NGG PAM recognition.",
        })

        calls = []

        def fake_build(provider, api_key=None):
            client = MagicMock(spec=BaseLLMClient)
            client.provider_name.return_value = provider

            def cwm(prompt, model, temperature=0.1, max_tokens=2048, **kw):
                calls.append((provider, model, max_tokens, api_key))
                if "research planner" in prompt.lower():
                    txt = plan_json
                elif "evidence extractor" in prompt.lower():
                    txt = extract_json
                elif "do not treat this as final verification" in prompt.lower():
                    txt = review_json
                elif "fact-checking verifier" in prompt.lower() or "verification" in prompt.lower() and "claim" in prompt.lower():
                    txt = verify_json
                else:
                    txt = "Summary: [Finding 1] Cas9 requires NGG PAM."
                return LLMResponse(
                    text=txt,
                    provider=provider,
                    model=model,
                    prompt_tokens=50,
                    completion_tokens=25,
                    total_tokens=75,
                    finish_reason="stop",
                )

            client.complete_with_meta.side_effect = cwm
            return client

        req = api.ResearchRequest(
            question="How does Cas9 achieve DNA targeting specificity?",
            max_web_sources=1,
            routing=api.RoutingConfig(
                providers=["gemini", "groq"],
                stage_providers={"planner": "gemini", "verifier": "groq", "writer": "gemini"},
                cross_model_review=True,
                max_reviews=1,
            ),
        )
        job = api.ResearchJob(
            id="job-phase72-test",
            question=req.question,
            domain=None,
            max_web_sources=1,
            routing=req.routing,
        )

        with patch("app.core.llm._build_client", side_effect=fake_build), \
             patch("app.api.search_web", return_value=[{"url": "https://example.org/cas9", "title": "Cas9 Study", "snippet": "Cas9 recognizes NGG PAM sequences in target DNA."}]), \
             patch("app.api.fetch_page_content", return_value="Cas9 recognizes NGG PAM sequences in target DNA with high specificity."):
            api._run_job(job)

        assert job.status == "completed", job.error
        session = get_session_manager().get_session(job.id)
        assert session is not None
        assert session.workspaces["planner"].invocations[0]["actual_provider"] == "gemini"
        assert session.workspaces["verifier"].invocations[0]["actual_provider"] == "groq"
        assert session.workspaces["writer"].invocations[0]["actual_provider"] == "gemini"
        assert session.workspaces["planner"].invocations[0]["credential_id"].endswith("...1111")
        assert session.workspaces["verifier"].invocations[0]["credential_id"].endswith("...2222")


# =============================================================================
# Phase G & H: Structured Output & Token Budgets
# =============================================================================

class TestPhaseGHStructuredOutputAndBudgets:
    def test_balanced_parser_edge_cases(self):
        # Braces inside strings + escaped quotes + preamble
        raw = '<think>Consider {a: 1}</think>\n{"msg": "Value with {braces} and \\"quotes\\"", "nested": {"arr": [1, 2]}} trailing'
        parsed = safe_parse(raw)
        assert parsed["nested"]["arr"] == [1, 2]
        assert "{braces}" in parsed["msg"]

    def test_incomplete_json_raises_extraction_error(self):
        with pytest.raises(JSONExtractionError, match="Incomplete or truncated"):
            extract_json_object('{"topic": "AI", "key_questions": ["q1"')

    def test_truncated_planner_response_attempts_bounded_repair_and_fails_if_still_truncated(self):
        truncated_resp = LLMResponse(text='{"topic": "AI"', provider="gemini", model="gemini-3.8-flash", finish_reason="length", truncated=True)
        with patch("app.agents.research_planner.ask_llm_with_meta", return_value=truncated_resp) as mock_meta:
            planner = ResearchPlanner(provider="gemini")
            with pytest.raises(PlanningError, match="truncated"):
                planner.create_plan("What is AI?")
        # Initial attempt + 1 bounded repair attempt = 2 calls
        assert mock_meta.call_count == 2

    def test_token_budgets_and_env_override(self, monkeypatch):
        monkeypatch.delenv("ARGUS_MAX_TOKENS_PLANNER", raising=False)
        assert _get_token_budget("planner") == 2048
        assert _get_token_budget("researcher") == 3072
        assert _get_token_budget("reviewer") == 1536
        assert _get_token_budget("verifier") == 1536
        assert _get_token_budget("writer") == 4096
        monkeypatch.setenv("ARGUS_MAX_TOKENS_PLANNER", "1536")
        assert _get_token_budget("planner") == 1536

    def test_openai_compatible_json_mode_and_finish_reason(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        mock_openai = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"status":"VERIFIED"}'
        mock_choice.finish_reason = "length"
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        mock_resp.usage.prompt_tokens = 10
        mock_resp.usage.completion_tokens = 512
        mock_resp.usage.total_tokens = 522
        mock_resp.model = "openai/gpt-oss-20b"
        mock_openai.chat.completions.create.return_value = mock_resp

        with patch("app.core.llm.OpenAI", return_value=mock_openai):
            client = GroqClient()
            res = client.complete_with_meta("p", "openai/gpt-oss-20b", max_tokens=512, response_format={"type": "json_object"})

        assert res.finish_reason == "length"
        assert res.truncated is True
        _, call_kw = mock_openai.chat.completions.create.call_args
        assert call_kw["max_tokens"] == 512
        assert call_kw["response_format"] == {"type": "json_object"}

    def test_planner_normalizes_nested_section_labels_in_key_questions(self):
        raw_payload = json.dumps({
            "topic": "Discoveries of Extraterrestrial Life and Space Phenomena",
            "key_questions": [
                "What evidence exists for extraterrestrial life beyond Earth?",
                "How have recent space missions contributed to our understanding of alien life and cosmic phenomena?",
                "sub_questions",
                ":",
                [
                    "What types of biosignatures have been detected in exoplanet atmospheres?",
                    "What anomalies in cosmic background radiation could indicate alien technology?",
                    "information_needed",
                    ":",
                    [
                        "Peer-reviewed journal articles on exoplanet biosignatures and SETI research.",
                        "Data sets from NASA's Kepler, TESS, and JWST missions, plus SETI signal archives.",
                    ],
                ],
            ],
        })
        planner = ResearchPlanner(provider="gemini")
        plan = planner._parse_response(raw_payload, "Extraterrestrial life?", "q-1")
        assert plan.topic == "Discoveries of Extraterrestrial Life and Space Phenomena"
        assert plan.key_questions == [
            "What evidence exists for extraterrestrial life beyond Earth?",
            "How have recent space missions contributed to our understanding of alien life and cosmic phenomena?",
        ]
        assert plan.sub_questions == [
            "What types of biosignatures have been detected in exoplanet atmospheres?",
            "What anomalies in cosmic background radiation could indicate alien technology?",
        ]
        assert plan.information_needed == [
            "Peer-reviewed journal articles on exoplanet biosignatures and SETI research.",
            "Data sets from NASA's Kepler, TESS, and JWST missions, plus SETI signal archives.",
        ]

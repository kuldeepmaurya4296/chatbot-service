"""Phase 8 production safety regression tests covering API contracts, auth, statelessness, overflow, failures, and cost telemetry."""
from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.config import settings
from app.main import app
from app.middleware.logging import log_interaction
from app.middleware.rate_limit import limiter
from app.rag.llm import (
    LLMProviderError,
    _enforce_context_window_guard,
    complete_llm,
    estimate_gemini_cost_usd,
    get_last_stream_meta,
    reset_stream_meta,
    stream_llm,
)
from app.rag.retriever import RetrievedChunk
from app.rag.session_manager import reset_memory_store, session_manager

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resets session store and rate limiter cleanly per test."""
    reset_memory_store()
    reset_stream_meta()
    limiter.reset()
    monkeypatch.setattr(settings, "app_env", "development")


def _parse_sse(raw: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw.strip().split("\n\n"):
        if block.startswith("data: "):
            events.append(json.loads(block[6:]))
    return events


def test_existing_apis_and_jwt_authentication_enforced() -> None:
    """Verifies /health stays healthy and /chat rejects missing or forged JWTs cleanly."""
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json().get("status") == "ok"

    no_auth = client.post("/chat", json={"message": "Hello"})
    assert no_auth.status_code in (401, 403)

    bad_auth = client.post(
        "/chat",
        json={"message": "Hello"},
        headers={"Authorization": "Bearer forged.jwt.token"},
    )
    assert bad_auth.status_code == 401


def test_session_management_and_temporary_stateless_chat_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies normal sessions persist turns while temporary=True runs completely statelessly."""
    sample = [
        RetrievedChunk(
            text="Bhopal office phone: +91 91091 41036 and email info@fakhriitservices.com.",
            source="mongo:companies",
            department="general",
            access_level="all",
            score=0.92,
            chunk_index=0,
        )
    ]
    monkeypatch.setattr("app.orchestration.nodes.retrieve", lambda *a, **kw: sample)
    monkeypatch.setattr("app.orchestration.nodes.stream_llm", lambda *a, **kw: iter(["Contact +91 91091 41036. Sources: mongo:companies"]))

    token = create_access_token(user_id="phase8_user", role="employee")
    headers = {"Authorization": f"Bearer {token}"}

    # Stateful persisted session
    resp = client.post("/chat", json={"message": "Office contact number?"}, headers=headers)
    assert resp.status_code == 200
    sid = resp.headers.get("X-Session-ID")
    assert sid
    done = next(ev for ev in _parse_sse(resp.text) if ev.get("done"))
    assert done["session_id"] == sid
    assert len(session_manager.get_session(sid, "phase8_user")["messages"]) >= 2

    # Stateless temporary mode
    temp_resp = client.post(
        "/chat",
        json={"message": "Office contact number?", "temporary": True},
        headers=headers,
    )
    assert temp_resp.status_code == 200
    assert temp_resp.headers.get("X-Temporary-Chat") == "true"
    assert "X-Session-ID" not in temp_resp.headers
    temp_done = next(ev for ev in _parse_sse(temp_resp.text) if ev.get("done"))
    assert temp_done["temporary"] is True
    assert "session_id" not in temp_done


def test_hinglish_conversation_support_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies Hinglish query executes end-to-end cleanly with language-matched fallback/answer."""
    monkeypatch.setattr("app.orchestration.nodes.retrieve", lambda *a, **kw: [])
    token = create_access_token(user_id="hinglish_user", role="employee")
    resp = client.post(
        "/chat",
        json={"message": "Kya maternity leave policy uplabdh hai?", "temporary": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    tokens = "".join(ev.get("token", "") for ev in _parse_sse(resp.text))
    assert any(w in tokens.lower() for w in ("maaf", "database", "bhopal", "fakhri"))


def test_token_overflow_guard_and_oversized_request_rejection() -> None:
    """Verifies gateway trims excessive message history and /chat rejects oversized messages with HTTP 400."""
    oversized_history = [{"role": "user", "content": "word " * 800} for _ in range(12)]
    msgs = (
        [{"role": "system", "content": "System prompt core"}]
        + oversized_history
        + [{"role": "user", "content": "Final question?"}]
    )
    trimmed = _enforce_context_window_guard(msgs, max_output_tokens=1024, context_window=3000)
    assert trimmed[0]["role"] == "system"
    assert trimmed[-1]["content"] == "Final question?"
    assert len(trimmed) < len(msgs)

    token = create_access_token(user_id="overflow_user", role="employee")
    bad = client.post(
        "/chat",
        json={"message": "x" * 1001},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert bad.status_code in (400, 422)


def test_timeout_and_provider_failure_emit_safe_sse_error_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies timeouts and Gemini provider errors yield controlled SSE error events without secrets."""
    monkeypatch.setattr(
        "app.orchestration.nodes.retrieve",
        lambda *a, **kw: [RetrievedChunk(text="Valid doc", source="mongo:companies", department="general", access_level="all", score=0.9, chunk_index=0)],
    )
    monkeypatch.setattr(
        "app.orchestration.nodes.stream_llm",
        lambda *a, **kw: (_ for _ in ()).throw(LLMProviderError("Gemini rate limit exceeded (429)")),
    )

    token = create_access_token(user_id="err_user", role="employee")
    resp = client.post(
        "/chat",
        json={"message": "Company info?", "temporary": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    err_ev = next(ev for ev in events if ev.get("error") is True and "code" in ev)
    assert err_ev["code"] == "LLM_PROVIDER_ERROR"
    assert "AIza" not in resp.text

    monkeypatch.setattr(
        "app.orchestration.nodes.stream_llm",
        lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("upstream timed out")),
    )
    resp_to = client.post(
        "/chat",
        json={"message": "Company info?", "temporary": True},
        headers={"Authorization": f"Bearer {token}"},
    )
    events_to = _parse_sse(resp_to.text)
    err_to = next(ev for ev in events_to if ev.get("error") is True and "code" in ev)
    assert err_to["code"] == "LLM_TIMEOUT"


def test_streaming_and_non_streaming_track_tokens_latency_and_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies both stream_llm and complete_llm record token consumption, latency_ms, and estimated_cost_usd."""
    fake_stream_chunk = SimpleNamespace(
        text="Verified streaming answer.",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(prompt_token_count=1200, candidates_token_count=300, total_token_count=1500),
        prompt_feedback=None,
    )
    fake_complete_resp = SimpleNamespace(
        text="Rewritten query",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=25, total_token_count=225),
        prompt_feedback=None,
    )

    class FakeModels:
        def generate_content_stream(self, **kwargs: Any):
            return iter([fake_stream_chunk])

        def generate_content(self, **kwargs: Any):
            return fake_complete_resp

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.models = FakeModels()

    fake_types = types.ModuleType("google.genai.types")
    fake_types.HttpOptions = lambda **kw: SimpleNamespace(**kw)
    fake_types.HttpRetryOptions = lambda **kw: SimpleNamespace(**kw)
    fake_types.GenerateContentConfig = lambda **kw: SimpleNamespace(**kw)
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeClient
    fake_genai.types = fake_types
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "AIzaDummyTestKeyForMocking12345")

    out_stream = "".join(stream_llm([{"role": "user", "content": "Hello"}]))
    assert out_stream == "Verified streaming answer."
    s_meta = get_last_stream_meta()
    assert s_meta["prompt_tokens"] == 1200
    assert s_meta["completion_tokens"] == 300
    assert s_meta["total_tokens"] == 1500
    assert s_meta["estimated_cost_usd"] == estimate_gemini_cost_usd(settings.llm_model, 1200, 300)
    assert s_meta["estimated_cost_usd"] > 0
    assert float(s_meta["latency_ms"]) >= 0.0

    out_complete = complete_llm([{"role": "user", "content": "Rewrite this"}])
    assert out_complete == "Rewritten query"
    c_meta = get_last_stream_meta()
    assert c_meta["prompt_tokens"] == 200
    assert c_meta["completion_tokens"] == 25
    assert c_meta["estimated_cost_usd"] > 0


def test_log_interaction_records_cost_and_masks_sensitive_tokens(caplog: pytest.LogCaptureFixture) -> None:
    """Verifies interaction logging masks credentials and emits token/cost/latency fields."""
    with caplog.at_level("INFO", logger="chatbot.access"):
        log_interaction(
            user_id="u_tele_01",
            question="Check Bearer secretToken123456 on mongodb://admin:pass123@host/db",
            sources=["mongo:companies"],
            latency_ms=42.75,
            model="gemini-3.5-flash-lite",
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
            estimated_cost_usd=0.00018,
        )
    payload = json.loads(caplog.records[-1].message)
    assert "secretToken123456" not in payload["question"]
    assert "pass123" not in payload["question"]
    assert payload["model"] == "gemini-3.5-flash-lite"
    assert payload["total_tokens"] == 1200
    assert payload["estimated_cost_usd"] == 0.00018
    assert payload["latency_ms"] == 42.75

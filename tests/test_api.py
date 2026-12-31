"""Integration and unit tests for FastAPI health and chat SSE endpoints across both orchestrators."""
from __future__ import annotations

import json
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.auth.jwt import create_access_token
from app.config import settings
from app.main import app
from app.middleware.rate_limit import limiter

client = TestClient(app)


@pytest.fixture(autouse=True)
def force_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forces mock LLM provider and calibrated threshold across all tests."""
    monkeypatch.setattr(settings, "llm_provider", "mock")
    monkeypatch.setattr(settings, "rag_score_threshold", 0.80)


@pytest.fixture(params=["langgraph"])
def orchestrator_mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Runs test in 'langgraph' orchestrator mode."""
    mode: str = request.param
    monkeypatch.setattr(settings, "orchestrator", mode)
    return mode


def _parse_sse(raw_text: str) -> tuple[str, list[str]]:
    """Extracts joined text and sources list from raw SSE data lines."""
    tokens: list[str] = []
    sources: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("data: "):
            data = json.loads(line[6:])
            if "token" in data:
                tokens.append(data["token"])
            if data.get("done") is True:
                sources = data.get("sources", [])
    return "".join(tokens), sources


def test_health_endpoint(orchestrator_mode: str) -> None:
    """Verifies that GET /health returns 200 with status ok, active orchestrator, and llm_provider."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "1.0.0"
    assert data["orchestrator"] == orchestrator_mode
    assert data["llm_provider"] in ("mock", "groq", "openai", "gemini")
    assert isinstance(data["require_tenant_isolation"], bool)


def test_health_llm_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that placeholder or missing keys resolve to 'mock' and never leak secrets."""
    # When configured for groq but with placeholder key
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "your-groq-api-key-here")
    resp = client.get("/health")
    assert resp.json()["llm_provider"] == "mock"
    assert "your-groq" not in resp.text

    # When configured with a valid key
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test_valid_fake_key_12345")
    resp_valid = client.get("/health")
    assert resp_valid.json()["llm_provider"] == "groq"
    assert "gsk_test" not in resp_valid.text



def test_chat_unauthorized(orchestrator_mode: str) -> None:
    """Verifies that POST /chat rejects requests missing a Bearer JWT."""
    resp = client.post("/chat", json={"message": "Hello"})
    assert resp.status_code == 401
    assert "credentials" in resp.json()["detail"].lower()


def test_chat_invalid_token(orchestrator_mode: str) -> None:
    """Verifies that POST /chat rejects invalid JWT tokens."""
    headers = {"Authorization": "Bearer invalid.jwt.token"}
    resp = client.post("/chat", json={"message": "Hello"}, headers=headers)
    assert resp.status_code == 401


def test_chat_employee_allowed(orchestrator_mode: str) -> None:
    """Verifies that an employee receives answers from employee handbook."""
    token = create_access_token(user_id="emp_test", role="employee")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": "What is the leave policy?"}

    resp = client.post("/chat", json=payload, headers=headers)
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    text, sources = _parse_sse(resp.text)
    assert "employee_handbook.md" in sources


def test_chat_employee_forbidden_doc(orchestrator_mode: str) -> None:
    """Verifies that an employee cannot access confidential HR salary bands."""
    token = create_access_token(user_id="emp_test", role="employee")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": "What are the salary bands for L1 and L2?"}

    resp = client.post("/chat", json=payload, headers=headers)
    assert resp.status_code == 200
    text, sources = _parse_sse(resp.text)
    assert "hr_benefits.md" not in sources
    assert "enough information" in text
    assert sources == []


def test_chat_hr_allowed_doc(orchestrator_mode: str) -> None:
    """Verifies that an HR user successfully retrieves HR confidential data."""
    token = create_access_token(user_id="hr_test", role="hr")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": "What are the salary bands for L1 and L2?"}

    resp = client.post("/chat", json=payload, headers=headers)
    assert resp.status_code == 200
    text, sources = _parse_sse(resp.text)
    assert "hr_benefits.md" in sources


def test_chat_role_spoofing_ignored(orchestrator_mode: str) -> None:
    """Verifies that role injected into request body is completely ignored."""
    token = create_access_token(user_id="emp_test", role="employee")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "message": "What are the salary bands for L1 and L2?",
        "role": "hr",
    }
    resp = client.post("/chat", json=payload, headers=headers)
    assert resp.status_code == 200
    text, sources = _parse_sse(resp.text)
    assert "hr_benefits.md" not in sources
    assert sources == []


def test_chat_message_length_validation(orchestrator_mode: str) -> None:
    """Verifies that messages exceeding max length are rejected."""
    token = create_access_token(user_id="emp_test", role="employee")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": "a" * 1500}

    resp = client.post("/chat", json=payload, headers=headers)
    assert resp.status_code == 422


def test_rate_limiter(orchestrator_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that exceeding the rate limit returns HTTP 429."""
    monkeypatch.setattr(settings, "rate_limit", "5/minute")
    limiter.reset()
    token = create_access_token(user_id="rate_limited_user", role="employee")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": "What is the leave policy?"}

    hit_429 = False
    for _ in range(10):
        resp = client.post("/chat", json=payload, headers=headers)
        if resp.status_code == 429:
            hit_429 = True
            break
    limiter.reset()
    assert hit_429 is True


def test_chat_temporary_mode_does_not_persist_session(
    orchestrator_mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies temporary chat streams answers without creating or storing server sessions while keeping RBAC."""
    from app.rag.session_manager import _MEMORY_SESSIONS, reset_memory_store, session_manager

    reset_memory_store()
    called = False

    def fail_if_called(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("Session persistence must not run in temporary mode")

    monkeypatch.setattr(session_manager, "get_or_create_session", fail_if_called)
    monkeypatch.setattr(session_manager, "save_user_message", fail_if_called)
    monkeypatch.setattr(session_manager, "save_assistant_message", fail_if_called)

    token = create_access_token(user_id="temp_emp", role="employee")
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "message": "What is the leave policy?",
        "history": [{"role": "user", "content": "Hello"}],
        "temporary": True,
    }
    resp = client.post("/chat", json=payload, headers=headers)
    assert resp.status_code == 200
    assert called is False
    assert "x-session-id" not in resp.headers
    assert resp.headers.get("x-temporary-chat") == "true"
    assert len(_MEMORY_SESSIONS) == 0

    events = [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    done_ev = next(ev for ev in events if ev.get("done") is True)
    assert done_ev.get("temporary") is True
    assert "session_id" not in done_ev
    assert "employee_handbook.md" in done_ev["sources"]

    # RBAC remains enforced in temporary mode
    hr_resp = client.post(
        "/chat",
        json={"message": "What are the salary bands for L1 and L2?", "temporary": True},
        headers=headers,
    )
    assert hr_resp.status_code == 200
    _, hr_sources = _parse_sse(hr_resp.text)
    assert "hr_benefits.md" not in hr_sources


def test_chat_cross_company_session_rejected_and_token_generator_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies token generator company defaults and strict 403 contract when session company_id changes."""
    from app.auth.jwt import decode_jwt_token  # noqa: PLC0415
    from app.rag.session_manager import _MEMORY_SESSIONS, session_manager  # noqa: PLC0415
    from scripts.generate_tokens import generate_dev_tokens  # noqa: PLC0415

    monkeypatch.setattr(session_manager, "_col_or_fallback", lambda: None)
    _MEMORY_SESSIONS.clear()
    default_tokens = generate_dev_tokens()
    scoped_tokens = generate_dev_tokens(company_id="comp-A")

    assert decode_jwt_token(default_tokens["super_admin"]).company_id is None
    assert decode_jwt_token(scoped_tokens["super_admin"]).company_id == "comp-A"

    legacy_sess = session_manager.create_session(None, "atul_bangre", "super-admin", company_id=None)
    legacy_sid = str(legacy_sess["session_id"])

    # Sending legacy company_id=None session under comp-A JWT must fail closed with clear 403 mismatch detail
    resp_403 = client.post(
        "/chat",
        json={"message": "hi", "session_id": legacy_sid},
        headers={"Authorization": f"Bearer {scoped_tokens['super_admin']}"},
    )
    assert resp_403.status_code == 403
    assert "session belongs to another" in resp_403.json()["detail"].lower()

    # Retrying cleanly without stale session_id issues a new comp-A-bound session
    resp_ok = client.post(
        "/chat",
        json={"message": "What are the leave policies?", "history": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": f"Bearer {scoped_tokens['super_admin']}"},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.headers.get("x-session-id")
    assert resp_ok.headers.get("x-session-id") != legacy_sid


def test_bson_out_of_range_datetime_serialization_and_csv_export_preflight() -> None:
    """Verifies out-of-range BSON DatetimeMS values normalize cleanly and denied CSV exports fail pre-stream."""
    from bson.datetime_ms import DatetimeMS  # noqa: PLC0415
    from app.rag.mongo_serializer import normalize_bson_value  # noqa: PLC0415

    # Year 37559 raises InvalidBSON if .as_datetime() is called directly
    out_of_range = DatetimeMS(1125899906842624)
    normalized = normalize_bson_value(out_of_range)
    assert isinstance(normalized, str)
    assert "DatetimeMS" in normalized

    # Denied role on streaming CSV export returns HTTP 403 cleanly instead of an empty 200 stream
    emp_tok = create_access_token(user_id="emp_1", role="employee")
    resp = client.get(
        "/entities/reports/export?report_type=pending_invoices&fmt=csv",
        headers={"Authorization": f"Bearer {emp_tok}"},
    )
    assert resp.status_code == 403


def test_gemini_dev_resilience_timeout_and_prod_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies Gemini bounded timeout option, dev fallback when rate-limited, and fail-closed prod errors."""
    import sys
    import types
    from app.rag import llm  # noqa: PLC0415

    captured_opts: list[object] = []

    class _RateLimitedChat:
        def send_message(self, prompt: str, stream: bool = True, **kwargs: object) -> object:
            del prompt, stream
            captured_opts.append(kwargs.get("request_options"))
            raise RuntimeError("429 TooManyRequests")

    class _RateLimitedModel:
        def __init__(self, **_k: object) -> None:
            pass

        def start_chat(self, **_k: object) -> _RateLimitedChat:
            return _RateLimitedChat()

    fake_genai = types.SimpleNamespace(configure=lambda **_k: None, GenerativeModel=_RateLimitedModel)
    fake_google = types.ModuleType("google")
    fake_google.generativeai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.generativeai", fake_genai)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-fake-test")
    monkeypatch.setattr(settings, "groq_api_key", "")

    # Development falls back gracefully without hanging; timeout/retry kwargs passed cleanly
    monkeypatch.setattr(settings, "app_env", "development")
    llm.reset_stream_meta()
    dev_out = "".join(llm.stream_llm([{"role": "user", "content": '<question>Leave policy</question>\n<context><document source="md:policy">39 leaves</document></context>'}]))
    assert "39 leaves" in dev_out or "company documentation" in dev_out
    assert all(isinstance(opt, dict) and opt.get("timeout") == 8.0 and opt.get("retry") is None for opt in captured_opts)

    # Production still fails closed with LLMProviderError
    llm.reset_stream_meta()
    monkeypatch.setattr(settings, "app_env", "production")
    with pytest.raises(llm.LLMProviderError):
        list(llm.stream_llm([{"role": "user", "content": "hi"}]))


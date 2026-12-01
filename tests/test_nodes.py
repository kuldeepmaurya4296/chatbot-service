"""Unit tests for LangGraph pipeline nodes, edges, role security, and execution."""
from __future__ import annotations

import logging
import pytest

from app.config import settings
from app.orchestration.graph import build_chat_graph, execute_graph
from app.orchestration.nodes import (
    FALLBACK_MESSAGE,
    authorize_node,
    finalize_node,
    generate_node,
    no_context_node,
    retrieve_node,
    route_after_retrieve,
)
from app.orchestration.state import ChatState
from app.rag.retriever import RetrievedChunk


@pytest.fixture(autouse=True)
def force_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforces mock LLM provider across all node unit tests."""
    monkeypatch.setattr(settings, "llm_provider", "mock")


def test_authorize_node_valid_roles() -> None:
    """Verifies that employee and hr roles are successfully authorized."""
    emp_state: ChatState = {"user_id": "u1", "role": "employee"}
    assert authorize_node(emp_state) == {"status": "authorized"}

    hr_state: ChatState = {"user_id": "u2", "role": "hr"}
    assert authorize_node(hr_state) == {"status": "authorized"}


def test_authorize_node_unknown_role_denies(caplog: pytest.LogCaptureFixture) -> None:
    """Verifies that an unknown role sets status=denied and emits a warning log."""
    with caplog.at_level(logging.WARNING):
        state: ChatState = {"user_id": "u_bad", "role": "contractor"}
        result = authorize_node(state)

    assert result == {"status": "denied"}
    assert "Access denied: invalid or missing role 'contractor'" in caplog.text


def test_authorize_node_missing_role_denies() -> None:
    """Verifies that missing or empty role sets status=denied."""
    state: ChatState = {"user_id": "u_anon", "role": ""}
    assert authorize_node(state) == {"status": "denied"}


def test_retrieve_node_denied_status_never_queries_vector_store() -> None:
    """Verifies that status=denied bypasses vector store and returns empty chunks."""
    state: ChatState = {
        "status": "denied",
        "role": "employee",
        "question": "What is the leave policy?",
    }
    result = retrieve_node(state)
    assert result == {"chunks": [], "sources": []}


def test_retrieve_node_missing_role_returns_empty() -> None:
    """Verifies that missing role returns empty chunks without querying vector store."""
    state: ChatState = {
        "status": "authorized",
        "role": "",
        "question": "What is the leave policy?",
    }
    result = retrieve_node(state)
    assert result == {"chunks": [], "sources": []}


def test_employee_never_gets_hr_chunks() -> None:
    """Verifies that employee query for confidential salary data never returns mongo:teammembers."""
    state: ChatState = {
        "status": "authorized",
        "role": "employee",
        "question": "What are the salary bands for engineering?",
    }
    result = retrieve_node(state)
    sources = result["sources"]
    assert "mongo:teammembers" not in sources


def test_hr_gets_both_chunks() -> None:
    """Verifies that an HR user can retrieve confidential HR chunks."""
    state: ChatState = {
        "status": "authorized",
        "role": "hr",
        "question": "What are the salary bands for engineering?",
    }
    result = retrieve_node(state)
    sources = result["sources"]
    assert "mongo:teammembers" in sources


def test_route_after_retrieve_no_chunks_goes_to_no_context() -> None:
    """Verifies conditional edge routes to no_context when chunks list is empty."""
    state: ChatState = {"status": "authorized", "chunks": []}
    assert route_after_retrieve(state) == "no_context"


def test_route_after_retrieve_denied_status_goes_to_no_context() -> None:
    """Verifies conditional edge routes to no_context when status is denied."""
    dummy_chunk = RetrievedChunk("text", "doc.md", "dept", "all", 0.9, 0)
    state: ChatState = {"status": "denied", "chunks": [dummy_chunk]}
    assert route_after_retrieve(state) == "no_context"


def test_route_after_retrieve_with_chunks_goes_to_generate() -> None:
    """Verifies conditional edge routes to generate when valid chunks exist."""
    dummy_chunk = RetrievedChunk("text", "doc.md", "dept", "all", 0.9, 0)
    state: ChatState = {"status": "authorized", "chunks": [dummy_chunk]}
    assert route_after_retrieve(state) == "generate"


def test_no_context_node_sets_fallback_without_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies no_context sets the standard fallback message without calling stream_llm."""
    def fake_llm(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("LLM must not be called on no_context path")

    monkeypatch.setattr("app.orchestration.nodes.stream_llm", fake_llm)

    state: ChatState = {"question": "unanswerable question"}
    result = no_context_node(state)
    from app.rag.prompt import FALLBACK_RESPONSES, GREETING_RESPONSES  # noqa: PLC0415
    assert result["answer_text"] in FALLBACK_RESPONSES
    assert result["status"] == "no_context"


def test_no_context_node_greeting_response() -> None:
    """Verifies no_context returns a friendly greeting for greetings without vector search."""
    state: ChatState = {"question": "hellow"}
    result = no_context_node(state)
    from app.rag.prompt import GREETING_RESPONSES  # noqa: PLC0415
    assert result["answer_text"] in GREETING_RESPONSES
    assert result["status"] == "no_context"


def test_generate_node_streams_tokens() -> None:
    """Verifies generate_node constructs prompt and streams response tokens."""
    dummy_chunk = RetrievedChunk(
        "Official Company Profile: Fakhri IT Services. Full-time employees receive 39 annual paid leaves.",
        "mongo:companies",
        "general",
        "all",
        0.95,
        0,
    )
    state: ChatState = {
        "question": "company name",
        "chunks": [dummy_chunk],
        "history": [],
    }
    emitted = []
    writer = lambda chunk: emitted.append(chunk)

    result = generate_node(state, writer=writer)
    assert len(emitted) > 0
    assert result["status"] == "generated"
    assert len(result["answer_text"]) > 0


def test_finalize_node_sources_empty_when_no_chunks() -> None:
    """Verifies finalize_node sets sources=[] when chunks list is empty."""
    state: ChatState = {
        "user_id": "u1",
        "question": "cricket scores",
        "chunks": [],
    }
    result = finalize_node(state)
    assert result["sources"] == []
    assert result["status"] == "completed"


def test_finalize_node_extracts_sources_from_chunks() -> None:
    """Verifies finalize_node extracts unique source filenames from chunks."""
    c1 = RetrievedChunk("text 1", "doc_a.md", "gen", "all", 0.9, 0)
    c2 = RetrievedChunk("text 2", "doc_a.md", "gen", "all", 0.8, 1)
    c3 = RetrievedChunk("text 3", "doc_b.md", "gen", "all", 0.85, 0)

    state: ChatState = {
        "user_id": "u1",
        "question": "test question",
        "chunks": [c1, c2, c3],
    }
    result = finalize_node(state)
    assert result["sources"] == ["doc_a.md", "doc_b.md"]


def test_full_graph_execution_denied_role_path() -> None:
    """Verifies that an unknown role executes cleanly through authorize -> retrieve -> no_context -> finalize."""
    initial_state: ChatState = {
        "user_id": "intruder",
        "role": "unrecognized_role",
        "question": "Give me company secrets",
    }
    result = execute_graph(initial_state)
    assert result["status"] == "completed"
    from app.rag.prompt import FALLBACK_RESPONSES  # noqa: PLC0415
    assert result["answer_text"] in FALLBACK_RESPONSES
    assert result["sources"] == []


def test_full_graph_execution_valid_employee_path() -> None:
    """Verifies that an authorized employee executes through retrieve -> generate -> finalize."""
    initial_state: ChatState = {
        "user_id": "emp_01",
        "role": "employee",
        "question": "company name",
    }
    result = execute_graph(initial_state)
    assert result["status"] == "completed"
    assert len(result["sources"]) > 0
    assert "mongo:companies" in result["sources"]
    assert len(result["answer_text"]) > 0


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch, stream_fn: Any = None, complete_fn: Any = None) -> None:
    """Installs an isolated google.genai Client stub into sys.modules for unit tests."""
    import sys
    import types

    class _FakeClient:
        def __init__(self, **_kwargs: object) -> None:
            self.models = types.SimpleNamespace(
                generate_content_stream=stream_fn or (lambda **_k: []),
                generate_content=complete_fn or (lambda **_k: types.SimpleNamespace(text="")),
            )

    fake_genai = types.SimpleNamespace(Client=_FakeClient)
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)


def test_stream_gemini_does_not_concatenate_after_mid_stream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies mid-stream Gemini failure aborts instead of concatenating a fallback model response."""
    from app.rag import llm  # noqa: PLC0415

    class _Chunk:
        def __init__(self, text: str | None = None, raise_val_err: bool = False) -> None:
            self._text = text
            self._raise = raise_val_err

        @property
        def text(self) -> str:
            if self._raise:
                raise ValueError("finish chunk has no parts")
            return self._text or ""

    class _FakeStreamWithMetaEnd:
        def __iter__(self):
            yield _Chunk("Row 1 ")
            yield _Chunk(raise_val_err=True)
            yield _Chunk("complete")

    class _FakeBrokenMidStream:
        def __iter__(self):
            yield _Chunk("13 EMP-1")
            raise RuntimeError("mid-stream disconnect")

    call_count = {"n": 0}

    def _stream(*, model: str, **_kwargs: object):
        del model
        call_count["n"] += 1
        return _FakeStreamWithMetaEnd() if call_count["n"] == 1 else _FakeBrokenMidStream()

    _install_fake_genai(monkeypatch, stream_fn=_stream)
    monkeypatch.setattr(llm.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(llm.settings, "llm_model", "gemini-3.5-flash")

    # 1. Trailing metadata chunk raising ValueError completes without restarting fallback model
    out = "".join(llm._stream_gemini([{"role": "user", "content": "hi"}]))
    assert out == "Row 1 complete"
    assert call_count["n"] == 1

    # 2. Broken mid-stream raises cleanly without invoking second fallback model
    call_count["n"] = 1
    with pytest.raises(RuntimeError, match="mid-stream disconnect"):
        list(llm._stream_gemini([{"role": "user", "content": "hi"}]))
    assert call_count["n"] == 2


def test_attempt_generation_discards_partial_output_on_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies generate retry discards interrupted partial chunks rather than concatenating answers."""
    from app.orchestration import nodes  # noqa: PLC0415

    attempts = {"count": 0}

    def flaky_stream(_messages: list[dict[str, str]]):
        attempts["count"] += 1
        if attempts["count"] == 1:
            yield "13 | Fatema Shabbir | EMP-1"
            raise RuntimeError("truncated mid-stream")
        yield "Clean complete directory response"

    monkeypatch.setattr(nodes, "stream_llm", flaky_stream)
    chunk = RetrievedChunk("Employee directory data", "mongo:users", "general", "all", 0.9, 0)
    val_res, retries = nodes._attempt_generation([{"role": "user", "content": "employees"}], [chunk], "employees")

    assert retries == 0
    assert attempts["count"] == 2
    assert val_res.cleaned_answer == "Clean complete directory response"
    assert "EMP-1" not in val_res.cleaned_answer


def test_retry_stays_on_single_gemini_model_for_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies transient errors retry strictly on the same Gemini model without switching to fallback models."""
    from app.orchestration import nodes  # noqa: PLC0415
    from app.rag import llm  # noqa: PLC0415

    seen_models: list[str] = []
    attempts = {"n": 0}

    class _Chunk:
        def __init__(self, text: str) -> None:
            self.text = text

    def _stream(*, model: str, **_kwargs: object):
        seen_models.append(model)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("transient timeout")
        yield _Chunk("Full clean same-model response")

    _install_fake_genai(monkeypatch, stream_fn=_stream)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    monkeypatch.setattr(llm.settings, "llm_provider", "gemini")
    monkeypatch.setattr(llm.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(llm.settings, "llm_model", "gemini-3.5-flash")
    monkeypatch.setattr(nodes, "stream_llm", llm.stream_llm)

    answer = nodes._generate_raw_answer([{"role": "user", "content": "list staff"}])
    assert answer == "Full clean same-model response"
    assert seen_models == ["gemini-3.5-flash", "gemini-3.5-flash"]


def test_gemini_failure_and_truncation_behavior_without_mock_or_model_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies persistent failures raise controlled LLMProviderError without mock, and MAX_TOKENS keeps output."""
    import types
    from app.orchestration import nodes  # noqa: PLC0415
    from app.rag import llm  # noqa: PLC0415

    assert nodes._is_truncated_response("| # | Name |\n|---|---|\n| 40 | **") is True
    assert nodes._is_truncated_response("| # | Name |\n|---|---|\n| 40 | **Zenab Husain** |") is False
    assert llm._is_safety_or_blocked_finish(3) is True
    assert llm._is_safety_or_blocked_finish("SAFETY") is True
    assert llm._is_safety_or_blocked_finish(2) is False
    assert llm._is_max_tokens_finish("MAX_TOKENS") is True
    assert llm._is_max_tokens_finish(2) is True
    assert llm._is_max_tokens_finish(1) is False

    seen_models: list[str] = []

    class _FinChunk:
        def __init__(self, text: str, finish_reason: str | None = None) -> None:
            self.text = text
            self.candidates = [types.SimpleNamespace(finish_reason=finish_reason)] if finish_reason is not None else []

    def _trunc_stream(*, model: str, **_kwargs: object):
        seen_models.append(model)
        yield _FinChunk("| # | Name |\n|---|---|\n| 40 | **Zenab Husain** |", finish_reason="MAX_TOKENS")

    _install_fake_genai(monkeypatch, stream_fn=_trunc_stream)
    monkeypatch.setattr(llm.settings, "llm_provider", "gemini")
    monkeypatch.setattr(llm.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(llm.settings, "llm_model", "gemini-3.5-flash")
    monkeypatch.setattr(nodes, "stream_llm", llm.stream_llm)

    answer = nodes._generate_raw_answer([{"role": "user", "content": "all 40 employees"}])
    assert "| 40 | **Zenab Husain** |" in answer
    assert seen_models == ["gemini-3.5-flash"]
    assert llm.get_last_stream_meta()["truncated"] is True

    # Persistent failure in development must raise LLMProviderError (never mock output, never switch model)
    seen_fail_models: list[str] = []

    def _fail_stream(*, model: str, **_kwargs: object):
        seen_fail_models.append(model)
        raise TimeoutError("Gemini upstream unavailable")

    _install_fake_genai(monkeypatch, stream_fn=_fail_stream)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    monkeypatch.setattr(llm.settings, "app_env", "development")

    with pytest.raises(llm.LLMProviderError):
        nodes._generate_raw_answer([{"role": "user", "content": "list staff"}])
    assert set(seen_fail_models) == {"gemini-3.5-flash"}


def test_gemini_429_daily_quota_vs_temp_rate_limit_vs_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies daily 429 fails fast with 0 retries, temp 429 respects Retry-After, and 400 stays distinct."""
    import types
    from app.rag import llm  # noqa: PLC0415

    monkeypatch.setattr(llm.settings, "llm_provider", "gemini")
    monkeypatch.setattr(llm.settings, "llm_model", "gemini-3.5-flash")
    monkeypatch.setattr(llm.settings, "gemini_api_key", "AIza-test-key")

    class _APIError(Exception):
        def __init__(self, message: str, code: int, status: str, retry_after: str | None = None) -> None:
            super().__init__(message)
            self.code = code
            self.status = status
            self.response = types.SimpleNamespace(
                status_code=code,
                headers={"Retry-After": retry_after} if retry_after else {},
            )

    # 1. Daily Free Tier quota exhaustion -> 1 attempt only, ZERO sleeps, no model switch
    daily_attempts: list[str] = []
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))

    def _daily_429(*, model: str, **_kwargs: object):
        daily_attempts.append(model)
        raise _APIError(
            "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: generate_content_free_tier_requests, limit: 20 per day.",
            code=429,
            status="RESOURCE_EXHAUSTED",
        )

    _install_fake_genai(monkeypatch, stream_fn=_daily_429)
    with pytest.raises(llm.LLMProviderError, match="daily request quota exhausted"):
        list(llm.stream_llm([{"role": "user", "content": "hi"}]))
    assert daily_attempts == ["gemini-3.5-flash"]
    assert sleeps == []

    # 2. HTTP 400 BadRequest -> fail fast, ZERO retries, distinct error message
    bad_attempts = {"n": 0}

    def _bad_req(*, model: str, **_kwargs: object):
        del model
        bad_attempts["n"] += 1
        raise _APIError("400 INVALID_ARGUMENT: invalid payload", code=400, status="INVALID_ARGUMENT")

    _install_fake_genai(monkeypatch, complete_fn=_bad_req)
    with pytest.raises(llm.LLMProviderError, match="400 BadRequest"):
        llm.complete_llm([{"role": "user", "content": "rewrite"}])
    assert bad_attempts["n"] == 1
    assert sleeps == []

    # 3. Temporary RPM rate-limit 429 with Retry-After -> retries on same model and succeeds
    rpm_models: list[str] = []

    def _rpm_429_then_ok(*, model: str, **_kwargs: object):
        rpm_models.append(model)
        if len(rpm_models) == 1:
            raise _APIError("429 RESOURCE_EXHAUSTED: Requests per minute exceeded, please check your plan and billing details.", code=429, status="RESOURCE_EXHAUSTED", retry_after="1.5")
        yield types.SimpleNamespace(text="Recovered answer", candidates=[types.SimpleNamespace(finish_reason="STOP")])

    _install_fake_genai(monkeypatch, stream_fn=_rpm_429_then_ok)
    out = "".join(llm.stream_llm([{"role": "user", "content": "hi"}]))
    assert out == "Recovered answer"
    assert rpm_models == ["gemini-3.5-flash", "gemini-3.5-flash"]
    assert sleeps == [1.5]

    # 4. Safety / prompt block raises controlled LLMProviderError without mock fallback
    def _safety_stream(*, model: str, **_kwargs: object):
        del model
        yield types.SimpleNamespace(text="", prompt_feedback=types.SimpleNamespace(block_reason="SAFETY"), candidates=[])

    _install_fake_genai(monkeypatch, stream_fn=_safety_stream)
    with pytest.raises(llm.LLMProviderError, match="blocked"):
        list(llm.stream_llm([{"role": "user", "content": "unsafe"}]))


def test_query_rewrite_uses_same_single_gemini_model_and_no_rewrite_model_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies query rewriting uses settings.llm_model without separate rewrite_model config."""
    import types
    from app.rag import condense  # noqa: PLC0415

    assert not hasattr(settings, "rewrite_model")
    seen_models: list[str] = []

    def _complete(*, model: str, **_kwargs: object) -> Any:
        seen_models.append(model)
        return types.SimpleNamespace(text="Annual paid leave carry forward policy", candidates=[types.SimpleNamespace(finish_reason="STOP")])

    _install_fake_genai(monkeypatch, complete_fn=_complete)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "llm_model", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-test-rewrite-key")
    monkeypatch.setattr(settings, "query_rewrite", True)
    monkeypatch.setattr(settings, "rewrite_backend", "llm")

    history = [
        {"role": "user", "content": "How many annual paid leaves do employees get?"},
        {"role": "assistant", "content": "Employees get 15 earned leaves annually."},
    ]
    rewritten = condense.condense_query("Can I carry them forward?", history=history)
    assert rewritten == "Annual paid leave carry forward policy"
    assert seen_models == ["gemini-3.5-flash"]


def test_chat_endpoint_returns_controlled_sse_error_when_gemini_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies POST /chat returns a controlled SSE error without mock fallback when Gemini fails."""
    import json
    from fastapi.testclient import TestClient
    from app.auth.jwt import create_access_token
    from app.main import app
    from app.rag import llm  # noqa: PLC0415

    client = TestClient(app)
    token = create_access_token(user_id="err_user", role="employee")
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr("app.rag.condense.get_active_llm_provider", lambda: "gemini")
    monkeypatch.setattr(
        "app.orchestration.nodes.retrieve",
        lambda *_a, **_k: [
            RetrievedChunk(
                text="Fakhri IT Services paid leave policy from MongoDB.",
                source="mongo:leave_policy",
                department="hr",
                access_level="employee",
                score=0.92,
                chunk_index=0,
            )
        ],
    )

    resp = client.post(
        "/chat",
        json={"message": "What is the leave policy?"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    err_ev = next(ev for ev in events if ev.get("error") is True and "code" in ev)
    assert err_ev["code"] == "LLM_PROVIDER_ERROR"
    assert "According to company documentation" not in resp.text
    assert "mock dev mode" not in resp.text
    assert llm.LLMProviderError.__name__ not in resp.text


def test_genai_client_enforces_safe_deadline_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies google-genai HttpOptions enforces a safe >=30s (30000ms) server deadline floor."""
    import sys
    import types
    from app.rag import llm  # noqa: PLC0415

    captured_opts: list[dict[str, Any]] = []

    class _FakeHttpOptions:
        def __init__(self, **kwargs: Any) -> None:
            captured_opts.append(kwargs)

    class _FakeRetryOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

    fake_types = types.SimpleNamespace(
        HttpOptions=_FakeHttpOptions,
        HttpRetryOptions=_FakeRetryOptions,
    )
    fake_genai = types.SimpleNamespace(Client=_FakeClient, types=fake_types)
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    llm._build_genai_client(timeout_s=5.0)
    llm._build_genai_client(timeout_s=45.0)
    assert captured_opts[0]["timeout"] == 30000
    assert captured_opts[1]["timeout"] == 45000


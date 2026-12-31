"""Regression tests for Step 6 Gemini & Groq streaming resilience and truncation fidelity (Defect #11)."""
from __future__ import annotations

import sys
import types
from typing import Any  # Dynamic SDK mocks

import pytest

from app.config import settings
from app.orchestration import nodes
from app.rag import llm
from app.rag.retriever import RetrievedChunk


def test_defect11_gemini_capped_stream_preserves_partial_text_and_sets_truncated_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces finish_reason=MAX_TOKENS stream cap and verifies accumulated partial text & truncation flags."""
    class _FakeChat:
        def send_message(self, prompt: str, stream: bool = True) -> Any:
            del prompt, stream
            return [
                types.SimpleNamespace(text="Invoice FISIPL001 INR 5,900.00. ", candidates=[types.SimpleNamespace(finish_reason=None)]),
                types.SimpleNamespace(text="Invoice FISIPL002 INR 11,800.00", candidates=[types.SimpleNamespace(finish_reason=2)]),
            ]

    class _FakeModel:
        def __init__(self, **_k: object) -> None:
            pass

        def start_chat(self, **_k: object) -> _FakeChat:
            return _FakeChat()

    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.generativeai", types.SimpleNamespace(configure=lambda **_k: None, GenerativeModel=_FakeModel))
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-fake-test")
    monkeypatch.setattr(settings, "llm_model", "gemini-3.5-flash")
    monkeypatch.setattr(settings, "max_output_tokens", 128)
    monkeypatch.setattr(settings, "app_env", "production")

    llm.reset_stream_meta()
    out = "".join(llm.stream_llm([{"role": "user", "content": "list invoices"}]))
    meta = llm.get_last_stream_meta()
    assert out == "Invoice FISIPL001 INR 5,900.00. Invoice FISIPL002 INR 11,800.00"
    assert meta["truncated"] is True
    assert meta["finish_reason"] == "max_tokens"
    assert meta["partial_text"] == out
    assert meta["content_filtered"] is False


def test_defect11_gemini_stream_failure_falls_back_to_non_streaming_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies stream=True pre-yield failure falls back safely to non-streaming completion on same model."""
    calls: list[bool] = []

    class _FakeChat:
        def send_message(self, prompt: str, stream: bool = True) -> Any:
            del prompt
            calls.append(stream)
            if stream:
                raise RuntimeError("REST streaming chunk decode failure")
            return types.SimpleNamespace(
                text="",
                candidates=[
                    types.SimpleNamespace(
                        finish_reason=2,
                        content=types.SimpleNamespace(parts=[types.SimpleNamespace(text="Recovered non-stream partial answer.")]),
                    )
                ],
            )

    class _FakeModel:
        def __init__(self, **_k: object) -> None:
            pass

        def start_chat(self, **_k: object) -> _FakeChat:
            return _FakeChat()

    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.generativeai", types.SimpleNamespace(configure=lambda **_k: None, GenerativeModel=_FakeModel))
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-fake-test")
    monkeypatch.setattr(settings, "llm_model", "gemini-3.5-flash")

    llm.reset_stream_meta()
    out = "".join(llm.stream_llm([{"role": "user", "content": "hello"}]))
    meta = llm.get_last_stream_meta()
    assert calls == [True, False]
    assert out == "Recovered non-stream partial answer."
    assert meta["used_fallback"] == "non_stream"
    assert meta["truncated"] is True
    assert meta["finish_reason"] == "max_tokens"


def test_defect11_gemini_safety_blocked_and_groq_parity_never_claim_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies Gemini SAFETY blocks fail cleanly, generate_node marks truncated, and Groq parity holds."""
    class _SafetyChat:
        def send_message(self, prompt: str, stream: bool = True) -> Any:
            del prompt, stream
            return [types.SimpleNamespace(text="blocked", candidates=[types.SimpleNamespace(finish_reason=3)])]

    class _SafetyModel:
        def __init__(self, **_k: object) -> None:
            pass

        def start_chat(self, **_k: object) -> _SafetyChat:
            return _SafetyChat()

    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.generativeai", types.SimpleNamespace(configure=lambda **_k: None, GenerativeModel=_SafetyModel))
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-fake-test")

    with pytest.raises(llm.LLMProviderError):
        list(llm.stream_llm([{"role": "user", "content": "unsafe"}]))
    assert llm.get_last_stream_meta()["content_filtered"] is True

    # End-to-end generate_node with capped Gemini stream preserves real text & sets truncated=True
    class _CappedChat:
        def send_message(self, prompt: str, stream: bool = True) -> Any:
            del prompt, stream
            return [types.SimpleNamespace(text="Invoice FISIPL001 is Paid for INR 5,900.00.", candidates=[types.SimpleNamespace(finish_reason=2)])]

    class _CappedModel:
        def __init__(self, **_k: object) -> None:
            pass

        def start_chat(self, **_k: object) -> _CappedChat:
            return _CappedChat()

    monkeypatch.setitem(sys.modules, "google.generativeai", types.SimpleNamespace(configure=lambda **_k: None, GenerativeModel=_CappedModel))
    monkeypatch.setattr(settings, "app_env", "production")
    chunks = [RetrievedChunk(text="Invoice FISIPL001 Paid INR 5,900.00", source="mongo:invoices", department="finance", access_level="finance", score=1.0, chunk_index=0)]
    res = nodes.generate_node({
        "user_id": "u_gem",
        "role": "finance",
        "company_id": "comp-A",
        "session_id": "",
        "temporary": True,
        "question": "Check invoice FISIPL001",
        "chunks": chunks,
        "history": [],
    })  # type: ignore[arg-type]
    assert "FISIPL001" in res["answer_text"]
    assert res["truncated"] is True
    assert res["continuation_available"] is True

    # Independent Groq capped stream verification
    class _FakeGroq:
        def __init__(self, **_k: object) -> None:
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

        def _create(self, **_kw: object) -> Any:
            return [
                types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content="Groq partial"), finish_reason=None)]),
                types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=None), finish_reason="length")]),
            ]

    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(APIError=Exception, APIStatusError=Exception, RateLimitError=Exception, Groq=_FakeGroq))
    monkeypatch.setattr(settings, "llm_provider", "groq")
    monkeypatch.setattr(settings, "groq_api_key", "gsk-fake-test")
    monkeypatch.setattr(settings, "llm_model", "llama-3.3-70b-versatile")
    g_out = "".join(llm.stream_llm([{"role": "user", "content": "groq test"}]))
    g_meta = llm.get_last_stream_meta()
    assert g_out == "Groq partial"
    assert g_meta["truncated"] is True
    assert g_meta["finish_reason"] == "length"

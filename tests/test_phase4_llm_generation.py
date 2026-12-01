"""Phase 4 Automated Tests: Model Config, Sampling (Temp/Top-P), Token Ceiling, Usage Telemetry & Markdown Repair."""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from pydantic import ValidationError

from app.config import Settings, settings
from app.orchestration import nodes
from app.rag import llm


def test_calibrated_llm_defaults_and_validators() -> None:
    """Verifies factual temperature, nucleus sampling top_p, stream timeout, 8192 token ceiling, and bounds."""
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.llm_temperature == 0.3
    assert settings.llm_top_p == 0.9
    assert settings.llm_stream_timeout_s == 60.0
    assert settings.max_output_tokens == 8192

    with pytest.raises(ValidationError):
        Settings(llm_temperature=1.8)
    with pytest.raises(ValidationError):
        Settings(llm_top_p=0.01)
    with pytest.raises(ValidationError):
        Settings(max_output_tokens=16)


def test_build_generate_config_passes_temperature_top_p_and_stop_sequences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies GenerateContentConfig carries calibrated temperature, top_p, token cap, and optional stop sequences."""
    captured: list[dict[str, Any]] = []

    class _FakeGenConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    fake_types = types.SimpleNamespace(GenerateContentConfig=_FakeGenConfig)
    fake_genai = types.SimpleNamespace(types=fake_types)
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    llm._build_generate_config("sys", temperature=0.3, max_output_tokens=8192, top_p=0.9, stop_sequences=["STOP_HERE"])
    assert captured[0]["temperature"] == 0.3
    assert captured[0]["top_p"] == 0.9
    assert captured[0]["max_output_tokens"] == 8192
    assert captured[0]["system_instruction"] == "sys"
    assert captured[0]["stop_sequences"] == ["STOP_HERE"]


def test_stream_gemini_captures_usage_metadata_top_p_and_stream_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies streaming client applies 60s timeout floor, top_p, 8192 token cap, and records usage telemetry."""
    seen_timeouts: list[Any] = []
    seen_configs: list[Any] = []

    class _FakeHttpOptions:
        def __init__(self, **kwargs: Any) -> None:
            seen_timeouts.append(kwargs.get("timeout"))

    class _FakeGenConfig:
        def __init__(self, **kwargs: Any) -> None:
            seen_configs.append(kwargs)

    class _ChunkWithUsage:
        def __init__(self, text: str, finish: str | None = None, usage: tuple[int, int, int] | None = None) -> None:
            self.text = text
            self.candidates = [types.SimpleNamespace(finish_reason=finish)] if finish else []
            self.usage_metadata = (
                types.SimpleNamespace(
                    prompt_token_count=usage[0],
                    candidates_token_count=usage[1],
                    total_token_count=usage[2],
                )
                if usage
                else None
            )

    class _FakeClient:
        def __init__(self, *, http_options: Any = None, **_k: object) -> None:
            del http_options
            self.models = types.SimpleNamespace(generate_content_stream=self._stream)

        def _stream(self, *, model: str, contents: Any = None, config: Any = None):
            del model, contents, config
            yield _ChunkWithUsage("Detailed response line 1.\n", usage=(120, 10, 130))
            yield _ChunkWithUsage("Final conclusion.", finish="STOP", usage=(120, 48, 168))

    fake_types = types.SimpleNamespace(HttpOptions=_FakeHttpOptions, GenerateContentConfig=_FakeGenConfig)
    fake_genai = types.SimpleNamespace(Client=_FakeClient, types=fake_types)
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-phase4-valid")
    monkeypatch.setattr(settings, "llm_stream_timeout_s", 60.0)
    monkeypatch.setattr(settings, "max_output_tokens", 8192)

    out = "".join(llm.stream_llm([{"role": "user", "content": "Explain SLA rules"}]))
    assert "Final conclusion." in out
    assert seen_timeouts == [60000]
    assert seen_configs[0]["max_output_tokens"] == 8192
    assert seen_configs[0]["top_p"] == 0.9
    meta = llm.get_last_stream_meta()
    assert meta["prompt_tokens"] == 120
    assert meta["completion_tokens"] == 48
    assert meta["total_tokens"] == 168
    assert meta["truncated"] is False


def test_max_tokens_truncation_safely_closes_unclosed_code_fence_and_bold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies hitting MAX_TOKENS preserves rich output while closing unclosed code blocks and prose bold markers."""
    assert nodes._is_truncated_response("Some answer **unclosed") is True
    assert nodes._is_truncated_response("```python\nprint(1)\n```") is False

    monkeypatch.setattr(
        "app.rag.llm.get_last_stream_meta",
        lambda: {"truncated": True, "model": "gemini-3.5-flash-lite"},
    )

    monkeypatch.setattr(
        nodes,
        "_invoke_stream",
        lambda _msgs: "```python\ndef demo(**kwargs):\n    return kwargs",
    )
    out_code = nodes._generate_raw_answer([{"role": "user", "content": "Show python snippet"}])
    assert out_code.count("```") % 2 == 0
    assert out_code.endswith("\n```")

    monkeypatch.setattr(
        nodes,
        "_invoke_stream",
        lambda _msgs: "Employee details:\n- Name: **Vivek Parihar",
    )
    out_prose = nodes._generate_raw_answer([{"role": "user", "content": "Show employee"}])
    assert out_prose.endswith("**")

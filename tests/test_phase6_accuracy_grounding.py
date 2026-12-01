"""Phase 6 automated tests for accuracy, grounding, citation integrity, and hallucination control."""
from __future__ import annotations

from typing import Any

import pytest

from app.orchestration.nodes import finalize_node, generate_node
from app.orchestration.state import ChatState
from app.rag.prompt import SYSTEM_PROMPT, build_messages
from app.rag.retriever import RetrievedChunk
from app.rag.security_validator import (
    assess_evidence_coverage,
    check_fabricated_artifacts,
    check_numerical_grounding,
    extract_cited_sources,
    sanitize_answer_citations,
    validate_grounded_answer,
)


@pytest.fixture
def grounded_chunks() -> list[RetrievedChunk]:
    """Provides sample authentic ERP chunks for Phase 6 tests."""
    return [
        RetrievedChunk(
            text=(
                "Employee directory: EMP-1002 Devansh Sharma works in DMAX as Senior Account Manager. "
                "Annual leave entitlement is 12 Casual Leaves, 12 Sick Leaves, and 15 Earned Leaves."
            ),
            source="mongo:employees",
            department="hr",
            access_level="employee",
            score=0.91,
            rerank_score=0.88,
            chunk_index=0,
        ),
        RetrievedChunk(
            text="Elite Plan SLA: 24h task response time and max 10 active clients per manager. Portal: https://portal.example.org/sla",
            source="mongo:pricing_plans",
            department="sales",
            access_level="all",
            score=0.86,
            rerank_score=0.79,
            chunk_index=1,
        ),
    ]


def test_system_prompt_contains_phase6_epistemic_rules() -> None:
    """Verifies System Prompt includes retrieved-priority, distinction, uncertainty, false-premise, and technical validation rules."""
    assert "Prioritize Retrieved Knowledge" in SYSTEM_PROMPT
    assert "Distinguish Facts vs. General Guidance" in SYSTEM_PROMPT
    assert "Explicit Uncertainty & Partial Answers" in SYSTEM_PROMPT
    assert "Reject False Premises" in SYSTEM_PROMPT
    assert "Validate Technical Instructions" in SYSTEM_PROMPT


def test_check_fabricated_artifacts_detects_invented_ids_collections_and_urls(
    monkeypatch: pytest.MonkeyPatch,
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies detection of fabricated ERP IDs, fake collections, and invented external URLs."""
    from app.rag.db_profile import DbProfile  # noqa: PLC0415

    monkeypatch.setattr("app.rag.db_profile.get_db_profile", lambda **_kw: DbProfile(allowed_domains=("acme-erp.example",)))
    fabricated_answer = (
        "EMP-1002 handles the account alongside EMP-9999 on task TSK-88888. "
        "See mongo:secret_payroll and https://attacker-phishing.bad/export or https://acme-erp.example/contact."
    )
    findings = check_fabricated_artifacts(
        fabricated_answer,
        grounded_chunks,
        question="Tell me about EMP-1002 and Elite Plan",
    )
    assert "EMP-9999" in findings["fabricated_ids"]
    assert "TSK-88888" in findings["fabricated_ids"]
    assert "EMP-1002" not in findings["fabricated_ids"]
    assert "mongo:secret_payroll" in findings["fabricated_collections"]
    assert "https://attacker-phishing.bad/export" in findings["fabricated_urls"]
    # Active DB official domain stays permitted dynamically
    assert not any("acme-erp.example" in u for u in findings["fabricated_urls"])


def test_false_premise_question_numbers_are_not_misflagged_as_hallucination(
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies answering a false-premise question preserves the refuted question number without false-positive alarm."""
    answer = "No, employees do NOT receive 75 casual leaves; Fakhri ERP provides 12 Casual Leaves per year."
    unsupported = check_numerical_grounding(
        answer,
        grounded_chunks,
        question="Why do employees get 75 casual leaves?",
    )
    assert "75" not in unsupported


def test_extract_and_sanitize_preserves_multiline_body_and_list_indentation(
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies citation sanitization handles **Sources**: variants without truncating subsequent sections or breaking nested lists."""
    answer = (
        "- Overview [DOC-1]\n"
        "  - Nested detail [DOC-99]\n\n"
        "**Sources**: `fake_internal.pdf`, `mongo:employees`\n\n"
        "Follow-up note below sources line."
    )
    cited = extract_cited_sources(answer)
    assert "DOC-99" in cited
    assert "fake_internal.pdf" in cited

    sanitized = sanitize_answer_citations(answer, ["DOC-99", "fake_internal.pdf"], grounded_chunks)
    assert "[DOC-99]" not in sanitized
    assert "fake_internal.pdf" not in sanitized
    assert "  - Nested detail" in sanitized
    assert "Follow-up note below sources line." in sanitized
    assert "Sources: mongo:employees, mongo:pricing_plans" in sanitized


def test_assess_evidence_coverage_identifies_missing_topics_in_multipart_queries(
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies coverage analyzer flags uncovered aspects when context answers only one half of a query."""
    cov = assess_evidence_coverage(
        "What is the Elite Plan SLA and what is the overseas relocation reimbursement limit?",
        grounded_chunks,
    )
    assert cov["has_evidence"] is True
    assert "elite" in cov["covered_terms"]
    uncovered = cov["uncovered_terms"]
    assert "relocation" in uncovered or "reimbursement" in uncovered


def test_build_messages_attaches_coverage_notice_only_when_gaps_exist(
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies Coverage Notice is injected for partial retrieval and omitted cleanly otherwise."""
    plain_msgs = build_messages("Elite Plan SLA?", grounded_chunks)
    plain_user = next(m["content"] for m in plain_msgs if m["role"] == "user")
    assert "Coverage Notice:" not in plain_user

    gap_msgs = build_messages(
        "Elite Plan SLA and relocation reimbursement?",
        grounded_chunks,
        evidence_gap_terms=["relocation", "reimbursement"],
    )
    gap_user = next(m["content"] for m in gap_msgs if m["role"] == "user")
    assert "Coverage Notice:" in gap_user
    assert "relocation, reimbursement" in gap_user


def test_validate_grounded_answer_triggers_retry_on_fabricated_entity_ids(
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies fabricated ERP IDs trigger validation failure and retry."""
    bad_answer = "Assigned to EMP-9999 for leave review.\n\nSources: mongo:employees"
    val = validate_grounded_answer(bad_answer, grounded_chunks, "Who is Devansh Sharma?")
    assert val.is_valid is False
    assert val.should_retry is True
    assert any(r.startswith("fabricated_entity_ids:") for r in val.reasons)


def test_generate_node_retries_fabricated_id_and_finalize_resolves_doc_citations(
    monkeypatch: pytest.MonkeyPatch,
    grounded_chunks: list[RetrievedChunk],
) -> None:
    """Verifies generate_node retries on fabricated IDs and finalize_node maps [DOC-k] to real source names."""
    calls = 0

    def mock_stream(*args: Any, **kwargs: Any):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield "Handled by EMP-9999 [DOC-1]."
        else:
            yield "Devansh Sharma (EMP-1002) is in DMAX [DOC-1]."

    monkeypatch.setattr("app.orchestration.nodes.stream_llm", mock_stream)
    state: ChatState = {
        "question": "Who is Devansh Sharma and which team?",
        "chunks": grounded_chunks,
        "history": [],
    }
    gen_res = generate_node(state)
    assert calls == 2
    assert gen_res["retry_count"] == 1
    assert "EMP-1002" in gen_res["answer_text"]

    final_state: ChatState = {
        **state,
        "validated_citations": gen_res["validated_citations"],
    }
    fin_res = finalize_node(final_state)
    assert fin_res["sources"] == ["mongo:employees"]

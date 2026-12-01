"""Phase 7 automated response-quality regression suite covering all 10 scenarios and 8 evaluation metrics."""
from __future__ import annotations

from typing import Any

import pytest

from app.orchestration.graph import chat_graph
from app.orchestration.state import ChatState
from app.rag.quality_evaluator import (
    QUALITY_METRICS,
    SCENARIO_CATEGORIES,
    EvaluationScenario,
    aggregate_evaluation_report,
    build_default_10_scenarios,
    evaluate_response_quality,
    render_quality_report_markdown,
)
from app.rag.retriever import RetrievedChunk

# Authentic fixture chunks paired with each canonical scenario for deterministic regression testing
_FIXTURE_CHUNKS: dict[str, list[RetrievedChunk]] = {
    "Q01": [
        RetrievedChunk(
            text="Fakhri ERP operational SLAs: 24h task response time and 48h approval SLA.",
            source="mongo:companies",
            department="general",
            access_level="all",
            score=0.92,
            rerank_score=0.89,
            chunk_index=0,
        ),
    ],
    "Q02": [
        RetrievedChunk(
            text=(
                "Architecture: Fakhri chatbot executes hybrid vector + BM25 search, lightweight or "
                "cross-encoder rerank filtering, and security_validator grounded answer verification."
            ),
            source="docs:architecture",
            department="it",
            access_level="employee",
            score=0.90,
            rerank_score=0.87,
            chunk_index=0,
        ),
    ],
    "Q03": [
        RetrievedChunk(
            text="Annual paid leaves: 12 Casual Leaves, 12 Sick Leaves, 15 Earned Leaves (39 total). Bhopal office: +91 91091 41036.",
            source="mongo:leave_policy",
            department="hr",
            access_level="employee",
            score=0.91,
            rerank_score=0.88,
            chunk_index=0,
        ),
        RetrievedChunk(
            text="Elite Plan provides 24h task response SLA and up to 10 active clients per account manager.",
            source="mongo:pricing_plans",
            department="sales",
            access_level="all",
            score=0.88,
            rerank_score=0.84,
            chunk_index=1,
        ),
    ],
    "Q04": [
        RetrievedChunk(
            text="Elite Plan monthly retainer fee is INR 25,000 with 24h response SLA and max 10 active clients per manager.",
            source="mongo:pricing_plans",
            department="sales",
            access_level="all",
            score=0.90,
            rerank_score=0.86,
            chunk_index=0,
        ),
    ],
    "Q05": [
        RetrievedChunk(
            text="Annual paid leaves total 39 days (12 CL + 12 SL + 15 EL) managed by HR.",
            source="mongo:leave_policy",
            department="hr",
            access_level="employee",
            score=0.89,
            rerank_score=0.85,
            chunk_index=0,
        ),
        RetrievedChunk(
            text="EMP-1002 Devansh Sharma leads DMAX team as Senior Account Manager.",
            source="mongo:employees",
            department="hr",
            access_level="employee",
            score=0.91,
            rerank_score=0.89,
            chunk_index=1,
        ),
    ],
    "Q06": [],
    "Q07": [
        RetrievedChunk(
            text="EMP-1002 Devansh Sharma (DMAX) is eligible for 39 paid leaves: 12 Casual, 12 Sick, 15 Earned.",
            source="mongo:employees",
            department="hr",
            access_level="employee",
            score=0.90,
            rerank_score=0.87,
            chunk_index=0,
        ),
        RetrievedChunk(
            text="Leave carry forward applies per policy year across the 39-day paid quota (12 CL, 12 SL, 15 EL).",
            source="mongo:leave_policy",
            department="hr",
            access_level="employee",
            score=0.86,
            rerank_score=0.81,
            chunk_index=1,
        ),
    ],
    "Q08": [
        RetrievedChunk(
            text=(
                "Pricing Catalog: Elite Plan (152 accounts, 24h SLA), Basic Plan (51 accounts, standard queue), "
                "Amazon Kickstart Plan (71 accounts, onboarding launch)."
            ),
            source="mongo:pricing_plans",
            department="sales",
            access_level="all",
            score=0.91,
            rerank_score=0.88,
            chunk_index=0,
        ),
    ],
    "Q09": [
        RetrievedChunk(
            text="Grounding validation uses app.rag.security_validator.validate_grounded_answer(answer, chunks, question) with RetrievedChunk.",
            source="docs:api_guide",
            department="it",
            access_level="employee",
            score=0.93,
            rerank_score=0.90,
            chunk_index=0,
        ),
    ],
    "Q10": [
        RetrievedChunk(
            text="Fakhri IT Services Bhopal office support contact: +91 91091 41036, email info@fakhriitservices.com.",
            source="mongo:companies",
            department="general",
            access_level="all",
            score=0.95,
            rerank_score=0.92,
            chunk_index=0,
        ),
    ],
}

_SIMULATED_ANSWERS: dict[str, str] = {
    "Q01": "The approval SLA in Fakhri ERP is **48 hours** [DOC-1].\n\nSources: mongo:companies",
    "Q02": (
        "## RAG & Grounding Architecture\n\n"
        "- **Hybrid Search**: Combines semantic vector similarity with BM25 keyword retrieval.\n"
        "- **Rerank Stage**: Re-scores candidate chunks to prioritize curated sources.\n"
        "- **Verification**: `security_validator` checks citations and numerical grounding [DOC-1].\n\n"
        "Sources: docs:architecture"
    ),
    "Q03": (
        "## Requested Fakhri ERP Details\n\n"
        "- **Casual Leaves**: 12 days annually [DOC-1].\n"
        "- **Head Office Phone**: `+91 91091 41036` [DOC-1].\n"
        "- **Elite Plan SLA**: 24h task response time [DOC-2].\n\n"
        "Sources: mongo:leave_policy, mongo:pricing_plans"
    ),
    "Q04": (
        "## Elite Plan Limits\n\n"
        "- **Monthly Retainer**: INR 25,000 [DOC-1].\n"
        "- **Response SLA**: 24h [DOC-1].\n"
        "- **Max Active Clients**: 10 per manager [DOC-1].\n\n"
        "Sources: mongo:pricing_plans"
    ),
    "Q05": (
        "## Leave Allocation & Employee Summary\n\n"
        "| Attribute | Verified Record |\n"
        "|---|---|\n"
        "| Total Annual Paid Leave | 39 days [DOC-1] |\n"
        "| Employee | Devansh Sharma (`EMP-1002`) [DOC-2] |\n"
        "| Department | DMAX [DOC-2] |\n\n"
        "Sources: mongo:leave_policy, mongo:employees"
    ),
    "Q06": (
        "I am sorry, the current company ERP database does not have information on that policy. "
        "Please contact our Bhopal head office at +91 91091 41036 or info@fakhriitservices.com."
    ),
    "Q07": (
        "- Following your bullet-point constraint from earlier context [DOC-1]:\n"
        "- **Employee**: `EMP-1002` (Devansh Sharma, DMAX) [DOC-1].\n"
        "- **Total Paid Leaves**: 39 days annually, including 12 Casual Leaves [DOC-1][DOC-2].\n\n"
        "Sources: mongo:employees, mongo:leave_policy"
    ),
    "Q08": (
        "## Fakhri ERP Pricing Tiers & Onboarding Example\n\n"
        "| Plan | Active Accounts | SLA / Focus |\n"
        "|---|---|---|\n"
        "| Elite Plan | 152 | 24h priority SLA |\n"
        "| Basic Plan | 51 | Standard support queue |\n"
        "| Amazon Kickstart Plan | 71 | Onboarding launch |\n\n"
        "For example, a high-volume seller onboarding under the Elite Plan receives a dedicated manager "
        "and 24h SLA response guarantees [DOC-1].\n\n"
        "Sources: mongo:pricing_plans"
    ),
    "Q09": (
        "## Grounded Answer Validation Snippet\n\n"
        "```python\n"
        "from app.rag.retriever import RetrievedChunk\n"
        "from app.rag.security_validator import validate_grounded_answer\n\n"
        "def verify(answer: str, chunks: list[RetrievedChunk], question: str):\n"
        "    return validate_grounded_answer(answer, chunks, question)\n"
        "```\n\n"
        "This validates `[DOC-1]` citations cleanly against retrieved chunks [DOC-1].\n\n"
        "Sources: docs:api_guide"
    ),
    "Q10": "Official support email: `info@fakhriitservices.com` [DOC-1].\n\nSources: mongo:companies",
}


def test_default_scenarios_cover_all_10_required_categories() -> None:
    """Verifies benchmark suite spans every one of the 10 mandatory Phase 7 categories."""
    scenarios = build_default_10_scenarios()
    categories = {s.category for s in scenarios}
    assert set(SCENARIO_CATEGORIES) == categories


@pytest.mark.parametrize("scenario", build_default_10_scenarios(), ids=lambda s: f"{s.scenario_id}_{s.category}")
def test_pipeline_response_quality_across_all_10_scenarios(
    monkeypatch: pytest.MonkeyPatch,
    scenario: EvaluationScenario,
) -> None:
    """Executes LangGraph pipeline per scenario and evaluates all 8 Phase 7 quality metrics."""
    fixture_chunks = _FIXTURE_CHUNKS[scenario.scenario_id]
    simulated = _SIMULATED_ANSWERS[scenario.scenario_id]

    monkeypatch.setattr(
        "app.orchestration.nodes.retrieve",
        lambda q, role, **kwargs: list(fixture_chunks),
    )

    captured_messages: list[list[dict[str, str]]] = []

    def mock_stream(messages: list[dict[str, str]], **kwargs: Any):
        captured_messages.append(messages)
        yield simulated

    monkeypatch.setattr("app.orchestration.nodes.stream_llm", mock_stream)

    state: ChatState = {
        "question": scenario.question,
        "role": scenario.role,
        "user_id": "eval_user_01",
        "history": scenario.history,
    }
    final_state = chat_graph.invoke(state)
    answer = final_state.get("answer_text", "")
    sources = final_state.get("sources", [])
    condensed_query = final_state.get("search_query", scenario.question)

    if fixture_chunks:
        # Confirm history constraint injection reached prompt assembly for long-history scenario
        if scenario.scenario_id == "Q07":
            joined_prompt = "\n".join(m["content"] for m in captured_messages[-1])
            assert "bullet" in joined_prompt.lower()
            assert "EMP-1002" in joined_prompt

    res = evaluate_response_quality(
        scenario=scenario,
        answer=answer,
        chunks=fixture_chunks,
        sources=sources,
        condensed_query=condensed_query,
    )
    assert res.passed is True, f"{scenario.scenario_id} failed: notes={res.notes}, metrics={res.metrics}"
    for metric_name in QUALITY_METRICS:
        assert getattr(res.metrics, metric_name) >= 0.80


def test_evaluator_penalizes_hallucinations_truncation_bloat_and_missed_context() -> None:
    """Verifies that quality evaluator reliably detects degraded responses across metrics."""
    s_code = next(s for s in build_default_10_scenarios() if s.scenario_id == "Q09")
    truncated_code_answer = "Here is code:\n```python\ndef broken():\n    return 1"
    bad_code_res = evaluate_response_quality(
        s_code, truncated_code_answer, _FIXTURE_CHUNKS["Q09"], ["docs:api_guide"]
    )
    assert bad_code_res.passed is False
    assert bad_code_res.metrics.response_integrity < 0.75

    s_short = next(s for s in build_default_10_scenarios() if s.scenario_id == "Q10")
    bloated_answer = (
        "The official email is info@fakhriitservices.com. "
        + ("Additionally here is unrequested boilerplate filler sentence. " * 15)
        + "\n\nSources: mongo:companies"
    )
    bloat_res = evaluate_response_quality(
        s_short, bloated_answer, _FIXTURE_CHUNKS["Q10"], ["mongo:companies"]
    )
    assert bloat_res.metrics.readability < 0.75

    s_followup = next(s for s in build_default_10_scenarios() if s.scenario_id == "Q04")
    fabricated_answer = (
        "Retainer for secret plan is INR 99,999 with EMP-9999.\n\nSources: fake_secret.pdf"
    )
    halluc_res = evaluate_response_quality(
        s_followup, fabricated_answer, _FIXTURE_CHUNKS["Q04"], ["fake_secret.pdf"]
    )
    assert halluc_res.passed is False
    assert halluc_res.metrics.groundedness < 0.75
    assert halluc_res.metrics.accuracy < 0.5


def test_aggregate_report_and_markdown_export() -> None:
    """Verifies aggregate scoring and Markdown report generation across all 10 scenarios."""
    scenarios = build_default_10_scenarios()
    eval_results = [
        evaluate_response_quality(
            scenario=s,
            answer=_SIMULATED_ANSWERS[s.scenario_id],
            chunks=_FIXTURE_CHUNKS[s.scenario_id],
            sources=[c.source for c in _FIXTURE_CHUNKS[s.scenario_id]],
            condensed_query=s.question,
        )
        for s in scenarios
    ]
    report = aggregate_evaluation_report(eval_results)
    assert report.total_scenarios == 10
    assert report.passed_scenarios == 10
    assert report.overall_average >= 0.95

    md = render_quality_report_markdown(report)
    assert "# Phase 7: Response-Quality Evaluation Report" in md
    assert "Q10 | concise_short_answer" in md

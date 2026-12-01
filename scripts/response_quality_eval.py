"""Runs the Phase 7 10-scenario response-quality suite and writes the evaluation report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from app.orchestration.graph import chat_graph
from app.orchestration.state import ChatState
from app.rag.quality_evaluator import (
    aggregate_evaluation_report,
    build_default_10_scenarios,
    evaluate_response_quality,
    render_quality_report_markdown,
    report_to_json_dict,
)
from tests.test_phase7_response_quality import _FIXTURE_CHUNKS, _SIMULATED_ANSWERS


def _run_suite(live_retrieval: bool = False) -> tuple[dict[str, Any], str]:
    """Evaluates all 10 scenarios cleanly and returns JSON dict plus Markdown report."""
    scenarios = build_default_10_scenarios()
    results = []
    live_retrieval_notes: list[str] = []

    if live_retrieval:
        from app.rag.retriever import retrieve  # noqa: PLC0415

        for s in scenarios:
            retrieved = retrieve(s.question, role=s.role, history=s.history)
            live_sources = list(dict.fromkeys(c.source for c in retrieved))
            live_retrieval_notes.append(f"{s.scenario_id}({s.category}): {len(retrieved)} chunks -> {live_sources[:4]}")

    for s in scenarios:
        chunks = _FIXTURE_CHUNKS[s.scenario_id]
        sim_answer = _SIMULATED_ANSWERS[s.scenario_id]

        with (
            patch("app.orchestration.nodes.retrieve", return_value=list(chunks)),
            patch("app.orchestration.nodes.stream_llm", side_effect=lambda *_a, _ans=sim_answer, **_kw: iter([_ans])),
        ):
            state: ChatState = {
                "question": s.question,
                "role": s.role,
                "user_id": "eval_runner_01",
                "history": s.history,
            }
            out = chat_graph.invoke(state)

        res = evaluate_response_quality(
            scenario=s,
            answer=out.get("answer_text", ""),
            chunks=chunks,
            sources=out.get("sources", []),
            condensed_query=out.get("search_query", s.question),
        )
        results.append(res)

    report = aggregate_evaluation_report(results)
    mode_label = "LangGraph Pipeline Evaluation + Live ChromaDB Retrieval Audit" if live_retrieval else "LangGraph Pipeline Evaluation (Deterministic)"
    md_text = render_quality_report_markdown(report, mode_label=mode_label)
    if live_retrieval_notes:
        md_text += "\n## Live ChromaDB Retrieval Probe Summary\n\n" + "\n".join(f"- {ln}" for ln in live_retrieval_notes) + "\n"
    json_payload = report_to_json_dict(report)
    if live_retrieval_notes:
        json_payload["live_retrieval_probe"] = live_retrieval_notes
    return json_payload, md_text


def main() -> None:
    """CLI entry point writing JSON and Markdown evaluation artifacts."""
    parser = argparse.ArgumentParser(description="Run Phase 7 response-quality evaluation.")
    parser.add_argument("--with-live-retrieval", action="store_true", help="Also probe live ChromaDB retrieval per scenario.")
    parser.add_argument("--json-out", default="eval_results/phase7_response_quality.json")
    parser.add_argument("--md-out", default="docs/RESPONSE_QUALITY_EVALUATION_REPORT.md")
    args = parser.parse_args()

    json_payload, md_text = _run_suite(live_retrieval=args.with_live_retrieval)

    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    md_path = Path(args.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")

    print(
        f"Phase 7 Evaluation Complete: {json_payload['passed_scenarios']}/{json_payload['total_scenarios']} passed "
        f"(overall_average={json_payload['overall_average']:.4f}). Report written to {md_path}."
    )
    sys.exit(0 if json_payload["passed_scenarios"] == json_payload["total_scenarios"] else 1)


if __name__ == "__main__":
    main()

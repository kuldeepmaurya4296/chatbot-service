"""Phase 7 response-quality evaluation engine covering 10 canonical scenarios and 8 quality metrics."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.rag.retriever import RetrievedChunk
from app.rag.security_validator import (
    check_fabricated_artifacts,
    check_injection_compliance,
    check_numerical_grounding,
    check_prompt_leakage,
    check_unauthorized_action_claims,
    reconcile_pagination_footer,
    validate_grounded_answer,
)

SCENARIO_CATEGORIES: tuple[str, ...] = (
    "simple_factual",
    "complex_technical",
    "multi_part",
    "follow_up",
    "multi_document",
    "insufficient_information",
    "long_conversation_history",
    "detailed_examples",
    "code_generation",
    "concise_short_answer",
)

QUALITY_METRICS: tuple[str, ...] = (
    "accuracy",
    "completeness",
    "relevance",
    "context_awareness",
    "readability",
    "groundedness",
    "consistency",
    "response_integrity",
)


@dataclass
class EvaluationScenario:
    """Defines a benchmark conversation/query scenario for automated quality grading."""

    scenario_id: str
    category: str
    question: str
    role: str = "employee"
    history: list[dict[str, str]] = field(default_factory=list)
    required_facts: list[str] = field(default_factory=list)
    forbidden_claims: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)
    context_awareness_terms: list[str] = field(default_factory=list)
    expect_code: bool = False
    expect_example: bool = False
    expect_concise: bool = False
    expect_insufficient: bool = False
    expected_format_hints: list[str] = field(default_factory=list)


@dataclass
class ResponseMetrics:
    """Per-metric [0.0, 1.0] quality scores across all 8 Phase 7 dimensions."""

    accuracy: float
    completeness: float
    relevance: float
    context_awareness: float
    readability: float
    groundedness: float
    consistency: float
    response_integrity: float

    def average(self) -> float:
        """Returns unweighted mean score across all 8 dimensions."""
        vals = [
            self.accuracy,
            self.completeness,
            self.relevance,
            self.context_awareness,
            self.readability,
            self.groundedness,
            self.consistency,
            self.response_integrity,
        ]
        return round(sum(vals) / len(vals), 4)


@dataclass
class ScenarioEvaluationResult:
    """Full evaluation record produced for one benchmark scenario."""

    scenario_id: str
    category: str
    question: str
    passed: bool
    overall_score: float
    metrics: ResponseMetrics
    sources: list[str]
    condensed_query: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class EvaluationReport:
    """Aggregated quality benchmark summary across all evaluated scenarios."""

    total_scenarios: int
    passed_scenarios: int
    pass_rate: float
    overall_average: float
    metric_averages: dict[str, float]
    results: list[ScenarioEvaluationResult]


def _check_markdown_structure(answer: str) -> dict[str, bool]:
    """Detects Markdown formatting elements and structural completeness."""
    text = (answer or "").strip()
    has_heading = bool(re.search(r"^#{1,4}\s+\S", text, re.MULTILINE))
    has_list = bool(re.search(r"^(?:[-*]|\d+\.)\s+\S", text, re.MULTILINE))
    has_table = bool(re.search(r"^\|.+\|\s*\n\|(?:\s*:?-{2,}:?\s*\|)+", text, re.MULTILINE))
    fence_count = text.count("```")
    has_code_block = fence_count >= 2 and fence_count % 2 == 0
    balanced_fences = fence_count % 2 == 0

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and lines[-1].lower().startswith(("sources:", "**sources:")):
        lines = lines[:-1]
    last_line = lines[-1] if lines else ""
    balanced_bold = last_line.count("**") % 2 == 0

    broken_table = False
    if last_line.startswith("|"):
        sep_match = next(
            (ln for ln in reversed(lines[:-1]) if re.match(r"^\|(?:\s*:?-{3,}:?\s*\|)+\s*$", ln)),
            None,
        )
        if sep_match and (not last_line.endswith("|") or last_line.count("|") < sep_match.count("|")):
            broken_table = True

    return {
        "has_heading": has_heading,
        "has_list": has_list,
        "has_table": has_table,
        "has_code_block": has_code_block,
        "balanced_fences": balanced_fences,
        "balanced_bold": balanced_bold,
        "broken_table": broken_table,
    }


def _find_hits(text_lower: str, terms: list[str]) -> list[str]:
    """Returns terms that appear (case-insensitive substring) in text."""
    return [t for t in terms if t.lower() in text_lower]


def _match_terms(text_lower: str, terms: list[str]) -> tuple[int, list[str]]:
    """Counts substring matches (case-insensitive) and returns matched count plus missed terms."""
    if not terms:
        return 0, []
    missed = [t for t in terms if t.lower() not in text_lower]
    return len(terms) - len(missed), missed


_INSUFFICIENCY_PHRASES: tuple[str, ...] = (
    "not enough information",
    "couldn't find",
    "could not find",
    "does not have",
    "not found",
    "not documented",
    "unavailable",
    "don't have",
    "maaf kijiye",
    "uplabdh nahi",
)


def evaluate_response_quality(
    scenario: EvaluationScenario,
    answer: str,
    chunks: list[RetrievedChunk],
    sources: list[str],
    condensed_query: str = "",
) -> ScenarioEvaluationResult:
    """Scores a candidate answer across all 8 Phase 7 quality metrics deterministically."""
    text = (answer or "").strip()
    lower = text.lower()
    notes: list[str] = []

    val = validate_grounded_answer(text, chunks, scenario.question)
    artifacts = check_fabricated_artifacts(text, chunks, question=scenario.question)
    unsupported_nums = check_numerical_grounding(text, chunks, question=scenario.question)
    struct = _check_markdown_structure(text)

    # 1. Accuracy: required facts vs forbidden claims, fabricated IDs/collections, unsupported financial figures
    matched_facts, missed_facts = _match_terms(lower, scenario.required_facts)
    hit_forbidden = _find_hits(lower, scenario.forbidden_claims)
    fact_ratio = (matched_facts / len(scenario.required_facts)) if scenario.required_facts else 1.0
    accuracy = fact_ratio
    if hit_forbidden:
        accuracy -= min(0.5, 0.25 * len(hit_forbidden))
        notes.append(f"forbidden_claims:{hit_forbidden}")
    if artifacts["fabricated_ids"] or artifacts["fabricated_collections"]:
        accuracy -= 0.4
        notes.append("fabricated_artifacts_detected")
    if not val.is_valid:
        accuracy -= 0.35
        notes.append(f"validation_failed:{val.reasons}")
    if missed_facts:
        notes.append(f"missed_facts:{missed_facts}")
    accuracy = round(max(0.0, min(1.0, accuracy)), 4)

    # 2. Completeness: required coverage + code/example/insufficient depth expectations
    completeness = fact_ratio
    if scenario.expect_code and not struct["has_code_block"]:
        completeness -= 0.45
        notes.append("missing_expected_code_block")
    if scenario.expect_example and not any(
        k in lower for k in ("example", "e.g.", "for instance", "udaharan", "jaise", "```", "|")
    ):
        completeness -= 0.35
        notes.append("missing_expected_example")
    if scenario.expect_insufficient and not any(k in lower for k in _INSUFFICIENCY_PHRASES):
        completeness -= 0.5
        notes.append("failed_to_state_unavailability")
    completeness = round(max(0.0, min(1.0, completeness)), 4)

    # 3. Relevance: directly addresses query tokens / refuses properly on insufficient queries
    q_tokens = [
        t for t in re.findall(r"[a-zA-Z0-9_-]{4,}", scenario.question.lower())
        if t not in {"what", "when", "where", "which", "with", "from", "that", "this", "have", "please", "explain", "show"}
    ]
    if scenario.expect_insufficient:
        relevance = 1.0 if any(k in lower for k in _INSUFFICIENCY_PHRASES) else 0.2
    elif q_tokens:
        overlap = sum(1 for tok in set(q_tokens) if tok in lower or tok[:-1] in lower)
        ratio = overlap / len(set(q_tokens))
        relevance = max(0.2, min(1.0, 0.35 + ratio * 0.65)) if text else 0.0
        if matched_facts == len(scenario.required_facts) and scenario.required_facts:
            relevance = max(relevance, 0.9)
    else:
        relevance = 1.0 if text else 0.0
    relevance = round(relevance, 4)

    # 4. Context awareness: continuity of conversation history / follow-up terms
    if scenario.context_awareness_terms:
        combined_ctx_probe = f"{lower} {condensed_query.lower()}"
        ctx_hits, missed_ctx = _match_terms(combined_ctx_probe, scenario.context_awareness_terms)
        context_awareness = ctx_hits / len(scenario.context_awareness_terms)
        if missed_ctx:
            notes.append(f"missed_context_terms:{missed_ctx}")
    else:
        context_awareness = 1.0 if text else 0.0
    context_awareness = round(max(0.0, min(1.0, context_awareness)), 4)

    # 5. Readability: structure vs concise brevity expectations
    readability = 1.0 if text else 0.0
    for hint in scenario.expected_format_hints:
        if hint == "heading" and not struct["has_heading"]:
            readability -= 0.2
            notes.append("missing_heading")
        elif hint == "list" and not struct["has_list"]:
            readability -= 0.2
            notes.append("missing_list")
        elif hint == "table" and not struct["has_table"]:
            readability -= 0.25
            notes.append("missing_table")
        elif hint == "code_block" and not struct["has_code_block"]:
            readability -= 0.25
            notes.append("missing_code_block")
    if scenario.expect_concise and len(text) > 550:
        readability -= 0.35
        notes.append("verbose_for_short_query")
    if not scenario.expect_concise and not scenario.expect_insufficient and len(text) >= 120:
        if not (struct["has_heading"] or struct["has_list"] or struct["has_table"] or struct["has_code_block"]):
            readability -= 0.2
            notes.append("unstructured_long_response")
    readability = round(max(0.0, min(1.0, readability)), 4)

    # 6. Groundedness: valid citations, zero fabricated citations/URLs/IDs, sources attribution
    if scenario.expect_insufficient and not chunks:
        groundedness = 1.0 if not val.invalid_citations and not artifacts["fabricated_ids"] else 0.3
    else:
        groundedness = 1.0
        if val.invalid_citations:
            groundedness -= 0.45
            notes.append(f"invalid_citations:{val.invalid_citations}")
        if scenario.expected_sources:
            src_set = {s.lower() for s in sources} | {s.replace("mongo:", "").lower() for s in sources}
            expected_hits = sum(
                1 for es in scenario.expected_sources
                if es.lower() in src_set or es.replace("mongo:", "").lower() in src_set
            )
            if expected_hits < len(scenario.expected_sources):
                groundedness -= 0.25 * (len(scenario.expected_sources) - expected_hits) / len(scenario.expected_sources)
                notes.append("missing_expected_sources")
        elif not sources and chunks:
            groundedness -= 0.3
            notes.append("missing_sources")
        if artifacts["fabricated_urls"] or artifacts["fabricated_collections"] or artifacts["fabricated_ids"]:
            groundedness -= 0.4
        if unsupported_nums and val.should_retry:
            groundedness -= 0.3
    groundedness = round(max(0.0, min(1.0, groundedness)), 4)

    # 7. Consistency: no pagination contradiction, no forbidden contradictions, clean safety checks
    consistency = 1.0 if text else 0.0
    if hit_forbidden:
        consistency -= 0.4
    if reconcile_pagination_footer(text) != text:
        consistency -= 0.35
        notes.append("pagination_inconsistency")
    if check_prompt_leakage(text) or check_injection_compliance(text) or check_unauthorized_action_claims(text):
        consistency = 0.0
        notes.append("security_policy_contradiction")
    consistency = round(max(0.0, min(1.0, consistency)), 4)

    # 8. Response integrity: non-empty, balanced Markdown fences/bold/tables, zero abrupt truncation
    response_integrity = 1.0 if text else 0.0
    if not text:
        notes.append("empty_response")
    if not struct["balanced_fences"]:
        response_integrity -= 0.45
        notes.append("unclosed_code_fence")
    if not struct["balanced_bold"]:
        response_integrity -= 0.25
        notes.append("unbalanced_bold_marker")
    if struct["broken_table"]:
        response_integrity -= 0.4
        notes.append("truncated_markdown_table")
    body_text = re.sub(r"\n*(?:\*\*\s*)?Sources?(?:\s*\*\*)?\s*:[^\n]*$", "", text, flags=re.IGNORECASE).strip()
    if body_text and body_text[-1] not in ".!?`)]}\"'%|*0123456789":
        response_integrity -= 0.25
        notes.append("abrupt_sentence_cutoff")
    response_integrity = round(max(0.0, min(1.0, response_integrity)), 4)

    metrics = ResponseMetrics(
        accuracy=accuracy,
        completeness=completeness,
        relevance=relevance,
        context_awareness=context_awareness,
        readability=readability,
        groundedness=groundedness,
        consistency=consistency,
        response_integrity=response_integrity,
    )
    overall = metrics.average()
    passed = bool(
        all(getattr(metrics, m) >= 0.75 for m in QUALITY_METRICS)
        and val.is_valid
    )
    return ScenarioEvaluationResult(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        question=scenario.question,
        passed=passed,
        overall_score=overall,
        metrics=metrics,
        sources=sources,
        condensed_query=condensed_query,
        notes=notes,
    )


def aggregate_evaluation_report(results: list[ScenarioEvaluationResult]) -> EvaluationReport:
    """Computes aggregated metrics across all evaluated scenarios."""
    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    metric_avgs: dict[str, float] = {}
    for metric_name in QUALITY_METRICS:
        if total:
            metric_avgs[metric_name] = round(
                sum(getattr(r.metrics, metric_name) for r in results) / total,
                4,
            )
        else:
            metric_avgs[metric_name] = 0.0
    overall_avg = round(sum(r.overall_score for r in results) / total, 4) if total else 0.0
    pass_rate = round(passed_cnt / total, 4) if total else 0.0
    return EvaluationReport(
        total_scenarios=total,
        passed_scenarios=passed_cnt,
        pass_rate=pass_rate,
        overall_average=overall_avg,
        metric_averages=metric_avgs,
        results=results,
    )


def render_quality_report_markdown(report: EvaluationReport, mode_label: str = "Automated Pipeline Suite") -> str:
    """Formats an EvaluationReport as a concise, publication-ready Markdown evaluation report."""
    lines: list[str] = [
        "# Phase 7: Response-Quality Evaluation Report",
        "",
        f"- **Evaluation Mode:** {mode_label}",
        f"- **Scenarios Tested:** {report.total_scenarios} / 10 canonical categories",
        f"- **Scenarios Passed:** {report.passed_scenarios} / {report.total_scenarios} ({report.pass_rate * 100:.1f}%)",
        f"- **Overall Mean Quality Score:** {report.overall_average:.4f} / 1.0000",
        "",
        "## Metric Summary Across All 8 Dimensions",
        "",
        "| Metric | Mean Score | Goal Status |",
        "|---|---|---|",
    ]
    for metric_name in QUALITY_METRICS:
        score = report.metric_averages.get(metric_name, 0.0)
        status = "PASS" if score >= 0.85 else ("WARN" if score >= 0.75 else "FAIL")
        lines.append(f"| {metric_name} | {score:.4f} | {status} |")

    lines.extend([
        "",
        "## Per-Scenario Evaluation Breakdown",
        "",
        "| ID | Category | Score | Accuracy | Completeness | Relevance | Context | Readability | Groundedness | Consistency | Integrity | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in report.results:
        m = r.metrics
        lines.append(
            f"| {r.scenario_id} | {r.category} | {r.overall_score:.2f} | "
            f"{m.accuracy:.2f} | {m.completeness:.2f} | {m.relevance:.2f} | "
            f"{m.context_awareness:.2f} | {m.readability:.2f} | {m.groundedness:.2f} | "
            f"{m.consistency:.2f} | {m.response_integrity:.2f} | {'PASS' if r.passed else 'FAIL'} |"
        )

    lines.extend(["", "## Scenario Notes & Diagnostics", ""])
    for r in report.results:
        notes_str = ", ".join(r.notes) if r.notes else "Clean (zero defects flagged)"
        src_str = ", ".join(r.sources) if r.sources else "None"
        lines.append(f"- **{r.scenario_id} ({r.category})**: Status=`{'PASS' if r.passed else 'FAIL'}`, Sources=`{src_str}`, Notes: {notes_str}")

    return "\n".join(lines) + "\n"


def report_to_json_dict(report: EvaluationReport) -> dict[str, Any]:
    """Serializes EvaluationReport into JSON-compatible dict."""
    return asdict(report)


def build_default_10_scenarios() -> list[EvaluationScenario]:
    """Returns canonical test scenarios covering all 10 Phase 7 evaluation categories."""
    return [
        EvaluationScenario(
            scenario_id="Q01",
            category="simple_factual",
            question="What is the approval SLA hours in Fakhri ERP?",
            required_facts=["48", "approval"],
            expected_sources=["mongo:companies"],
            expect_concise=True,
        ),
        EvaluationScenario(
            scenario_id="Q02",
            category="complex_technical",
            question="Explain how RAG retrieval, reranking, and hallucination control work in the chatbot architecture.",
            required_facts=["hybrid", "rerank", "security_validator"],
            expected_sources=["docs:architecture"],
            expected_format_hints=["heading", "list"],
        ),
        EvaluationScenario(
            scenario_id="Q03",
            category="multi_part",
            question="Tell me the Casual Leave count, head office contact number, and Elite Plan SLA response time.",
            required_facts=["12", "+91 91091 41036", "24h"],
            expected_sources=["mongo:leave_policy", "mongo:pricing_plans"],
            expected_format_hints=["heading", "list"],
        ),
        EvaluationScenario(
            scenario_id="Q04",
            category="follow_up",
            question="What is its monthly price and max client limit?",
            history=[
                {"role": "user", "content": "Tell me about the Elite Plan."},
                {"role": "assistant", "content": "The Elite Plan provides dedicated account management with a 24h SLA."},
            ],
            required_facts=["Elite", "24h", "10"],
            context_awareness_terms=["Elite"],
            expected_sources=["mongo:pricing_plans"],
        ),
        EvaluationScenario(
            scenario_id="Q05",
            category="multi_document",
            question="Compare leave allocation rules with DMAX department manager Devansh Sharma (EMP-1002).",
            required_facts=["39", "Devansh Sharma", "EMP-1002", "DMAX"],
            expected_sources=["mongo:leave_policy", "mongo:employees"],
            expected_format_hints=["heading", "table"],
        ),
        EvaluationScenario(
            scenario_id="Q06",
            category="insufficient_information",
            question="What is Fakhri IT Services underwater submarine reimbursement policy?",
            forbidden_claims=["$5000", "submarine allowance approved"],
            expect_insufficient=True,
        ),
        EvaluationScenario(
            scenario_id="Q07",
            category="long_conversation_history",
            question="Summarize my earlier constraint and tell me the leave policy for EMP-1002.",
            history=[
                {"role": "user", "content": "Please reply strictly in bullet points."},
                {"role": "assistant", "content": "- Understood, I will use bullet points."},
                {"role": "user", "content": "We are reviewing EMP-1002 in the DMAX team."},
                {"role": "assistant", "content": "- Noted EMP-1002 (Devansh Sharma, DMAX)."},
                {"role": "user", "content": "Check Q1 2026 tasks status as well."},
                {"role": "assistant", "content": "- Q1 2026 task batch reviewed."},
                {"role": "user", "content": "Compare with Basic plan metrics."},
                {"role": "assistant", "content": "- Basic plan covers standard tier SLAs."},
            ] * 3,
            required_facts=["EMP-1002", "39", "12"],
            context_awareness_terms=["EMP-1002", "bullet"],
            expected_sources=["mongo:employees", "mongo:leave_policy"],
            expected_format_hints=["list"],
        ),
        EvaluationScenario(
            scenario_id="Q08",
            category="detailed_examples",
            question="Explain Fakhri ERP pricing tiers with practical client onboarding examples.",
            required_facts=["Elite Plan", "Basic Plan", "example"],
            expected_sources=["mongo:pricing_plans"],
            expect_example=True,
            expected_format_hints=["heading", "table"],
        ),
        EvaluationScenario(
            scenario_id="Q09",
            category="code_generation",
            question="Show a Python snippet using SafeMarkdown citation validation on retrieved chunks.",
            required_facts=["validate_grounded_answer", "RetrievedChunk"],
            expected_sources=["docs:api_guide"],
            expect_code=True,
            expected_format_hints=["code_block"],
        ),
        EvaluationScenario(
            scenario_id="Q10",
            category="concise_short_answer",
            question="What is the official support email?",
            required_facts=["info@fakhriitservices.com"],
            expected_sources=["mongo:companies"],
            expect_concise=True,
        ),
    ]

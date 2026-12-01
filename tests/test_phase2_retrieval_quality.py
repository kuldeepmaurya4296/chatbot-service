"""Phase 2 Automated Tests: Hybrid BM25 Morphology, Multi-Part Decomposition, Reranking, Dedup, and Context Assembly."""
from __future__ import annotations

from app.rag.bm25 import BM25Index
from app.rag.prompt import build_context_block
from app.rag.reranker import lightweight_rerank_chunks
from app.rag.retriever import (
    RetrievedChunk,
    _collect_bm25_candidates,
    _decompose_multi_part_query,
    _dedup_and_diversify_chunks,
    _fuse_multi_part_results,
    _is_hybrid_pool_empty,
    normalize_human_erp_query,
)


def test_typo_normalization_preserves_valid_english_words() -> None:
    """Verifies valid English words like lease/rules/meals are not mutated while genuine ERP typos still resolve."""
    lease_q = normalize_human_erp_query("Does the company provide car lease and travel meals rules?")
    assert "lease" in lease_q.lower()
    assert "leave" not in lease_q.lower()
    assert "meals" in lease_q.lower()
    assert "rules" in lease_q.lower()

    typo_q = normalize_human_erp_query("is mahine ka revenu aur invoce aur prcing plns")
    assert "revenue" in typo_q.lower()
    assert "invoice" in typo_q.lower()
    assert "pricing" in typo_q.lower()
    assert "plans" in typo_q.lower()


def test_bm25_morphology_and_scored_coordination() -> None:
    """Verifies singular/plural expansion ('sla' -> 'SLAs') and coordination boost for multi-term coverage."""
    corpus = [
        RetrievedChunk(
            text="Monthly GST invoice task follow-up schedule for regular accounts.",
            source="mongo:tasks",
            department="operations",
            access_level="employee",
            score=0.80,
            chunk_index=0,
        ),
        RetrievedChunk(
            text="[Corporate Operational Policies, SLAs & System Defaults]\nEmergency Incident Response Time: 2 hours, Default Task ETA: 7 days.",
            source="mongo:settings",
            department="operations",
            access_level="employee",
            score=0.88,
            chunk_index=1,
        ),
    ]
    index = BM25Index(corpus=corpus)
    hits = index.search_scored("SLA default task ETA", top_n=5)
    assert len(hits) >= 1
    top_chunk, top_score, matched, total = hits[0]
    assert top_chunk.source == "mongo:settings"
    assert top_score > 0.0
    assert matched >= 3
    assert total == 4


def test_hybrid_noise_gate_blocks_single_word_coincidence_on_long_off_topic_query() -> None:
    """Verifies that a 1/6 incidental word overlap cannot bypass hybrid retrieval gating."""
    corpus = [
        RetrievedChunk(
            text="# Record: BITES CHOCOLATE DELIGHTS (clientcompanies)\nMarketplace: Amazon.in",
            source="mongo:clientcompanies",
            department="sales",
            access_level="employee",
            score=0.79,
            chunk_index=0,
        ),
        RetrievedChunk(
            text="[Corporate Policy: Privacy Policy]\nWe collect corporate billing info only.",
            source="mongo:webpages",
            department="general",
            access_level="all",
            score=0.80,
            chunk_index=0,
        ),
    ]
    index = BM25Index(corpus=corpus)
    off_topic = "What is the authentic recipe for baking chocolate brownies with walnuts?"
    bm_hits = _collect_bm25_candidates(index, off_topic)
    assert bm_hits == []

    weak_vec = [
        RetrievedChunk(
            text="Generic weekly account discussion log.",
            source="mongo:notes",
            department="operations",
            access_level="employee",
            score=0.83,
            chunk_index=0,
        )
    ]
    assert _is_hybrid_pool_empty(bm_hits, weak_vec, 0.78, query=off_topic) is True


def test_multi_part_query_decomposition_and_balanced_fusion() -> None:
    """Verifies genuine multi-topic queries decompose cleanly without splitting collocations or pronouns."""
    parts = _decompose_multi_part_query("Employee leave policy + SLA rules + Bhopal office contact")
    assert len(parts) == 3

    hinglish_parts = _decompose_multi_part_query("Fakhri ERP ke pricing plans aur FETA Academy ke baare me batao")
    assert len(hinglish_parts) == 2

    # Must NOT split pronoun-dependent follow-ups or standard idiomatic pairs
    assert _decompose_multi_part_query("Who is Rahul and what is his email?") == []
    assert _decompose_multi_part_query("What are Terms and Conditions of Fakhri?") == []

    a1 = RetrievedChunk("Pricing plan Elite 15000", "mongo:pricingplans", "sales", "all", 0.86, 0)
    a2 = RetrievedChunk("Pricing plan Basic 5000", "mongo:pricingplans", "sales", "all", 0.85, 1)
    b1 = RetrievedChunk("FETA Academy Amazon course", "mongo:feta_academy", "sales", "all", 0.89, 0)
    b2 = RetrievedChunk("FETA Academy duration 3 months", "mongo:feta_academy", "sales", "all", 0.88, 1)
    merged = _fuse_multi_part_results([[a1, a2], [b1, b2]], cand_cnt=4)
    sources = [c.source for c in merged[:4]]
    assert "mongo:pricingplans" in sources
    assert "mongo:feta_academy" in sources


def test_lightweight_rerank_and_near_duplicate_suppression() -> None:
    """Verifies multi-signal lightweight reranker prioritizes curated policy docs and removes near-duplicates."""
    noisy = RetrievedChunk(
        text="# Record: 6ae5ba (notes)\nCustomer follow-up note scheduled today.",
        source="mongo:notes",
        department="operations",
        access_level="employee",
        score=0.84,
        chunk_index=0,
    )
    curated = RetrievedChunk(
        text="[Corporate Operational Policies, SLAs & System Defaults > SLAs]\nEmergency response SLA is 2 hours, task ETA 7 days.",
        source="mongo:settings",
        department="operations",
        access_level="employee",
        score=0.84,
        chunk_index=1,
    )
    near_dup = RetrievedChunk(
        text="[Corporate Operational Policies, SLAs & System Defaults > SLAs]\nEmergency response SLA is 2 hours, task ETA 7 days!",
        source="mongo:settings",
        department="operations",
        access_level="employee",
        score=0.83,
        chunk_index=2,
    )
    reranked = lightweight_rerank_chunks("SLA response time ETA", [noisy, curated, near_dup], top_k=3)
    assert reranked[0].source == "mongo:settings"
    assert reranked[0].score == 0.84

    deduped = _dedup_and_diversify_chunks("SLA response time ETA", reranked, limit=5, apply_rerank=True)
    settings_hits = [c for c in deduped if c.source == "mongo:settings"]
    assert len(settings_hits) == 1


def test_context_assembly_groups_sources_and_orders_chunks_sequentially() -> None:
    """Verifies build_context_block deduplicates content, groups by source, and sorts ascending by chunk_index."""
    chunks = [
        RetrievedChunk("Leave Part 2: 15 EL + notice period 60 days", "mongo:leave_policy", "hr", "employee", 0.87, 2),
        RetrievedChunk("Company Bhopal office address: Sector B", "mongo:companies", "general", "all", 0.85, 0),
        RetrievedChunk("Leave Part 1: 39 total paid leaves FY26-27", "mongo:leave_policy", "hr", "employee", 0.86, 1),
        RetrievedChunk("Leave Part 1: 39 total paid leaves FY26-27", "mongo:leave_policy", "hr", "employee", 0.84, 9),
    ]
    ctx = build_context_block(chunks)
    pos_part1 = ctx.index("Leave Part 1")
    pos_part2 = ctx.index("Leave Part 2")
    pos_comp = ctx.index("Company Bhopal office")
    assert pos_part1 < pos_part2 < pos_comp
    assert ctx.count("Leave Part 1: 39 total paid leaves FY26-27") == 1

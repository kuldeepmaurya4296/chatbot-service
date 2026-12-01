"""
Top-k semantic search over ChromaDB with permission filtering at query time
and a minimum similarity threshold gate.

Permission filtering happens HERE — inside the ChromaDB where-clause —
never after the LLM has seen the results.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import chromadb

from app.config import settings
from app.rag.embedder import get_embedding_function

if TYPE_CHECKING:
    from app.rag.bm25 import BM25Index

_logger = logging.getLogger("chatbot.retriever")

# Maps each permitted role to its allowed access levels.
# Single source of truth for all role definitions across the application.
ROLE_ACCESS: dict[str, list[str]] = {
    "client": ["all"],
    "employee": ["all", "employee"],
    "operations": ["all", "employee", "operations"],
    "hr": ["all", "employee", "hr"],
    "it": ["all", "employee", "it"],
    "finance": ["all", "employee", "finance"],
    "admin": ["all", "employee", "hr", "it", "finance", "operations"],
    "super-admin": ["all", "employee", "hr", "it", "finance", "operations", "founder", "super-admin"],
    "superadmin": ["all", "employee", "hr", "it", "finance", "operations", "founder", "super-admin"],
    "founder": ["all", "employee", "hr", "it", "finance", "operations", "founder", "super-admin"],
}


@dataclass(frozen=True)
class RetrievedChunk:
    """Immutable container for a single retrieved document chunk."""

    text: str
    source: str
    department: str
    access_level: str
    score: float | None  # cosine similarity ∈ [0, 1] — higher is more relevant, or None
    chunk_index: int
    rerank_score: float | None = None  # cross-encoder score ∈ [0, 1], or None


def _build_where_clause(
    role: str,
    client_id: str | None = None,
    company_id: str | None = None,
) -> dict[str, object]:
    """Builds ChromaDB metadata filter with role, client, and company isolation."""
    if role not in ROLE_ACCESS:
        _logger.warning("Unrecognized role %r provided to retriever; denying access", role)
        raise PermissionError(f"Access denied: role {role!r} is not recognized")
    if getattr(settings, "require_tenant_isolation", False) and not company_id:
        _logger.warning("Tenant isolation required but company_id missing for role %r", role)
        raise PermissionError("Access denied: tenant identity (company_id) is required")

    if role == "client":
        if client_id:
            self_sources = [
                "mongo:clientcompanies",
                "mongo:clientaccounts",
                "mongo:subscriptionevents",
                "mongo:supporttickets",
            ]
            base_where: dict[str, object] = {
                "$or": [
                    {"access_level": "all"},
                    {"$and": [{"client_id": client_id}, {"access_level": "client"}]},
                    {"$and": [{"client_id": client_id}, {"source": {"$in": self_sources}}]},
                ]
            }
        else:
            base_where = {"access_level": "all"}
    else:
        allowed = ROLE_ACCESS[role]
        base_where = (
            {"access_level": allowed[0]}
            if len(allowed) == 1
            else {"access_level": {"$in": allowed}}
        )

    if company_id:
        return {"$and": [base_where, {"company_id": company_id}]}
    return base_where


def get_collection_name(
    mode: str | None = None, table_max_rows: int | None = None
) -> str:
    """Returns the ChromaDB collection name including embedding model and chunking mode."""
    active_mode = mode or settings.chunking_mode
    active_rows = (
        table_max_rows
        if table_max_rows is not None
        else settings.table_max_rows_per_chunk
    )
    base = settings.chroma_collection
    for m in ("section", "hierarchical_t4", "hierarchical"):
        if base.endswith(f"_{m}"):
            base = base[: -len(m)].rstrip("_")
            break
    suffix = (
        f"{active_mode}_t{active_rows}"
        if (active_mode == "hierarchical" and active_rows > 0)
        else active_mode
    )
    return f"{base}_{suffix}"


_COLLECTION_CACHE: dict[tuple[str, str], chromadb.Collection] = {}


def _open_collection(
    mode: str | None = None, table_max_rows: int | None = None
) -> chromadb.Collection:
    """Opens and caches existing ChromaDB collection, verifying model and mode compatibility."""
    active_mode = mode or settings.chunking_mode
    active_rows = (
        table_max_rows
        if table_max_rows is not None
        else settings.table_max_rows_per_chunk
    )
    col_name = get_collection_name(active_mode, table_max_rows=active_rows)
    key = (settings.chroma_persist_dir, col_name)
    if key in _COLLECTION_CACHE:
        return _COLLECTION_CACHE[key]

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = client.get_collection(
        name=col_name,
        embedding_function=get_embedding_function(),
    )
    if collection.metadata:
        stored_model = collection.metadata.get("embedding_model")
        if stored_model and stored_model != settings.embedding_model:
            raise RuntimeError(
                f"Collection {col_name!r} was created with model {stored_model!r}, "
                f"which does not match configured {settings.embedding_model!r}. Never mix embeddings!"
            )
        stored_mode = collection.metadata.get("chunking_mode")
        if stored_mode and stored_mode != active_mode:
            raise RuntimeError(
                f"Collection {col_name!r} was created with chunking mode {stored_mode!r}, "
                f"which does not match configured {active_mode!r}."
            )
    _COLLECTION_CACHE[key] = collection
    return collection


def _parse_results(
    results: dict[str, list[list[object]]],  # Chroma query results structure
) -> list[RetrievedChunk]:
    """Converts raw ChromaDB query results into a sorted list of RetrievedChunk objects."""
    documents: list[str] = results["documents"][0]  # type: ignore[assignment]
    metadatas: list[dict[str, object]] = results["metadatas"][0]  # type: ignore[assignment]
    distances: list[float] = results["distances"][0]  # type: ignore[assignment]

    chunks: list[RetrievedChunk] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        score = round(1.0 - dist, 4)
        chunks.append(
            RetrievedChunk(
                text=doc,
                source=str(meta.get("source", "unknown")),
                department=str(meta.get("department", "")),
                access_level=str(meta.get("access_level", "")),
                score=score,
                chunk_index=int(meta.get("chunk_index", 0)),  # type: ignore[arg-type]
            )
        )
    chunks.sort(key=lambda c: c.score, reverse=True)
    return chunks


def invalidate_collection_cache() -> None:
    """Clears in-memory ChromaDB collection handles, BM25 index cache, entity, and schema caches."""
    _COLLECTION_CACHE.clear()
    from app.rag.bm25 import invalidate_bm25_cache  # noqa: PLC0415
    from app.rag.entity_lookup import invalidate_entity_cache  # noqa: PLC0415
    from app.rag.schema_discovery import invalidate_schema_cache  # noqa: PLC0415

    invalidate_bm25_cache()
    invalidate_entity_cache()
    invalidate_schema_cache()


_DEVANAGARI_ERP_TERMS: tuple[tuple[str, str], ...] = (
    ("इस महीने", "this month"),
    ("पिछले महीने", "last month"),
    ("आज", "today"),
    ("इस साल", "this year"),
    ("पिछले साल", "last year"),
    ("छुट्टियां", "leave policy annual leave"),
    ("छुट्टियाँ", "leave policy annual leave"),
    ("छुट्टी", "leave policy"),
    ("अवकाश", "leave policy annual leave"),
    ("कर्मचारियों", "employees"),
    ("कर्मचारी", "employee"),
    ("साल", "year annual"),
    ("वार्षिक", "annual"),
    ("रेवेन्यू", "revenue"),
    ("राजस्व", "revenue"),
    ("कमाई", "revenue"),
    ("जीएसटी", "gst"),
    ("इनवॉइस", "invoice"),
    ("सैलरी", "salary"),
    ("वेतन", "salary"),
    ("कुल", "total"),
    ("कितने", "how many count"),
    ("कितनी", "how many count"),
    ("कितना", "how much total"),
)


_HINGLISH_ERP_EXPANSIONS: dict[str, str] = {
    "chutti": "leave holiday closure annual leave policy",
    "chuttiya": "leave holiday closure annual leave policy",
    "chuttiyan": "leave holiday closure annual leave policy",
    "chhutti": "leave holiday closure annual leave policy",
    "chhuttiyan": "leave holiday closure annual leave policy",
    "chhuti": "leave holiday closure annual leave policy",
    "chhutiya": "leave holiday closure annual leave policy",
    "avkash": "leave holiday closure annual leave policy",
    "moharram": "moharram holiday closure announcement",
    "muharram": "moharram muharram holiday closure announcement",
    "diwali": "diwali holiday closure announcement",
    "holi": "holi holiday closure announcement",
    "eid": "eid holiday closure announcement",
    "naukri": "job recruitment",
    "bharti": "job recruitment",
    "kamai": "revenue amount",
    "hisab": "invoice billing",
    "tankhwa": "salary compensation",
    "tanqwa": "salary compensation",
    "pagar": "salary compensation",
    "niyam": "policy rules",
    "niyamo": "policy rules",
    "niyamon": "policy rules",
    "karyalay": "office address",
    "daftar": "office address",
    "sampark": "contact phone email",
    "beema": "insurance",
    "baare": "about",
    "bare": "about",
    "jankari": "details",
    "jaankari": "details",
    "bta": "batao",
    "btao": "batao",
    "btaiye": "bataiye",
    "scor": "score",
    "plns": "plans",
    "leav": "leave",
    "inactiv": "inactive",
    "emplye": "employee",
    "employe": "employee",
    "employes": "employees",
    "clints": "clients",
    "clint": "client",
    "clent": "client",
    "trining": "training",
    "wfh": "wfh work from home",
    "sla": "sla service level agreements response escalation",
    "slas": "sla service level agreements response escalation",
}

_CANONICAL_ERP_WORDS: tuple[str, ...] = (
    "employee", "employees", "seller", "sellers", "client", "clients",
    "customer", "customers", "revenue", "invoice", "invoices", "pending",
    "completed", "overdue", "active", "inactive", "disabled", "department",
    "scorecard", "achievement", "application", "applications", "ticket",
    "tickets", "manager", "profile", "details", "designation", "target",
    "tasks", "leads", "month", "quarter", "mahine", "pichle", "kitne",
    "kitna", "salary", "leave", "leaves", "policy", "policies", "holiday",
    "holidays", "pricing", "plans", "training", "academy", "score", "scores",
    "total", "refund", "privacy", "address", "contact", "office", "support",
    "service", "services", "hours", "bonus", "insurance", "probation",
    "notice", "carry", "forward", "emergency", "default", "priority",
)
_CANONICAL_ERP_SET: frozenset[str] = frozenset(_CANONICAL_ERP_WORDS)
_TYPO_EXEMPT_WORDS: frozenset[str] = frozenset({
    "store", "world", "plant", "plate", "title", "roles", "email", "phone",
    "users", "notes", "lease", "rules", "meals", "allow", "below", "above",
    "since", "being", "weeks", "years", "price", "brand", "check", "claim",
    "grant", "level", "order", "place", "share", "stage", "state", "track",
    "teams", "files", "forms", "links", "local", "shift", "floor", "write",
    "staff", "valid", "parts", "cards", "stays", "seats", "rates", "cakes",
})
_GENERIC_ERP_CORPUS_TOKENS: frozenset[str] = frozenset({
    "it", "services", "erp", "platform", "company", "provide", "provides",
    "allow", "allows", "having", "using", "based", "related", "under",
    "corporate", "internal", "organization", "system", "database",
})


def damerau_levenshtein(s1: str, s2: str) -> int:
    """Computes Damerau-Levenshtein distance treating one adjacent character swap as cost 1."""
    n, m = len(s1), len(s2)
    if s1 == s2:
        return 0
    if abs(n - m) > 2:
        return max(n, m)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            val = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and s1[i - 1] == s2[j - 2] and s1[i - 2] == s2[j - 1]:
                val = min(val, dp[i - 2][j - 2] + 1)
            dp[i][j] = val
    return dp[n][m]


def _correct_erp_token(tok: str) -> str:
    """Normalizes informal Hinglish words and single-edit spelling mistakes against canonical ERP terms."""
    low = tok.lower()
    if low in _HINGLISH_ERP_EXPANSIONS:
        return _HINGLISH_ERP_EXPANSIONS[low]
    if len(low) < 5 or low in _CANONICAL_ERP_SET or low in _TYPO_EXEMPT_WORDS or not low.isalpha():
        return tok
    best: str | None = None
    best_dist = 99
    for cw in _CANONICAL_ERP_WORDS:
        if abs(len(low) - len(cw)) > 1:
            continue
        if len(low) == 5 and low[0] != cw[0]:
            continue
        max_allowed = 2 if len(low) >= 8 else 1
        d = damerau_levenshtein(low, cw)
        if d <= max_allowed and d < best_dist:
            best_dist = d
            best = cw
            if d == 1 and low[0] == cw[0]:
                break
    return best if best is not None else tok


def normalize_human_erp_query(text: str) -> str:
    """Expands Devanagari ERP terms, Hinglish synonyms, and human typos cleanly for planning and search."""
    if not text or not text.strip():
        return text
    has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in text)
    hints = [eng for hi, eng in _DEVANAGARI_ERP_TERMS if hi in text] if has_devanagari else []
    words = re.findall(r"[A-Za-z0-9'@_-]+", text)
    corrected = [_correct_erp_token(w) for w in words]
    expanded = " ".join(corrected)
    if hints:
        expanded = f"{expanded} {' '.join(dict.fromkeys(' '.join(hints).split()))}".strip()
    if expanded.lower() != " ".join(words).lower():
        return f"{text} {expanded}".strip() if has_devanagari else expanded
    return text


def normalize_devanagari_erp_terms(text: str) -> str:
    """Backwards-compatible alias normalizing Devanagari terms, Hinglish synonyms, and human typos."""
    return normalize_human_erp_query(text)


def chunk_identity_key(chunk: RetrievedChunk) -> tuple[str, int, str]:
    """Builds a unique chunk dedup key so distinct MongoDB records sharing chunk_index=0 never collide."""
    digest = hashlib.sha1(chunk.text.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return (chunk.source, chunk.chunk_index, digest)


def _build_bm25_chunk(
    chunk: RetrievedChunk,
    query_embedding: list[float] | None,
    chunk_embeddings: dict[Any, list[float]] | None,
    key: tuple[str, int, str],
) -> RetrievedChunk:
    """Builds a RetrievedChunk with true vector similarity or None if uncomputed."""
    import numpy as np  # noqa: PLC0415

    true_score: float | None = None
    emb_vec = None
    if chunk_embeddings is not None:
        emb_vec = chunk_embeddings.get(key)
        if emb_vec is None:
            emb_vec = chunk_embeddings.get((chunk.source, chunk.chunk_index))
    if query_embedding is not None and emb_vec is not None:
        true_score = round(float(np.dot(query_embedding, emb_vec)), 4)
    return RetrievedChunk(
        text=chunk.text,
        source=chunk.source,
        department=chunk.department,
        access_level=chunk.access_level,
        score=true_score,
        chunk_index=chunk.chunk_index,
    )


def _fuse_reciprocal_rank(
    vector_chunks: list[RetrievedChunk],
    bm25_chunks: list[RetrievedChunk],
    query_embedding: list[float] | None = None,
    chunk_embeddings: dict[Any, list[float]] | None = None,
    rrf_k: float = 60.0,
    candidate_limit: int = 8,
) -> list[RetrievedChunk]:
    """Combines vector and BM25 candidates using score-aware RRF preserving cosine provenance."""
    from collections import Counter  # noqa: PLC0415

    rrf_scores: Counter[tuple[str, int, str]] = Counter()
    chunk_map: dict[tuple[str, int, str], RetrievedChunk] = {}

    for rank, chunk in enumerate(vector_chunks, start=1):
        key = chunk_identity_key(chunk)
        rrf_scores[key] += 1.0 / (rrf_k + rank)
        chunk_map[key] = chunk

    for rank, chunk in enumerate(bm25_chunks, start=1):
        key = chunk_identity_key(chunk)
        rrf_scores[key] += 1.0 / (rrf_k + rank)
        if key not in chunk_map:
            chunk_map[key] = _build_bm25_chunk(
                chunk, query_embedding, chunk_embeddings, key
            )

    def _rank_key(k: tuple[str, int, str]) -> float:
        base = rrf_scores[k]
        sc = chunk_map[k].score
        # Small bounded tie-breaker so high-cosine curated docs outrank weak noise at equal RRF
        bonus = 0.012 * max(0.0, sc - 0.72) if (sc is not None and sc >= 0.72) else 0.0
        return base + bonus

    fused_keys = sorted(rrf_scores.keys(), key=_rank_key, reverse=True)
    return [chunk_map[k] for k in fused_keys[:candidate_limit]]


def _fuse_query_lists(
    list_a: list[RetrievedChunk],
    list_b: list[RetrievedChunk],
    candidate_limit: int,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combines two candidate lists from multi-query retrieval using Reciprocal Rank Fusion."""
    rrf_scores: dict[tuple[str, int, str], float] = {}
    chunk_map: dict[tuple[str, int, str], RetrievedChunk] = {}

    for rank, chunk in enumerate(list_a, start=1):
        key = chunk_identity_key(chunk)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        chunk_map[key] = chunk

    for rank, chunk in enumerate(list_b, start=1):
        key = chunk_identity_key(chunk)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
        if key not in chunk_map or (chunk.score is not None and (chunk_map[key].score is None or chunk.score > chunk_map[key].score)):
            chunk_map[key] = chunk

    fused_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
    return [chunk_map[k] for k in fused_keys[:candidate_limit]]


def _query_vector_store(
    collection: chromadb.Collection, query: str, where: dict[str, object], n: int
) -> list[RetrievedChunk]:
    """Queries collection with query-prefixed embedding and parses results into sorted chunks."""
    embed_fn = get_embedding_function()
    embed_query = getattr(embed_fn, "embed_query", embed_fn)
    query_embeddings = embed_query([query])
    results = collection.query(
        query_embeddings=query_embeddings,
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return _parse_results(results)  # type: ignore[arg-type]


def _resolve_score_threshold(
    query: str,
    score_threshold: float | None,
) -> float:
    """Resolves language-aware similarity score threshold from query and configuration."""
    if score_threshold is not None:
        return score_threshold
    from app.rag.prompt import detect_language  # noqa: PLC0415

    lang = detect_language(query)
    if lang == "hinglish" and settings.rag_score_threshold_hinglish is not None:
        return settings.rag_score_threshold_hinglish
    if lang == "hindi" and settings.rag_score_threshold_hindi is not None:
        return settings.rag_score_threshold_hindi
    if lang in ("hinglish", "hindi") and settings.rag_score_threshold_hinglish is None:
        return min(settings.rag_score_threshold, 0.75)
    return settings.rag_score_threshold


def _clean_bm25_query(query: str) -> str:
    """Strips conversational noise words to extract core search terms for BM25."""
    noise = _DEEP_CHECK_STOPWORDS | {
        "have", "has", "had", "you", "your", "yours", "know", "knowledge",
        "can", "could", "would", "do", "does", "did", "the", "a", "an",
    }
    words = [w for w in query.lower().split() if w.strip("?!.,:;") not in noise]
    return " ".join(words) if words else query


def _extract_specific_tokens(query: str) -> list[str]:
    """Extracts unique non-boilerplate domain tokens from a normalized query."""
    cleaned = _clean_bm25_query(query)
    toks = re.findall(r"\d+(?:\.\d+)+|[\u0900-\u0963\u0970-\u097F\w]+", cleaned.lower())
    return list(dict.fromkeys(t for t in toks if t not in _GENERIC_ERP_CORPUS_TOKENS and len(t) >= 2))


def _token_matches_doc(token: str, doc_tokens: set[str]) -> bool:
    """Checks exact or simple plural/singular equivalence between a query token and document tokens."""
    if token in doc_tokens:
        return True
    if len(token) >= 3 and f"{token}s" in doc_tokens:
        return True
    if len(token) >= 5 and token.endswith("s") and token[:-1] in doc_tokens:
        return True
    return False


def _chunk_semantic_cosine(
    chunk: RetrievedChunk,
    query_embedding: list[float] | None,
    chunk_embeddings: dict[Any, list[float]] | None,
) -> float | None:
    """Computes or reads true cosine similarity for a chunk without blocking when unavailable."""
    if chunk.score is not None:
        return chunk.score
    if query_embedding is None or not chunk_embeddings:
        return None
    import numpy as np  # noqa: PLC0415

    key = chunk_identity_key(chunk)
    emb = chunk_embeddings.get(key) or chunk_embeddings.get((chunk.source, chunk.chunk_index))
    if emb is None:
        return None
    return round(float(np.dot(query_embedding, emb)), 4)


def _is_hybrid_pool_empty(
    bm25_chunks: list[RetrievedChunk],
    vector_chunks: list[RetrievedChunk],
    thresh: float,
    query: str = "",
    is_reranker: bool = False,
) -> bool:
    """Rejects queries where both sparse BM25 and dense vector signals fail semantic/lexical gating."""
    if bm25_chunks:
        return False
    if thresh <= 0.0:
        return not vector_chunks
    if not vector_chunks or vector_chunks[0].score is None or vector_chunks[0].score < thresh:
        return True
    if is_reranker:
        return False

    # Guard against high baseline cosine noise from boilerplate brand terms when zero specific terms match
    from app.rag.prompt import detect_language  # noqa: PLC0415

    if query and detect_language(query) == "english":
        norm_q = normalize_devanagari_erp_terms(query)
        spec_toks = _extract_specific_tokens(norm_q)
        if len(spec_toks) >= 3:
            top_vec_score = vector_chunks[0].score or 0.0
            if top_vec_score < max(thresh, 0.89):
                has_lexical_anchor = False
                for ch in vector_chunks[:5]:
                    doc_toks = set(re.findall(r"\d+(?:\.\d+)+|\w+", ch.text.lower()))
                    if any(_token_matches_doc(t, doc_toks) for t in spec_toks):
                        has_lexical_anchor = True
                        break
                if not has_lexical_anchor:
                    return True
    return False


def _collect_bm25_candidates(
    bm25_index: BM25Index,
    query: str,
    query_embedding: list[float] | None = None,
    thresh: float = 0.0,
) -> list[RetrievedChunk]:
    """Searches BM25 index with cleaned/expanded queries and filters single-token off-topic noise."""
    search_q = normalize_devanagari_erp_terms(query)
    cleaned_q = _clean_bm25_query(search_q)

    scored_rows = list(bm25_index.search_scored(cleaned_q, top_n=settings.hybrid_candidates))
    if cleaned_q != search_q.lower():
        orig_rows = bm25_index.search_scored(search_q, top_n=settings.hybrid_candidates)
        seen = {chunk_identity_key(c) for c, _, _, _ in scored_rows}
        for row in orig_rows:
            k = chunk_identity_key(row[0])
            if k not in seen:
                scored_rows.append(row)
                seen.add(k)

    spec_toks = _extract_specific_tokens(search_q)
    if len(spec_toks) >= 3:
        credible: list[RetrievedChunk] = []
        for chunk, _bm_sc, _matched, _tot in scored_rows:
            doc_toks = set(re.findall(r"\d+(?:\.\d+)+|[\u0900-\u0963\u0970-\u097F\w]+", chunk.text.lower()))
            spec_hits = sum(1 for t in spec_toks if _token_matches_doc(t, doc_toks))
            if spec_hits >= 2:
                # For marginal 2-token overlap on large generic queries (e.g. "won" + "world"), verify cosine near threshold
                cov_ratio = spec_hits / len(spec_toks)
                cos = _chunk_semantic_cosine(chunk, query_embedding, bm25_index.embeddings)
                if cos is not None and thresh > 0.0 and cov_ratio < 0.45 and cos < (thresh - 0.04):
                    continue
                credible.append(chunk)
        return credible
    return [c for c, _, _, _ in scored_rows]


def _is_unmeaningful_ascii_gibberish(query: str, bm25_index: BM25Index) -> bool:
    """Rejects random ASCII keyboard mashing with zero BM25/vocabulary overlap from dense E5 centroids."""
    if not query.isascii() or bm25_index.n_docs == 0:
        return False
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query)]
    if not tokens or len(tokens) > 3:
        return False
    if any(t in bm25_index.doc_freqs for t in tokens):
        return False
    return all(len(t) >= 6 for t in tokens)


def _execute_hybrid_fusion(
    vector_chunks: list[RetrievedChunk],
    query: str,
    role: str,
    mode: str | None,
    table_max_rows: int | None,
    cand_limit: int,
    req_k: int,
    thresh: float = 0.0,
    client_id: str | None = None,
    company_id: str | None = None,
    is_reranker: bool = False,
) -> list[RetrievedChunk]:
    """Retrieves BM25 candidates and fuses with vector candidates using score-aware RRF."""
    from app.rag.bm25 import get_bm25_index  # noqa: PLC0415

    col_name = get_collection_name(mode, table_max_rows=table_max_rows)
    bm25_index = get_bm25_index(col_name, role, client_id=client_id, company_id=company_id)

    expanded_q = normalize_devanagari_erp_terms(query)
    embed_fn = get_embedding_function()
    embed_query = getattr(embed_fn, "embed_query", embed_fn)
    query_emb = list(embed_query([expanded_q])[0])

    bm25_chunks = _collect_bm25_candidates(bm25_index, query, query_embedding=query_emb, thresh=thresh)

    if not bm25_chunks and _is_unmeaningful_ascii_gibberish(query, bm25_index):
        return []
    if _is_hybrid_pool_empty(bm25_chunks, vector_chunks, thresh, query=query, is_reranker=is_reranker):
        return []

    fused = _fuse_reciprocal_rank(
        vector_chunks,
        bm25_chunks,
        query_embedding=query_emb,
        chunk_embeddings=bm25_index.embeddings,
        candidate_limit=cand_limit,
    )
    return fused[:req_k]


def _apply_rerank_and_grade(
    candidates: list[RetrievedChunk],
    query: str,
    reranker_model: str | None,
    is_grader: bool,
    rerank_min_score: float | None,
    thresh: float,
    req_k: int,
) -> list[RetrievedChunk]:
    """Reranks role-filtered candidate chunks (ONNX cross-encoder or lightweight fallback) and applies grader."""
    from app.rag.reranker import lightweight_rerank_chunks, rerank_chunks  # noqa: PLC0415

    model_key = reranker_model or settings.reranker_model
    try:
        reranked = rerank_chunks(query, candidates, model_key=model_key, top_k=len(candidates))
    except FileNotFoundError:
        _logger.debug("ONNX cross-encoder assets absent for model %r; applying multi-signal lightweight reranker", model_key)
        reranked = lightweight_rerank_chunks(query, candidates, top_k=len(candidates))
    if not is_grader:
        return reranked[:req_k]

    min_score = (
        settings.rerank_min_score if rerank_min_score is None else rerank_min_score
    )
    graded = [
        c
        for c in reranked
        if (c.rerank_score is not None and c.rerank_score >= min_score)
        and (c.score is None or thresh <= 0.0 or c.score >= thresh)
    ]
    return graded[:req_k]


_DEEP_CHECK_STOPWORDS: frozenset[str] = frozenset({
    "kaun", "kya", "kaise", "kahan", "kab", "kyun", "kisko", "kiska", "kiski", "konsa", "kaunsi", "konsi",
    "hai", "hain", "tha", "thi", "the", "hoga", "hogi", "hoge",
    "batao", "bataiye", "bata", "btana", "batana", "bolo", "bologe", "de", "do", "dena", "dedo",
    "dikhao", "dikhana", "samjhao", "samjhana", "pls", "yaar",
    "mujhe", "mera", "meri", "mere", "hum", "humein", "hamara", "hamari", "hamare",
    "aap", "aapka", "aapki", "aapke", "tum", "tumhara", "tumhari", "tumhare",
    "unka", "unki", "unke", "uska", "uski", "uske", "yeh", "woh", "wo",
    "baare", "bare",
    "ke", "ki", "ka", "ko", "se", "me", "mein", "par", "pe", "bhi", "aur",
    "in", "on", "at", "to", "for", "of", "with", "from", "by", "about",
    "and", "or", "but", "nor", "so", "as", "than", "then", "if", "else", "while",
    "who", "what", "where", "when", "why", "how", "which", "is", "are", "was", "were",
    "be", "been", "being", "does", "do", "did", "can", "could", "would", "should",
    "may", "might", "will", "shall", "must", "have", "has", "had",
    "there", "here", "this", "that", "these", "those", "any", "some",
    "want", "need", "know", "tell", "give", "show", "please", "plz", "details", "info", "information",
})


def _clean_for_deep_check(query: str) -> str:
    """Extracts entity keywords from casual conversational queries for fallback deep search."""
    tokens = re.findall(r"\b[\w-]+\b", query.lower())
    kept = [w for w in tokens if w not in _DEEP_CHECK_STOPWORDS and len(w) > 1]
    return " ".join(kept)


def _fetch_candidate_pool(
    collection: chromadb.Collection,
    query: str,
    where: dict[str, object],
    role: str,
    mode: str | None,
    table_max_rows: int | None,
    is_hybrid: bool,
    cand_count: int,
    cand_limit: int,
    thresh: float,
    client_id: str | None = None,
    company_id: str | None = None,
    is_reranker: bool = False,
) -> list[RetrievedChunk]:
    """Retrieves and gates initial vector/hybrid candidate chunks with HNSW beam widening on large corpora."""
    dense_q = normalize_devanagari_erp_terms(query)
    raw_count = collection.count()
    doc_total = raw_count if isinstance(raw_count, int) and raw_count > 0 else cand_limit
    # Chroma HNSW uses n_results to bound internal search_ef; widen probe depth on large collections
    probe_limit = min(cand_limit, doc_total) if doc_total <= 50 else min(max(cand_limit * 10, 160), doc_total)
    vector_chunks = _query_vector_store(collection, dense_q, where, probe_limit)[: max(cand_limit, 24)]
    if is_hybrid:
        return _execute_hybrid_fusion(
            vector_chunks,
            query,
            role,
            mode,
            table_max_rows,
            cand_limit,
            cand_count,
            thresh=thresh,
            client_id=client_id,
            company_id=company_id,
            is_reranker=is_reranker,
        )
    if thresh > 0.0 and (not vector_chunks or vector_chunks[0].score is None or vector_chunks[0].score < thresh):
        return []
    return vector_chunks[:cand_count]


def _open_accessible_collection(
    role: str,
    mode: str | None,
    table_max_rows: int | None,
    client_id: str | None = None,
    company_id: str | None = None,
) -> tuple[chromadb.Collection, dict[str, object]] | None:
    """Opens ChromaDB collection and builds role/tenant permission filter, returning None on denial."""
    try:
        where = _build_where_clause(role, client_id=client_id, company_id=company_id)
        collection = _open_collection(mode=mode, table_max_rows=table_max_rows)
    except (PermissionError, Exception):
        return None
    return (collection, where) if collection.count() > 0 else None


def _fuse_secondary_query(
    candidates: list[RetrievedChunk],
    collection: chromadb.Collection,
    original_query: str | None,
    query: str,
    where: dict[str, object],
    role: str,
    mode: str | None,
    table_max_rows: int | None,
    is_hybrid: bool,
    cand_count: int,
    cand_limit: int,
    thresh: float,
    client_id: str | None = None,
    company_id: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieves candidates for secondary original query and Hinglish keyword cleanup, fusing via RRF."""
    from app.rag.prompt import detect_language, is_greeting  # noqa: PLC0415

    merged = candidates
    if (
        settings.rewrite_mode == "both"
        and original_query
        and original_query.strip().lower() != query.strip().lower()
        and not is_greeting(original_query)
    ):
        orig_cands = _fetch_candidate_pool(
            collection,
            original_query,
            where,
            role,
            mode,
            table_max_rows,
            is_hybrid,
            cand_count,
            cand_limit,
            thresh,
            client_id=client_id,
            company_id=company_id,
        )
        merged = _fuse_query_lists(merged, orig_cands, candidate_limit=cand_count)

    if merged and detect_language(query) == "hinglish":
        from app.rag.db_profile import get_db_profile  # noqa: PLC0415

        comp_words = set(re.findall(r"[a-z]{3,}", get_db_profile().company_name.lower()))
        cleaned_tokens = [t for t in _clean_for_deep_check(query).split() if t not in comp_words]
        if len(cleaned_tokens) >= 2:
            clean_q = " ".join(cleaned_tokens)
            if clean_q != query.strip().lower():
                clean_cands = _fetch_candidate_pool(
                    collection,
                    clean_q,
                    where,
                    role,
                    mode,
                    table_max_rows,
                    is_hybrid,
                    cand_count,
                    cand_limit,
                    thresh,
                    client_id=client_id,
                    company_id=company_id,
                )
                if clean_cands:
                    merged = _fuse_query_lists(clean_cands, merged, candidate_limit=cand_count)
    return merged


def _run_deep_check(
    collection: chromadb.Collection,
    query: str,
    where: dict[str, object],
    role: str,
    mode: str | None,
    table_max_rows: int | None,
    is_hyb: bool,
    cand_cnt: int,
    cand_lim: int,
    thresh: float,
    client_id: str | None = None,
    company_id: str | None = None,
) -> list[RetrievedChunk]:
    """Executes Tier-2 fallback deep keyword search when primary retrieval yields no chunks."""
    cleaned = _clean_for_deep_check(query)
    if not cleaned or cleaned == query.strip().lower():
        return []
    rescued = _fetch_candidate_pool(
        collection,
        cleaned,
        where,
        role,
        mode,
        table_max_rows,
        is_hyb,
        cand_cnt,
        cand_lim,
        thresh * 0.90,
        client_id=client_id,
        company_id=company_id,
    )
    if rescued:
        _logger.info("Tier-2 Deep Check rescued query %r using cleaned keywords %r", query, cleaned)
    return rescued


_CLIENT_PART_RE: re.Pattern[str] = re.compile(r"Part\s+(\d+)\s*/\s*Page\s+\d+", re.IGNORECASE)


def _build_client_chunk(text: str, meta: dict[str, object]) -> RetrievedChunk:
    """Builds a RetrievedChunk from a ChromaDB client subscription document."""
    return RetrievedChunk(
        text=text,
        source=str(meta.get("source", "mongo:client_subscriptions")),
        department=str(meta.get("department", "operations")),
        access_level=str(meta.get("access_level", "employee")),
        score=1.0,
        chunk_index=int(meta.get("chunk_index", 0)),  # type: ignore[arg-type]
    )


def _merge_split_client_chunks(chunk_texts: list[str]) -> str:
    """Reassembles hierarchical sub-chunks of the same client batch without duplicating headers."""
    merged_lines: list[str] = []
    seen_lines: set[str] = set()
    for text in chunk_texts:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped in seen_lines and not stripped.startswith("- **"):
                continue
            if stripped.startswith("- **"):
                if stripped in seen_lines:
                    continue
                seen_lines.add(stripped)
            elif len(merged_lines) == 0 or not stripped.startswith(("[", "#")):
                seen_lines.add(stripped)
            else:
                if stripped in seen_lines:
                    continue
                seen_lines.add(stripped)
            merged_lines.append(line)
    return "\n".join(merged_lines)


def _retrieve_client_page(
    collection: chromadb.Collection,
    where: dict[str, object],
    page_num: int,
) -> list[RetrievedChunk]:
    """Retrieves ordered client directory chunks using ChromaDB where-clause RBAC filtering."""
    client_where: dict[str, object] = {"$and": [where, {"source": "mongo:client_subscriptions"}]}
    res = collection.get(where=client_where, include=["documents", "metadatas"])
    docs = res.get("documents") or []
    metas = res.get("metadatas") or []
    if not docs:
        return []
    overview: RetrievedChunk | None = None
    grouped_pages: dict[int, list[tuple[str, dict[str, object]]]] = {}
    for doc, meta in sorted(zip(docs, metas), key=lambda x: int(x[1].get("chunk_index", 0))):
        match = _CLIENT_PART_RE.search(doc)
        if match is None:
            if int(meta.get("chunk_index", 0)) == 0 or "Overview]" in doc:
                overview = _build_client_chunk(doc, meta)
            continue
        if "\n- **" not in doc:
            continue
        grouped_pages.setdefault(int(match.group(1)), []).append((doc, meta))
    if not grouped_pages:
        return [overview] if overview is not None else []
    target = min(max(page_num, 1), max(grouped_pages.keys()))
    parts = grouped_pages[target]
    if len(parts) == 1:
        selected = _build_client_chunk(parts[0][0], parts[0][1])
    else:
        selected = _build_client_chunk(
            _merge_split_client_chunks([p[0] for p in parts]),
            parts[0][1],
        )
    if target == 1 and overview is not None:
        return [overview, selected]
    return [selected]


def _try_retrieve_client_page(
    collection: chromadb.Collection,
    where: dict[str, object],
    role: str,
    query: str,
    original_query: str | None,
    history: list[dict[str, str]] | None,
    client_page: int | None,
) -> list[RetrievedChunk] | None:
    """Returns ordered client page chunks for unfiltered list/pagination queries, else None."""
    from app.rag.condense import resolve_client_list_page  # noqa: PLC0415

    target_page = (
        client_page
        if client_page is not None
        else resolve_client_list_page(query, history=history, original_query=original_query)
    )
    if target_page is None:
        return None
    ordered_clients = _retrieve_client_page(collection, where, target_page)
    allowed_levels = ROLE_ACCESS.get(role.lower(), [])
    if ordered_clients or "employee" not in allowed_levels:
        return ordered_clients
    return None


_MULTI_PART_SPLIT_RE: re.Pattern[str] = re.compile(
    r"\s*(?:\+|;|\bvs\.?\b|\bversus\b)\s*|\s+/\s+|\?\s+(?=\S)",
    re.IGNORECASE,
)
_DANGLING_PRONOUNS: frozenset[str] = frozenset({
    "his", "her", "their", "them", "its", "it", "this", "that", "those", "these",
    "uska", "uski", "uske", "unka", "unki", "unke", "iska", "iski", "iske", "inme", "usme",
})
_COLOCATED_AND_PHRASES: tuple[str, ...] = (
    "terms and conditions", "work and home", "salary and bonus", "salary and ctc",
    "bands and compensation", "lost or stolen", "sales and marketing", "it and development",
    "p1 and p2", "roles and permissions", "departments and teams", "response times and",
    "policies and guidelines", "probation and notice", "refund and cancellation",
    "casual leave and", "sick leave and",
)


def _decompose_multi_part_query(query: str) -> list[str]:
    """Splits genuine multi-topic queries into up to 3 focused sub-queries preserving standalone clarity."""
    q = (query or "").strip()
    if len(q) < 12:
        return []
    parts = [p.strip(" ?!.,;") for p in _MULTI_PART_SPLIT_RE.split(q) if p.strip(" ?!.,;")]
    q_low = q.lower()
    if (" and " in q_low or " aur " in q_low) and not any(col in q_low for col in _COLOCATED_AND_PHRASES):
        refined_parts: list[str] = []
        for seg in parts:
            seg_low = seg.lower()
            if (" and " in seg_low or " aur " in seg_low) and not any(col in seg_low for col in _COLOCATED_AND_PHRASES):
                sub_segs = [p.strip(" ?!.,;") for p in re.split(r"\s+\b(?:and|aur)\b\s+", seg, flags=re.IGNORECASE) if p.strip(" ?!.,;")]
                # Only keep split pieces if multiple pieces are meaningful topic clauses
                meaningful = [s for s in sub_segs if len(_extract_specific_tokens(normalize_devanagari_erp_terms(s))) >= 2]
                if len(meaningful) >= 2:
                    refined_parts.extend(meaningful)
                    continue
            refined_parts.append(seg)
        parts = refined_parts
    if len(parts) < 2:
        return []

    valid_parts: list[str] = []
    for p in parts[:4]:
        p_toks = re.findall(r"\b[\w-]+\b", p.lower())
        if any(t in _DANGLING_PRONOUNS for t in p_toks):
            return []
        if len(_extract_specific_tokens(normalize_devanagari_erp_terms(p))) < 2:
            return []
        valid_parts.append(p)
    return valid_parts[:3] if len(valid_parts) >= 2 else []


def _fuse_multi_part_results(
    sub_lists: list[list[RetrievedChunk]],
    cand_cnt: int,
) -> list[RetrievedChunk]:
    """Interleaves sub-query chunk lists round-robin so every sub-topic retains context coverage."""
    merged: list[RetrievedChunk] = []
    seen: set[tuple[str, int, str]] = set()
    max_len = max((len(lst) for lst in sub_lists), default=0)
    for idx in range(max_len):
        for lst in sub_lists:
            if idx < len(lst):
                ch = lst[idx]
                k = chunk_identity_key(ch)
                if k not in seen:
                    seen.add(k)
                    merged.append(ch)
                    if len(merged) >= max(cand_cnt, 16):
                        return merged
    return merged


def _chunk_token_set(text: str) -> set[str]:
    """Builds normalized lexical token set for near-duplicate suppression."""
    return set(re.findall(r"[\u0900-\u0963\u0970-\u097F\w]{2,}", text.lower()))


def _dedup_and_diversify_chunks(
    query: str,
    chunks: list[RetrievedChunk],
    limit: int,
    apply_rerank: bool = False,
) -> list[RetrievedChunk]:
    """Deduplicates near-identical chunks and enforces soft source diversity when balanced."""
    if not chunks:
        return []

    from app.rag.reranker import (  # noqa: PLC0415
        _TRANSACTIONAL_BULK_SOURCES,
        _TRANSACTIONAL_QUERY_HINTS,
        lightweight_rerank_chunks,
    )

    ranked = lightweight_rerank_chunks(query, chunks, top_k=len(chunks)) if apply_rerank else chunks

    # 1. Near-duplicate suppression across overlapping excerpts (preserving pagination directories)
    deduped: list[RetrievedChunk] = []
    seen_sets: list[set[str]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    for ch in ranked:
        k = chunk_identity_key(ch)
        if k in seen_keys:
            continue
        toks = _chunk_token_set(ch.text)
        is_near_dup = False
        if len(toks) >= 12 and ch.source != "mongo:client_subscriptions":
            for prev_toks in seen_sets:
                union = len(toks | prev_toks)
                if union > 0 and (len(toks & prev_toks) / union) >= 0.85:
                    is_near_dup = True
                    break
        if is_near_dup:
            continue
        seen_keys.add(k)
        seen_sets.append(toks)
        deduped.append(ch)

    if not apply_rerank:
        return deduped[:limit]

    # 2. Soft source-diversity cap on high-volume transactional chatter when non-transactional query
    q_toks = set(re.findall(r"\b[\w-]+\b", query.lower()))
    transactional_intent = bool(q_toks & _TRANSACTIONAL_QUERY_HINTS)
    if transactional_intent:
        return deduped[:limit]

    primary: list[RetrievedChunk] = []
    overflow: list[RetrievedChunk] = []
    source_counts: dict[str, int] = {}
    for ch in deduped:
        cnt = source_counts.get(ch.source, 0)
        cap = 3 if ch.source in _TRANSACTIONAL_BULK_SOURCES else 5
        if cnt < cap:
            primary.append(ch)
            source_counts[ch.source] = cnt + 1
        else:
            overflow.append(ch)
    combined = primary + overflow
    return combined[:limit]


def _maybe_augment_with_dynamic_agent(
    query: str,
    role: str,
    chunks: list[RetrievedChunk],
    *,
    history: list[dict[str, str]] | None = None,
    client_id: str | None = None,
    company_id: str | None = None,
    plan_intent: str = "",
) -> list[RetrievedChunk]:
    """Enriches retrieval with ChatGPT-style read-only MongoDB query execution when live gaps remain."""
    try:
        from app.rag.llm import get_active_llm_provider  # noqa: PLC0415

        if get_active_llm_provider() != "gemini":
            return chunks
        from app.rag.db_brain import learn_db_brain  # noqa: PLC0415
        from app.rag.mongo_agent import run_dynamic_db_agent, should_run_dynamic_agent  # noqa: PLC0415

        brain = learn_db_brain()
        if not should_run_dynamic_agent(query, role, chunks, brain, plan_intent=plan_intent):
            return chunks
        agent_chunks = run_dynamic_db_agent(
            query,
            role=role,
            history=history,
            initial_chunks=chunks,
            client_id=client_id,
            company_id=company_id,
            brain=brain,
        )
        if not agent_chunks:
            return chunks
        has_live_agent_hits = any(
            ("- **Matching Total Count**: 0" not in c.text and "- **Matched Documents**: 0" not in c.text)
            for c in agent_chunks
        )
        seen = {chunk_identity_key(c) for c in agent_chunks}
        # Retain live deterministic / 360 / collection-inspection chunks, trimming redundant Chroma vector noise when live agent hits succeeded
        kept = []
        for c in chunks:
            ck = chunk_identity_key(c)
            if ck in seen:
                continue
            if has_live_agent_hits and c.text.lstrip().startswith("[") and not c.text.startswith("# "):
                continue
            kept.append(c)
        return list(agent_chunks) + kept[:6]
    except Exception as exc:
        _logger.debug("Dynamic MongoDB agent skipped (%s)", type(exc).__name__)
        return chunks


def retrieve(
    query: str,
    role: str,
    score_threshold: float | None = None,
    mode: str | None = None,
    table_max_rows: int | None = None,
    top_k: int | None = None,
    hybrid_search: bool | None = None,
    reranker: bool | None = None,
    reranker_model: str | None = None,
    grader: bool | None = None,
    rerank_min_score: float | None = None,
    original_query: str | None = None,
    client_id: str | None = None,
    history: list[dict[str, str]] | None = None,
    client_page: int | None = None,
    company_id: str | None = None,
) -> list[RetrievedChunk]:
    """Queries ChromaDB and entity layers with role, client, and company isolation."""
    from app.rag.prompt import is_greeting  # noqa: PLC0415

    col_info = _open_accessible_collection(
        role, mode, table_max_rows, client_id=client_id, company_id=company_id
    )
    if is_greeting(query) or col_info is None:
        return []
    collection, where = col_info

    ordered_clients = _try_retrieve_client_page(
        collection,
        where,
        role,
        query,
        original_query,
        history,
        client_page,
    )
    if ordered_clients is not None:
        return ordered_clients

    from app.rag.cross_module_analytics import run_planned_query_for_chat  # noqa: PLC0415
    from app.rag.query_planner import plan_natural_language_query  # noqa: PLC0415
    from app.rag.security_validator import assess_evidence_coverage  # noqa: PLC0415

    hybrid_supplement_from: list[RetrievedChunk] = []
    uncovered_companion_terms: list[str] = []
    eff_q = original_query or query
    plan = plan_natural_language_query(eff_q)
    if plan.intent in ("FILTERED_LIST", "FINANCIAL_ANALYTICS", "KPI_ANALYTICS", "CROSS_MODULE_ANALYTICS", "CLARIFICATION_REQUIRED"):
        planned_chunks = run_planned_query_for_chat(
            eff_q,
            role=role,
            client_id=client_id,
            company_id=company_id,
            plan=plan,
        )
        if planned_chunks:
            from app.rag.entity_tools import inspect_mentioned_collection_for_chat  # noqa: PLC0415

            if plan.intent == "KPI_ANALYTICS":
                kpi_inspect = inspect_mentioned_collection_for_chat(
                    eff_q,
                    role=role,
                    client_id=client_id,
                    company_id=company_id,
                )
                if kpi_inspect:
                    planned_chunks = list(planned_chunks) + kpi_inspect
            if (
                plan.intent == "FINANCIAL_ANALYTICS"
                and re.search(r"\b(?:\d+\s+clients?|kitne\s+clients?|total\s+clients?)\b", eff_q.lower())
            ):
                from app.rag.analytics_engine import compute_directory_count_analytics, format_analytics_chunks  # noqa: PLC0415
                try:
                    seller_cnt = compute_directory_count_analytics(role=role, client_id=client_id, company_id=company_id, scope="sellers")
                    if seller_cnt.authorized:
                        planned_chunks = list(planned_chunks) + format_analytics_chunks(seller_cnt, role)
                except Exception:
                    pass
            allow_gap_fill = (
                planned_chunks[0].source != "erp:query_planner"
                and plan.filters.get("bi_flow") != "erp_snapshot"
                and (
                    plan.intent in ("FINANCIAL_ANALYTICS", "KPI_ANALYTICS")
                    or plan.filters.get("bi_flow") == "directory_counts"
                )
            )
            cov = assess_evidence_coverage(eff_q, planned_chunks) if allow_gap_fill else {}
            gap_terms = [str(t) for t in cov.get("uncovered_terms", []) if str(t).strip()]
            if gap_terms and allow_gap_fill:
                hybrid_supplement_from.extend(planned_chunks)
                uncovered_companion_terms = gap_terms
            else:
                return _maybe_augment_with_dynamic_agent(
                    eff_q, role, planned_chunks,
                    history=history, client_id=client_id, company_id=company_id, plan_intent=plan.intent,
                )

    has_planned_analytics = bool(hybrid_supplement_from)
    from app.rag.entity_tools import inspect_mentioned_collection_for_chat, run_entity_discovery_for_chat  # noqa: PLC0415

    collection_inspect_chunks = inspect_mentioned_collection_for_chat(
        eff_q,
        role=role,
        client_id=client_id,
        company_id=company_id,
    )
    if collection_inspect_chunks:
        hybrid_supplement_from.extend(collection_inspect_chunks)

    discovery_chunks = run_entity_discovery_for_chat(
        query,
        role=role,
        original_query=original_query,
        history=history,
        client_id=client_id,
        company_id=company_id,
    )
    if discovery_chunks and not hybrid_supplement_from:
        return discovery_chunks

    from app.rag.entity_lookup import lookup_entity_360  # noqa: PLC0415

    if not has_planned_analytics:
        entity_chunks = lookup_entity_360(
            query,
            role=role,
            original_query=original_query,
            history=history,
            client_id=client_id,
            company_id=company_id,
        )
        if entity_chunks:
            # Drop generic scoresnapshots sample preview when entity 360 hydrated specific team/user score snapshots
            if any(
                c.source in ("mongo:scoresnapshots", "mongo:kpiperformancerecords")
                and ("### Team KPI" in c.text or "### Individual KPI" in c.text or "### KPI Performance & Score Snapshots" in c.text)
                for c in entity_chunks
            ):
                hybrid_supplement_from = [
                    c for c in hybrid_supplement_from
                    if not (c.source == "mongo:scoresnapshots" and c.text.startswith("# Live MongoDB Collection Inspection:"))
                ]
            if any(w in eff_q.lower() for w in ("total invoices", "invoices summary", "invoice summary")):
                from app.rag.analytics_engine import compute_invoice_analytics, format_analytics_chunks  # noqa: PLC0415
                try:
                    inv_summary = compute_invoice_analytics(role=role, client_id=client_id, company_id=company_id)
                    if inv_summary.authorized:
                        entity_chunks = format_analytics_chunks(inv_summary, role) + entity_chunks
                except Exception:
                    pass
            cov = assess_evidence_coverage(eff_q, entity_chunks)
            _ignored_gap_words = {
                "prerformance", "performnce", "exmaple", "real", "example", "examples",
                "check", "checks", "fail", "reason", "detail", "details", "request", "requests",
            }
            gap_terms = [
                str(t) for t in cov.get("uncovered_terms", [])
                if str(t).strip() and str(t).lower() not in _ignored_gap_words
            ]
            has_live_team_profiles = any(
                c.source == "mongo:teams" and "# Complete Team Profile:" in c.text
                for c in entity_chunks
            )
            has_live_multi_notes = (
                "note" in eff_q.lower()
                and any(c.source == "mongo:notes" and "Notes Authored by" in c.text for c in entity_chunks)
            )
            needs_global_context = bool(
                re.search(r"\b(?:total\s+kitn[aei]|key\s+team\s+leads|all\s+team\s+leads|total\s+.*\s+lines?)\b", eff_q.lower())
            )
            if (gap_terms and not has_live_team_profiles and not has_live_multi_notes) or needs_global_context:
                hybrid_supplement_from.extend(entity_chunks)
                uncovered_companion_terms = gap_terms or _extract_specific_tokens(eff_q)
            else:
                merged_ent: list[RetrievedChunk] = []
                seen_ent: set[tuple[str, int, str]] = set()
                for c in [*hybrid_supplement_from, *entity_chunks]:
                    ck = chunk_identity_key(c)
                    if ck not in seen_ent:
                        seen_ent.add(ck)
                        merged_ent.append(c)
                return _maybe_augment_with_dynamic_agent(
                    eff_q, role, merged_ent,
                    history=history, client_id=client_id, company_id=company_id, plan_intent=plan.intent,
                )

    is_hyb = settings.hybrid_search if hybrid_search is None else hybrid_search
    is_rr = settings.reranker if reranker is None else reranker
    is_gr = settings.grader if grader is None else grader

    req_k = top_k if top_k is not None else (settings.rerank_top_k if is_rr else settings.rag_top_k)
    cand_cnt = settings.rerank_candidates if is_rr else max(req_k, 12 if is_hyb else req_k)
    cand_lim = max(cand_cnt, settings.hybrid_candidates) if is_hyb else cand_cnt
    thresh = _resolve_score_threshold(query, score_threshold)

    candidates = _fetch_candidate_pool(
        collection,
        query,
        where,
        role,
        mode,
        table_max_rows,
        is_hyb,
        cand_cnt,
        cand_lim,
        thresh,
        client_id=client_id,
        company_id=company_id,
        is_reranker=is_rr,
    )
    gap_cands: list[RetrievedChunk] = []
    if uncovered_companion_terms:
        gap_q = " ".join(uncovered_companion_terms)
        gap_cands = _fetch_candidate_pool(
            collection,
            gap_q,
            where,
            role,
            mode,
            table_max_rows,
            is_hyb,
            cand_cnt,
            cand_lim,
            thresh,
            client_id=client_id,
            company_id=company_id,
            is_reranker=is_rr,
        )
        if gap_cands:
            from app.rag.reranker import lightweight_rerank_chunks  # noqa: PLC0415

            gap_ranked = lightweight_rerank_chunks(gap_q, gap_cands, top_k=len(gap_cands))
            candidates = _fuse_multi_part_results([gap_ranked, candidates], max(cand_cnt, 18)) if candidates else gap_ranked
    used_multi_part = False
    if is_hyb and (sub_queries := _decompose_multi_part_query(query)):
        from app.rag.reranker import lightweight_rerank_chunks  # noqa: PLC0415

        sub_lists: list[list[RetrievedChunk]] = []
        for sq in sub_queries:
            sq_res = _fetch_candidate_pool(
                collection, sq, where, role, mode, table_max_rows,
                is_hyb, max(5, cand_cnt // len(sub_queries) + 3), cand_lim, thresh,
                client_id=client_id, company_id=company_id, is_reranker=is_rr,
            )
            if sq_res:
                sub_lists.append(lightweight_rerank_chunks(sq, sq_res, top_k=len(sq_res)))
        if sub_lists:
            used_multi_part = True
            multi_merged = _fuse_multi_part_results(sub_lists, cand_cnt)
            candidates = _fuse_multi_part_results([multi_merged, candidates], max(cand_cnt, 16)) if candidates else multi_merged

    candidates = _fuse_secondary_query(
        candidates,
        collection,
        original_query,
        query,
        where,
        role,
        mode,
        table_max_rows,
        is_hyb,
        cand_cnt,
        cand_lim,
        thresh,
        client_id=client_id,
        company_id=company_id,
    )
    if not candidates and score_threshold is None:
        from app.rag.prompt import detect_language  # noqa: PLC0415

        if detect_language(query) in ("hinglish", "hindi"):
            candidates = _run_deep_check(
                collection,
                query,
                where,
                role,
                mode,
                table_max_rows,
                is_hyb,
                cand_cnt,
                cand_lim,
                thresh,
                client_id=client_id,
                company_id=company_id,
            )
    if not candidates:
        return _maybe_augment_with_dynamic_agent(
            eff_q, role, hybrid_supplement_from,
            history=history, client_id=client_id, company_id=company_id, plan_intent=plan.intent,
        )
    rank_query = " ".join(uncovered_companion_terms) if len(uncovered_companion_terms) >= 2 else query
    if is_rr:
        final_rag = _apply_rerank_and_grade(candidates, rank_query, reranker_model, is_gr, rerank_min_score, thresh, req_k)
    else:
        final_rag = _dedup_and_diversify_chunks(rank_query, candidates, limit=req_k, apply_rerank=(is_hyb and not used_multi_part))
    if not hybrid_supplement_from:
        # Rescue genuine uncovered ERP domain terms in mixed queries (e.g. "starter ₹0" inside math+python queries)
        if final_rag and is_hyb:
            from app.rag.bm25 import get_bm25_index  # noqa: PLC0415
            from app.rag.reranker import lightweight_rerank_chunks  # noqa: PLC0415

            cov_rag = assess_evidence_coverage(eff_q, final_rag)
            uncov = [str(t).lower() for t in cov_rag.get("uncovered_terms", []) if str(t).strip()]
            if uncov:
                bm_idx = get_bm25_index(get_collection_name(mode, table_max_rows=table_max_rows), role, client_id=client_id, company_id=company_id)
                vocab_terms = [t for t in uncov if t in bm_idx.doc_freqs][:4]
                if vocab_terms:
                    vocab_q = " ".join(vocab_terms)
                    extra_cands = _fetch_candidate_pool(
                        collection, vocab_q, where, role, mode, table_max_rows,
                        is_hyb, max(6, cand_cnt // 2), cand_lim, thresh,
                        client_id=client_id, company_id=company_id, is_reranker=is_rr,
                    )
                    if extra_cands:
                        extra_top = lightweight_rerank_chunks(vocab_q, extra_cands, top_k=2)
                        seen_fin = {chunk_identity_key(c) for c in final_rag}
                        for ch in extra_top:
                            ck = chunk_identity_key(ch)
                            if ck not in seen_fin:
                                seen_fin.add(ck)
                                final_rag = list(final_rag) + [ch]
        # Ensure sibling SLA section chunk is included alongside Workflow Defaults when SLA/settings retrieved
        if any(c.source == "mongo:settings" for c in final_rag) and re.search(r"\bslas?\b|service\s+level", eff_q, re.IGNORECASE):
            if not any("Service Level Agreements (SLAs)" in c.text for c in final_rag):
                sla_extra = _fetch_candidate_pool(
                    collection, "Service Level Agreements Emergency Incident Response Time Standard Task",
                    where, role, mode, table_max_rows, is_hyb, 4, cand_lim, thresh,
                    client_id=client_id, company_id=company_id, is_reranker=is_rr,
                )
                seen_fin = {chunk_identity_key(c) for c in final_rag}
                for ch in sla_extra:
                    if ch.source == "mongo:settings" and "Service Level Agreements" in ch.text:
                        ck = chunk_identity_key(ch)
                        if ck not in seen_fin:
                            final_rag = [ch] + list(final_rag)
                            break
        return _maybe_augment_with_dynamic_agent(
            eff_q, role, final_rag,
            history=history, client_id=client_id, company_id=company_id, plan_intent=plan.intent,
        )
    merged = list(hybrid_supplement_from)
    has_live_team_profiles = any(
        c.source == "mongo:teams" and "# Complete Team Profile:" in c.text
        for c in merged
    )
    has_live_entity_kpi = any(
        c.source in ("mongo:kpiperformancerecords", "mongo:scoresnapshots")
        and (
            "### Individual KPI Performance Records" in c.text
            or "### Team KPI Performance Records" in c.text
            or "### KPI Performance & Score Snapshots" in c.text
            or "### Team KPI Score Snapshots" in c.text
        )
        for c in merged
    )
    live_inspected_catalog_sources = {
        c.source for c in merged
        if c.text.startswith("# Live MongoDB Collection Inspection:")
        and (
            "- **Total Stored Documents**: 0" in c.text
            or c.source.removeprefix("mongo:") not in {
                "users", "leads", "tasks", "clientaccounts", "invoices",
                "notes", "approvalrequests", "scoresnapshots", "kpiperformancerecords",
            }
        )
    }
    seen_sup = {chunk_identity_key(c) for c in merged}
    if gap_cands and len(uncovered_companion_terms) >= 2:
        from app.rag.reranker import lightweight_rerank_chunks  # noqa: PLC0415

        gap_top = lightweight_rerank_chunks(" ".join(uncovered_companion_terms), gap_cands, top_k=6)
        for ch in gap_top:
            if has_live_team_profiles and ch.source in ("mongo:team_leadership", "mongo:teams"):
                continue
            if has_live_entity_kpi and ch.source in ("mongo:kpiperformancerecords", "mongo:scoresnapshots", "mongo:leads", "mongo:users", "mongo:reportingrelations"):
                continue
            if ch.source in live_inspected_catalog_sources:
                continue
            ck = chunk_identity_key(ch)
            if ck not in seen_sup:
                seen_sup.add(ck)
                merged.append(ch)
    for ch in final_rag:
        if has_live_team_profiles and ch.source in ("mongo:team_leadership", "mongo:teams"):
            continue
        if has_live_entity_kpi and ch.source in ("mongo:kpiperformancerecords", "mongo:scoresnapshots", "mongo:leads", "mongo:users", "mongo:reportingrelations"):
            continue
        if ch.source in live_inspected_catalog_sources:
            continue
        ck = chunk_identity_key(ch)
        if ck not in seen_sup:
            seen_sup.add(ck)
            merged.append(ch)
            if len(merged) >= max(req_k, len(hybrid_supplement_from) + 10):
                break
    return _maybe_augment_with_dynamic_agent(
        eff_q, role, merged,
        history=history, client_id=client_id, company_id=company_id, plan_intent=plan.intent,
    )


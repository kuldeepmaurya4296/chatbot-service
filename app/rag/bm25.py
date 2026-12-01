"""
Pure-Python Okapi BM25 implementation with role-based security isolation.

Role filtering happens BEFORE indexing and scoring: unauthorized chunks
never enter the BM25 index, candidate list, or score calculations.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from typing import Any

from app.rag.retriever import ROLE_ACCESS, RetrievedChunk, _build_where_clause, chunk_identity_key, damerau_levenshtein

TOKEN_PATTERN = re.compile(
    r"\d+(?:\.\d+)+|[\u0900-\u0963\u0970-\u097F\w]+", re.UNICODE
)


def tokenize_bm25(text: str) -> list[str]:
    """Tokenizes text preserving dot-separated numbers, acronyms, and Hindi characters."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """In-memory Okapi BM25 index over a fixed set of pre-filtered chunks."""

    def __init__(
        self,
        corpus: list[RetrievedChunk],
        embeddings: dict[tuple[str, int], list[float]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Initializes BM25 index with precomputed document frequencies and length statistics."""
        self.corpus = corpus
        self.embeddings: dict[tuple[str, int], list[float]] = embeddings or {}
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(tokenize_bm25(c.text)) for c in corpus]
        self.avgdl = (
            sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        )
        self.n_docs = len(corpus)

        self.term_freqs: list[Counter[str]] = [
            Counter(tokenize_bm25(c.text)) for c in corpus
        ]
        self.doc_freqs: Counter[str] = Counter()
        for tf in self.term_freqs:
            for term in tf:
                self.doc_freqs[term] += 1

        self.idf: dict[str, float] = {
            t: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for t, df in self.doc_freqs.items()
        }
        self._terms_by_len: dict[int, tuple[str, ...]] = {}
        buckets: dict[int, list[str]] = {}
        for t, df in self.doc_freqs.items():
            if df >= 2 and len(t) >= 5 and t.isalpha():
                buckets.setdefault(len(t), []).append(t)
        self._terms_by_len = {k: tuple(v) for k, v in buckets.items()}

    def _expand_token_group(self, token: str) -> tuple[str, ...]:
        """Returns matching morphological singular/plural or single-edit fuzzy variants for one query token."""
        if token in self.doc_freqs:
            variants = [token]
            if len(token) >= 3 and not token.endswith("s") and f"{token}s" in self.doc_freqs:
                variants.append(f"{token}s")
            elif len(token) >= 4 and token.endswith("s") and token[:-1] in self.doc_freqs:
                variants.append(token[:-1])
            return tuple(dict.fromkeys(variants))

        # Singular/plural morphology check even when exact form isn't in doc_freqs (e.g. 'sla' -> 'slas')
        if len(token) >= 3 and f"{token}s" in self.doc_freqs:
            return (f"{token}s",)
        if len(token) >= 4 and f"{token}es" in self.doc_freqs:
            return (f"{token}es",)
        if len(token) >= 5 and token.endswith("s") and token[:-1] in self.doc_freqs:
            return (token[:-1],)
        if len(token) >= 6 and token.endswith("ies") and f"{token[:-3]}y" in self.doc_freqs:
            return (f"{token[:-3]}y",)
        if len(token) >= 5 and token.endswith("y") and f"{token[:-1]}ies" in self.doc_freqs:
            return (f"{token[:-1]}ies",)

        if len(token) < 5 or not token.isalpha():
            return (token,)
        for cand_len in (len(token) - 1, len(token), len(token) + 1):
            for term in self._terms_by_len.get(cand_len, ()):
                if term[0] == token[0] and damerau_levenshtein(token, term) == 1:
                    return (term,)
        return (token,)

    def _expand_fuzzy_tokens(self, tokens: list[str]) -> list[str]:
        """Resolves morphological singular/plural forms and minor human typos against corpus terms."""
        out: list[str] = []
        for t in tokens:
            for v in self._expand_token_group(t):
                if v not in out:
                    out.append(v)
        return out

    def search_scored(
        self, query: str, top_n: int = 8
    ) -> list[tuple[RetrievedChunk, float, int, int]]:
        """Scores corpus documents using Okapi BM25 + term coordination, returning (chunk, score, matched, total)."""
        raw_tokens = list(dict.fromkeys(tokenize_bm25(query)))
        if not raw_tokens or self.n_docs == 0:
            return []

        token_groups: list[tuple[str, ...]] = [self._expand_token_group(t) for t in raw_tokens]
        total_groups = len(token_groups)
        avgdl = self.avgdl if self.avgdl > 0.0 else 1.0

        scored: list[tuple[int, float, int]] = []
        for idx, (tf, dl) in enumerate(zip(self.term_freqs, self.doc_lens)):
            score = 0.0
            matched_groups = 0
            norm = 1.0 - self.b + self.b * (dl / avgdl)
            for group in token_groups:
                best_t_score = 0.0
                hit = False
                for t in group:
                    freq = tf.get(t, 0)
                    if freq > 0:
                        hit = True
                        numerator = freq * (self.k1 + 1.0)
                        denominator = freq + self.k1 * norm
                        cand_sc = self.idf.get(t, 0.0) * (numerator / denominator)
                        if cand_sc > best_t_score:
                            best_t_score = cand_sc
                if hit:
                    matched_groups += 1
                    score += best_t_score
            if score > 0.0:
                if total_groups >= 2:
                    coord = 0.65 + 0.35 * (matched_groups / total_groups)
                    score *= coord
                scored.append((idx, score, matched_groups))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            (self.corpus[idx], round(sc, 4), matched, total_groups)
            for idx, sc, matched in scored[:top_n]
        ]

    def search(self, query: str, top_n: int = 8) -> list[RetrievedChunk]:
        """Scores corpus documents using BM25 and returns the top-n matching chunks."""
        return [chunk for chunk, _, _, _ in self.search_scored(query, top_n=top_n)]


_BM25_CACHE: dict[tuple[str, str, str, str], BM25Index] = {}


def _fetch_role_chunks(
    collection_name: str,
    role: str,
    client_id: str | None = None,
    company_id: str | None = None,
) -> tuple[list[RetrievedChunk], dict[tuple[str, int], list[float]]]:
    """Queries ChromaDB with role, client, and company filters before indexing BM25."""
    import chromadb  # noqa: PLC0415
    from app.config import settings  # noqa: PLC0415

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = client.get_collection(name=collection_name)
    where = _build_where_clause(role, client_id=client_id, company_id=company_id)
    data = collection.get(
        where=where, include=["documents", "metadatas", "embeddings"]
    )

    chunks: list[RetrievedChunk] = []
    embeddings: dict[Any, list[float]] = {}
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    raw_embs = data.get("embeddings")
    embs_list = [] if raw_embs is None else raw_embs

    for doc, meta, emb in zip(documents, metadatas, embs_list):
        source = str(meta.get("source", "unknown"))
        idx = int(meta.get("chunk_index", 0))  # type: ignore[arg-type]
        chunk = RetrievedChunk(
            text=doc,
            source=source,
            department=str(meta.get("department", "")),
            access_level=str(meta.get("access_level", "")),
            score=None,
            chunk_index=idx,
        )
        chunks.append(chunk)
        if emb is not None:
            embeddings[chunk_identity_key(chunk)] = list(emb)
    return chunks, embeddings


def get_bm25_index(
    collection_name: str,
    role: str,
    client_id: str | None = None,
    company_id: str | None = None,
) -> BM25Index:
    """Retrieves or constructs the role- and tenant-isolated BM25 index from ChromaDB."""
    if role not in ROLE_ACCESS:
        raise PermissionError(f"Access denied: role {role!r} is not recognized")

    key = (collection_name, role, client_id or "", company_id or "")
    if key in _BM25_CACHE:
        return _BM25_CACHE[key]

    chunks, embeddings = _fetch_role_chunks(
        collection_name, role, client_id=client_id, company_id=company_id
    )
    index = BM25Index(corpus=chunks, embeddings=embeddings)
    _BM25_CACHE[key] = index
    return index


def invalidate_bm25_cache() -> None:
    """Clears all in-memory BM25 index instances across collections and roles."""
    _BM25_CACHE.clear()

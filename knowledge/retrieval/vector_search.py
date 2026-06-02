"""
MEYNIMF Vector RAG & Hybrid Search Engine.
Implements pgvector semantic search + BM25 keyword search for high-precision retrieval.
"""

import math
import re
from collections import Counter

from pydantic import BaseModel


class SearchResult(BaseModel):
    """A single search result with relevance scoring."""
    document_id: str
    title: str
    content: str
    source: str
    semantic_score: float
    keyword_score: float
    combined_score: float
    doi: str | None = None
    url: str | None = None


class SearchQuery(BaseModel):
    """A structured search query."""
    query_text: str
    top_k: int = 10
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    filters: dict = {}


def tokenize(text: str) -> list[str]:
    """Tokenizes text into lowercase terms."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


class HybridSearchEngine:
    """
    Combines pgvector semantic search with BM25 keyword matching
    for high-precision retrieval of research context.
    """

    def __init__(self, semantic_weight: float = 0.7, keyword_weight: float = 0.3):
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self._documents: list[dict[str, object]] = []
        self._idf_cache: dict[str, float] = {}
        self._avg_doc_length: float = 0.0

    def index_documents(self, documents: list[dict[str, object]]) -> None:
        """
        Indexes documents for hybrid search.
        Each doc: {"id": str, "title": str, "content": str, "source": str,
                   "embedding": list[float], "doi": str|None, "url": str|None}
        """
        self._documents.extend(documents)
        self._compute_idf()

    def _compute_idf(self) -> None:
        """Precomputes IDF values for BM25 scoring."""
        n = len(self._documents)
        if n == 0:
            return

        df: Counter[str] = Counter()
        total_length = 0

        for doc in self._documents:
            tokens = tokenize(doc.get("content", "") + " " + doc.get("title", ""))
            total_length += len(tokens)
            for token in set(tokens):
                df[token] += 1

        self._avg_doc_length = total_length / n if n > 0 else 1.0

        for term, freq in df.items():
            self._idf_cache[term] = math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)

    def bm25_score(self, query_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        """Computes BM25 score for a document against query tokens."""
        doc = self._documents[doc_idx]
        doc_tokens = tokenize(doc.get("content", "") + " " + doc.get("title", ""))
        doc_len = len(doc_tokens)
        tf_counter = Counter(doc_tokens)

        score = 0.0
        for token in query_tokens:
            if token not in self._idf_cache:
                continue
            tf = tf_counter.get(token, 0)
            idf = self._idf_cache[token]
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / self._avg_doc_length)
            score += idf * (numerator / denominator)
        return score

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Computes cosine similarity between two embedding vectors."""
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: SearchQuery, query_embedding: list[float] | None = None) -> list[SearchResult]:
        """Performs hybrid search combining semantic and keyword matching."""
        if not self._documents:
            return []

        query_tokens = tokenize(query.query_text)

        # Compute raw BM25 scores
        raw_bm25 = [self.bm25_score(query_tokens, i) for i in range(len(self._documents))]
        max_bm25 = max(raw_bm25) if raw_bm25 and max(raw_bm25) > 0 else 1.0

        # Compute raw semantic scores
        raw_semantic = []
        for i in range(len(self._documents)):
            if query_embedding and self._documents[i].get("embedding"):
                raw_semantic.append(self.cosine_similarity(query_embedding, self._documents[i]["embedding"]))
            else:
                raw_semantic.append(0.0)
        max_semantic = max(raw_semantic) if raw_semantic and max(raw_semantic) > 0 else 1.0

        results: list[SearchResult] = []
        for i, doc in enumerate(self._documents):
            keyword_norm = raw_bm25[i] / max_bm25
            semantic_norm = raw_semantic[i] / max_semantic

            combined = (
                query.semantic_weight * semantic_norm
                + query.keyword_weight * keyword_norm
            )

            results.append(SearchResult(
                document_id=doc.get("id", ""),
                title=doc.get("title", ""),
                content=doc.get("content", "")[:500],
                source=doc.get("source", ""),
                semantic_score=round(semantic_norm, 4),
                keyword_score=round(keyword_norm, 4),
                combined_score=round(combined, 4),
                doi=doc.get("doi"),
                url=doc.get("url"),
            ))

        results.sort(key=lambda x: x.combined_score, reverse=True)
        return results[:query.top_k]

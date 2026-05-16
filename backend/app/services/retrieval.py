"""
Advanced hybrid retrieval service.

Strategy 1: Hybrid Search
  - Dense search via ChromaDB (semantic)
  - Sparse search via BM25 (keyword)
  - Score fusion using Reciprocal Rank Fusion (RRF)

Strategy 2: Cross-encoder Reranking
  - After initial retrieval, rerank with a cross-encoder for precision

Strategy 3: Query Rewriting
  - Rewrite ambiguous queries before retrieval (handled in Planner node)
"""
from typing import List, Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.logging import get_logger
from app.services.vector_store import get_vector_store

logger = get_logger(__name__)

# BM25 in-memory index (rebuilt per query — can be cached for large corpora)
_bm25_corpus: List[str] = []
_bm25_docs: List[Document] = []
_bm25_index: Optional[BM25Okapi] = None


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def _reciprocal_rank_fusion(
    dense_results: List[Document],
    sparse_results: List[Document],
    k: int = 60,
) -> List[Document]:
    """
    Combine dense and sparse results using Reciprocal Rank Fusion.
    Score = sum(1 / (k + rank)) for each list.
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    def get_doc_id(doc: Document) -> str:
        return str(doc.metadata.get("chunk_index", "")) + doc.page_content[:50]

    for rank, doc in enumerate(dense_results):
        doc_id = get_doc_id(doc)
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        doc_map[doc_id] = doc

    for rank, doc in enumerate(sparse_results):
        doc_id = get_doc_id(doc)
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        doc_map[doc_id] = doc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [doc_map[did] for did in sorted_ids]


async def hybrid_search(
    query: str,
    top_k: int = None,
    filter_doc_ids: Optional[List[str]] = None,
) -> List[Document]:
    """
    Perform hybrid search combining dense vector search with BM25 keyword search.
    Results are fused via Reciprocal Rank Fusion.
    """
    top_k = top_k or settings.TOP_K_RESULTS
    vs = await get_vector_store()

    # Build metadata filter if doc_ids are specified
    where_filter = None
    if filter_doc_ids:
        where_filter = {"doc_id": {"$in": filter_doc_ids}}

    # ── Dense Search ──────────────────────────────────────────────────────────
    try:
        dense_docs = vs.similarity_search(
            query,
            k=top_k * 2,
            filter=where_filter,
        )
    except Exception as e:
        logger.warning("dense_search_failed", error=str(e))
        dense_docs = []

    # ── BM25 Sparse Search ────────────────────────────────────────────────────
    try:
        all_docs = vs.similarity_search("", k=1000, filter=where_filter)
        if all_docs:
            corpus = [_tokenize(d.page_content) for d in all_docs]
            bm25 = BM25Okapi(corpus)
            scores = bm25.get_scores(_tokenize(query))
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: top_k * 2]
            sparse_docs = [all_docs[i] for i in top_indices]
        else:
            sparse_docs = []
    except Exception as e:
        logger.warning("sparse_search_failed", error=str(e))
        sparse_docs = []

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────
    fused = _reciprocal_rank_fusion(dense_docs, sparse_docs)
    final = fused[:top_k]

    logger.info(
        "hybrid_search",
        query=query[:80],
        dense_count=len(dense_docs),
        sparse_count=len(sparse_docs),
        fused_count=len(final),
    )
    return final


async def rerank_results(
    query: str,
    docs: List[Document],
) -> List[Document]:
    """
    Cross-encoder reranking using sentence-transformers.
    More expensive but highly precise.
    """
    if not docs:
        return docs
    try:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [[query, doc.page_content] for doc in docs]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        logger.info("reranking_done", input_count=len(docs))
        return [doc for doc, _ in ranked]
    except Exception as e:
        logger.warning("reranking_failed", error=str(e), fallback="original order")
        return docs

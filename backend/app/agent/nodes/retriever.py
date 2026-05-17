"""
RETRIEVER NODE
─────────────────────────────────────────────────────────────────────────────
Responsibilities:
  1. Execute hybrid search (dense + BM25) against ChromaDB for document sub-questions
  2. Execute web search for web-strategy sub-questions
  3. Apply cross-encoder reranking to combined results
  4. Return deduplicated, ranked chunks with metadata
"""
import asyncio
from typing import List

from app.agent.state import AgentState
from app.core.config import settings
from app.core.logging import get_logger
from app.services.retrieval import hybrid_search, rerank_results
from app.services.web_search import web_search
from app.core.cache import cache_get, cache_set
logger = get_logger(__name__)


_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

async def _do_document_search(question: str, document_ids: List[str]) -> List[dict]:
    if not document_ids:
        return []
    try:
        docs = await hybrid_search(
            query=question,
            top_k=settings.TOP_K_RESULTS,
            filter_doc_ids=document_ids,
        )
        # Cross-encoder reranking
        docs = await rerank_results(question, docs)

        chunks = []
        for doc in docs:
            chunks.append({
                "content": doc.page_content,
                "source_type": "document",
                "title": doc.metadata.get("filename", "Document"),
                "filename": doc.metadata.get("filename"),
                "page": doc.metadata.get("page"),
                "url": None,
                "score": 0.9,
                "doc_id": doc.metadata.get("doc_id"),
            })
        return chunks
    except Exception as e:
        logger.warning("document_search_failed", error=str(e))
        return []


async def _do_web_search(question: str) -> List[dict]:
    cache_key = {"q": question}
    cached = cache_get("web_search", cache_key)
    if cached:
        logger.debug("web_search_cache_hit", question=question)
        return cached

    try:
        web_results = await web_search(question, max_results=5)
        chunks = [
            {
                "content": r["snippet"],
                "source_type": "web",
                "title": r["title"],
                "filename": None,
                "page": None,
                "url": r["url"],
                "score": r.get("score", 0.5),
            }
            for r in web_results
        ]
        cache_set("web_search", cache_key, chunks, ttl_seconds=3600)
        return chunks
    except Exception as e:
        logger.warning("web_search_failed", error=str(e))
        return []

async def retriever_node(state: AgentState) -> dict:
    """LangGraph node — retrieves relevant context from documents and web."""
    # If query was refused by planner, skip retrieval
    if state.get("final_answer"):
        return {}

    sub_questions = state.get("sub_questions", [])
    rewritten_query = state.get("rewritten_query") or state["original_query"]
    document_ids = state.get("document_ids", [])
    use_web = state.get("use_web_search", True)

    if not sub_questions:
        sub_questions = [{"question": rewritten_query, "strategy": "both"}]

    logger.info("retriever_start", sub_questions=len(sub_questions))

    tasks = []

    for sq in sub_questions:
        if not isinstance(sq, dict):
            continue
        question = sq.get("question", rewritten_query)
        strategy = sq.get("strategy", "both")

        if strategy in ("document_search", "both") and document_ids:
            tasks.append(_do_document_search(question, document_ids))

        if strategy in ("web_search", "both") and use_web:
            tasks.append(_do_web_search(question))

    all_chunks: List[dict] = []
    if tasks:
        results = await asyncio.gather(*tasks)
        for res in results:
            all_chunks.extend(res)

    # Deduplicate by content snippet
    seen = set()
    deduped = []
    for chunk in all_chunks:
        key = chunk["content"][:100]
        if key not in seen:
            seen.add(key)
            deduped.append(chunk)

    # Sort by score descending
    deduped.sort(key=lambda x: x.get("score", 0), reverse=True)

    logger.info("retriever_done", total_chunks=len(deduped))
    return {"retrieved_chunks": deduped}

"""
Web search service.
Primary:  Tavily (has free tier, designed for LLM agents)
Fallback: DuckDuckGo (completely free, no API key needed)
"""
from typing import List, Dict, Any

from app.core.config import settings
from app.core.cache import cache_get, cache_set
from app.core.logging import get_logger

logger = get_logger(__name__)


async def web_search(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search the web and return structured results.
    Each result: { title, url, snippet, score }
    Cached for 1 hour.
    """
    cached = cache_get("web_search", {"query": query, "max": max_results})
    if cached:
        return cached

    results = await _try_tavily(query, max_results) or await _try_duckduckgo(query, max_results)
    cache_set("web_search", {"query": query, "max": max_results}, results, ttl_seconds=3600)
    return results


async def _try_tavily(query: str, max_results: int) -> List[Dict[str, Any]]:
    if not settings.TAVILY_API_KEY:
        return []
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.TAVILY_API_KEY)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_raw_content=False,
        )
        results = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "snippet": r.get("content", "")[:500],
                "score": r.get("score", 0.0),
            }
            for r in response.get("results", [])
        ]
        logger.info("web_search_tavily", query=query[:60], count=len(results))
        return results
    except Exception as e:
        logger.warning("tavily_search_failed", error=str(e))
        return []


async def _try_duckduckgo(query: str, max_results: int) -> List[Dict[str, Any]]:
    """DuckDuckGo fallback — no API key needed."""
    try:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", "")[:500],
                    "score": 0.5,
                })
        logger.info("web_search_ddg", query=query[:60], count=len(results))
        return results
    except Exception as e:
        logger.warning("duckduckgo_search_failed", error=str(e))
        return []

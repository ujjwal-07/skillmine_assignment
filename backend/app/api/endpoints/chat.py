"""
Chat / query endpoint.
POST /chat/stream  — SSE streaming response through the LangGraph agent
POST /chat/        — Synchronous response (for testing)
"""
import asyncio
import json
import time
from typing import List, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.core.logging import get_logger
from app.agent.graph import run_agent_stream

logger = get_logger(__name__)
router = APIRouter()


class ChatRequest(BaseModel):
    query: str
    use_web_search: bool = True
    document_ids: Optional[List[str]] = None
    chat_history: Optional[List[dict]] = None
    conversation_id: Optional[str] = None


class SyncChatRequest(BaseModel):
    query: str
    use_web_search: bool = True
    document_ids: Optional[List[str]] = None
    chat_history: Optional[List[dict]] = None


async def _sse_generator(request: ChatRequest):
    """
    Server-Sent Events generator.
    Yields events in the format: data: <json>\n\n
    
    Event types:
      - step_update: { type, node, status, label, detail }
      - token:       { type, content }
      - done:        { type, answer, citations, token_counts, latency_ms }
      - error:       { type, message }
    """
    start_time = time.perf_counter()
    try:
        async for event in run_agent_stream(
            query=request.query,
            use_web_search=request.use_web_search,
            document_ids=request.document_ids or [],
            chat_history=request.chat_history or [],
        ):
            yield f"data: {json.dumps(event)}\n\n"
            await asyncio.sleep(0)  # allow other coroutines to run
            
    except asyncio.CancelledError:
        logger.info("chat_stream_cancelled", query=request.query)
        raise
    except Exception as e:
        logger.error("chat_stream_error", query=request.query, error=str(e))
        error_event = {"type": "error", "message": str(e)}
        yield f"data: {json.dumps(error_event)}\n\n"
    finally:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info("chat_stream_complete", latency_ms=latency_ms)
        yield "data: [DONE]\n\n"


@router.post("/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream the agent's response as Server-Sent Events.
    The client should consume this as an EventSource / fetch with ReadableStream.
    """
    logger.info(
        "chat_request",
        query=request.query[:100],
        doc_count=len(request.document_ids or []),
        web_search=request.use_web_search,
    )
    return StreamingResponse(
        _sse_generator(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/")
async def chat_sync(request: SyncChatRequest):
    """Synchronous chat endpoint — collects full agent output (for testing / eval)."""
    events = []
    async for event_str in _sse_generator(
        ChatRequest(
            query=request.query,
            use_web_search=request.use_web_search,
            document_ids=request.document_ids,
            chat_history=request.chat_history,
        )
    ):
        if event_str.startswith("data: ") and event_str.strip() != "data: [DONE]":
            try:
                event = json.loads(event_str[6:])
                events.append(event)
            except json.JSONDecodeError:
                pass

    done_event = next((e for e in events if e.get("type") == "done"), {})
    return {
        "answer": done_event.get("answer", ""),
        "citations": done_event.get("citations", []),
        "agent_steps": [e for e in events if e.get("type") == "step_update"],
        "token_counts": done_event.get("token_counts", {}),
        "latency_ms": done_event.get("latency_ms"),
    }

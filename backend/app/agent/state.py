"""
LangGraph Agent State — the shared state object passed between nodes.
"""
from typing import List, Optional, Annotated
from typing_extensions import TypedDict
import operator


class AgentState(TypedDict):
    # ── Input ────────────────────────────────────────────────────────────────
    original_query: str
    document_ids: List[str]
    use_web_search: bool
    chat_history: List[dict]

    # ── Planner output ────────────────────────────────────────────────────────
    sub_questions: List[dict]   # [{ question, strategy }]
    rewritten_query: str

    # ── Retriever output ──────────────────────────────────────────────────────
    retrieved_chunks: List[dict]   # [{ content, source_type, title, filename, page, url, score }]

    # ── Synthesizer output ────────────────────────────────────────────────────
    draft_answer: str
    citations: List[dict]

    # ── Critic output ─────────────────────────────────────────────────────────
    critique: str
    is_grounded: bool
    critic_iteration: int

    # ── Final output ──────────────────────────────────────────────────────────
    final_answer: str

    # ── Telemetry ─────────────────────────────────────────────────────────────
    token_counts: dict
    errors: Annotated[List[str], operator.add]  # accumulate errors across nodes

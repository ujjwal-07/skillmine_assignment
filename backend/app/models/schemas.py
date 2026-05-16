"""Pydantic schemas for request/response validation."""
from typing import List, Optional
from pydantic import BaseModel


# ─── Documents ────────────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    id: str
    filename: Optional[str] = None
    file_type: Optional[str] = None
    size_bytes: int = 0
    status: str = "processing"   # processing | ready | error
    chunk_count: int = 0
    uploaded_at: float = 0.0
    error: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentResponse]
    total: int


# ─── Citations ────────────────────────────────────────────────────────────────

class Citation(BaseModel):
    id: int
    source_type: str           # "document" | "web"
    title: str
    snippet: str
    filename: Optional[str] = None
    page: Optional[int] = None
    url: Optional[str] = None


# ─── Agent Steps ─────────────────────────────────────────────────────────────

class AgentStep(BaseModel):
    node: str                  # planner | retriever | synthesizer | critic
    status: str                # active | done | error
    label: str
    detail: Optional[str] = None


# ─── Chat ─────────────────────────────────────────────────────────────────────

class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation] = []
    agent_steps: List[AgentStep] = []
    token_counts: dict = {}
    latency_ms: Optional[float] = None


# ─── Agent State (internal) ───────────────────────────────────────────────────

class SubQuestion(BaseModel):
    question: str
    strategy: str              # "document_search" | "web_search" | "both"


class RetrievedChunk(BaseModel):
    content: str
    source_type: str
    title: str
    filename: Optional[str] = None
    page: Optional[int] = None
    url: Optional[str] = None
    score: float = 0.0

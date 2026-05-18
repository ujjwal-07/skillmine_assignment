"""
SYNTHESIZER NODE
─────────────────────────────────────────────────────────────────────────────
Responsibilities:
  1. Build a context window from retrieved chunks
  2. Generate a comprehensive answer with inline citations [1], [2], etc.
  3. Every factual claim must reference a citation
  4. Uses the stronger SYNTHESIS_MODEL for highest quality output
  5. Validates output against Pydantic schema with retries
"""
import json
import re
import asyncio
from typing import Optional
from pydantic import BaseModel, Field, ValidationError, field_validator

from app.agent.state import AgentState
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class CitationSchema(BaseModel):
    id: int = Field(..., ge=1, description="Citation index, must be >= 1")
    source_type: str = Field(..., description="document or web")
    title: str = Field(..., min_length=1)
    snippet: str = Field(..., min_length=1)
    filename: Optional[str] = None
    page: Optional[int] = None
    url: Optional[str] = None

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, v: str) -> str:
        if v not in ("document", "web"):
            raise ValueError(f"source_type must be 'document' or 'web', got '{v}'")
        return v


class SynthesisOutputSchema(BaseModel):
    answer: str = Field(..., min_length=10, description="Answer with inline citations")
    citations: list[CitationSchema] = Field(..., min_length=0)

    @field_validator("answer")
    @classmethod
    def answer_must_have_citation(cls, v: str) -> str:
        if not re.findall(r"\[\d+\]", v):
            logger.warning("synthesizer_no_citations_in_answer")
        return v


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert research synthesizer. Your job is to write a
comprehensive, well-structured answer to a research question using only the provided
source chunks. You also have access to the chat history for context.

CRITICAL RULES:
1. Every factual claim MUST end with an inline citation like [1], [2], etc.
   Example: "The sky is blue [1] and water is wet [2]."
   NEVER write a sentence without a citation number at the end.
2. Only use information from the provided sources — no hallucinations.
3. If sources are insufficient, clearly say what could not be answered.
4. Cover ALL information from the sources — do not summarize or omit details.
5. Return a JSON object with:
   {
     "answer": "Your answer text with inline citations like [1], [2]...",
     "citations": [
       {
         "id": 1,
         "source_type": "document" or "web",
         "title": "Source title",
         "snippet": "The exact text snippet supporting the claim",
         "filename": "file.pdf or null",
         "page": 3 or null,
         "url": "https://... or null"
       }
     ]
   }

IMPORTANT: The "answer" field MUST contain [1], [2] etc. inline.
Only output valid JSON. No markdown code blocks. No preamble. Start directly with {."""

USER_TEMPLATE = """Chat History:
{history}

Research question: {query}

Source chunks (use ONLY these):
{context}

Write a comprehensive, cited answer:"""

RETRY_SYSTEM_PROMPT = """You are an expert research synthesizer. Your previous response
had schema validation errors. Please fix them and return valid JSON.

SCHEMA REQUIREMENTS:
- "answer": string with at least 10 characters, must contain [N] citations
- "citations": array of objects, each with:
    - "id": integer >= 1
    - "source_type": exactly "document" or "web" (no other values)
    - "title": non-empty string
    - "snippet": non-empty string
    - "filename": string or null
    - "page": integer or null
    - "url": string or null

Only output valid JSON. Start directly with {."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_history(history: list) -> str:
    if not history:
        return "None"
    formatted = []
    for msg in history[-5:]:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        formatted.append(f"{role.capitalize()}: {content}")
    return "\n".join(formatted)


def _build_context(chunks: list) -> tuple[str, list]:
    context_parts = []
    citations = []
    for i, chunk in enumerate(chunks[:10], 1):  # ← reduce from 15 to 10 chunks
        context_parts.append(
            f"[{i}] ({chunk['source_type'].upper()}) {chunk['title']}\n"
            f"{'URL: ' + chunk['url'] if chunk.get('url') else 'File: ' + (chunk.get('filename') or 'Unknown')}\n"
            f"{chunk['content'][:400]}\n"  # ← reduce from 600 to 400 chars per chunk
        )
        citations.append({
            "id": i,
            "source_type": chunk["source_type"],
            "title": chunk["title"],
            "snippet": chunk["content"][:200],  # ← reduce from 300 to 200
            "filename": chunk.get("filename"),
            "page": chunk.get("page"),
            "url": chunk.get("url"),
        })
    return "\n---\n".join(context_parts), citations

def _parse_json_response(content: str) -> dict:
    """
    Robust JSON extraction from LLM output.
    Handles: pure JSON, ```json fenced blocks, JSON embedded in prose.
    """
    if not content or not content.strip():
        raise ValueError("Empty response from LLM")

    text = content.strip()

    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Find first JSON object if prose is present
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
        else:
            raise ValueError(f"No JSON object found in response: {content[:200]}")

    return json.loads(text)


def _validate_schema(raw: dict) -> SynthesisOutputSchema:
    """Validate raw dict against Pydantic schema."""
    return SynthesisOutputSchema(**raw)


def _get_llm():
    """Build the synthesis LLM — handles Gemini, Groq, and OpenAI."""
    model = settings.SYNTHESIS_MODEL

    # if model.startswith("gemini/"):
    #     from langchain_google_genai import ChatGoogleGenerativeAI
    #     return ChatGoogleGenerativeAI(
    #         model=model.replace("gemini/", ""),
    #         google_api_key=settings.GOOGLE_API_KEY,  # ← correct key
    #         temperature=0.2,
    #         max_output_tokens=8192,                   # ← Gemini uses this, not max_tokens
    #         # NOTE: no model_kwargs/response_format — Gemini doesn't support it
    #         # JSON output is enforced via the system prompt instead
    #     )

    if model.startswith("groq/"):
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model.replace("groq/", ""),
            api_key=settings.GROQ_API_KEY,
            temperature=0.2,
            max_tokens=2048,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.2,
            max_tokens=2048,
            model_kwargs={"response_format": {"type": "json_object"}},
        )


# ── Main Node ─────────────────────────────────────────────────────────────────

MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds between retries


def _check_api_keys() -> bool:
    """Check if any LLM API key is configured."""
    model = settings.SYNTHESIS_MODEL
    if model.startswith("gemini/") and settings.GOOGLE_API_KEY:
        return True
    if model.startswith("groq/") and settings.GROQ_API_KEY:
        return True
    if settings.OPENAI_API_KEY:
        return True
    return False


async def synthesizer_node(state: AgentState) -> dict:
    """LangGraph node — generates a cited answer from retrieved chunks."""
    if state.get("final_answer"):
        return {}

    query = state.get("rewritten_query") or state["original_query"]
    chunks = state.get("retrieved_chunks", [])
    chat_history = state.get("chat_history", [])

    if not chunks:
        sqs = state.get("sub_questions", [{}])
        first_sq = sqs[0] if sqs else {}
        if isinstance(first_sq, dict) and first_sq.get("strategy") == "none":
            pass
        else:
            return {
                "draft_answer": "I could not find relevant information to answer this question.",
                "citations": [],
            }

    context, fallback_citations = _build_context(chunks)
    logger.info("synthesizer_start", query=query[:80], source_count=len(fallback_citations))

    # No API key configured — simple fallback
    if not _check_api_keys():
        return {
            "draft_answer": "Based on the retrieved sources:\n\n" +
                            "\n\n".join(f"[{i+1}] {c['snippet']}" for i, c in enumerate(fallback_citations[:3])),
            "citations": fallback_citations,
        }

    from langchain_core.messages import SystemMessage, HumanMessage

    llm = _get_llm()
    last_error = None
    last_raw = ""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if attempt == 1:
                messages = [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=USER_TEMPLATE.format(
                        history=_format_history(chat_history),
                        query=query,
                        context=context,
                    )),
                ]
            else:
                # Pass previous bad response + exact error for self-correction
                messages = [
                    SystemMessage(content=RETRY_SYSTEM_PROMPT),
                    HumanMessage(content=(
                        f"Previous invalid response:\n{last_raw}\n\n"
                        f"Validation error:\n{last_error}\n\n"
                        f"Research question: {query}\n\n"
                        f"Source chunks:\n{context}\n\n"
                        f"Fix the JSON and return a valid response:"
                    )),
                ]

            response = await llm.ainvoke(messages)
            raw_content = response.content if isinstance(response.content, str) else str(response.content)
            last_raw = raw_content

            logger.debug("synthesizer_raw_response", attempt=attempt, preview=raw_content[:200])

            # Step 1 — parse JSON
            raw_dict = _parse_json_response(raw_content)

            # Step 2 — validate schema
            validated = _validate_schema(raw_dict)

            logger.info("synthesizer_done", attempt=attempt, citation_count=len(validated.citations))

            return {
                "draft_answer": validated.answer,
                "citations": [c.model_dump() for c in validated.citations],
            }

        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_error = str(e)
            logger.warning("synthesizer_validation_failed", attempt=attempt, error=last_error)
            if attempt < MAX_RETRIES:
                await asyncio.sleep(RETRY_DELAY)
            continue

        except Exception as e:
            error_str = str(e).lower()

            # Rate limit — back off and retry
            if "rate_limit" in error_str or "429" in error_str:
                if attempt < MAX_RETRIES:
                    wait = 60 * attempt  # 60s, 120s, 180s
                    logger.warning("synthesizer_rate_limit", attempt=attempt, wait=wait)
                    await asyncio.sleep(wait)
                    continue

            # Gemini specific errors
            if "google" in error_str or "generativeai" in error_str:
                logger.error("synthesizer_gemini_error", error=str(e))

            logger.error("synthesizer_error", error=str(e))
            return {
                "draft_answer": f"Synthesis error: {str(e)}",
                "citations": fallback_citations,
                "errors": [f"Synthesizer error: {str(e)}"],
            }

    # All retries exhausted
    logger.error("synthesizer_all_retries_failed", attempts=MAX_RETRIES, last_error=last_error)
    return {
        "draft_answer": last_raw.strip() or "Failed to generate a valid answer after retries.",
        "citations": fallback_citations,
        "errors": [f"Schema validation failed after {MAX_RETRIES} attempts: {last_error}"],
    }
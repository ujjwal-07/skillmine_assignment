"""
SYNTHESIZER NODE
─────────────────────────────────────────────────────────────────────────────
Responsibilities:
  1. Build a context window from retrieved chunks
  2. Generate a comprehensive answer with inline citations [1], [2], etc.
  3. Every factual claim must reference a citation
  4. Uses the stronger SYNTHESIS_MODEL for highest quality output
"""
import json
import re
from app.agent.state import AgentState
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an expert research synthesizer. Your job is to write a
comprehensive, well-structured answer to a research question using only the provided
source chunks. You also have access to the chat history for context.

CRITICAL RULES:
1. Every factual claim MUST end with an inline citation like [1], [2], etc.
2. Only use information from the provided sources — no hallucinations.
3. If sources are insufficient, clearly say what could not be answered.
4. Structure your answer clearly with paragraphs.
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

Only output valid JSON. No markdown code blocks. No preamble. Start directly with {."""

USER_TEMPLATE = """Chat History:
{history}

Research question: {query}

Source chunks (use ONLY these):
{context}

Write a comprehensive, cited answer:"""


def _format_history(history: list) -> str:
    if not history:
        return "None"
    
    formatted = []
    # Take last 5 messages to avoid blowing up context
    for msg in history[-5:]:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        formatted.append(f"{role.capitalize()}: {content}")
    return "\n".join(formatted)


def _build_context(chunks: list) -> tuple[str, list]:
    """Format chunks into a numbered context string and return citation map."""
    context_parts = []
    citations = []
    for i, chunk in enumerate(chunks[:15], 1):  # Limit context window
        context_parts.append(
            f"[{i}] ({chunk['source_type'].upper()}) {chunk['title']}\n"
            f"{'URL: ' + chunk['url'] if chunk.get('url') else 'File: ' + (chunk.get('filename') or 'Unknown')}\n"
            f"{chunk['content'][:600]}\n"
        )
        citations.append({
            "id": i,
            "source_type": chunk["source_type"],
            "title": chunk["title"],
            "snippet": chunk["content"][:300],
            "filename": chunk.get("filename"),
            "page": chunk.get("page"),
            "url": chunk.get("url"),
        })
    return "\n---\n".join(context_parts), citations


def _parse_json_response(content: str) -> dict:
    """
    Robust JSON extraction from LLM output.
    Handles: pure JSON, ```json fenced blocks, ``` fenced blocks,
             and JSON embedded in stray prose.
    """
    if not content or not content.strip():
        raise ValueError("Empty response from LLM")

    text = content.strip()

    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # If response still starts with prose, find the first JSON object
    if not text.startswith("{"):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
        else:
            raise ValueError(f"No JSON object found in response: {content[:200]}")

    return json.loads(text)


def _get_llm():
    """Build the synthesis LLM with JSON mode enforced where supported."""
    model = settings.SYNTHESIS_MODEL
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


async def synthesizer_node(state: AgentState) -> dict:
    """LangGraph node — generates a cited answer from retrieved chunks."""
    if state.get("final_answer"):
        return {}

    query = state.get("rewritten_query") or state["original_query"]
    chunks = state.get("retrieved_chunks", [])
    chat_history = state.get("chat_history", [])

    if not chunks:
        # We can still try to answer from history if strategy was none
        sqs = state.get("sub_questions", [{}])
        first_sq = sqs[0] if sqs else {}
        if isinstance(first_sq, dict) and first_sq.get("strategy") == "none":
            pass
        else:
            return {
                "draft_answer": "I could not find relevant information to answer this question.",
                "citations": [],
            }

    context, citations = _build_context(chunks)

    logger.info("synthesizer_start", query=query[:80], source_count=len(citations))

    if not settings.GROQ_API_KEY and not settings.OPENAI_API_KEY:
        # Simple fallback without LLM
        return {
            "draft_answer": "Based on the retrieved sources, here is what was found:\n\n" +
                            "\n\n".join(f"[{i+1}] {c['snippet']}" for i, c in enumerate(citations[:3])),
            "citations": citations,
        }

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = _get_llm()
        response = await llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_TEMPLATE.format(
                history=_format_history(chat_history),
                query=query,
                context=context
            )),
        ])

        raw_content = response.content if isinstance(response.content, str) else str(response.content)
        logger.debug("synthesizer_raw_response", preview=raw_content[:200])

        try:
            result = _parse_json_response(raw_content)
        except (json.JSONDecodeError, ValueError) as parse_err:
            # JSON parsing failed — fall back to using the raw text as the answer
            logger.warning(
                "synthesizer_json_parse_failed",
                error=str(parse_err),
                preview=raw_content[:200],
            )
            return {
                "draft_answer": raw_content.strip() or "The model returned an unparseable response.",
                "citations": citations,
                "errors": [f"JSON parse failed: {str(parse_err)}"],
            }

        logger.info("synthesizer_done", citation_count=len(result.get("citations", [])))
        return {
            "draft_answer": result.get("answer", "") if isinstance(result, dict) else "",
            "citations": result.get("citations", citations) if isinstance(result, dict) else citations,
        }

    except Exception as e:
        logger.error("synthesizer_error", error=str(e))
        return {
            "draft_answer": f"Synthesis error: {str(e)}. Raw context: {context[:500]}",
            "citations": citations,
            "errors": [f"Synthesizer error: {str(e)}"],
        }
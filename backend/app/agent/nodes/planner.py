"""
PLANNER NODE
─────────────────────────────────────────────────────────────────────────────
Responsibilities:
  1. Detect if this is an adversarial / off-topic query and refuse it
  2. Decompose the original query into sub-questions
  3. Assign a retrieval strategy to each sub-question
  4. Rewrite the query for better retrieval (HyDE-style or clarification)

Uses the cheaper/faster model (PLANNING_MODEL) to minimize cost.
"""
import json
from app.agent.state import AgentState
from app.core.config import settings
from app.core.logging import get_logger
from app.core.cache import cache_get, cache_set

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a research query planner. Your job is to analyze a user's
research question and break it down into clear sub-questions that can be answered
by searching documents or the web. You also have access to the chat history to understand the context.

RULES:
1. If the query is harmful, offensive, or completely off-topic for research, output {"refuse": true, "reason": "..."}.
2. If the query is just a simple greeting (like "hi", "hello", "hey") or a conversational pleasantry, output {"is_greeting": true, "response": "Hello! How can I help you with your research today?"}.
3. Otherwise, output a JSON object with:
   - "rewritten_query": A clearer version of the original query for retrieval, taking chat history into account.
   - "sub_questions": Array of { "question": str, "strategy": "document_search"|"web_search"|"both"|"none" }

Keep sub-questions focused and specific. Maximum 4 sub-questions. If the user is asking a conversational question that requires no search, use strategy "none".
Only output valid JSON. No markdown, no explanation."""

USER_TEMPLATE = """Chat History:
{history}

Original query: {query}

Available context:
- Documents uploaded: {has_docs}
- Web search enabled: {web_enabled}

Decompose this query:"""


def _get_llm():
    """Get the planning LLM (cheaper model)."""
    model = settings.PLANNING_MODEL
    if model.startswith("groq/"):
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model.replace("groq/", ""),
            api_key=settings.GROQ_API_KEY,
            temperature=0.1,
            max_tokens=1024,
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.1,
            max_tokens=1024,
        )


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


async def planner_node(state: AgentState) -> dict:
    """LangGraph node — decomposes the query into sub-questions."""
    query = state["original_query"]
    has_docs = len(state.get("document_ids", [])) > 0
    web_enabled = state.get("use_web_search", True)
    chat_history = state.get("chat_history", [])

    logger.info("planner_start", query=query[:100])

    # Check cache
    cache_key = {"query": query, "has_docs": has_docs, "web": web_enabled, "history_len": len(chat_history)}
    cached = cache_get("planner", cache_key)
    if cached:
        logger.info("planner_cache_hit")
        return cached

    # Fallback if no LLM keys configured
    if not settings.GROQ_API_KEY and not settings.OPENAI_API_KEY:
        logger.warning("no_llm_key_configured", fallback="trivial_plan")
        return _trivial_plan(query, has_docs, web_enabled)

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = _get_llm()
        response = await llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_TEMPLATE.format(
                history=_format_history(chat_history),
                query=query,
                has_docs=has_docs,
                web_enabled=web_enabled,
            )),
        ])

        try:
            result = json.loads(response.content.strip())
            if result is None or not isinstance(result, dict):
                result = {}
        except json.JSONDecodeError:
            result = {}

        # Handle refusal
        if result.get("refuse"):
            logger.warning("query_refused", reason=result.get("reason"))
            return {
                "sub_questions": [],
                "rewritten_query": "",
                "final_answer": f"⚠️ This query cannot be processed: {result.get('reason', 'off-topic or harmful')}",
                "is_grounded": True,
            }

        # Handle simple greetings
        if result.get("is_greeting"):
            logger.info("query_is_greeting")
            return {
                "sub_questions": [],
                "rewritten_query": "",
                "final_answer": result.get("response", "Hello! How can I help you today?"),
                "is_grounded": True,
            }

        plan = {
            "rewritten_query": result.get("rewritten_query", query),
            "sub_questions": result.get("sub_questions", [{"question": query, "strategy": _get_trivial_strategy(has_docs, web_enabled)}]),
        }
        cache_set("planner", cache_key, plan, ttl_seconds=1800)
        logger.info("planner_done", sub_questions=len(plan["sub_questions"]))
        return plan

    except Exception as e:
        logger.error("planner_error", error=str(e))
        return {
            **_trivial_plan(query, has_docs, web_enabled),
            "errors": [f"Planner error: {str(e)}"],
        }


def _get_trivial_strategy(has_docs: bool, web_enabled: bool) -> str:
    if has_docs and web_enabled:
        return "both"
    elif has_docs:
        return "document_search"
    elif web_enabled:
        return "web_search"
    else:
        return "none"


def _trivial_plan(query: str, has_docs: bool, web_enabled: bool) -> dict:
    """Fallback: treat entire query as one sub-question."""
    return {
        "rewritten_query": query,
        "sub_questions": [{"question": query, "strategy": _get_trivial_strategy(has_docs, web_enabled)}],
    }

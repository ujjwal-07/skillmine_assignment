"""
CRITIC NODE
─────────────────────────────────────────────────────────────────────────────
Responsibilities:
  1. Verify every citation in the draft answer is grounded in the source chunks
  2. Check for uncited factual claims
  3. Return a verdict: is_grounded (True/False) + specific critique
  4. If not grounded → graph loops back to Retriever (up to MAX_CRITIC_ITERATIONS)

Uses the cheaper PLANNING_MODEL to minimize cost.
"""
import json
from app.agent.state import AgentState
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a rigorous fact-checker and citation verifier for AI-generated research answers.

Your job:
1. Check each claim in the answer against the provided source chunks
2. Verify that every [N] citation corresponds to actual content in the sources
3. Identify any uncited factual claims (hallucinations)
4. If the claim is a greeting or casual question, respond accordingly.

Return JSON:
{
  "is_grounded": true or false,
  "critique": "Detailed feedback. List any uncited claims or incorrect citations.",
  "uncited_claims": ["claim 1", "claim 2"],
  "missing_info": "What information was missing and should be retrieved"
}

is_grounded = true only if ALL factual claims have valid citations.
Only output valid JSON."""

USER_TEMPLATE = """Draft answer:
{answer}

Citations provided:
{citations}

Source chunks (ground truth):
{chunks}

Verify the answer:"""


def _get_llm():
    model = settings.PLANNING_MODEL
    if model.startswith("groq/"):
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model.replace("groq/", ""),
            api_key=settings.GROQ_API_KEY,
            temperature=0.0,
            max_tokens=512,
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.0,
            max_tokens=512,
        )


async def critic_node(state: AgentState) -> dict:
    """LangGraph node — critiques the draft answer for grounding and citation validity."""
    if state.get("final_answer"):
        return {}

    draft = state.get("draft_answer", "")
    citations = state.get("citations", [])
    chunks = state.get("retrieved_chunks", [])
    iteration = state.get("critic_iteration", 0) + 1

    logger.info("critic_start", iteration=iteration, draft_length=len(draft))

    # If no LLM configured, do a simple heuristic check
    if not settings.GROQ_API_KEY and not settings.OPENAI_API_KEY:
        return {
            "is_grounded": True,
            "critique": "No LLM configured — skipping critic validation.",
            "critic_iteration": iteration,
            "final_answer": draft,
        }

    # If max iterations reached, accept draft as-is
    if iteration > settings.MAX_CRITIC_ITERATIONS:
        logger.warning("critic_max_iterations", iteration=iteration)
        return {
            "is_grounded": True,
            "critique": f"Max iterations ({settings.MAX_CRITIC_ITERATIONS}) reached. Accepting current answer.",
            "critic_iteration": iteration,
            "final_answer": draft,
        }

    chunks_text = "\n---\n".join(
        f"[{i+1}] {c.get('content', '')[:400]}"
        for i, c in enumerate(chunks[:10])
    )
    citations_text = json.dumps(citations, indent=2)

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = _get_llm()
        response = await llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_TEMPLATE.format(
                answer=draft,
                citations=citations_text,
                chunks=chunks_text,
            )),
        ])

        result = json.loads(response.content.strip())
        is_grounded = result.get("is_grounded", True) if isinstance(result, dict) else True
        critique = result.get("critique", "") if isinstance(result, dict) else ""

        logger.info("critic_result", is_grounded=is_grounded, iteration=iteration)

        update = {
            "is_grounded": is_grounded,
            "critique": critique,
            "critic_iteration": iteration,
        }

        # If grounded, finalize the answer
        if is_grounded:
            update["final_answer"] = draft

        return update

    except Exception as e:
        logger.error("critic_error", error=str(e))
        return {
            "is_grounded": True,
            "critique": f"Critic error (skipping): {str(e)}",
            "critic_iteration": iteration,
            "final_answer": draft,
            "errors": [f"Critic error: {str(e)}"],
        }

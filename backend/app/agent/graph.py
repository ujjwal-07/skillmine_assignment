"""
LangGraph Agent Graph — FIXED streaming implementation.

Graph topology:
              ┌─────────┐
  START ──────► PLANNER ──► RETRIEVER ──► SYNTHESIZER ──► CRITIC ──► END
                                 ▲                             │
                                 └──── (if not grounded) ──────┘
                                           (max 2 retries)
"""
import asyncio
import time
from typing import AsyncGenerator

from langgraph.graph import StateGraph, START, END

from app.agent.state import AgentState
from app.agent.nodes.planner import planner_node
from app.agent.nodes.retriever import retriever_node
from app.agent.nodes.synthesizer import synthesizer_node
from app.agent.nodes.critic import critic_node
from app.core.logging import get_logger

logger = get_logger(__name__)


# ── Conditional routing from Critic ───────────────────────────────────────────

def route_critic(state: AgentState) -> str:
    if state.get("final_answer"):
        return "end"
    if not state.get("is_grounded", True):
        return "retriever"
    return "end"


# ── Build the graph ────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", "critic")

    graph.add_conditional_edges(
        "critic",
        route_critic,
        {
            "retriever": "retriever",
            "end": END,
        },
    )

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


# ── Streaming runner ───────────────────────────────────────────────────────────

NODE_LABELS = {
    "planner":     "Decomposing query into sub-questions...",
    "retriever":   "Searching documents and web...",
    "synthesizer": "Generating grounded answer...",
    "critic":      "Verifying citations and faithfulness...",
}


async def run_agent_stream(
    query: str,
    use_web_search: bool = True,
    document_ids: list = None,
    chat_history: list = None,
) -> AsyncGenerator[dict, None]:
    """
    Run the agent graph and yield SSE events.

    Event types:
      step_update: { type, node, status, label, detail }
      token:       { type, content }        (simulated token streaming)
      done:        { type, answer, citations, token_counts, latency_ms }
      error:       { type, message }
    """
    start_time = time.perf_counter()
    graph = get_graph()

    initial_state: AgentState = {
        "original_query": query,
        "document_ids": document_ids or [],
        "use_web_search": use_web_search,
        "chat_history": chat_history or [],
        "sub_questions": [],
        "rewritten_query": "",
        "retrieved_chunks": [],
        "draft_answer": "",
        "citations": [],
        "critique": "",
        "is_grounded": False,
        "critic_iteration": 0,
        "final_answer": "",
        "token_counts": {},
        "errors": [],
    }

    # Collect final state incrementally from streaming
    final_state = dict(initial_state)
    tokens_streamed = False

    try:
        async for chunk in graph.astream(initial_state, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                if node_name == "__end__":
                    continue

                # Merge node output into final_state
                if isinstance(node_output, dict):
                    for k, v in node_output.items():
                        if k == "errors" and isinstance(v, list):
                            final_state["errors"] = final_state.get("errors", []) + v
                        else:
                            final_state[k] = v

                # Emit step_update: node completed
                yield {
                    "type": "step_update",
                    "node": node_name,
                    "status": "done",
                    "label": f"✓ {NODE_LABELS.get(node_name, node_name)}",
                    "detail": _get_step_detail(node_name, node_output),
                }

                # Stream synthesizer answer token-by-token
                if node_name == "synthesizer" and isinstance(node_output, dict) and node_output.get("draft_answer") and not tokens_streamed:
                    answer = node_output["draft_answer"]
                    words = answer.split(" ")
                    for i in range(0, len(words), 5):
                        word_chunk = " ".join(words[i:i + 5]) + " "
                        yield {"type": "token", "content": word_chunk}
                        await asyncio.sleep(0.02)
                    tokens_streamed = True

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        final_answer = final_state.get("final_answer") or final_state.get("draft_answer", "")
        citations = final_state.get("citations", [])

        yield {
            "type": "done",
            "answer": final_answer,
            "citations": citations,
            "token_counts": final_state.get("token_counts", {}),
            "latency_ms": latency_ms,
        }

    except Exception as e:
        logger.error("graph_execution_error", error=str(e))
        yield {"type": "error", "message": str(e)}


def _get_step_detail(node_name: str, output: dict) -> str:
    """Extract a human-readable detail string from a node's output."""
    if not output:
        return ""
    if node_name == "planner":
        sq = output.get("sub_questions", [])
        return f"Created {len(sq)} sub-question(s)"
    if node_name == "retriever":
        chunks = output.get("retrieved_chunks", [])
        docs = sum(1 for c in chunks if c.get("source_type") == "document")
        web = sum(1 for c in chunks if c.get("source_type") == "web")
        return f"{len(chunks)} chunks ({docs} doc, {web} web)"
    if node_name == "synthesizer":
        cites = output.get("citations", [])
        return f"{len(cites)} citations generated"
    if node_name == "critic":
        grounded = output.get("is_grounded", True)
        iteration = output.get("critic_iteration", 1)
        return f"Iteration {iteration} — {'✓ Grounded' if grounded else '⚠ Needs revision'}"
    return ""

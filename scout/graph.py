"""Wires the nodes into a LangGraph StateGraph."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

from . import nodes, schemas
from .schemas import ScoutState


def _make_checkpointer() -> MemorySaver:
    """MemorySaver that is explicitly allowed to store our Pydantic models (future-proof)."""
    allowed = [(schemas.__name__, name) for name, obj in vars(schemas).items()
               if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", nodes.intake)
    g.add_node("check_clarity", nodes.check_clarity)
    g.add_node("ask_user", nodes.ask_user)              # PAUSE 1 (interrupt)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)      # PAUSE 2 (optional interrupt)
    g.add_node("fetch_postings", nodes.fetch_postings)  # tool calling
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("analyse_batch", nodes.analyse_batch)    # runs in parallel via Send
    g.add_node("compute_stats", nodes.compute_stats)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    # Decision 1: request clear? -> skip the pause, or pause and then re-check with the answers
    g.add_conditional_edges("check_clarity", nodes.route_after_clarity,
                            {"ask_user": "ask_user", "plan_search": "plan_search"})
    g.add_edge("ask_user", "check_clarity")
    g.add_conditional_edges("plan_search", nodes.route_after_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
    g.add_edge("approve_plan", "fetch_postings")
    # Decision 2: enough postings? -> broaden and fetch again (max 2), or fan out to analysis batches
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch,
                            ["broaden_search", "analyse_batch", "compute_stats"])
    g.add_edge("broaden_search", "fetch_postings")
    g.add_edge("analyse_batch", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer saves state after every step; this is what lets a paused run resume.
    return g.compile(checkpointer=checkpointer or _make_checkpointer())

"""Small helper used by the CLI, the web UI and the tests: start a run, detect a pause, resume it."""
from dataclasses import dataclass
from typing import Callable, Optional

from langgraph.types import Command

from .schemas import HiringRequest, MarketBrief


@dataclass
class Paused:
    kind: str          # "clarify" or "approve_plan"
    payload: dict      # what to show the user


@dataclass
class Finished:
    brief: MarketBrief
    markdown: str


def _drive(graph, graph_input, thread_id: str, on_step: Optional[Callable[[str], None]] = None):
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    for update in graph.stream(graph_input, config, stream_mode="updates"):
        if on_step:
            for node in update:
                if node != "__interrupt__":
                    on_step(node)
    snap = graph.get_state(config)
    if snap.next:  # the graph is waiting at an interrupt()
        for task in snap.tasks:
            for itr in task.interrupts:
                value = dict(itr.value)
                return Paused(kind=value.pop("type"), payload=value)
    return Finished(brief=snap.values["brief"], markdown=snap.values["brief_markdown"])


def start_run(graph, request: HiringRequest, thread_id: str, require_plan_approval: bool = False, on_step=None):
    return _drive(graph, {"request": request, "require_plan_approval": require_plan_approval}, thread_id, on_step)


def resume_run(graph, thread_id: str, answer, on_step=None):
    """`answer` is a list of strings for 'clarify', or a string for 'approve_plan'."""
    return _drive(graph, Command(resume=answer), thread_id, on_step)

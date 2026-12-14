"""The shared state that every node in the graph reads and updates."""
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class State(TypedDict):
    question: str
    messages: Annotated[list, add_messages]   # the conversation between the agents
    sender: str                               # who spoke last: "XRD", "PI" or "Scientist"
    candidates: list                          # [{"formula": ..., "reason": ...}]
    rounds: int                               # number of PI turns so far
    xrd_files: list                           # paths of XRD patterns to analyse (optional)
    xrd_tables: str                           # numeric XRD results (Markdown), from the tools
    xrd_summary: str                          # the XRD analyst's summary and questions
    xrd_check: str                            # the PI's literature check of the XRD results

"""The graph: (XRD analyst ->) PI <-> Scientist, routed by a chat manager, then a report.

Based on the multi-agent network in Robson et al., Adv. Mater. 2025: the PI reads
paper summaries, the Scientist checks full papers, and a chat manager passes messages
between them until the PI gives FINAL_ANSWER. An XRD analyst is added at the start:
it analyses our own XRD data and asks the PI to check it against the literature.
"""
from langgraph.graph import END, START, StateGraph

from config import MAX_ROUNDS
from agent.nodes import pi_node, report_node, scientist_node, xrd_node
from agent.state import State


def start_router(state):
    """With XRD files, the XRD analyst speaks first; otherwise the PI starts."""
    return "xrd" if state.get("xrd_files") else "pi"


def chat_manager(state):
    """Decide who speaks next."""
    last = state["messages"][-1].content
    if state["sender"] == "PI":
        # FINAL_ANSWER only counts after the Scientist has checked at least one list
        if "FINAL_ANSWER" in last and state["rounds"] > 1:
            return "report"
        return "scientist"
    # the Scientist spoke last: back to the PI, unless we are out of rounds
    return "pi" if state["rounds"] < MAX_ROUNDS else "report"


def build_graph():
    g = StateGraph(State)
    g.add_node("xrd", xrd_node)
    g.add_node("pi", pi_node)
    g.add_node("scientist", scientist_node)
    g.add_node("report", report_node)
    g.add_conditional_edges(START, start_router, {"xrd": "xrd", "pi": "pi"})
    g.add_edge("xrd", "pi")
    g.add_conditional_edges("pi", chat_manager, {"scientist": "scientist", "report": "report"})
    g.add_conditional_edges("scientist", chat_manager, {"pi": "pi", "report": "report"})
    g.add_edge("report", END)
    return g.compile()

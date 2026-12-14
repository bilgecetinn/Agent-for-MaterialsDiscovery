"""Run the multi-agent network.

Examples:
    python run.py
    python run.py --question "Which substitutions could raise Li-ion conductivity in Li0.33La0.56TiO3?"
    python run.py --xrd data/xrd/example_pattern.csv
"""
import argparse

from agent.graph import build_graph

parser = argparse.ArgumentParser()
parser.add_argument("--question", default=(
    "Which substitutions could raise room-temperature Li-ion conductivity "
    "in lithium lanthanum titanate perovskites?"))
parser.add_argument("--xrd", nargs="*", default=[], help="XRD pattern files to analyse first")
args = parser.parse_args()

app = build_graph()
app.invoke({"question": args.question, "messages": [], "sender": "", "candidates": [],
            "rounds": 0, "xrd_files": args.xrd, "xrd_tables": "", "xrd_summary": "",
            "xrd_check": ""},
           {"recursion_limit": 30})

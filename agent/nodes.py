"""The nodes of the graph: XRD analyst, PI, Scientist, and the final report."""
import datetime
import json
import re

from langchain_core.messages import AIMessage

from config import RESULTS, make_llm
from agent.prompts import PI_PROMPT, PI_XRD_TASK, SCIENTIST_PROMPT, XRD_PROMPT
from tools import rule_check
from tools.bayes_opt import suggest_next
from tools.papers import load_summaries
from tools.retrieval import Retriever
from tools.xrd import analyse_pattern, to_markdown

llm = make_llm()


def summaries_digest(max_items=30):
    """Short text version of the paper summaries: the PI's knowledge."""
    lines = []
    for s in load_summaries()[:max_items]:
        sigma = s.get("conductivity_S_cm")
        a = s.get("lattice_parameter_A")
        lines.append(f"[{s['id']}] {s.get('composition') or '?'}"
                     f" | sigma={sigma if sigma is not None else 'n/a'} S/cm"
                     f" | a={a if a is not None else 'n/a'} Å"
                     f" | impurities={s.get('impurity_phases') or 'n/a'}"
                     f" | {s.get('key_finding') or ''}")
    return "\n".join(lines)


def parse_candidates(text):
    m = (re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
         or re.search(r"(\{\s*\"candidates\".*\})", text, re.S))
    if not m:
        return []
    try:
        return [c for c in json.loads(m.group(1)).get("candidates", []) if c.get("formula")][:5]
    except json.JSONDecodeError:
        return []


def xrd_node(state):
    """The XRD analyst: run the XRD tools, summarise, and ask the PI to check the literature."""
    tables = []
    for path in state["xrd_files"]:
        try:
            tables.append(to_markdown(analyse_pattern(path)))
        except Exception as err:
            tables.append(f"### XRD: {path}\nCould not analyse this file: {err}")
    tables = "\n\n".join(tables)
    answer = llm.invoke([("system", XRD_PROMPT), ("human", tables)]).content
    print(f"\n--- XRD analyst ---\n{answer}")
    return {"messages": [AIMessage(answer, name="XRD")], "sender": "XRD",
            "xrd_tables": tables, "xrd_summary": answer}


def pi_node(state):
    """The PI checks XRD results against the literature (if any) and proposes candidates."""
    system = PI_PROMPT
    extra = ""
    if state.get("xrd_summary"):
        extra += f"\n\nXRD ANALYST REPORT:\n{state['xrd_summary']}"
        if state.get("sender") == "XRD":
            system = PI_PROMPT + "\n\n" + PI_XRD_TASK
    if state.get("sender") == "Scientist":
        extra += "\n\nSCIENTIST REVIEW OF YOUR LAST LIST:\n" + state["messages"][-1].content
    prompt = f"QUESTION: {state['question']}\n\nPAPER SUMMARIES:\n{summaries_digest()}{extra}"
    answer = llm.invoke([("system", system), ("human", prompt)]).content
    update = {"messages": [AIMessage(answer, name="PI")], "sender": "PI",
              "candidates": parse_candidates(answer) or state.get("candidates", []),
              "rounds": state.get("rounds", 0) + 1}
    if state.get("sender") == "XRD":
        update["xrd_check"] = answer.split("```json")[0].strip()
    print(f"\n--- PI (round {update['rounds']}) ---\n{answer}")
    return update


def scientist_node(state):
    """The Scientist checks every candidate with the rule checker and the full-text evidence."""
    retriever = Retriever()
    blocks = []
    for c in state.get("candidates", []):
        check = rule_check.check(c["formula"])
        evidence = retriever.search(f"{c['formula']} {c.get('reason', '')}", k=3)
        ev = "\n".join(f"  [{e['paper_id']}] {e['text'][:400]}" for e in evidence)
        result = "passed" if check["ok"] else "FAILED: " + "; ".join(check["issues"])
        blocks.append(f"CANDIDATE {c['formula']}\nPI reason: {c.get('reason', '')}\n"
                      f"RULE CHECK: {result}\nEVIDENCE:\n{ev}")
    if not blocks:
        blocks = ["The PI gave no readable candidates. Ask for a JSON list."]
    answer = llm.invoke([("system", SCIENTIST_PROMPT), ("human", "\n\n".join(blocks))]).content
    print(f"\n--- Scientist ---\n{answer}")
    return {"messages": [AIMessage(answer, name="Scientist")], "sender": "Scientist"}


def report_node(state):
    """XRD results, rule checks and Bayesian optimisation, saved as a Markdown report."""
    cands = state.get("candidates", [])
    checks = {c["formula"]: rule_check.check(c["formula"]) for c in cands}
    passed = [f for f, r in checks.items() if r["ok"]]
    if passed:
        bo, note = suggest_next(passed, batch_size=len(passed))
    else:
        bo, note = [], "No candidate passed the rule check."
    bo_by = {r["formula"]: r for r in bo}

    lines = ["# Candidate report", "",
             f"*Generated {datetime.datetime.now():%Y-%m-%d %H:%M}. "
             "Needs human review before any experiment.*", "",
             f"**Question:** {state['question']}", ""]
    if state.get("xrd_tables"):
        lines += ["## XRD analysis (automatic)", "", state["xrd_tables"], "",
                  "## XRD analyst summary", "", state.get("xrd_summary", ""), "",
                  "## PI literature check of the XRD results", "", state.get("xrd_check", ""), ""]
    lines += ["## Candidates", "",
              "| Formula | Rule check | BO: predicted log10(σ) ± uncertainty | PI reason |",
              "|---|---|---|---|"]
    for c in cands:
        r, b = checks[c["formula"]], bo_by.get(c["formula"])
        rc = "passed" if r["ok"] else "failed: " + "; ".join(r["issues"])
        pred = f"{b['predicted_log10_sigma']} ± {b['uncertainty']}" if b else "-"
        lines.append(f"| {c['formula']} | {rc} | {pred} | {c.get('reason', '').replace('|', '/')} |")
    scientist = next((m.content for m in reversed(state["messages"])
                      if getattr(m, "name", "") == "Scientist"), "none")
    lines += ["", f"**Bayesian optimisation:** {note}",
              "Suggested order to test: " + (", ".join(r["formula"] for r in bo) or "none"), "",
              "## Last Scientist review", "", scientist]
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport saved to {path}")
    return {"messages": [AIMessage(f"FINAL_ANSWER: report saved to {path}", name="Report")]}

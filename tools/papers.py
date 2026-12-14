"""Find papers on arXiv, save them, and summarise each one into a fixed JSON format."""
import json
import re
import tempfile

import arxiv

from config import DATA, PAPERS, make_llm
from agent.prompts import SUMMARY_PROMPT


def download_papers(query, n=20, full_text=False):
    """Save each paper as data/papers/<id>.json (title, url, abstract, optional full text)."""
    PAPERS.mkdir(parents=True, exist_ok=True)
    client = arxiv.Client()
    saved = []
    for r in client.results(arxiv.Search(query=query, max_results=n,
                                         sort_by=arxiv.SortCriterion.Relevance)):
        pid = r.get_short_id()
        text = ""
        if full_text:
            try:
                from pypdf import PdfReader
                with tempfile.TemporaryDirectory() as tmp:
                    pdf = r.download_pdf(dirpath=tmp, filename="paper.pdf")
                    text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
            except Exception as err:                  # keep going with the abstract
                print(f"  full text failed for {pid}: {err}")
        paper = {"id": pid, "title": r.title, "year": r.published.year, "url": r.entry_id,
                 "abstract": r.summary, "text": text}
        (PAPERS / f"{pid}.json").write_text(json.dumps(paper, ensure_ascii=False), encoding="utf-8")
        saved.append(pid)
        print(f"  saved {pid}: {r.title[:70]}")
    return saved


def extract_json(text):
    """Return the first {...} block in a model answer as a dict, or None."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def summarise_papers():
    """Summarise every saved paper into data/summaries.json."""
    llm = make_llm()
    summaries = []
    for p in sorted(PAPERS.glob("*.json")):
        paper = json.loads(p.read_text(encoding="utf-8"))
        source = (paper.get("text") or paper["abstract"])[:6000]
        answer = llm.invoke([("system", SUMMARY_PROMPT),
                             ("human", f"Title: {paper['title']}\n\n{source}")]).content
        record = extract_json(answer) or {"key_finding": "summary failed"}
        record.update({"id": paper["id"], "title": paper["title"], "url": paper["url"]})
        summaries.append(record)
        print(f"  summarised {paper['id']}")
    (DATA / "summaries.json").write_text(json.dumps(summaries, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
    return summaries


def load_summaries():
    path = DATA / "summaries.json"
    if not path.exists():
        raise SystemExit("No summaries found. Run: python prepare_data.py")
    return json.loads(path.read_text(encoding="utf-8"))

"""Step 1: download papers, summarise them, and build the retrieval index.

Examples:
    python prepare_data.py --query "lithium lanthanum titanate perovskite ionic conductivity" --n 20
    python prepare_data.py --skip-download          # only redo summaries and index
"""
import argparse

from tools.papers import download_papers, summarise_papers
from tools.retrieval import build_index

parser = argparse.ArgumentParser()
parser.add_argument("--query", default="perovskite oxide lithium ion conductor solid electrolyte")
parser.add_argument("--n", type=int, default=20, help="number of papers")
parser.add_argument("--full-text", action="store_true", help="also download PDFs (slower)")
parser.add_argument("--skip-download", action="store_true")
args = parser.parse_args()

if not args.skip_download:
    print("1/3 Downloading papers from arXiv ...")
    download_papers(args.query, args.n, args.full_text)
print("2/3 Summarising papers (PI knowledge) ...")
summarise_papers()
print("3/3 Building the retrieval index (Scientist knowledge) ...")
print(f"  {build_index()} chunks indexed. Done.")

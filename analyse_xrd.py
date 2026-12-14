"""Analyse XRD files without any LLM and print the result.

Example:
    python analyse_xrd.py data/xrd/example_pattern.csv
"""
import sys

from tools.xrd import analyse_pattern, to_markdown

if len(sys.argv) < 2:
    raise SystemExit("Usage: python analyse_xrd.py path/to/pattern.csv [more files]")
for path in sys.argv[1:]:
    print(to_markdown(analyse_pattern(path)), "\n")

# Multi-agent idea generator for perovskite solid electrolytes

This is a learning project that explores how LLM agents can support materials discovery. Given a research question (and, optionally, XRD data from our own samples), a small multi-agent network reads scientific papers and proposes perovskite oxide compositions that could have high Li-ion conductivity for solid-state battery electrolytes.

The design follows the multi-agent network of Robson et al., *Adv. Mater.* 2025 ("Multi-agent-network-based idea generator for zinc-ion battery electrolyte discovery"), adapted to a new problem and extended with an XRD analyst:

- an **XRD analyst** analyses our XRD patterns (peaks, d-spacings, phase and hkl assignment, lattice parameter) and asks the PI to check the results against the literature;
- a **PI agent** reads paper summaries, checks the XRD results against them, and proposes candidate compositions;
- a **Scientist agent** checks each proposal against the full papers (retrieval-augmented generation) and the rule checker;
- a **chat manager** routes messages between them until the PI gives a final answer.

Non-LLM tools keep the results grounded:

- **XRD tools**: background removal, peak finding, Bragg's law, peak assignment and lattice refinement;
- a **rule checker**: allowed elements, charge balance, ABO₃ formula;
- **Bayesian optimisation**: a Gaussian process with expected improvement that ranks the candidates and gives an uncertainty for each.

The LLMs interpret and propose; the numbers come from data and models. A person reviews the final report before any experiment.

## How it works

```
 XRD data ──► XRD tools ──► XRD analyst ──► PI agent ◄── paper summaries
                                           ▲      │ candidates
              full-text index ──► Scientist ◄─────┘ (rule check + evidence)
                                           │
                         chat manager: CONTINUE / FINAL_ANSWER
                                           ▼
             report: XRD results + literature check + rule checks + Bayesian optimisation
```

## Setup (Windows PowerShell, free local model)

1. Install [Ollama](https://ollama.com), then download two models:
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
2. Create an environment and install the packages:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

## Run

```powershell
# 1. download papers, summarise them, build the retrieval index
python prepare_data.py --query "lithium lanthanum titanate perovskite ionic conductivity" --n 20

# 2. (optional) try the XRD tools alone on a synthetic test pattern
python make_example_xrd.py
python analyse_xrd.py data/xrd/example_pattern.csv

# 3. run the agents, with or without XRD data
python run.py
python run.py --xrd data/xrd/example_pattern.csv
```

The report is saved to `results/report.md`.

To test the whole pipeline without any model, set `LLM_PROVIDER=fake` (scripted answers, for checking the code only).

## XRD data and references

- Put patterns in `data/xrd/` as two columns: 2θ (°) and intensity.
- Reference phases are in `data/xrd_references.json`: a cubic cell (`"type": "cubic"`, refined from the data), a list of peak positions from a database card (`"type": "peaks"`), or a CIF file (`"type": "cif"`, needs `pip install pymatgen`).

## Project structure

| Path | What it does |
|---|---|
| `config.py` | Model choice (Ollama, Anthropic or fake) and paths |
| `prepare_data.py` | Downloads papers, summarises them, builds the index |
| `run.py` | Runs the multi-agent network |
| `analyse_xrd.py` | Runs the XRD tools alone, without any LLM |
| `make_example_xrd.py` | Creates a synthetic XRD test pattern |
| `agent/prompts.py` | Prompts for all agents and for the summaries |
| `agent/nodes.py` | XRD analyst, PI, Scientist and report nodes |
| `agent/graph.py` | The LangGraph graph and the chat-manager router |
| `tools/xrd.py` | Peak finding, assignment and lattice refinement |
| `tools/papers.py` | arXiv download and paper summaries |
| `tools/retrieval.py` | Chunking, embeddings and search (RAG) |
| `tools/rule_check.py` | Hard rules for every composition |
| `tools/bayes_opt.py` | Gaussian process + expected improvement |
| `data/example_measurements.csv` | **Made-up example data** to test the optimiser |
| `data/xrd_references.json` | Reference phases for XRD assignment |
| `data/xrd/` | Your XRD patterns (see its README) |

## Limitations

- Learning project: results are for discussion, not validated predictions.
- `data/example_measurements.csv` and the synthetic XRD pattern are **illustrative, not real data**.
- The XRD tools match peak positions, not a full Rietveld refinement. The cubic reference ignores intensities and superstructure peaks; the reference values in `xrd_references.json` are approximate and should be checked against a database (COD or ICDD).
- The rule checker uses one fixed oxidation state per element and checks the formula, not the crystal structure.
- A small local model (Qwen 2.5 7B) is much weaker than the GPT-4 used by Robson et al.; it can misread papers or break the output format.
- As Robson et al. found, LLMs give qualitative ideas but cannot predict exact values: experiments are still needed.

## Reference

Robson, M. J. et al. Multi-agent-network-based idea generator for zinc-ion battery electrolyte discovery. *Adv. Mater.* 37, 2502649 (2025).

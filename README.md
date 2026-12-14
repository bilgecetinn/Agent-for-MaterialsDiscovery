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
 
```mermaid
flowchart TD
    subgraph INPUTS["Inputs"]
        Q(["Research question"])
        X[("XRD files<br/>.xrdml .ras .uxd .csv .xy")]
        P[("Papers from arXiv")]
        M[("Measured conductivities<br/>measurements.csv")]
    end
 
    subgraph PREP["Data preparation (no LLM)"]
        S["Paper summaries<br/>(PI knowledge)"]
        I["Full-text vector index<br/>(Scientist knowledge)"]
        XT["XRD tools: background, peaks,<br/>d-spacing, hkl, lattice parameter"]
    end
 
    subgraph MAN["Multi-agent network (LangGraph)"]
        XA["XRD Analyst<br/>summarises the XRD results"]
        PI["Principal Investigator<br/>literature check + candidates"]
        CM{{"Chat Manager<br/>CONTINUE / FINAL_ANSWER"}}
        SC["Scientist<br/>evidence + rule checks"]
    end
 
    subgraph OUT["Grounding and output (no LLM)"]
        RC["Rule checker<br/>elements, charge balance, ABO3"]
        BO["Bayesian optimisation<br/>Gaussian process + expected improvement"]
        R[["results/report.md<br/>reviewed by a person"]]
    end
 
    P --> S
    P --> I
    X --> XT --> XA
    XA -- "please check against the literature" --> PI
    Q --> PI
    S --> PI
    PI --> CM
    CM -- "new or changed candidates" --> SC
    SC -- "review: KEEP / CHANGE / DROP" --> CM
    CM -- "feedback" --> PI
    I --> SC
    RC --> SC
    CM -- "FINAL_ANSWER" --> R
    RC --> R
    M --> BO --> R
```
 
### The agents
 
| Agent | Reads | Does | Output | From Robson et al. 2025? |
|---|---|---|---|---|
| **XRD Analyst** | Numbers from the XRD tools | Summarises phases, lattice parameter and unexplained peaks; asks the PI questions | Summary + questions for the PI | **New** in this project |
| **Principal Investigator (PI)** | Paper summaries, XRD summary, Scientist reviews | Checks XRD results against the literature; proposes up to 5 compositions | Candidate list (JSON) | Same role, adapted |
| **Scientist** | Full-text passages (RAG) + rule-check results | Checks each candidate: evidence, rules, verdict | KEEP / CHANGE / DROP review | Same role, adapted |
| **Chat Manager** | The last message | Routes PI ↔ Scientist; stops at FINAL_ANSWER or after `MAX_ROUNDS` | Next speaker | Same idea |
 
The tools (XRD analysis, rule checker, Bayesian optimisation) are plain Python: they produce the numbers, and the agents only interpret them.
 
### Differences from Robson et al. 2025
 
- **Problem:** perovskite oxide compositions for Li-ion solid electrolytes, instead of Lewis-base components for zinc-ion electrolytes.
- **Model:** a free local model (Qwen 2.5 7B through Ollama) instead of GPT-4.
- **Papers:** downloaded from arXiv automatically, instead of a curated set of 79 papers.
- **PI knowledge:** the PI gets a digest of all summaries; in the paper it searched them with a retriever.
- **Extra steps:** the XRD Analyst, the rule checker, Bayesian optimisation, a round limit and a final report are additions.
 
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
 
- Put patterns in `data/xrd/`. Supported formats: Panalytical `.xrdml`, Rigaku `.ras`, Bruker `.uxd`, and two-column text (`.csv`, `.xy`, `.txt`, `.dat`). Bruker `.raw`/`.brml`: export as `.xy` from DIFFRAC.EVA first.
- `python convert_xrd.py data/xrd/sample.xrdml` converts any supported file to a simple CSV (optional; the agents read the formats directly).
- Reference phases are in `data/xrd_references.json`: a cubic cell (`"type": "cubic"`, refined from the data), a list of peak positions from a database card (`"type": "peaks"`), or a CIF file (`"type": "cif"`, needs `pip install pymatgen`).
 
## Project structure
 
| Path | What it does |
|---|---|
| `config.py` | Model choice (Ollama, Anthropic or fake) and paths |
| `prepare_data.py` | Downloads papers, summarises them, builds the index |
| `run.py` | Runs the multi-agent network |
| `analyse_xrd.py` | Runs the XRD tools alone, without any LLM |
| `convert_xrd.py` | Converts instrument XRD files to CSV |
| `make_example_xrd.py` | Creates a synthetic XRD test pattern |
| `agent/prompts.py` | Prompts for all agents and for the summaries |
| `agent/nodes.py` | XRD analyst, PI, Scientist and report nodes |
| `agent/graph.py` | The LangGraph graph and the chat-manager router |
| `tools/xrd.py` | Peak finding, assignment and lattice refinement |
| `tools/xrd_formats.py` | Readers for .xrdml, .ras, .uxd and text files |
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

# Agent-for-MaterialsDiscovery
Learning project: a LangGraph multi-agent network (PI + Scientist) that reads papers and proposes perovskite oxide compositions for solid-state Li-ion electrolytes, with rule checks and Bayesian optimisation. Inspired by Robson et al., Adv. Mater. 2025.

# Multi-agent idea generator for perovskite solid electrolytes

This is a learning project that explores how LLM agents can support materials discovery. Given a research question, a small multi-agent network reads scientific papers and proposes perovskite oxide compositions that could have high Li-ion conductivity for solid-state battery electrolytes.

The design follows the multi-agent network of Robson et al. (Adv. Mater. 2025), adapted to a new problem:

a PI agent reads paper summaries and proposes candidate compositions;
a Scientist agent checks each proposal against the full papers (retrieval-augmented generation) and adds citations;
a chat manager routes messages between them until a final answer is reached.

Two non-LLM tools keep the results grounded:

a rule checker (charge balance, allowed elements, ABO₃ formula);
a Bayesian optimisation tool (Gaussian process with expected improvement) that suggests the next batch of experiments, with uncertainty.

The LLM proposes ideas, and the numbers come from data and models. A person reviews the final list before any experiment.

It runs free on a local open-source model through Ollama (default: Qwen 2.5 7B) and can switch to the Anthropic API.

Status: work in progress. Results are for learning and discussion only, not validated predictions.

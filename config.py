"""Shared settings: which LLM and which embedding model to use, and where files live."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PAPERS = DATA / "papers"
RESULTS = ROOT / "results"

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()   # ollama | anthropic | fake
MAX_ROUNDS = int(os.getenv("MAX_ROUNDS", "3"))           # PI <-> Scientist rounds


def make_llm():
    """Return the chat model. Default: a free local model through Ollama."""
    if PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"), temperature=0)
    if PROVIDER == "fake":
        from agent.fake_llm import FakeLLM          # offline test mode, no model needed
        return FakeLLM()
    from langchain_ollama import ChatOllama
    return ChatOllama(model=os.getenv("LLM_MODEL", "qwen2.5:7b"), temperature=0, num_ctx=8192)


def make_embeddings():
    """Return the embedding model used for retrieval (RAG)."""
    if PROVIDER == "fake":
        from langchain_core.embeddings import DeterministicFakeEmbedding
        return DeterministicFakeEmbedding(size=64)
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=os.getenv("EMBED_MODEL", "nomic-embed-text"))

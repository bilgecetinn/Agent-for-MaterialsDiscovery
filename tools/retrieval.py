"""Simple retrieval (RAG): split papers into chunks, embed them, find the closest chunks."""
import json

import numpy as np

from config import DATA, PAPERS, make_embeddings

INDEX = DATA / "index.npz"
CHUNKS = DATA / "chunks.json"


def chunk(text, size=900, overlap=150):
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def build_index():
    """Embed every chunk of every paper in data/papers/. Run after downloading papers."""
    chunks = []
    for p in sorted(PAPERS.glob("*.json")):
        paper = json.loads(p.read_text(encoding="utf-8"))
        for c in chunk(paper.get("text") or paper["abstract"]):
            chunks.append({"paper_id": paper["id"], "title": paper["title"], "text": c})
    if not chunks:
        raise SystemExit("No papers in data/papers/. Run prepare_data.py first.")
    vectors = np.array(make_embeddings().embed_documents([c["text"] for c in chunks]))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    np.savez(INDEX, vectors=vectors)
    CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return len(chunks)


class Retriever:
    def __init__(self):
        if not INDEX.exists():
            raise SystemExit("No index found. Run: python prepare_data.py")
        self.vectors = np.load(INDEX)["vectors"]
        self.chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
        self.emb = make_embeddings()

    def search(self, query, k=3):
        q = np.array(self.emb.embed_query(query))
        q /= np.linalg.norm(q) + 1e-12
        best = np.argsort(-(self.vectors @ q))[:k]
        return [self.chunks[i] for i in best]

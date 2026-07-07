"""
Brute-force cosine-similarity retrieval over the RAG knowledge base
(data/train.jsonl).

We deliberately skip a vector-database dependency (Chroma/FAISS/etc): the
knowledge base is ~50 documents. An approximate-nearest-neighbor index earns
its complexity at tens of thousands of vectors and up; at this scale it adds
a dependency and a failure mode for zero speed benefit over a single
NumPy matrix multiply. If the knowledge base grows past ~50k examples,
swapping this for FAISS is a ~20-line change (embeddings are already
computed via the same interface a vector DB would need).
"""
import json
from pathlib import Path

from embeddings import embed_passages, embed_query, cosine_sim_matrix

DATA_DIR = Path(__file__).parent.parent / "data"


class Retriever:
    def __init__(self, train_path=None):
        train_path = train_path or DATA_DIR / "train.jsonl"
        self.examples = [json.loads(l) for l in open(train_path) if l.strip()]
        corpus_texts = [f"{e['incoming_email']}\n\n{e['reply']}" for e in self.examples]
        self.matrix = embed_passages(corpus_texts)

    def retrieve(self, incoming_email, k=3):
        query_vec = embed_query(incoming_email)
        sims = cosine_sim_matrix(query_vec, self.matrix)
        ranked = sorted(range(len(self.examples)), key=lambda i: -sims[i])

        results = []
        for i in ranked[:k]:
            ex = dict(self.examples[i])
            ex["similarity"] = float(sims[i])
            results.append(ex)
        return results

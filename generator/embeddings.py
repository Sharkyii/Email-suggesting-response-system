"""
Thin wrapper around a sentence-transformers embedding model.

Model: BAAI/bge-small-en-v1.5 -- a strong, widely-used open retrieval
embedding model (BGE family; consistently near the top of the MTEB
retrieval leaderboard for its size class), small enough (~130MB) to run
locally with no per-call API cost or latency, which matters since every
generation and every evaluation does at least one retrieval lookup.

BGE models are trained with an asymmetric convention: queries get an
instruction prefix, indexed passages do not. Skipping this measurably hurts
retrieval quality, so both encode functions are exposed separately rather
than a single generic `encode`.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed_passages(texts):
    """Embed past emails / documents that will be searched over."""
    model = get_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text):
    """Embed an incoming email that we are about to search with."""
    model = get_model()
    vec = model.encode(_QUERY_PREFIX + text, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vec, dtype=np.float32)


def cosine_sim_matrix(query_vec, passage_matrix):
    """Both inputs are already L2-normalized, so dot product == cosine similarity."""
    return passage_matrix @ query_vec

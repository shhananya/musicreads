"""Shared: load the multilingual encoder + trained emotion head and score texts."""
import pickle, numpy as np, torch
from sentence_transformers import SentenceTransformer
from moods import MOODS, EMBED_MODEL

_model = None


def load():
    global _model
    if _model is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _model = (SentenceTransformer(EMBED_MODEL, device=device),
                  pickle.load(open("data/emotion_head.pkl", "rb")))
        _model[0].max_seq_length = 128   # reviews/lyric chunks rarely need more; much faster
    return _model


def score(texts, batch_size=64, progress=False):
    """Mood probabilities for each text (rows sum to 1)."""
    enc, head = load()
    E = enc.encode(["query: " + t for t in texts], batch_size=batch_size,
                   normalize_embeddings=True, show_progress_bar=progress)
    P = head.predict_proba(E)
    return P / P.sum(axis=1, keepdims=True)


def to_dict(vec):
    return {m: round(float(v), 4) for m, v in zip(MOODS, vec)}

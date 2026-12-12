"""Pure-numpy metrics, so they can be unit-tested without torch or a GPU.

A "workspace vector" is a probability distribution over the vocabulary: the
lens readout at the response position, averaged over a band of middle layers.
"""
import numpy as np


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def topk_jaccard(a, b, k=20):
    ta = set(np.argsort(-np.asarray(a))[:k].tolist())
    tb = set(np.argsort(-np.asarray(b))[:k].tolist())
    return len(ta & tb) / len(ta | tb)


def mean_pairwise_cosine(vectors):
    """Average cosine over all unordered pairs: how alike are separate streams?"""
    v = np.asarray(vectors, dtype=np.float64)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    sims = v @ v.T
    iu = np.triu_indices(len(v), k=1)
    return float(sims[iu].mean())


def mass_on(vec, token_ids):
    """Total probability on a set of token ids."""
    vec = np.asarray(vec)
    return float(vec[list(token_ids)].sum()) if token_ids else 0.0


def bootstrap_ci(values, n=10_000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean of `values`."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a, b, **kw):
    """CI for mean(a - b) over paired items (same prompt)."""
    return bootstrap_ci(np.asarray(a) - np.asarray(b), **kw)

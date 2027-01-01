import numpy as np


def soft_alignment(S, k=5):
    """Return, for every column of S, the similarity-weighted mean layer number of its k most similar rows."""
    S = np.asarray(S, dtype=float)
    L_base = S.shape[0]
    if k < 1 or k > L_base:
        raise ValueError("k must be between 1 and the number of baseline layers")

    # Stable sort of -S: largest first, ties keep the lower layer first
    top = np.argsort(-S, axis=0, kind="stable")[:k]      # shape (k, L)
    weights = np.take_along_axis(S, top, axis=0)         # shape (k, L)

    totals = weights.sum(axis=0)
    if np.any(totals <= 0):
        raise ValueError("selected similarities must have a positive sum")

    depth = (weights * (top + 1)).sum(axis=0) / totals   # layers start at 1
    return [round(float(a), 4) for a in depth]


def depth_shift(S, S_self, k=5):
    """Return soft_alignment(S, k) minus soft_alignment(S_self, k), entry by entry."""
    S = np.asarray(S, dtype=float)
    S_self = np.asarray(S_self, dtype=float)
    if S.shape[1] != S_self.shape[1]:
        raise ValueError("S and S_self must have the same number of columns")

    model = soft_alignment(S, k)
    base = soft_alignment(S_self, k)
    return [round(a - b, 4) for a, b in zip(model, base)]
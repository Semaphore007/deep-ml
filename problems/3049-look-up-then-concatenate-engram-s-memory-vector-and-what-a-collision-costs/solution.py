import numpy as np


def engram_lookup(tables, z):
    """Return the memory vectors, shape (T, O * K * d_h): orders outer, heads inner."""
    z = np.asarray(z).astype(np.intp)
    T, O, K = z.shape

    slices = [np.asarray(tables[i][k])[z[:, i, k]]      # each (T, d_h)
              for i in range(O)
              for k in range(K)]
    return np.concatenate(slices, axis=1)


def flat_lookup(flat, offsets, z):
    """Return the same memory vectors from one stacked table with row offsets of shape (O, K)."""
    flat = np.asarray(flat)
    z = np.asarray(z).astype(np.intp)
    offsets = np.asarray(offsets).astype(np.intp)
    T, O, K = z.shape

    rows = z + offsets                                  # (O, K) broadcasts over T
    return flat[rows].reshape(T, O * K * flat.shape[1]) # explicit width handles T = 0


def shared_slices(z_a, z_b):
    """Return the fraction of slices two positions share, rounded to 4 decimals."""
    same = np.asarray(z_a) == np.asarray(z_b)
    return round(float(same.mean()), 4)

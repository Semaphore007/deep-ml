import numpy as np

def make_diagonal(x):
    x = np.asarray(x)
    n = x.shape[0]
    m = np.zeros((n, n), dtype=x.dtype)
    m[np.arange(n), np.arange(n)] = x
    return m
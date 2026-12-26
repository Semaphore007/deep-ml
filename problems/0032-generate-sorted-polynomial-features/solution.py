import numpy as np
from itertools import combinations_with_replacement

def polynomial_features(X, degree):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n_samples, n_features = X.shape

    columns = [
        np.prod(X[:, list(combo)], axis=1)
        for d in range(degree + 1)
        for combo in combinations_with_replacement(range(n_features), d)
    ]

    return np.sort(np.column_stack(columns), axis=1)
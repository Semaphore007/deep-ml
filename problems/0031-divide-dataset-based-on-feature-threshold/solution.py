import numpy as np

def divide_on_feature(X, feature_i, threshold):
    """
    Splits the dataset X into two subsets based on feature `feature_i`.

    - Numeric threshold:     rows where X[:, feature_i] >= threshold go to the first subset
    - Non-numeric threshold: rows where X[:, feature_i] == threshold go to the first subset

    Returns: np.array([X_1, X_2])
    """
    X = np.asarray(X)

    if isinstance(threshold, (int, float)):
        mask = X[:, feature_i] >= threshold
    else:
        mask = X[:, feature_i] == threshold

    X_1 = X[mask]
    X_2 = X[~mask]

    return np.array([X_1, X_2], dtype=object)

import numpy as np

def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    """
    Calculates the sample covariance matrix.
    """
    arr = np.array(vectors, dtype=float)

    cov = np.cov(arr, ddof=1)

    return cov.tolist()


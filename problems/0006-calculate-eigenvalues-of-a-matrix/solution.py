import numpy as np

def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    eigenvalues = np.linalg.eigvals(matrix)
    eigenvalues = np.real_if_close(eigenvalues)
    return sorted(eigenvalues.tolist(), reverse=True)
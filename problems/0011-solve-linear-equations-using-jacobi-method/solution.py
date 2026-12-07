
import numpy as np

def solve_jacobi(A: np.ndarray, b: np.ndarray, n: int) -> list:
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    size = len(b)

    # Initial guess
    x = np.zeros(size)

    for _ in range(n):
        x_new = np.zeros(size)

        for i in range(size):
            total = 0

            for j in range(size):
                if i != j:
                    total += A[i][j] * x[j]

            x_new[i] = (b[i] - total) / A[i][i]

        x = x_new

    return x.tolist()

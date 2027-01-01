import numpy as np

def gaussian_elimination(A, b):
    """
    Solves the system Ax = b using Gaussian Elimination with partial pivoting.
    
    :param A: Coefficient matrix, shape (n, n)
    :param b: Right-hand side, shape (n,) or (n, m)
    :return: Solution x, with the same shape as b
    """
    A = np.asarray(A)
    b = np.asarray(b)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")
    n = A.shape[0]
    if b.ndim not in (1, 2) or b.shape[0] != n:
        raise ValueError("b must have shape (n,) or (n, m)")

    # Work on floating-point (or complex) copies so the inputs stay unchanged
    dtype = np.result_type(A, b, np.float64)
    U = A.astype(dtype, copy=True)
    y = b.astype(dtype, copy=True).reshape(n, 1 if b.ndim == 1 else b.shape[1])

    # Pivots at or below this size are treated as zero
    tol = n * np.finfo(dtype).eps * np.max(np.abs(U), initial=0.0)

    # Forward elimination
    for k in range(n):
        # Partial pivoting: pick the largest entry on or below the diagonal
        p = k + np.argmax(np.abs(U[k:, k]))
        if np.abs(U[p, k]) <= tol:
            raise np.linalg.LinAlgError("Matrix is singular or nearly singular")

        if p != k:
            U[[k, p]] = U[[p, k]]
            y[[k, p]] = y[[p, k]]

        factors = U[k+1:, k] / U[k, k]
        U[k+1:, k:] -= np.outer(factors, U[k, k:])
        y[k+1:] -= np.outer(factors, y[k])

    # Back substitution
    x = np.zeros_like(y)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x.reshape(b.shape)

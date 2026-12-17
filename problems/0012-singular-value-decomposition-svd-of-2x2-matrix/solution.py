import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.

    Returns (U, S, Vt) where A ≈ U @ diag(S) @ Vt
    """
    A = np.asarray(A, dtype=float)
    eps = 1e-12

    a1, a2 = A[:, 0], A[:, 1]
    a = a1 @ a1          # (AᵀA)[0,0]
    d = a2 @ a2          # (AᵀA)[1,1]
    b = a1 @ a2          # (AᵀA)[0,1]

    # One Jacobi rotation that makes the columns of A orthogonal
    if abs(b) < eps:
        c, s = 1.0, 0.0
    else:
        theta = 0.5 * np.arctan2(2.0 * b, a - d)
        c, s = np.cos(theta), np.sin(theta)

    V = np.array([[c, -s],
                  [s,  c]])

    B = A @ V                          # columns are now orthogonal
    S = np.linalg.norm(B, axis=0)      # singular values = column norms

    # Sort singular values in descending order
    idx = np.argsort(-S)
    S = S[idx]
    B = B[:, idx]
    V = V[:, idx]

    # Build U by normalizing the columns of B
    U = np.zeros((2, 2))
    if S[0] > eps:
        U[:, 0] = B[:, 0] / S[0]
        if S[1] > eps:
            U[:, 1] = B[:, 1] / S[1]
        else:
            # Rank-1 case: complete the orthonormal basis
            U[:, 1] = np.array([-U[1, 0], U[0, 0]])
    else:
        U = np.eye(2)                  # zero matrix

    return U, S, V.T
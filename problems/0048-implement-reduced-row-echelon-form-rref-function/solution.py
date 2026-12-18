import numpy as np

def rref(matrix, tol=1e-10):
    A = np.array(matrix, dtype=float)  # copy, so the input isn't modified
    rows, cols = A.shape
    r = 0  # current pivot row

    for c in range(cols):
        if r >= rows:
            break

        # Partial pivoting: largest entry in this column at or below row r
        p = r + np.argmax(np.abs(A[r:, c]))
        if abs(A[p, c]) < tol:
            A[r:, c] = 0.0
            continue

        if p != r:
            A[[r, p]] = A[[p, r]]

        A[r] = A[r] / A[r, c]  # make the pivot 1

        for i in range(rows):
            if i != r:
                A[i] = A[i] - A[i, c] * A[r]

        r += 1

    A[np.abs(A) < tol] = 0.0
    return A
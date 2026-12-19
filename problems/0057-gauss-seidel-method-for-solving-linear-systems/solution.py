import numpy as np


def gauss_seidel(A, b, n, x_ini=None):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    size = b.shape[0]

    if x_ini is None:
        x = np.zeros(size, dtype=float)
    else:
        x = np.array(x_ini, dtype=float).reshape(size)

    for _ in range(int(n)):
        for i in range(size):
            s = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]
            x[i] = (b[i] - s) / A[i, i]

    return x
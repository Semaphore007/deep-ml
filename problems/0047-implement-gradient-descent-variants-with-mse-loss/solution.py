import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.

    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')

    Returns:
        Optimized weights
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float).copy()
    m = X.shape[0]

    if method == 'batch':
        bs = m
    elif method == 'stochastic':
        bs = 1
    elif method == 'mini_batch':
        bs = batch_size
    else:
        raise ValueError("method must be 'batch', 'stochastic', or 'mini_batch'.")

    for _ in range(n_epochs):
        for start in range(0, m, bs):
            Xb = X[start:start + bs]
            yb = y[start:start + bs]
            k = len(yb)
            # MSE gradient: (2/k) * Xbᵀ(Xb w - yb)
            grad = (2.0 / k) * (Xb.T @ (Xb @ w - yb))
            w -= learning_rate * grad

    return w

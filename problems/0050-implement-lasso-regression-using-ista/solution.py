import numpy as np

def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(w) * np.maximum(np.abs(w) - threshold, 0.0)

def l1_regularization_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    n_samples, n_features = X.shape

    weights = np.zeros(n_features)
    bias = 0.0

    for _ in range(max_iter):
        error = X @ weights + bias - y

        # Gradients of (1 / 2n) * sum(error^2)
        grad_w = X.T @ error / n_samples
        grad_b = error.mean()

        new_weights = soft_threshold(
            weights - learning_rate * grad_w,
            learning_rate * alpha,
        )
        bias -= learning_rate * grad_b  # bias is not regularized

        change = np.linalg.norm(new_weights - weights)
        weights = new_weights

        if change < tol:
            break

    return weights, float(bias)
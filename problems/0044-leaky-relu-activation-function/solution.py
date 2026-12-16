def leaky_relu(z: float, alpha: float = 0.01) -> float | int:
    """
    Leaky ReLU activation function.

    f(z) = z          if z > 0
           alpha * z  otherwise
    """
    return z if z > 0 else alpha * z

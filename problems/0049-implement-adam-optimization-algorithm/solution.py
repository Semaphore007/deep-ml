import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999,
                   epsilon=1e-8, num_iterations=10):
    x = np.array(x0, dtype=float)   # copy, so x0 isn't modified
    m = np.zeros_like(x)            # first moment estimate
    v = np.zeros_like(x)            # second moment estimate

    for t in range(1, num_iterations + 1):
        g = np.asarray(grad(x), dtype=float)

        m = beta1 * m + (1 - beta1) * g          # update biased first moment
        v = beta2 * v + (1 - beta2) * g**2       # update biased second moment

        m_hat = m / (1 - beta1**t)               # bias-corrected first moment
        v_hat = v / (1 - beta2**t)               # bias-corrected second moment

        x = x - learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

    return x
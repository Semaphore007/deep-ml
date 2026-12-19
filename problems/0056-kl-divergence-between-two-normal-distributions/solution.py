import numpy as np


def kl_divergence_normal(mu_p, sigma_p, mu_q, sigma_q):
    mu_p = np.asarray(mu_p, dtype=float)
    sigma_p = np.asarray(sigma_p, dtype=float)
    mu_q = np.asarray(mu_q, dtype=float)
    sigma_q = np.asarray(sigma_q, dtype=float)

    kl = (
        np.log(sigma_q / sigma_p)
        + (sigma_p ** 2 + (mu_p - mu_q) ** 2) / (2.0 * sigma_q ** 2)
        - 0.5
    )
    return float(kl) if kl.ndim == 0 else kl
import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    data = np.asarray(data, dtype=float)

    mean = data.mean(axis=0)
    std = data.std(axis=0)  # population std (ddof=0)
    rng = data.max(axis=0) - data.min(axis=0)

    # avoid division by zero for constant columns
    safe_std = np.where(std == 0, 1.0, std)
    safe_rng = np.where(rng == 0, 1.0, rng)

    standardized_data = (data - mean) / safe_std
    normalized_data = (data - data.min(axis=0)) / safe_rng

    return standardized_data, normalized_data
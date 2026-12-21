import numpy as np

def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.
    
    Args:
        data: List or numpy array of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    x = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("data must not be empty")

    # np.unique sorts, so argmax picks the smallest of any tied modes
    values, counts = np.unique(x, return_counts=True)
    p25, p50, p75 = np.percentile(x, [25, 50, 75])

    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "mode": float(values[np.argmax(counts)]),
        "variance": float(np.var(x)),
        "standard_deviation": float(np.std(x)),
        "25th_percentile": float(p25),
        "50th_percentile": float(p50),
        "75th_percentile": float(p75),
        "interquartile_range": float(p75 - p25),
    }
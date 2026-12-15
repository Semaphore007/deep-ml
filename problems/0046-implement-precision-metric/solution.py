import numpy as np


def precision(y_true, y_pred):
    """
    Calculate the precision metric for binary classification.

    Args:
        y_true: Array of true binary labels (0 or 1)
        y_pred: Array of predicted binary labels (0 or 1)

    Returns:
        Precision value as a float
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))

    denom = tp + fp
    if denom == 0:
        return 0.0  # no positive predictions; precision is undefined

    return float(tp / denom)
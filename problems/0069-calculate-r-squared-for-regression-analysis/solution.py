import numpy as np

def r_squared(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")

    ss_res = np.sum((y_true - y_pred) ** 2)

    # Check for a constant target directly, since the computed mean can have rounding error
    if np.all(y_true == y_true.flat[0]):
        return 1.0 if ss_res == 0 else 0.0

    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)

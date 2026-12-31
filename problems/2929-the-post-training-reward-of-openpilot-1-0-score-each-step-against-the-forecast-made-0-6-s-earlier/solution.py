import numpy as np


def lag_steps(dt, lag=0.6):
    """Return the number of steps n in lag seconds (ValueError if it is not a whole number)."""
    if dt <= 0 or lag < 0:
        raise ValueError("dt must be positive and lag non-negative")
    ratio = lag / dt
    n = round(ratio)
    if abs(ratio - n) > 1e-9:
        raise ValueError("lag is not a whole number of steps")
    return int(n)


def step_reward(acc, forecast):
    """Return max(0, 3 - e_lat - e_long) for one step, rounded to 4 decimals."""
    e_lat = abs(float(acc[0]) - float(forecast[0]))
    e_long = abs(float(acc[1]) - float(forecast[1]))
    return round(max(0.0, 3.0 - e_lat - e_long), 4)


def episode_rewards(acc, forecasts, dt, lag=0.6):
    """Return one reward per step, read against the forecast made lag seconds earlier (None before it exists)."""
    n = lag_steps(dt, lag)
    acc = np.asarray(acc, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)

    if acc.ndim != 2 or acc.shape[1] != 2:
        raise ValueError("acc must have shape (T, 2)")
    T = acc.shape[0]
    if forecasts.ndim != 3 or forecasts.shape[0] != T or forecasts.shape[2] != 2:
        raise ValueError("forecasts must have shape (T, H, 2) with the same T as acc")
    if forecasts.shape[1] <= n:
        raise ValueError("forecast horizon H must be greater than n")

    return [
        None if t < n else step_reward(acc[t], forecasts[t - n, n])
        for t in range(T)
    ]

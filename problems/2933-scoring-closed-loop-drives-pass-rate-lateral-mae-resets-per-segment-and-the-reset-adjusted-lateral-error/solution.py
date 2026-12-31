import numpy as np


def _raw_mae(errors):
    errors = np.asarray(errors, dtype=float)
    if errors.size == 0:
        raise ValueError("errors must not be empty")
    return float(np.mean(np.abs(errors)))


def segment_mae(errors):
    """Mean absolute lateral error of one segment, rounded to 4 decimals."""
    return round(_raw_mae(errors), 4)


def reset_adjusted_error(lateral_mae, resets_per_segment):
    """Lateral MAE plus 3/26 m per average reset, rounded to 4 decimals."""
    if lateral_mae < 0 or resets_per_segment < 0:
        raise ValueError("inputs must be non-negative")
    return round(float(lateral_mae + 3 / 26 * resets_per_segment), 4)


def _metrics(segments):
    n = len(segments)
    mae = sum(_raw_mae(s["lat_errors"]) for s in segments) / n
    resets = sum(s["resets"] for s in segments) / n
    passed = sum(bool(s["passed"]) for s in segments) / n
    return {
        "segments": n,
        "pass_rate": round(float(passed), 4),
        "lateral_mae": round(float(mae), 4),
        "resets_per_segment": round(float(resets), 4),
        # computed from the unrounded values
        "reset_adjusted": reset_adjusted_error(mae, resets),
    }


def score_drives(segments):
    """Return {"overall": metrics, "by_type": {type: metrics}} with five metrics per group."""
    if len(segments) == 0:
        raise ValueError("segments must not be empty")

    groups = {}
    for s in segments:
        if s["resets"] < 0 or s["resets"] != int(s["resets"]):
            raise ValueError("resets must be a non-negative whole number")
        groups.setdefault(s["type"], []).append(s)

    return {
        "overall": _metrics(segments),
        # sorted to match the order in the expected output
        "by_type": {kind: _metrics(groups[kind]) for kind in sorted(groups)},
    }
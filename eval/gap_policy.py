"""Six-hour forecast routing. Inputs contain only observations available at issuance."""
import numpy as np
import pandas as pd


def route(history, predict_complete, model_cut, fallback_cut, *, allow_previous=False):
    """Rows are oldest to newest with one column per hour, including issuance."""
    x = history.to_numpy(dtype=float)
    if x.ndim != 2 or x.shape[1] != 24:
        raise ValueError("Require 24 hourly slots including issuance")
    valid = np.isfinite(x) & (x >= 0)
    full = valid.all(axis=1)
    current = ~full & valid[:, -1]
    previous = ~valid[:, -1] & valid[:, -2] & allow_previous
    value = np.full(len(x), np.nan)
    if full.any():
        value[full] = predict_complete(x[full])
        if not np.isfinite(value[full]).all():
            raise ValueError("Nonfinite model output")
    value[current] = x[current, -1]
    value[previous] = x[previous, -2]
    result = pd.DataFrame({
        "source": np.select([full, current, previous], ["model", "current", "previous"], "missing"),
        "prediction": value,
        "cut": np.where(full, model_cut, fallback_cut),
    }, index=history.index)
    result["alert"] = result.prediction.ge(result.cut).astype("boolean").mask(result.prediction.isna())
    return result

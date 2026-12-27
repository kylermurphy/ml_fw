"""Choose a perturbation scale by scoring forecasts at a range of scales."""
import warnings
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .scores import score_ensemble

_METRICS = ("crps", "spread_skill")


def _loss(scores: pd.DataFrame, metric: str) -> np.ndarray:
    """Return the value to minimize for each row of scores."""
    if metric == "crps":
        return scores["crps"].to_numpy()
    # The log treats a spread half as large and twice as large as equally bad.
    with np.errstate(divide="ignore"):
        return np.abs(np.log(scores["ratio"].to_numpy()))


def tune_scale(
    forecast: Callable[[float], np.ndarray],
    obs: np.ndarray,
    scales: Sequence[float],
    metric: str = "crps",
    holdout: float = 0.3,
    level: float = 0.9,
) -> dict:
    """
    Find the perturbation scale whose forecasts score best.

    Calls forecast once per scale, picks the best scale on the first part of
    the record and scores every scale again on the last part, which played no
    role in the choice.

    Parameters
    ----------
    forecast : callable
        Function that takes a scale and returns the forecast ensemble, with
        shape (n_ensemble, n_times). It usually perturbs the model inputs at
        that scale and runs the model on every member. Use the same random
        draws for every scale (for example with
        ml_fw.perturbed_input.rescale_ensemble), or sampling noise will blur
        the comparison.
    obs : np.ndarray
        Observations in time order with shape (n_times,). NaN marks a missing
        value.
    scales : sequence of float
        Scales to try, for example np.arange(0, 2.1, 0.25).
    metric : str, optional
        'crps' (default) picks the lowest mean fair CRPS. 'spread_skill'
        picks the spread-skill ratio closest to 1.
    holdout : float, optional
        Fraction of the record, at its end, kept out of the choice. 0 uses
        the whole record for tuning.
    level : float, optional
        Nominal level for the coverage column.

    Returns
    -------
    dict
        - best_scale: the chosen scale
        - metric: the metric used
        - tuning: DataFrame of scores on the tuning period, indexed by scale
        - holdout: the same for the held-out period, or None if holdout is 0

        The score columns are those of score_ensemble.

    Warns
    -----
    UserWarning
        If the best scale is the smallest or largest one tried, because the
        real optimum may lie outside the range.

    Notes
    -----
    The chosen scale makes the forecasts calibrated. It isn't a measurement
    of the input uncertainty: perturbing the inputs also has to make up for
    errors in the model itself, which pushes the scale up.
    """
    if metric not in _METRICS:
        raise ValueError(
            f"metric must be one of {list(_METRICS)}, got {metric!r}."
        )
    if not 0 <= holdout < 1:
        raise ValueError("holdout must be at least 0 and below 1.")
    scales = np.asarray(scales, dtype=float)
    if scales.ndim != 1 or len(scales) < 2:
        raise ValueError("scales must list at least 2 values.")
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("scales must be finite and not negative.")
    scales = np.unique(scales)
    if len(scales) < 2:
        raise ValueError("scales must list at least 2 different values.")
    obs = np.asarray(obs, dtype=float)
    if obs.ndim != 1:
        raise ValueError("obs must be a 1D array.")

    n_tuning = len(obs) - int(round(holdout * len(obs)))
    periods = {"tuning": slice(0, n_tuning)}
    if n_tuning < len(obs):
        periods["holdout"] = slice(n_tuning, None)
    for name, period in periods.items():
        if np.isnan(obs[period]).all():
            raise ValueError(f"The {name} period has no observations.")

    rows = {name: [] for name in periods}
    for scale in scales:
        ensemble = np.asarray(forecast(float(scale)), dtype=float)
        if ensemble.ndim != 2 or ensemble.shape[1] != len(obs):
            raise ValueError(
                "forecast must return an array with shape "
                f"(n_ensemble, {len(obs)}), got {ensemble.shape}."
            )
        for name, period in periods.items():
            rows[name].append(
                score_ensemble(ensemble[:, period], obs[period], level)
            )

    index = pd.Index(scales, name="scale")
    tables = {k: pd.DataFrame(v, index=index) for k, v in rows.items()}
    loss = _loss(tables["tuning"], metric)
    if np.isnan(loss).all():
        raise ValueError(f"{metric} is undefined at every scale.")
    best = int(np.nanargmin(loss))
    if best in (0, len(scales) - 1):
        side = "smallest" if best == 0 else "largest"
        warnings.warn(
            f"The best scale ({scales[best]:g}) is the {side} one tried. "
            "Try a wider range.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "best_scale": float(scales[best]),
        "metric": metric,
        "tuning": tables["tuning"],
        "holdout": tables.get("holdout"),
    }

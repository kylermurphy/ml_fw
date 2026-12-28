"""
Verification scores for ensemble forecasts.

Every function takes an ensemble with shape (n_ensemble, n_times) and
observations with shape (n_times,). Times where the observation is NaN are
left out of the scores.
"""
import warnings
from typing import Optional, Sequence

import numpy as np
from scipy.stats import chisquare


def _validate_forecast(
    ensemble: np.ndarray, obs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the ensemble, the observations and a mask of observed times."""
    ensemble = np.asarray(ensemble, dtype=float)
    obs = np.asarray(obs, dtype=float)
    if obs.ndim != 1:
        raise ValueError("obs must be a 1D array.")
    if ensemble.ndim != 2 or ensemble.shape[1] != len(obs):
        raise ValueError("ensemble must have shape (n_ensemble, len(obs)).")
    if ensemble.shape[0] < 2:
        raise ValueError("ensemble must have at least 2 members.")
    if not np.isfinite(ensemble).all():
        raise ValueError("ensemble must not contain NaN or infinite values.")
    if np.isinf(obs).any():
        raise ValueError("obs must not contain infinite values.")
    valid = ~np.isnan(obs)
    if not valid.any():
        raise ValueError("obs must contain at least one value that isn't NaN.")
    return ensemble, obs, valid


def fair_crps(ensemble: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """
    Compute the fair continuous ranked probability score at each time.

    The CRPS rewards ensembles that are both close to the observation and
    honest about their spread. Lower is better, in the units of obs. The fair
    version removes the bias of a finite ensemble, so scores from ensembles
    of different sizes can be compared.

    Parameters
    ----------
    ensemble : np.ndarray
        Forecast ensemble with shape (n_ensemble, n_times).
    obs : np.ndarray
        Observations with shape (n_times,). NaN marks a missing value.

    Returns
    -------
    np.ndarray
        Score at each time, NaN where obs is NaN. Average it with np.nanmean.

    Notes
    -----
    With m members x_i, the score is mean|x_i - obs| minus
    sum|x_i - x_j| / (2 m (m - 1)). Single values can be slightly negative.
    """
    ensemble, obs, _ = _validate_forecast(ensemble, obs)
    m = ensemble.shape[0]
    error = np.mean(np.abs(ensemble - obs), axis=0)
    # Sorting turns the sum over all pairs into a weighted sum over members.
    weights = 2 * np.arange(1, m + 1) - m - 1
    pair_sum = 2 * (weights @ np.sort(ensemble, axis=0))
    return error - pair_sum / (2 * m * (m - 1))


def _ranks(
    ensemble: np.ndarray, obs: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Count the members below each observation, breaking ties at random."""
    below = np.sum(ensemble < obs, axis=0)
    ties = np.sum(ensemble == obs, axis=0)
    return below + rng.integers(0, ties + 1)


def rank_histogram(
    ensemble: np.ndarray, obs: np.ndarray, seed: Optional[int] = None
) -> dict:
    """
    Count where the observations fall among the sorted ensemble members.

    A calibrated ensemble gives a flat histogram. A U shape means the
    ensemble is too narrow, a dome means it is too wide and a slope means it
    is biased.

    Parameters
    ----------
    ensemble : np.ndarray
        Forecast ensemble with shape (n_ensemble, n_times).
    obs : np.ndarray
        Observations with shape (n_times,). NaN marks a missing value.
    seed : int or None, optional
        Seed for breaking ties between members and observations.

    Returns
    -------
    dict
        - counts: observations at each rank, with shape (n_ensemble + 1,)
        - expected: count at each rank for a flat histogram
        - chi2: chi-squared statistic against a flat histogram
        - p_value: p-value of chi2

    Notes
    -----
    The p-value assumes independent times. Hourly or otherwise autocorrelated
    data break that assumption and make the p-value far too small, so look at
    the shape of the histogram first.
    """
    ensemble, obs, valid = _validate_forecast(ensemble, obs)
    rng = np.random.default_rng(seed)
    n_ranks = ensemble.shape[0] + 1
    ranks = _ranks(ensemble[:, valid], obs[valid], rng)
    counts = np.bincount(ranks, minlength=n_ranks)
    expected = len(ranks) / n_ranks
    if expected < 5:
        warnings.warn(
            f"Only {expected:.1f} observations are expected at each rank. "
            "The chi-squared test needs about 5 or more; use fewer members "
            "or more observations.",
            UserWarning,
            stacklevel=2,
        )
    test = chisquare(counts)
    return {
        "counts": counts,
        "expected": expected,
        "chi2": float(test.statistic),
        "p_value": float(test.pvalue),
    }


def pit_values(
    ensemble: np.ndarray, obs: np.ndarray, seed: Optional[int] = None
) -> np.ndarray:
    """
    Compute the randomized probability integral transform at each time.

    The PIT is the forecast probability of a value below the observation. It
    is uniform between 0 and 1 for a calibrated ensemble. It carries the same
    information as the rank histogram on a scale that doesn't depend on the
    ensemble size.

    Parameters
    ----------
    ensemble : np.ndarray
        Forecast ensemble with shape (n_ensemble, n_times).
    obs : np.ndarray
        Observations with shape (n_times,). NaN marks a missing value.
    seed : int or None, optional
        Seed for the random position of each value within its rank.

    Returns
    -------
    np.ndarray
        PIT value at each time, NaN where obs is NaN.
    """
    ensemble, obs, valid = _validate_forecast(ensemble, obs)
    rng = np.random.default_rng(seed)
    ranks = _ranks(ensemble[:, valid], obs[valid], rng)
    pit = np.full(len(obs), np.nan)
    pit[valid] = (ranks + rng.random(len(ranks))) / (ensemble.shape[0] + 1)
    return pit


def coverage(
    ensemble: np.ndarray,
    obs: np.ndarray,
    level: "float | Sequence[float]" = 0.9,
) -> "float | np.ndarray":
    """
    Compute how often observations fall inside the central interval.

    For a calibrated ensemble, the 90% interval holds the observation about
    90% of the time. A lower value means the ensemble is too narrow.

    Parameters
    ----------
    ensemble : np.ndarray
        Forecast ensemble with shape (n_ensemble, n_times).
    obs : np.ndarray
        Observations with shape (n_times,). NaN marks a missing value.
    level : float or sequence of float, optional
        Nominal coverage, between 0 and 1.

    Returns
    -------
    float or np.ndarray
        Fraction of observations inside the interval, one per level.

    Raises
    ------
    ValueError
        If a level is above (n_ensemble - 1) / (n_ensemble + 1), the widest
        interval that the ensemble's extremes can represent.
    """
    ensemble, obs, valid = _validate_forecast(ensemble, obs)
    levels = np.atleast_1d(np.asarray(level, dtype=float))
    if levels.ndim != 1 or not ((levels > 0) & (levels < 1)).all():
        raise ValueError("level must be between 0 and 1.")
    m = ensemble.shape[0]
    widest = (m - 1) / (m + 1)
    if levels.max() > widest + 1e-12:
        raise ValueError(
            f"{m} members can't represent a level above {widest:.3f}. "
            "Use a larger ensemble or a lower level."
        )
    tail = (1 - levels) / 2
    # The 'weibull' quantiles put equal probability between sorted members,
    # which gives the nominal coverage for a finite calibrated ensemble.
    members = ensemble[:, valid]
    low = np.quantile(members, tail, axis=0, method="weibull")
    high = np.quantile(members, 1 - tail, axis=0, method="weibull")
    inside = (obs[valid] >= low) & (obs[valid] <= high)
    fraction = inside.mean(axis=1)
    return float(fraction[0]) if np.ndim(level) == 0 else fraction


def spread_skill(ensemble: np.ndarray, obs: np.ndarray) -> dict:
    """
    Compare the ensemble spread with the error of the ensemble mean.

    Parameters
    ----------
    ensemble : np.ndarray
        Forecast ensemble with shape (n_ensemble, n_times).
    obs : np.ndarray
        Observations with shape (n_times,). NaN marks a missing value.

    Returns
    -------
    dict
        - spread: root-mean ensemble variance, multiplied by
          sqrt((n_ensemble + 1) / n_ensemble) for the finite ensemble size
        - rmse: root-mean-square error of the ensemble mean
        - ratio: spread / rmse. 1 is ideal, below 1 is too narrow and above 1
          is too wide
    """
    ensemble, obs, valid = _validate_forecast(ensemble, obs)
    members = ensemble[:, valid]
    m = members.shape[0]
    variance = np.mean(np.var(members, axis=0, ddof=1))
    spread = float(np.sqrt((m + 1) / m * variance))
    error = members.mean(axis=0) - obs[valid]
    rmse = float(np.sqrt(np.mean(error**2)))
    return {
        "spread": spread,
        "rmse": rmse,
        "ratio": spread / rmse if rmse > 0 else float("nan"),
    }


def score_ensemble(
    ensemble: np.ndarray, obs: np.ndarray, level: float = 0.9
) -> dict:
    """
    Summarize an ensemble forecast in one dict of numbers.

    Parameters
    ----------
    ensemble : np.ndarray
        Forecast ensemble with shape (n_ensemble, n_times).
    obs : np.ndarray
        Observations with shape (n_times,). NaN marks a missing value.
    level : float, optional
        Nominal level for the coverage.

    Returns
    -------
    dict
        Keys: crps (time mean of fair_crps), spread, rmse, ratio, coverage.
    """
    return {
        "crps": float(np.nanmean(fair_crps(ensemble, obs))),
        **spread_skill(ensemble, obs),
        "coverage": coverage(ensemble, obs, level),
    }

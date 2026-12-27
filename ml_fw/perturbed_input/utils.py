"""Shared constants and input validation."""
import numpy as np
from typing import Any

# Sorted tuple so error messages print in a consistent, readable order.
VALID_METHODS = ("auto", "block", "empirical", "gaussian", "kde")


def _validate_1d_array(array: Any, name: str) -> np.ndarray:
    """Validate and coerce input to a clean 1-D float NumPy array."""
    array = np.asarray(array, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array.")
    if len(array) < 10:
        raise ValueError(f"{name} must contain at least 10 values.")
    if np.isnan(array).any():
        raise ValueError(f"{name} must not contain NaN values.")
    return array


def _validate_array(array: Any, name: str) -> np.ndarray:
    """
    Validate and coerce input to a clean 2-D float NumPy array.

    The result has shape (n, n_series). A 1-D input of shape (n,) is promoted
    to (n, 1).
    """
    array = np.asarray(array, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    elif array.ndim != 2:
        raise ValueError(f"{name} must be a 1D or 2D array.")
    if array.shape[0] < 10:
        raise ValueError(f"{name} must contain at least 10 values.")
    if np.isnan(array).any():
        raise ValueError(f"{name} must not contain NaN values.")
    return array


def _validate_scale(scale: Any, n_series: int) -> np.ndarray:
    """Return the perturbation scale as an array with one value per series."""
    scales = np.asarray(scale, dtype=float)
    if scales.ndim == 0:
        scales = np.full(n_series, float(scales))
    elif scales.shape != (n_series,):
        raise ValueError(
            "scale must be one number or one number per series "
            f"({n_series} required, got shape {scales.shape})."
        )
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("scale must be finite and not negative.")
    return scales


def _validate_ensemble(
    y: np.ndarray, ensemble: Any, was_1d: bool
) -> np.ndarray:
    """
    Check an ensemble against the 2-D y it perturbs.

    Returns it with shape (n_ensemble, npts_y, n_series).
    """
    ensemble = np.asarray(ensemble, dtype=float)
    if was_1d and ensemble.ndim == 2:
        ensemble = ensemble[..., None]
    if ensemble.ndim != 3 or ensemble.shape[1:] != y.shape:
        raise ValueError(
            "ensemble must have shape (n_ensemble, n) for 1D y or "
            "(n_ensemble, npts_y, n_series) for 2D y."
        )
    return ensemble

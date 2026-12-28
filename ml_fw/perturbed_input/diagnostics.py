"""Residual statistics and sampling-method selection."""
import warnings
from typing import Sequence

import numpy as np
from scipy.stats import skew, kurtosis, shapiro, normaltest
from statsmodels.stats.diagnostic import acorr_ljungbox

from .utils import (
    _validate_1d_array,
    _validate_array,
    _validate_ensemble,
    _validate_scale,
)

_SHAPIRO_MAX_N = 5000


def _recommend_method(
    shapiro_pvalue: float,
    ljungbox_pvalue: float,
    skewness: float,
    kurtosis_value: float,
) -> str:
    """Recommend a residual sampling method based on diagnostic statistics."""
    normal = shapiro_pvalue > 0.05
    independent = ljungbox_pvalue > 0.05
    low_skew = abs(skewness) < 0.5
    low_kurtosis = abs(kurtosis_value) < 1
    high_skew = abs(skewness) >= 1
    high_kurtosis = abs(kurtosis_value) >= 3

    if not independent:
        return "block"
    if normal and low_skew and low_kurtosis:
        return "gaussian"
    if high_skew or high_kurtosis:
        return "kde"
    return "empirical"


def characterize_residuals(residuals: np.ndarray) -> dict:
    """
    Compute residual statistics and diagnostic tests.

    Parameters
    ----------
    residuals : np.ndarray
        Residual series from a fitted model.

    Returns
    -------
    dict
        Keys: mean, std, skewness, kurtosis, shapiro_pvalue, ljungbox_pvalue,
        recommended_method, block_length.

    Notes
    -----
    For series longer than 5000 samples, the D'Agostino-Pearson test replaces
    Shapiro-Wilk to avoid spurious normality rejection caused by excess
    statistical power at large n.
    """
    residuals = _validate_1d_array(residuals, "residuals")

    n = len(residuals)
    mean_value = float(np.mean(residuals))
    std_value = float(np.std(residuals, ddof=1))
    skewness = float(skew(residuals))
    kurtosis_value = float(kurtosis(residuals))

    if n > _SHAPIRO_MAX_N:
        warnings.warn(
            f"Residual length ({n}) exceeds {_SHAPIRO_MAX_N}. "
            "Switching from Shapiro-Wilk to D'Agostino-Pearson normality test "
            "to avoid spurious rejection for large samples.",
            UserWarning,
            stacklevel=2,
        )
        shapiro_pvalue = float(normaltest(residuals).pvalue)
    else:
        shapiro_pvalue = float(shapiro(residuals).pvalue)

    ljung_box_table = acorr_ljungbox(
        residuals, lags=[5, 10, 20], return_df=True
    )
    ljungbox_pvalue = float(ljung_box_table["lb_pvalue"].min())

    block_length = max(1, int(n ** (1 / 3)))

    recommended_method = _recommend_method(
        shapiro_pvalue=shapiro_pvalue,
        ljungbox_pvalue=ljungbox_pvalue,
        skewness=skewness,
        kurtosis_value=kurtosis_value,
    )

    return {
        "mean": mean_value,
        "std": std_value,
        "skewness": skewness,
        "kurtosis": kurtosis_value,
        "shapiro_pvalue": shapiro_pvalue,
        "ljungbox_pvalue": ljungbox_pvalue,
        "recommended_method": recommended_method,
        "block_length": block_length,
    }


def check_ensemble_spread(
    y: np.ndarray,
    ensemble: np.ndarray,
    fit: "dict | list[dict]",
    scale: "float | Sequence[float]" = 1.0,
) -> dict:
    """
    Compare an ensemble's perturbations with the residuals they came from.

    This is a self-consistency check: the standard deviation of
    ensemble - y should be close to scale times the standard deviation of the
    residuals. It says nothing about whether the scale gives good forecasts;
    see ml_fw.calibration for that.

    Parameters
    ----------
    y : np.ndarray
        The series that was perturbed, with shape (n,) or (npts_y, n_series).
    ensemble : np.ndarray
        Output of generate_perturbations for y.
    fit : dict or list of dict
        Result of fit_model for the series the residuals came from, one per
        series in column order.
    scale : float or sequence of float, optional
        Scale the ensemble was made with.

    Returns
    -------
    dict
        Arrays with one value per series:
        - expected_std: scale * std(residuals)
        - actual_std: std(ensemble - y) over all members and times
        - ratio: actual_std / expected_std (nan when expected_std is 0)
        - mean_shift: mean(ensemble - y)

    Notes
    -----
    A ratio slightly above 1 is normal with method='kde', because the kernel
    adds its own width to the residual distribution.
    """
    was_1d = np.asarray(y).ndim == 1
    y = _validate_array(y, "y")
    ensemble = _validate_ensemble(y, ensemble, was_1d)
    n_series = y.shape[1]
    scales = _validate_scale(scale, n_series)
    fits = [fit] if isinstance(fit, dict) else list(fit)
    if len(fits) != n_series:
        raise ValueError(
            "fit must supply one fit dict per series in y "
            f"({n_series} required, got {len(fits)})."
        )

    perturbations = ensemble - y
    residual_std = np.array([np.std(f["residuals"], ddof=1) for f in fits])
    expected_std = scales * residual_std
    actual_std = np.std(perturbations, axis=(0, 1), ddof=1)
    ratio = np.full(n_series, np.nan)
    np.divide(actual_std, expected_std, out=ratio, where=expected_std > 0)

    return {
        "expected_std": expected_std,
        "actual_std": actual_std,
        "ratio": ratio,
        "mean_shift": np.mean(perturbations, axis=(0, 1)),
    }

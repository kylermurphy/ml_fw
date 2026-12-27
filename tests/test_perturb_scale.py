"""Tests for the perturbation scale in ml_fw.perturbed_input."""
import numpy as np
import pytest

from ml_fw.perturbed_input import (
    check_ensemble_spread,
    generate_perturbations,
    rescale_ensemble,
)


def make_fit(n=400, sd=2.0, seed=0):
    """Return a series and a fit dict with known residuals (no ARIMA run)."""
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.normal(size=n))
    residuals = rng.normal(0, sd, n)
    return y, {
        "model": None,
        "fitted": y - residuals,
        "residuals": residuals,
        "order": (0, 0, 0),
        "seasonal_order": (0, 0, 0, 0),
        "aic": 0.0,
    }


@pytest.mark.parametrize("method", ["gaussian", "empirical", "kde", "block"])
def test_scale_multiplies_the_sampled_residuals(method):
    """Scale 1 is the default, and other scales reuse the same draws."""
    y, fit = make_fit()
    kwargs = dict(n_ensemble=8, method=method, fit=fit, seed=3)
    default = generate_perturbations(y, **kwargs)
    one = generate_perturbations(y, scale=1, **kwargs)
    half = generate_perturbations(y, scale=0.5, **kwargs)

    np.testing.assert_array_equal(default, one)
    np.testing.assert_allclose(half - y, 0.5 * (default - y), atol=1e-12)


def test_scale_zero_returns_y():
    """Every member should equal y at scale 0."""
    y, fit = make_fit()
    ensemble = generate_perturbations(y, n_ensemble=4, fit=fit, scale=0)
    np.testing.assert_array_equal(ensemble, np.tile(y, (4, 1)))


def test_rescale_matches_generating_at_that_scale():
    """Rescaling should equal regenerating with the same seed, in 1D and 2D."""
    y1, fit1 = make_fit(seed=1)
    y2, fit2 = make_fit(seed=2)
    y = np.column_stack([y1, y2])
    cases = [(y1, fit1, 1.7), (y, [fit1, fit2], [0.25, 3.0])]
    for series, fit, scale in cases:
        base = generate_perturbations(series, n_ensemble=5, fit=fit, seed=9)
        direct = generate_perturbations(
            series, n_ensemble=5, fit=fit, seed=9, scale=scale
        )
        rescaled = rescale_ensemble(series, base, scale)
        assert rescaled.shape == base.shape
        np.testing.assert_allclose(rescaled, direct, atol=1e-10)


def test_one_scale_per_series():
    """Each column should get its own scale."""
    y1, fit = make_fit()
    y = np.column_stack([y1, y1])
    ensemble = generate_perturbations(
        y, n_ensemble=5, method="block", fit=[fit, fit], scale=[1, 2], seed=0
    )
    np.testing.assert_allclose(
        ensemble[:, :, 1] - y1, 2 * (ensemble[:, :, 0] - y1), atol=1e-10
    )


@pytest.mark.parametrize("scale", [-1, np.nan, np.inf, [1, 2], []])
def test_invalid_scale_raises(scale):
    """Negative, non-finite or wrongly sized scales should be rejected."""
    y, fit = make_fit()
    with pytest.raises(ValueError, match="scale must be"):
        generate_perturbations(y, fit=fit, scale=scale)
    with pytest.raises(ValueError, match="scale must be"):
        rescale_ensemble(y, y[None, :], scale)


def test_rescale_rejects_mismatched_shapes():
    """The ensemble must belong to y."""
    y, _ = make_fit()
    with pytest.raises(ValueError, match="ensemble must have shape"):
        rescale_ensemble(y, np.zeros((5, len(y) - 1)), 1)


def test_check_ensemble_spread():
    """The spread should match its scale, and a wrong scale should show."""
    y, fit = make_fit(sd=2.0)
    ensemble = generate_perturbations(
        y, n_ensemble=100, method="gaussian", fit=fit, scale=1.5, seed=0
    )
    check = check_ensemble_spread(y, ensemble, fit, scale=1.5)
    assert check["expected_std"][0] == pytest.approx(3.0, rel=0.1)
    assert check["ratio"][0] == pytest.approx(1, abs=0.02)

    wrong = check_ensemble_spread(y, ensemble, fit, scale=1.0)
    assert wrong["ratio"][0] == pytest.approx(1.5, abs=0.03)
    flat = check_ensemble_spread(y, np.tile(y, (3, 1)), fit, scale=0)
    assert np.isnan(flat["ratio"][0]) and flat["actual_std"][0] == 0

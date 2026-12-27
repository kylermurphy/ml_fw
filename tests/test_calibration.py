"""Tests for ml_fw.calibration."""
import warnings

import numpy as np
import pytest

from ml_fw.calibration import (
    coverage,
    fair_crps,
    pit_values,
    rank_histogram,
    score_ensemble,
    spread_skill,
    tune_scale,
)


def make_forecast(width=1.0, n_ensemble=19, n_times=4000, seed=0):
    """Return an ensemble whose spread is width times the right one."""
    rng = np.random.default_rng(seed)
    center = np.sin(np.arange(n_times) / 50)
    obs = center + rng.normal(size=n_times)
    ensemble = center + width * rng.normal(size=(n_ensemble, n_times))
    return ensemble, obs


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def test_fair_crps_matches_the_definition():
    """The sorted formula should equal the sum over every pair of members."""
    ensemble, obs = make_forecast(n_ensemble=7, n_times=30)
    m = len(ensemble)
    error = np.abs(ensemble - obs).mean(axis=0)
    pairs = np.abs(ensemble[:, None] - ensemble[None, :]).sum(axis=(0, 1))
    expected = error - pairs / (2 * m * (m - 1))
    np.testing.assert_allclose(fair_crps(ensemble, obs), expected)


def test_fair_crps_does_not_depend_on_ensemble_size():
    """Small and large ensembles should score the known Gaussian value."""
    exact = 1 / np.sqrt(np.pi)  # expected CRPS of a perfect N(0, 1) forecast
    for n_ensemble in (3, 40):
        ensemble, obs = make_forecast(n_ensemble=n_ensemble, n_times=20000)
        assert fair_crps(ensemble, obs).mean() == pytest.approx(exact, 0.03)


def test_calibrated_ensemble_passes_every_check():
    """The right spread should look calibrated in every score."""
    ensemble, obs = make_forecast()
    assert rank_histogram(ensemble, obs)["p_value"] > 0.01
    pit = pit_values(ensemble, obs, seed=0)
    assert pit.min() >= 0 and pit.max() <= 1
    assert pit.mean() == pytest.approx(0.5, abs=0.02)
    assert pit.var() == pytest.approx(1 / 12, abs=0.005)
    np.testing.assert_allclose(
        coverage(ensemble, obs, [0.5, 0.9]), [0.5, 0.9], atol=0.03
    )
    assert spread_skill(ensemble, obs)["ratio"] == pytest.approx(1, abs=0.04)


@pytest.mark.parametrize("width", [0.5, 2.0])
def test_wrong_spread_is_flagged(width):
    """A narrow ensemble should give a U shape and a wide one a dome."""
    ensemble, obs = make_forecast(width=width)
    result = rank_histogram(ensemble, obs)
    counts = result["counts"]
    ends, middle = counts[[0, -1]].mean(), counts[8:12].mean()
    ratio = spread_skill(ensemble, obs)["ratio"]
    covered = coverage(ensemble, obs, 0.9)
    assert counts.sum() == len(obs)
    assert result["p_value"] < 1e-6
    if width < 1:
        assert ends > 2 * middle and ratio < 0.7 and covered < 0.8
    else:
        assert middle > 2 * ends and ratio > 1.5 and covered > 0.95


def test_ties_are_spread_over_the_ranks():
    """Members equal to the observation should not pile into one rank."""
    ensemble, obs = np.zeros((4, 5000)), np.zeros(5000)
    counts = rank_histogram(ensemble, obs, seed=0)["counts"]
    np.testing.assert_allclose(counts, 1000, rtol=0.15)


def test_missing_observations_are_skipped():
    """Scores with gaps should equal scores without those times."""
    ensemble, obs = make_forecast(n_times=500)
    gappy = obs.copy()
    gappy[::5] = np.nan
    keep = ~np.isnan(gappy)
    with_gaps = score_ensemble(ensemble, gappy)
    without = score_ensemble(ensemble[:, keep], obs[keep])
    assert with_gaps == pytest.approx(without)
    assert np.isnan(pit_values(ensemble, gappy)[~keep]).all()
    assert np.isnan(fair_crps(ensemble, gappy)[~keep]).all()
    assert rank_histogram(ensemble, gappy)["counts"].sum() == keep.sum()


def test_rank_histogram_warns_when_counts_are_small():
    """The chi-squared test needs enough observations at each rank."""
    ensemble, obs = make_forecast(n_times=50)
    with pytest.warns(UserWarning, match="chi-squared"):
        rank_histogram(ensemble, obs)


def test_invalid_scores_input_raises():
    """Bad shapes, sizes, values and levels should be rejected."""
    ensemble, obs = make_forecast(n_times=20)
    with pytest.raises(ValueError, match="ensemble must have shape"):
        fair_crps(ensemble[:, :-1], obs)
    with pytest.raises(ValueError, match="at least 2 members"):
        fair_crps(ensemble[:1], obs)
    with pytest.raises(ValueError, match="obs must be a 1D"):
        fair_crps(ensemble, obs[None, :])
    with pytest.raises(ValueError, match="at least one value"):
        fair_crps(ensemble, np.full(20, np.nan))
    broken = ensemble.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="must not contain NaN"):
        fair_crps(broken, obs)
    with pytest.raises(ValueError, match="between 0 and 1"):
        coverage(ensemble, obs, 1.0)
    with pytest.raises(ValueError, match="19 members can't represent"):
        coverage(ensemble, obs, 0.95)


# ---------------------------------------------------------------------------
# tune_scale
# ---------------------------------------------------------------------------

def make_problem(response, input_error, n_times=1500, seed=0):
    """Return forecast(scale) and obs for a model with noisy inputs."""
    rng = np.random.default_rng(seed)
    truth = np.zeros(n_times)
    steps = rng.normal(size=n_times)
    for i in range(1, n_times):
        truth[i] = 0.9 * truth[i - 1] + steps[i]
    measured = truth + input_error * rng.normal(size=n_times)
    noise = rng.normal(size=(40, n_times))
    return lambda s: response(measured + s * noise), response(truth)


@pytest.mark.parametrize("metric", ["crps", "spread_skill"])
@pytest.mark.parametrize(
    "response", [lambda x: 2 * x, lambda x: 10 * np.tanh(x / 1.5)],
    ids=["linear", "saturating"]
)
def test_tune_scale_recovers_a_known_scale(response, metric):
    """The best scale should match the true input error."""
    forecast, obs = make_problem(response, input_error=0.5)
    scales = np.arange(0, 1.6, 0.125)
    result = tune_scale(forecast, obs, scales, metric=metric)
    assert result["best_scale"] == pytest.approx(0.5, abs=0.13)
    held_out = result["holdout"].loc[result["best_scale"]]
    assert held_out["ratio"] == pytest.approx(1, abs=0.15)
    assert list(result["tuning"].index) == list(scales)


def test_tune_scale_ignores_the_holdout_when_choosing():
    """Changing the held-out observations should not change the choice."""
    forecast, obs = make_problem(lambda x: x, input_error=0.5, n_times=1000)
    scales = [0.25, 0.5, 0.75, 1.0]
    first = tune_scale(forecast, obs, scales, holdout=0.4)
    changed = obs.copy()
    changed[600:] += 50
    second = tune_scale(forecast, changed, scales, holdout=0.4)
    assert first["best_scale"] == second["best_scale"]
    assert first["tuning"].equals(second["tuning"])
    assert not first["holdout"].equals(second["holdout"])


def test_tune_scale_is_repeatable_and_sorts_scales():
    """The same forecast should give the same answer in any scale order."""
    forecast, obs = make_problem(lambda x: x, input_error=0.5, n_times=400)
    first = tune_scale(forecast, obs, [0.25, 0.5, 1.0], holdout=0)
    second = tune_scale(forecast, obs, [1.0, 0.25, 0.5, 0.5], holdout=0)
    assert first["best_scale"] == second["best_scale"]
    assert first["tuning"].equals(second["tuning"])
    assert first["holdout"] is None


@pytest.mark.parametrize(
    "scales, side", [([0.05, 0.1, 0.2], "largest"), ([1, 2, 3], "smallest")]
)
def test_tune_scale_warns_at_the_edge(scales, side):
    """An optimum at the end of the range should be reported."""
    forecast, obs = make_problem(lambda x: x, input_error=0.5)
    with pytest.warns(UserWarning, match=f"is the {side} one tried"):
        tune_scale(forecast, obs, scales)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tune_scale(forecast, obs, [0.1, 0.5, 2.0])


def test_tune_scale_rejects_bad_input():
    """Bad settings and forecast shapes should be rejected."""
    forecast, obs = make_problem(lambda x: x, 0.5, n_times=100)
    with pytest.raises(ValueError, match="metric must be"):
        tune_scale(forecast, obs, [0, 1], metric="rmse")
    with pytest.raises(ValueError, match="holdout must be"):
        tune_scale(forecast, obs, [0, 1], holdout=1)
    for scales in ([1], [1, 1], [-1, 1], [0, np.nan]):
        with pytest.raises(ValueError, match="scales must"):
            tune_scale(forecast, obs, scales)
    with pytest.raises(ValueError, match="forecast must return"):
        tune_scale(lambda s: forecast(s).T, obs, [0, 1])
    gappy = obs.copy()
    gappy[70:] = np.nan
    with pytest.raises(ValueError, match="holdout period has no"):
        tune_scale(forecast, gappy, [0, 1])

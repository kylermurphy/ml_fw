# Ensemble Calibration

Scores an ensemble forecast against observations, and finds the input perturbation scale that gives the best-calibrated forecasts.

An ensemble is calibrated when its spread matches its real errors: the 90% interval should hold the observation about 90% of the time. `ml_fw.perturbed_input` sizes its perturbations from ARIMA residuals, and nothing guarantees that this size gives calibrated forecasts. `tune_scale` finds the size that does.

---

## Quick start

```python
import numpy as np
from ml_fw.calibration import tune_scale
from ml_fw.perturbed_input import generate_perturbations, rescale_ensemble

# driver: 1-D model input, obs: observed target at the same times
ensemble = generate_perturbations(driver, n_ensemble=39, seed=42)

def forecast(scale):
    """Return the forecast ensemble, shape (n_ensemble, n_times)."""
    inputs = rescale_ensemble(driver, ensemble, scale)
    return model.predict(inputs.reshape(-1, 1)).reshape(inputs.shape)

result = tune_scale(forecast, obs, scales=np.arange(0, 2.1, 0.25))
result["best_scale"]   # the chosen scale
result["holdout"]      # scores of every scale on data not used to choose it
```

`forecast` is the only link to your model, so any model works: scikit-learn, a neural network or a physics code. If the model uses lagged or several inputs, build them inside `forecast`.

To use the result, pass it to `generate_perturbations(..., scale=result["best_scale"])`.

---

## Worked example

[`examples/example_tune_scale.py`](examples/example_tune_scale.py) runs the whole workflow on simulated solar wind data, where the true answer is known. A gradient-boosting model forecasts activity from a speed measured with a 20 km/s error.

```bash
python ml_fw/calibration/examples/example_tune_scale.py
```

```
Perturbation size at scale 1: 36.0 km/s (1.00 of the ARIMA residuals)
Best scale: 0.6, or 21.6 km/s (true measurement error: 20 km/s)

Held-out scores:
        crps  spread   rmse  ratio  coverage
scale
0.6    0.276   0.562  0.536  1.049     0.867
1.0    0.298   0.900  0.549  1.638     0.953
```

![Left: mean CRPS against perturbation scale, lowest at 0.6. Middle: dome-shaped rank histogram at scale 1. Right: nearly flat rank histogram at scale 0.6.](../../docs/images/tune_scale.png)

At scale 1 the rank histogram is dome-shaped: the ensemble is too wide. At the tuned scale it is nearly flat. The tall last bar that remains comes from errors in the model, which no perturbation scale can remove.

---

## Scores

Every function takes `ensemble` with shape `(n_ensemble, n_times)` and `obs` with shape `(n_times,)`. Times where `obs` is NaN are skipped. NaN in the ensemble is an error.

| Function | Returns | Calibrated value |
|---|---|---|
| `fair_crps` | Score at each time, in the units of `obs`. Rewards accuracy and honest spread | Lower is better |
| `rank_histogram` | `counts`, `expected`, `chi2`, `p_value` | Flat counts |
| `pit_values` | Probability integral transform at each time | Uniform between 0 and 1 |
| `coverage` | Fraction of observations inside the central interval | Equal to `level` |
| `spread_skill` | `spread`, `rmse`, `ratio` | `ratio` of 1 |
| `score_ensemble` | `crps`, `spread`, `rmse`, `ratio` and `coverage` in one dict | |

**Reading a rank histogram:** a U shape means the ensemble is too narrow, a dome means it is too wide, and a slope means it is biased.

**Ensemble size:** `fair_crps`, `coverage` and `spread_skill` all correct for a finite number of members. `m` members can represent an interval of at most `(m - 1) / (m + 1)`, so a 90% interval needs at least 19 members.

---

## `tune_scale`

```python
tune_scale(forecast, obs, scales, metric="crps", holdout=0.3, level=0.9)
```

| Parameter | Description |
|---|---|
| `forecast` | Function that takes a scale and returns the forecast ensemble |
| `obs` | Observations in time order |
| `scales` | Scales to try. The model runs once per scale |
| `metric` | `'crps'` (lowest mean fair CRPS) or `'spread_skill'` (ratio closest to 1) |
| `holdout` | Fraction at the end of the record that is scored but not used to choose. 0 turns it off |
| `level` | Nominal level for the `coverage` column |

It returns a dict with `best_scale`, `metric`, and two DataFrames of scores indexed by scale: `tuning` and `holdout`. It warns when the best scale is the smallest or largest one tried.

---

## Limits

- **The tuned scale isn't a measurement of input uncertainty.** Perturbing the inputs also has to make up for errors in the model, which pushes the scale up. Report it as the scale that calibrates the forecasts.
- **The chi-squared p-value assumes independent times.** Hourly data are autocorrelated, so the p-value comes out far too small. Look at the shape of the histogram first.
- **Reuse the random draws.** Rescale one ensemble, as above, instead of generating a new one at each scale. Otherwise sampling noise blurs the comparison.
- **One scale at a time.** For several drivers, `tune_scale` searches a common multiplier. `rescale_ensemble` accepts one scale per series, so `forecast` can apply fixed ratios between them.

---

## References

- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *Quarterly Journal of the Royal Meteorological Society*, 140, 1917–1923.
- Fortin, V., et al. (2014). Why should ensemble spread match the RMSE of the ensemble mean? *Journal of Hydrometeorology*, 15, 1708–1713.
- Hamill, T. M. (2001). Interpretation of rank histograms for verifying ensemble forecasts. *Monthly Weather Review*, 129, 550–560.

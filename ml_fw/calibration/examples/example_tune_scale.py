"""
Tune the size of input perturbations for a machine-learning forecast.

All data here are simulated, so that the right answer is known. A model
forecasts geomagnetic activity from a solar wind driver that is measured with
error. The example:

1. trains a model on the first part of the record;
2. perturbs the driver over the rest of it with generate_perturbations;
3. searches for the scale that gives calibrated forecasts with tune_scale;
4. checks the result on held-out data and plots it.

Run it with: python example_tune_scale.py
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ml_fw.calibration import rank_histogram, tune_scale
from ml_fw.perturbed_input import (
    check_ensemble_spread,
    fit_model,
    generate_perturbations,
    rescale_ensemble,
)

INPUT_ERROR = 20.0  # km/s, measurement error of the simulated driver
N_TRAIN = 3000
N_ENSEMBLE = 39


def simulate(n, rng):
    """Return a measured solar wind speed and the activity it drives."""
    speed = np.full(n, 450.0)
    for i in range(1, n):
        speed[i] = 450 + 0.95 * (speed[i - 1] - 450) + rng.normal(0, 25)
    activity = 5 + 4 * np.tanh((speed - 500) / 100)
    measured = speed + rng.normal(0, INPUT_ERROR, n)
    return measured, activity


def run_model(model, driver):
    """Run the model on every member of a (n_ensemble, n_times) driver."""
    return model.predict(driver.reshape(-1, 1)).reshape(driver.shape)


def plot_result(result, before, after):
    """Plot the scale search and the rank histograms before and after."""
    blue, orange, gray = "#257de0", "#d95f0e", "#666666"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    best = result["best_scale"]

    table = result["tuning"]
    axes[0].plot(table.index, table["crps"], color=blue, lw=2)
    axes[0].plot(best, table.loc[best, "crps"], "o", color=blue, ms=8)
    axes[0].annotate(
        f"Best scale: {best:g}", (best, table.loc[best, "crps"]),
        xytext=(0, 40), textcoords="offset points", ha="center",
    )
    axes[0].set(
        title="Scale search (tuning period)",
        xlabel="Perturbation scale", ylabel="Mean fair CRPS (lower is better)",
    )

    top = 1.25 * max(before["counts"].max(), after["counts"].max())
    panels = [("Held-out ranks at scale 1", before, orange),
              (f"Held-out ranks at scale {best:g}", after, blue)]
    for ax, (title, histogram, color) in zip(axes[1:], panels):
        counts = histogram["counts"]
        ax.bar(np.arange(len(counts)), counts, color=color, width=0.8)
        ax.axhline(histogram["expected"], color=gray, lw=1, ls="--")
        ax.text(
            0.98, 0.97, "Dashed line: perfectly calibrated", color=gray,
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
        )
        ax.set(title=title, xlabel="Rank of the observation",
               ylabel="Number of times", ylim=(0, top))

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def main():
    """Run the example and return the figure."""
    rng = np.random.default_rng(7)
    measured, activity = simulate(6000, rng)

    # 1. Train on the first part of the record.
    model = HistGradientBoostingRegressor(random_state=0)
    model.fit(measured[:N_TRAIN, None], activity[:N_TRAIN])
    driver, obs = measured[N_TRAIN:], activity[N_TRAIN:]

    # 2. Perturb the driver once, at scale 1. Small search limits keep the
    #    ARIMA fit fast.
    fit = fit_model(
        driver,
        auto_arima_kwargs={"start_p": 1, "start_q": 1, "max_p": 2, "max_q": 2},
    )
    ensemble = generate_perturbations(
        driver, n_ensemble=N_ENSEMBLE, fit=fit, method="gaussian", seed=42
    )
    check = check_ensemble_spread(driver, ensemble, fit)
    print(f"Perturbation size at scale 1: {check['actual_std'][0]:.1f} km/s "
          f"({check['ratio'][0]:.2f} of the ARIMA residuals)")

    # 3. Search. Rescaling reuses the same random draws at every scale.
    def forecast(scale):
        return run_model(model, rescale_ensemble(driver, ensemble, scale))

    result = tune_scale(forecast, obs, scales=np.arange(0, 1.6, 0.1))
    best = result["best_scale"]
    print(f"Best scale: {best:g}, or {best * check['actual_std'][0]:.1f} km/s "
          f"(true measurement error: {INPUT_ERROR:g} km/s)")

    # 4. Compare scale 1 with the tuned scale on the held-out period.
    print("\nHeld-out scores:")
    print(result["holdout"].loc[[best, 1.0]].round(3).to_string())
    held_out = slice(len(obs) - round(0.3 * len(obs)), None)
    before, after = (
        rank_histogram(forecast(s)[:, held_out], obs[held_out], seed=0)
        for s in (1.0, best)
    )
    return plot_result(result, before, after)


if __name__ == "__main__":
    main()
    plt.show()

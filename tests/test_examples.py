"""Run the calibration example, so that it can't go stale."""
import re
import runpy
from pathlib import Path

import matplotlib

import ml_fw

EXAMPLE = "calibration/examples/example_tune_scale.py"


def test_tune_scale_example(capsys):
    """The example should run and recover the simulated input error."""
    matplotlib.use("Agg")
    path = Path(ml_fw.__file__).parent / EXAMPLE
    if not path.exists():  # examples may be left out of an installed copy
        path = Path(__file__).parents[1] / "ml_fw" / EXAMPLE
    figure = runpy.run_path(str(path))["main"]()
    assert len(figure.axes) == 3
    best = re.search(r"Best scale: ([\d.]+)", capsys.readouterr().out)
    assert 0.4 <= float(best[1]) <= 0.8

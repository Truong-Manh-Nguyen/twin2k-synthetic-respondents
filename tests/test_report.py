import pandas as pd
import pytest

pytest.importorskip("matplotlib")
from scr.report import failure_log, sensitivity, write_all          # noqa: E402
from test_estimation import _res                                      # noqa: E402


def test_write_all_tables_figures(tmp_path):
    out = write_all(_res(), tmp_path, "SYNTHETIC TEST", ["m"])
    for f in ("table_overall.csv", "table_by_product.csv", "failure_log.csv", "fig_delta_by_n.png", "fig_per_product.png"):
        assert (tmp_path / f).stat().st_size > 0
    assert out["label"] == "SYNTHETIC TEST"


def test_failure_log_and_sensitivity():
    fl = failure_log({"failures_by_method": {"ai_only_B0": 2}},
                     pd.DataFrame({"K": [10, 10], "valid_profiles": [9, 10], "copies_excluded": [1, 0]}))
    assert fl.set_index("kind")["count"].to_dict() == {"nonfinite_estimate": 2, "invalid_profiles": 1, "copies_excluded": 1}
    a = pd.DataFrame({"method": ["m"], "n": [5], "d_se": [0.1]})
    s = sensitivity({"uniform": a, "empirical_dev": a.assign(d_se=0.2)}, ["m"])
    assert list(s.columns) == ["method", "n", "d_se[uniform]", "d_se[empirical_dev]"]

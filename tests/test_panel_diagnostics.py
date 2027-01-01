import math

import pandas as pd
import pytest

from fictional_panel import make_fictional_panel
from mutual_fund_ml.panel_diagnostics import format_panel_diagnostics, run_panel_diagnostics


def _panel(rows):
    return pd.DataFrame(rows, columns=["Scheme Name", "TS_Month End", "Category", "Average"])


def test_month_effect_r2_is_one_when_all_schemes_match_within_month():
    df = _panel(
        [
            ("A", 202401, "Flexi", 1.0),
            ("B", 202401, "Large", 1.0),
            ("A", 202402, "Flexi", 3.0),
            ("B", 202402, "Large", 3.0),
        ]
    )
    results = run_panel_diagnostics(df)

    assert results["models"]["month_fe"]["r2"] == pytest.approx(1.0)
    assert results["models"]["scheme_fe"]["r2"] == pytest.approx(0.0)
    assert results["models"]["month_scheme_fe"]["r2"] == pytest.approx(1.0)
    assert results["partial_r2"]["month_given_scheme"] == pytest.approx(1.0)


def test_scheme_effect_r2_is_one_when_schemes_are_stable_and_months_do_nothing():
    df = _panel(
        [
            ("A", 202401, "Flexi", 1.0),
            ("B", 202401, "Large", 3.0),
            ("A", 202402, "Flexi", 1.0),
            ("B", 202402, "Large", 3.0),
        ]
    )
    results = run_panel_diagnostics(df)

    assert results["models"]["scheme_fe"]["r2"] == pytest.approx(1.0)
    assert results["models"]["month_fe"]["r2"] == pytest.approx(0.0)
    assert results["partial_r2"]["scheme_given_month"] == pytest.approx(1.0)


def test_combined_model_handles_joint_month_and_scheme_effects():
    df = _panel(
        [
            ("A", 202401, "Flexi", 0.0),
            ("B", 202401, "Large", 1.0),
            ("A", 202402, "Flexi", 2.0),
            ("B", 202402, "Large", 3.0),
        ]
    )
    results = run_panel_diagnostics(df)

    assert results["models"]["month_scheme_fe"]["r2"] == pytest.approx(1.0)
    assert 0.0 < results["models"]["month_fe"]["r2"] < 1.0
    assert 0.0 < results["models"]["scheme_fe"]["r2"] < 1.0
    assert results["partial_r2"]["month_given_scheme"] > 0.0
    assert results["partial_r2"]["scheme_given_month"] > 0.0


def test_unbalanced_panel_and_nested_category_are_reported():
    df = _panel(
        [
            ("A", 202401, "Flexi", 1.0),
            ("A", 202402, "Flexi", 2.0),
            ("B", 202401, "Large", 3.0),
        ]
    )
    results = run_panel_diagnostics(df)

    assert results["panel_status"] == "Unbalanced"
    assert results["category_nested_within_scheme"] is True
    assert results["num_schemes"] == 2
    assert results["num_periods"] == 2


def test_duplicate_scheme_month_keys_fail_validation():
    df = _panel(
        [
            ("A", 202401, "Flexi", 1.0),
            ("A", 202401, "Flexi", 1.5),
        ]
    )

    with pytest.raises(ValueError, match="unique Scheme Name \\+ TS_Month End"):
        run_panel_diagnostics(df)


def test_percentage_vs_decimal_scaling_changes_ss_not_r2():
    decimal_df = _panel(
        [
            ("A", 202401, "Flexi", 0.01),
            ("B", 202401, "Large", 0.01),
            ("A", 202402, "Flexi", 0.03),
            ("B", 202402, "Large", 0.03),
        ]
    )
    percent_df = decimal_df.copy()
    percent_df["Average"] = percent_df["Average"] * 100.0

    decimal_results = run_panel_diagnostics(decimal_df)
    percent_results = run_panel_diagnostics(percent_df)

    assert percent_results["models"]["month_fe"]["r2"] == pytest.approx(decimal_results["models"]["month_fe"]["r2"])
    assert percent_results["weighted_decomposition"]["total_ss"] == pytest.approx(
        decimal_results["weighted_decomposition"]["total_ss"] * 10000.0
    )
    assert percent_results["overall_std"] == pytest.approx(decimal_results["overall_std"] * 100.0)


def test_between_and_within_scheme_shares_are_additive_only_for_that_decomposition():
    df = _panel(
        [
            ("A", 202401, "Flexi", 1.0),
            ("A", 202402, "Flexi", 2.0),
            ("B", 202401, "Large", 3.0),
            ("B", 202402, "Large", 4.0),
        ]
    )
    results = run_panel_diagnostics(df)
    decomposition = results["weighted_decomposition"]

    total_share = decomposition["between_scheme_share"] + decomposition["within_scheme_share"]
    assert math.isclose(total_share, 1.0, rel_tol=1e-9)


def test_report_states_model_fit_and_warns_against_adding_shares():
    df = _panel(
        [
            ("A", 202401, "Flexi", 1.0),
            ("A", 202402, "Flexi", 2.5),
            ("B", 202401, "Large", 3.0),
            ("B", 202402, "Large", 4.0),
        ]
    )
    report = format_panel_diagnostics(run_panel_diagnostics(df))

    assert "B. Month fixed effects" in report
    assert "not mutually additive shares" in report
    assert "Variance of Month Means" not in report


def test_fictional_panel_is_driven_by_its_simulated_market():
    results = run_panel_diagnostics(make_fictional_panel([]))

    assert results["panel_status"] == "Unbalanced"
    assert results["models"]["month_fe"]["r2"] > 0.6
    assert results["models"]["scheme_fe"]["r2"] < 0.1

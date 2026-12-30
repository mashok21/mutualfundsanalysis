import pandas as pd
import pytest

import run_pipeline
from conftest import build_fictional_project, use_project_root
from fictional_panel import FUND_WITH_GAP
from mutual_fund_ml.config import load_config
from mutual_fund_ml.feature_engineering import remove_leakage_features
from panel_checks import (
    check_adjacent_months,
    check_chronological,
    check_no_copy_of_target,
    check_no_return_derived_columns,
    check_splits_disjoint,
)

MODES = ["explanatory", "forecasting"]


# --- The pipeline's output respects each safeguard -------------------------

@pytest.mark.parametrize("mode", MODES)
def test_no_leakage_features_in_processed_data(project, mode):
    df = project.processed(mode)
    check_no_return_derived_columns(df)
    check_no_copy_of_target(df)


@pytest.mark.parametrize("mode", MODES)
def test_split_disjointness(project, mode):
    check_splits_disjoint(project.processed(mode))


def test_chronological_split_ordering(project):
    split = project.config["parameters"]["chronological_split"]
    check_chronological(project.processed("forecasting"), split["train_end"], split["val_end"])


def test_forecasting_adjacent_months(project):
    check_adjacent_months(project.processed("forecasting"))


def test_month_before_a_gap_is_dropped(fictional_project):
    """August 2023 is missing for this fund, so July 2023 has no valid target."""
    df = fictional_project.processed("forecasting")
    months = set(df.loc[df["Scheme Name"] == FUND_WITH_GAP, "TS_Month End"])
    assert 202307 not in months
    assert {202306, 202309} <= months


def test_no_target_in_preprocessing_inputs():
    schema = load_config()["schema"]
    active = remove_leakage_features(schema["pca_variables"], schema["excluded_from_modeling"])
    assert schema["target_col"] not in active


# --- Each safeguard catches a deliberate violation --------------------------

def test_leak_through_the_pipeline_is_caught(tmp_path):
    """Allows Sharpe through the config, runs the pipeline and expects the check to fail."""
    def allow_sharpe(config):
        config["schema"]["excluded_from_modeling"].remove("Sharpe")

    leaky = build_fictional_project(tmp_path / "leaky", allow_sharpe)
    with pytest.raises(AssertionError, match="Sharpe"):
        check_no_return_derived_columns(leaky.processed("explanatory"))


def test_renamed_target_is_caught(fictional_project):
    df = fictional_project.processed("explanatory")
    df["harmless_name"] = df["target"] * 2 + 1
    with pytest.raises(AssertionError, match="harmless_name"):
        check_no_copy_of_target(df)


def test_row_in_two_splits_is_caught(fictional_project):
    df = fictional_project.processed("explanatory")
    copied = df[df["split"] == "train"].head(1).assign(split="test")
    with pytest.raises(AssertionError, match="more than one split"):
        check_splits_disjoint(pd.concat([df, copied]))


def test_holdout_row_in_training_is_caught(fictional_project):
    df = fictional_project.processed("forecasting")
    df.loc[df.index[df["split"] == "test"][0], "split"] = "train"
    split = fictional_project.config["parameters"]["chronological_split"]
    with pytest.raises(AssertionError, match="after train_end"):
        check_chronological(df, split["train_end"], split["val_end"])


def test_non_adjacent_target_is_caught(fictional_project):
    df = fictional_project.processed("forecasting")
    df.loc[0, "target_month"] = df.loc[0, "TS_Month End"] + 100
    with pytest.raises(AssertionError, match="next calendar month"):
        check_adjacent_months(df)


# --- The full pipeline runs without the legacy spreadsheet -------------------

@pytest.mark.parametrize("mode", MODES)
def test_legacy_spreadsheet_is_optional(fictional_project, mode):
    assert not list(fictional_project.root.rglob("PCA_K-Means-Cluster.xlsx"))
    with use_project_root(fictional_project.root):
        run_pipeline.run_model(mode)
    outputs = fictional_project.root / fictional_project.config["paths"]["output_dir"]
    assert list(outputs.rglob(f"model_comparison*{mode}.csv"))

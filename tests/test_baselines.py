"""Checks the validation-stage baselines against figures worked out separately here."""
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import RandomizedSearchCV

import run_ensemble_validation
import run_pipeline
from conftest import use_project_root
from fictional_panel import LATE_FUND


def month_before(yyyymm):
    return yyyymm - 1 if yyyymm % 100 > 1 else yyyymm - 89


@pytest.fixture(scope="module")
def modelled_project(fictional_project):
    with use_project_root(fictional_project.root):
        run_pipeline.run_model("forecasting")
    return fictional_project


@pytest.fixture(scope="module")
def expected(modelled_project):
    """Rebuilds both baselines row by row from the raw fictional panel."""
    raw = modelled_project.raw()
    split = modelled_project.config["parameters"]["chronological_split"]
    actual = {(r[0], r[1]): r[2] for r in raw[["Scheme Name", "TS_Month End", "Average"]].itertuples(index=False)}

    rows = [(fund, month, actual[(fund, month_before(month))], value)
            for (fund, month), value in actual.items() if (fund, month_before(month)) in actual]
    df = pd.DataFrame(rows, columns=["fund", "target_month", "previous", "target"])
    train = df[df["target_month"] <= split["train_end"]]
    val = df[(df["target_month"] > split["train_end"]) & (df["target_month"] <= split["val_end"])]

    fund_means = {fund: group["target"].mean() for fund, group in train.groupby("fund")}
    fund_mean = val["fund"].map(lambda f: fund_means.get(f, train["target"].mean()))
    return {
        "previous_mae": np.abs(val["target"] - val["previous"]).mean(),
        "fund_mean_mae": np.abs(val["target"] - fund_mean).mean(),
        "unseen_previous_mae": np.abs(val["target"] - val["previous"])[val["fund"] == LATE_FUND].mean(),
    }


@pytest.mark.parametrize("model, key", [
    ("Previous-Month Baseline", "previous_mae"),
    ("Scheme Hist-Mean Baseline", "fund_mean_mae"),
])
def test_pipeline_baseline(modelled_project, expected, model, key):
    folder = modelled_project.root / modelled_project.config["paths"]["output_dir"]
    table = pd.read_csv(next(folder.rglob("model_comparison_initial_forecasting.csv"))).set_index("Model")
    assert table.loc[model, "MAE_Val"] == pytest.approx(expected[key])


def test_ensemble_report_baselines(modelled_project, expected, monkeypatch):
    """One tuning candidate is enough, because the baselines do not depend on tuning."""
    monkeypatch.setattr(run_ensemble_validation, "RandomizedSearchCV",
                        lambda *args, **kwargs: RandomizedSearchCV(*args, **{**kwargs, "n_iter": 1}))
    with use_project_root(modelled_project.root):
        run_ensemble_validation.main()
    folder = modelled_project.root / modelled_project.config["paths"]["output_dir"]
    report = next(folder.rglob("ensemble_validation_results.txt")).read_text(encoding="utf-8")

    overall = re.search(r"Previous-Month Persistence\s+\|\s+([\d.]+)", report)
    unseen = re.search(r"UNSEEN SCHEMES.*?Persistence Baseline: MAE=([\d.]+)", report, re.S)
    assert float(overall[1]) == pytest.approx(expected["previous_mae"], abs=1e-4)
    assert float(unseen[1]) == pytest.approx(expected["unseen_previous_mae"], abs=1e-4)


def test_scheme_mean_does_not_depend_on_row_order():
    from mutual_fund_ml.baselines import scheme_mean_returns

    train = pd.DataFrame({"Scheme Name": ["A", "B", "A", "B"], "target": [1.0, 10.0, 3.0, 30.0]})
    rows = pd.DataFrame({"Scheme Name": ["B", "A", "New fund"]})
    for order in ([0, 1, 2, 3], [3, 0, 2, 1]):
        assert scheme_mean_returns(train.iloc[order], rows).tolist() == [20.0, 2.0, 11.0]

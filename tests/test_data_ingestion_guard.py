import ast
import re
from pathlib import Path

import pandas as pd
import pytest

from conftest import use_project_root
from mutual_fund_ml.config import load_config
from mutual_fund_ml.data_loading import load_raw_data
from panel_checks import check_unique_panel_key


def test_raw_file_immutability(project):
    """Loading must not change the raw file, and nor must the fictional pipeline run."""
    before = project.raw_hash() if project.is_local else project.original_hash
    with use_project_root(project.root):
        load_raw_data()
    assert project.raw_hash() == before, "The raw data file was modified"


def test_panel_key_uniqueness(project):
    """Each fund has at most one row per month."""
    check_unique_panel_key(project.raw())


def test_duplicate_fund_month_is_caught(fictional_project):
    df = fictional_project.raw()
    with pytest.raises(AssertionError, match="duplicate fund-month"):
        check_unique_panel_key(pd.concat([df, df.head(1)]))


def test_forecasting_holdout_never_fit():
    """
    Statically guards the frozen January-April 2026 forecasting holdout.

    Verifies, via source-code analysis of run_final_evaluation.py, that the
    holdout-derived variables (test_mask / df_test / X_test / y_test) are
    never passed into a `.fit(...)` call - i.e. the frozen holdout is only
    ever used for `.predict()`, never for training or retuning.

    This test performs static analysis only; it does not execute
    run_final_evaluation.py, which is intentionally never run outside a
    deliberate, locked final-evaluation event.
    """
    script_path = Path(__file__).resolve().parent.parent / "run_final_evaluation.py"
    assert script_path.exists(), "run_final_evaluation.py is missing - cannot verify the holdout guard!"

    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    holdout_identifiers = {"test_mask", "df_test", "X_test", "y_test"}

    violations = []
    for node in ast.walk(tree):
        is_fit_call = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "fit"
        )
        if not is_fit_call:
            continue

        referenced_names = set()
        for arg in list(node.args) + [kw.value for kw in node.keywords]:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Name):
                    referenced_names.add(sub.id)

        if referenced_names & holdout_identifiers:
            violations.append(sorted(referenced_names & holdout_identifiers))

    assert not violations, (
        f"Holdout-derived variable(s) passed into a .fit() call in run_final_evaluation.py: {violations}. "
        "The frozen January-April 2026 holdout must never be used for training or retuning."
    )

    # Confirm the holdout window boundaries in config match what the script encodes.
    config = load_config()
    chron = config["parameters"]["chronological_split"]
    assert chron["val_end"] == 202512, "val_end boundary has shifted - holdout window definition changed!"
    assert chron["test_end"] == 202604, "test_end boundary has shifted - holdout window definition changed!"
    assert re.search(r"test_mask\s*=.*>=\s*202601", source), (
        "Expected holdout threshold (target_month >= 202601) not found in run_final_evaluation.py - "
        "the holdout split logic may have been changed."
    )

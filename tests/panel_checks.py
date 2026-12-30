"""Data-integrity checks shared by the tests. Each raises AssertionError on a violation."""

# Measures calculated from the same month's return, so they reveal the target.
RETURN_DERIVED = [
    "Sharpe", "Sortino", "Jensen`s Alpha", "Treynor", "Fama",
    "Standard Deviation", "Semi Standard Deviation", "Beta (Slope)",
    "Correlation", "Beta (Correlation)", "R-Squared", "SD Annualised",
    "Downside Probability", "Down Side Risk", "Tracking Error", "Information Ratio",
    "Return due to Selectivity", "Return due to Improper",
]
PANEL_KEY = ["Scheme Name", "TS_Month End"]


def check_unique_panel_key(df):
    duplicates = int(df.duplicated(subset=PANEL_KEY).sum())
    assert duplicates == 0, f"{duplicates} duplicate fund-month rows"


def check_no_return_derived_columns(df):
    found = [c for c in RETURN_DERIVED if c in df.columns]
    assert not found, f"Return-derived columns in the design matrix: {found}"


def check_no_copy_of_target(df, threshold=0.999):
    """Catches a leaked target even when the column has been renamed or rescaled."""
    features = df.select_dtypes("number").drop(columns=["target"])
    features = features.loc[:, features.std() > 0]
    correlation = features.corrwith(df["target"]).abs()
    copies = correlation[correlation > threshold].index.tolist()
    assert not copies, f"Columns that reproduce the target: {copies}"


def check_splits_disjoint(df):
    splits_per_row = df.groupby(PANEL_KEY)["split"].nunique()
    shared = splits_per_row[splits_per_row > 1]
    assert shared.empty, f"{len(shared)} fund-months appear in more than one split"


def check_chronological(df, train_end, val_end):
    dates = {name: df.loc[df["split"] == name, "target_month"] for name in ("train", "val", "test")}
    empty = [name for name, d in dates.items() if d.empty]
    assert not empty, f"Empty splits: {empty}"
    assert dates["train"].max() <= train_end, "Training rows fall after train_end"
    assert dates["val"].min() > train_end, "Validation rows fall inside the training period"
    assert dates["val"].max() <= val_end, "Validation rows fall after val_end"
    assert dates["test"].min() > val_end, "Holdout rows fall before the holdout period"


def check_adjacent_months(df):
    def count(yyyymm):
        return yyyymm // 100 * 12 + yyyymm % 100

    gap = count(df["target_month"]) - count(df["TS_Month End"])
    assert (gap == 1).all(), "Some targets are not from the next calendar month"

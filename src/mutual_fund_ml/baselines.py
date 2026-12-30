"""Simple forecasts that a fitted model has to beat. All are in actual return units."""
import numpy as np
import pandas as pd

PANEL_KEY = ["Scheme Name", "TS_Month End"]

def previous_month_returns(rows: pd.DataFrame, panel: pd.DataFrame, return_col: str = "Average") -> np.ndarray:
    """Predicts that each scheme repeats its latest return.

    Reads the return from the untransformed panel. The feature matrix cannot be used,
    because its return column has been standardised.
    """
    returns = panel.set_index(PANEL_KEY)[return_col]
    return returns.reindex(pd.MultiIndex.from_frame(rows[PANEL_KEY])).to_numpy()

def scheme_mean_returns(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Predicts each scheme's mean training return, or the overall mean for a new scheme."""
    means = train.groupby("Scheme Name")["target"].mean()
    return rows["Scheme Name"].map(means).fillna(train["target"].mean()).to_numpy()

"""Generates a fictional fund panel in the same layout as the private dataset.

Every value is simulated from a fixed seed. No real scheme, return or NAV is used.
"""
import numpy as np
import pandas as pd

START, END = "2021-07", "2026-04"
N_FUNDS = 24
CATEGORIES = ["Fictional Large Cap", "Fictional Mid Cap", "Fictional Small Cap"]

# Two irregularities the pipeline has to handle.
FUND_WITH_GAP, MISSING_MONTH = "Fictional Fund 03", 202308
LATE_FUND, LATE_START = "Fictional Fund 24", 202502


def make_fictional_panel(feature_names, seed=21):
    """Returns one row per fund and month, with the given feature columns."""
    rng = np.random.default_rng(seed)
    months = [p.year * 100 + p.month for p in pd.period_range(START, END, freq="M")]
    market = rng.normal(1.0, 4.0, len(months))

    frames = []
    for i in range(N_FUNDS):
        n = len(months)
        beta = rng.uniform(0.7, 1.3)
        risk = rng.uniform(3, 6, n)
        returns = beta * market + rng.normal(0, 1.5, n)
        data = {
            "Scheme Code": 900001 + i,
            "Scheme Name": f"Fictional Fund {i + 1:02d}",
            "TS_Month End": months,
            "Category": CATEGORIES[i % len(CATEGORIES)],
            "Average": returns,
        }
        for name in feature_names:
            data[name] = np.abs(rng.uniform(10, 50) + rng.normal(0, 3, n))
        # Ratios built from the same month's return: exactly what must not leak.
        data["Sharpe"] = (returns - 0.5) / risk
        data["Jensen`s Alpha"] = returns - beta * market
        data["Standard Deviation"] = risk
        data["Downside Probability"] = rng.uniform(0, 1, n)
        frames.append(pd.DataFrame(data))

    panel = pd.concat(frames, ignore_index=True)
    gap = (panel["Scheme Name"] == FUND_WITH_GAP) & (panel["TS_Month End"] == MISSING_MONTH)
    not_launched = (panel["Scheme Name"] == LATE_FUND) & (panel["TS_Month End"] < LATE_START)
    panel = panel[~gap & ~not_launched].reset_index(drop=True)

    # A few missing values, so that imputation is exercised.
    holes = rng.choice(panel.index, size=20, replace=False)
    panel.loc[holes, "ER_Scheme PE (x)"] = np.nan
    return panel

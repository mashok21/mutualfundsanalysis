from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _fit_fixed_effects_model(df: pd.DataFrame, target_col: str, effect_cols: list[str]) -> Dict[str, Any]:
    y = df[target_col].astype(float).reset_index(drop=True)
    design = pd.DataFrame(index=df.index)
    for effect_col in effect_cols:
        dummies = pd.get_dummies(df[effect_col], prefix=effect_col, drop_first=True, dtype=float)
        design = pd.concat([design, dummies], axis=1)

    X = sm.add_constant(design, has_constant="add")
    model = sm.OLS(y, X).fit()

    residual_ss = float(np.sum(np.square(model.resid)))
    total_ss = float(np.sum(np.square(y - y.mean())))
    r2 = float(1.0 - residual_ss / total_ss) if total_ss else 0.0
    n_obs = int(len(df))
    n_params = int(X.shape[1])
    adj_r2 = np.nan
    if total_ss and n_obs > n_params:
        adj_r2 = float(1.0 - (residual_ss / (n_obs - n_params)) / (total_ss / (n_obs - 1)))

    return {
        "effects": effect_cols,
        "n_obs": n_obs,
        "n_params": n_params,
        "residual_ss": residual_ss,
        "total_ss": total_ss,
        "r2": r2,
        "adj_r2": adj_r2,
    }


def _weighted_scheme_decomposition(df: pd.DataFrame, target_col: str) -> Dict[str, float]:
    overall_mean = float(df[target_col].mean())
    grouped = df.groupby("Scheme Name")[target_col]
    counts = grouped.size().astype(float)
    means = grouped.mean().astype(float)

    between_ss = float(np.sum(counts * np.square(means - overall_mean)))
    within_ss = float(
        df.groupby("Scheme Name")[target_col]
        .apply(lambda x: float(np.sum(np.square(x - x.mean()))))
        .sum()
    )
    total_ss = float(np.sum(np.square(df[target_col] - overall_mean)))
    between_share = between_ss / total_ss if total_ss else np.nan
    within_share = within_ss / total_ss if total_ss else np.nan

    return {
        "between_scheme_ss": between_ss,
        "within_scheme_ss": within_ss,
        "total_ss": total_ss,
        "between_scheme_share": between_share,
        "within_scheme_share": within_share,
    }


def _partial_r2(restricted_rss: float, full_rss: float) -> float:
    if restricted_rss == 0:
        return 0.0
    return float((restricted_rss - full_rss) / restricted_rss)


def run_panel_diagnostics(df: pd.DataFrame, target_col: str = "Average") -> Dict[str, Any]:
    """Runs fixed-effects panel diagnostics on the scheme-month return panel."""
    required_cols = {"Scheme Name", "TS_Month End", "Category", target_col}
    missing = required_cols.difference(df.columns)
    if missing:
        raise KeyError(f"Panel diagnostics require columns {sorted(required_cols)}; missing {sorted(missing)}")

    panel_df = df[list(required_cols)].dropna().copy()
    panel_df["TS_Month End"] = panel_df["TS_Month End"].astype(int)
    panel_df[target_col] = panel_df[target_col].astype(float)

    duplicate_scheme_month = int(panel_df.duplicated(["Scheme Name", "TS_Month End"]).sum())
    if duplicate_scheme_month:
        raise ValueError(
            "Panel diagnostics require unique Scheme Name + TS_Month End keys; "
            f"found {duplicate_scheme_month} duplicates."
        )

    num_schemes = int(panel_df["Scheme Name"].nunique())
    num_periods = int(panel_df["TS_Month End"].nunique())
    num_categories = int(panel_df["Category"].nunique())
    total_obs = int(len(panel_df))

    obs_counts = panel_df["Scheme Name"].value_counts()
    is_balanced = bool((obs_counts.nunique() == 1) and (obs_counts.iloc[0] == num_periods))
    panel_status = "Balanced" if is_balanced else "Unbalanced"
    stats_obs = obs_counts.describe().to_dict()

    intercept_only = _fit_fixed_effects_model(panel_df, target_col, [])
    month_fe = _fit_fixed_effects_model(panel_df, target_col, ["TS_Month End"])
    scheme_fe = _fit_fixed_effects_model(panel_df, target_col, ["Scheme Name"])
    month_scheme_fe = _fit_fixed_effects_model(panel_df, target_col, ["TS_Month End", "Scheme Name"])
    category_fe = _fit_fixed_effects_model(panel_df, target_col, ["Category"])

    category_nested_within_scheme = bool(panel_df.groupby("Scheme Name")["Category"].nunique().max() <= 1)
    weighted_decomposition = _weighted_scheme_decomposition(panel_df, target_col)

    results = {
        "target_col": target_col,
        "num_schemes": num_schemes,
        "num_periods": num_periods,
        "num_categories": num_categories,
        "total_obs": total_obs,
        "panel_status": panel_status,
        "duplicate_scheme_month": duplicate_scheme_month,
        "category_nested_within_scheme": category_nested_within_scheme,
        "obs_per_scheme_mean": float(stats_obs["mean"]),
        "obs_per_scheme_std": float(stats_obs["std"]),
        "obs_per_scheme_min": float(stats_obs["min"]),
        "obs_per_scheme_25pct": float(stats_obs["25%"]),
        "obs_per_scheme_50pct": float(stats_obs["50%"]),
        "obs_per_scheme_75pct": float(stats_obs["75%"]),
        "obs_per_scheme_max": float(stats_obs["max"]),
        "overall_mean": float(panel_df[target_col].mean()),
        "overall_std": float(panel_df[target_col].std(ddof=1)),
        "weighted_decomposition": weighted_decomposition,
        "models": {
            "intercept_only": intercept_only,
            "month_fe": month_fe,
            "scheme_fe": scheme_fe,
            "month_scheme_fe": month_scheme_fe,
            "category_fe": category_fe,
        },
        "partial_r2": {
            "month_vs_intercept": _partial_r2(intercept_only["residual_ss"], month_fe["residual_ss"]),
            "scheme_vs_intercept": _partial_r2(intercept_only["residual_ss"], scheme_fe["residual_ss"]),
            "category_vs_intercept": _partial_r2(intercept_only["residual_ss"], category_fe["residual_ss"]),
            "month_given_scheme": _partial_r2(scheme_fe["residual_ss"], month_scheme_fe["residual_ss"]),
            "scheme_given_month": _partial_r2(month_fe["residual_ss"], month_scheme_fe["residual_ss"]),
        },
    }

    return results


def format_panel_diagnostics(results: Dict[str, Any]) -> str:
    """Formats panel diagnostics dictionary into a readable report string."""
    models = results["models"]
    partial = results["partial_r2"]
    decomposition = results["weighted_decomposition"]

    lines = [
        "PANEL DATA DIAGNOSTICS REPORT",
        "=============================",
        f"Target Column:              {results['target_col']}",
        f"Total Observations:         {results['total_obs']:,}",
        f"Number of schemes:          {results['num_schemes']}",
        f"Number of months:           {results['num_periods']}",
        f"Number of categories:       {results['num_categories']}",
        f"Panel Status:               {results['panel_status']}",
        f"Duplicate scheme-months:    {results['duplicate_scheme_month']}",
        f"Category nested in scheme:  {'Yes' if results['category_nested_within_scheme'] else 'No'}",
        "",
        "Observations per Scheme Statistics:",
        "----------------------------------",
        f"  Mean:   {results['obs_per_scheme_mean']:.2f}",
        f"  StdDev: {results['obs_per_scheme_std']:.2f}",
        f"  Min:    {results['obs_per_scheme_min']:.0f}",
        f"  25%:    {results['obs_per_scheme_25pct']:.0f}",
        f"  50%:    {results['obs_per_scheme_50pct']:.0f}",
        f"  75%:    {results['obs_per_scheme_75pct']:.0f}",
        f"  Max:    {results['obs_per_scheme_max']:.0f}",
        "",
        "Additive Between/Within Scheme Decomposition:",
        "---------------------------------------------",
        f"  Total SS:                 {decomposition['total_ss']:.6f}",
        f"  Between-Scheme SS:        {decomposition['between_scheme_ss']:.6f}",
        f"  Within-Scheme SS:         {decomposition['within_scheme_ss']:.6f}",
        f"  Between-Scheme Share:     {decomposition['between_scheme_share']:.4%}",
        f"  Within-Scheme Share:      {decomposition['within_scheme_share']:.4%}",
        "",
        "Fixed-Effects Model Fit:",
        "------------------------",
        f"{'Model':<24}{'Params':>8}{'RSS':>16}{'R2':>10}{'Adj R2':>10}",
    ]

    for model_name, label in [
        ("intercept_only", "A. Intercept only"),
        ("month_fe", "B. Month fixed effects"),
        ("scheme_fe", "C. Scheme fixed effects"),
        ("month_scheme_fe", "D. Month + Scheme FE"),
        ("category_fe", "Supplement: Category FE"),
    ]:
        model = models[model_name]
        adj_r2 = "nan" if np.isnan(model["adj_r2"]) else f"{model['adj_r2']:.4f}"
        lines.append(
            f"{label:<24}{model['n_params']:>8}{model['residual_ss']:>16.6f}{model['r2']:>10.4f}{adj_r2:>10}"
        )

    lines.extend(
        [
            "",
            "Incremental / Partial R2:",
            "-------------------------",
            f"  Month FE vs intercept:         {partial['month_vs_intercept']:.4f}",
            f"  Scheme FE vs intercept:        {partial['scheme_vs_intercept']:.4f}",
            f"  Category FE vs intercept:      {partial['category_vs_intercept']:.4f}",
            f"  Month FE given scheme FE:      {partial['month_given_scheme']:.4f}",
            f"  Scheme FE given month FE:      {partial['scheme_given_month']:.4f}",
            "",
            "Interpretation Notes:",
            "---------------------",
            "  - These fixed-effects R2 values measure sample variation absorbed by indicator sets.",
            "  - They are not causal effects and should be described as associations within this panel.",
            "  - Month, scheme, and category values above are not mutually additive shares unless explicitly stated.",
        ]
    )
    if results["category_nested_within_scheme"]:
        lines.append(
            "  - Category is effectively nested within scheme here, so category and scheme effects are not jointly identified."
        )
    return "\n".join(lines) + "\n"


def save_panel_diagnostics(results: Dict[str, Any], output_path: Path) -> None:
    """Saves panel diagnostics report to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_str = format_panel_diagnostics(results)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_str)


def compute_vif_table(df_numeric: pd.DataFrame) -> pd.DataFrame:
    """Computes per-feature Variance Inflation Factors for a numeric design matrix.

    Only continuous numerical features should be passed in (no constant, no
    one-hot dummy columns), so the resulting VIFs isolate structural
    multicollinearity among the raw financial/concentration features rather
    than reflecting dummy-encoding artifacts.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X = df_numeric.astype(float).copy()
    X.insert(0, "const", 1.0)

    vif_rows = [
        {"feature": col, "VIF": variance_inflation_factor(X.values, i)}
        for i, col in enumerate(X.columns) if col != "const"
    ]
    df_vif = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)
    return df_vif


def format_vif_table(df_vif: pd.DataFrame) -> str:
    """Formats a VIF table into a readable report string."""
    lines = [
        "EXPLANATORY OLS - VARIANCE INFLATION FACTOR (VIF) DIAGNOSTICS",
        "=" * 63,
        "",
        f"{'Feature':<55}{'VIF':>8}",
        "-" * 63,
    ]
    for _, row in df_vif.iterrows():
        lines.append(f"{row['feature']:<55}{row['VIF']:>8.3f}")
    lines.append("")
    lines.append("Notes:")
    lines.append("[1] VIF > 10 conventionally indicates high multicollinearity.")
    lines.append("[2] Computed on raw numerical features only (constant and")
    lines.append("    Category/Month dummy columns excluded).")
    return "\n".join(lines) + "\n"


def save_vif_table(df_vif: pd.DataFrame, output_path: Path) -> None:
    """Saves a VIF diagnostics report to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_str = format_vif_table(df_vif)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_str)

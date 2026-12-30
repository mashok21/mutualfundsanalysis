# Mutual fund analysis

[![Tests](https://github.com/mashok21/mutualfundsanalysis/actions/workflows/tests.yml/badge.svg)](https://github.com/mashok21/mutualfundsanalysis/actions/workflows/tests.yml)

**Can the characteristics that distinguish funds also predict their returns next month?**

On the final chronological holdout, **none of the fitted models improved on a simple forecast of zero return**. Ridge performed best among the fitted models. The result applies to the tested sample and period. The holdout is closed.

The project separates three questions:

| Question | Method | Interpretation |
| --- | --- | --- |
| Which portfolios look alike? | [Structural PCA](src/mutual_fund_ml/pca.py) and [clustering](src/mutual_fund_ml/clustering.py) | Similarity in portfolio characteristics |
| What moves with returns in the same month? | Regression and collinearity diagnostics | Association within a period |
| What could have been predicted beforehand? | Chronological evaluation against simple baselines | Performance on later observations |

## Try the method with fictional funds

![Three groups of fictional portfolios projected onto two principal components](examples/groups.png)

Each dot is one of [90 simulated portfolios](examples/fictional_funds.csv). The [example](examples/demo.py) standardises large-cap exposure, top-ten concentration and turnover before fitting two principal components and grouping funds with K-means.

The highest-turnover group averages about 92% turnover. The group with the largest large-cap allocation averages about 30% turnover. We deliberately generated three distinct profiles and set the cluster count to three. This illustrates the method only. No returns enter this example.

From the repository root, in a fresh Python environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python examples/demo.py
python -m pytest -q
```

The demo regenerates the CSV and chart using a fixed seed. It requires no private data and never runs the forecasting evaluation.

## Research pipeline

The original scheme-level data are proprietary. For a compatible dataset, see the [data lifecycle](data/README.md), [ingestion protocol](docs/data_ingestion_protocol.md) and [configuration](config/config.yaml). The synthetic CSV above only supports the illustrative example.

- [Pipeline entry point](run_pipeline.py) and [reusable modules](src/mutual_fund_ml/)
- [Tests](tests/) including [leakage checks](tests/test_leakage.py), which run the pipeline on a [fictional panel](tests/fictional_panel.py) and confirm that deliberate leaks are caught. Checks on the private dataset are skipped when it is absent.
- [PCA and forecasting audit](docs/audit_findings_pca_reconciliation.md) covering variable selection and time splits. Some referenced working papers are outside this public repository.
- [Migration notes](docs/linux_migration_report.md)

## Safe validation

The pipeline supports a validation-only stage that checks configuration,
schema, and data-loading wiring without requiring the final holdout to be
opened:

```bash
python run_pipeline.py --stage validate --mode forecasting
```

`run_final_evaluation.py` executes the project's final forecasting holdout
evaluation. **It must not be re-run for model selection or tuning purposes**
— see [Forecasting governance](#forecasting-governance) below.

---

## Forecasting governance

This project enforces a strict, frozen forecasting protocol:

- The final forecasting holdout period has already been evaluated once and
  is now **closed**. It must not be reopened for model development, tuning,
  or search.
- **Frozen conclusion:** no fitted model demonstrated incremental
  next-month forecasting value over the strongest simple baseline, the
  zero-return forecast, on the final holdout.
- Ridge was the best-performing fitted model tested, but it is **not**
  approved as a production forecasting model.
- Splits are chronological, not shuffled, to avoid look-ahead leakage.

The primary demonstrated value of this project lies in its descriptive
analysis, fund characterisation, structural PCA, clustering, and
contemporaneous (non-forecasting) explanatory analysis — not in next-month
return prediction.

---

---

[Ashok M](https://mashok21.com/) | [Research](https://mashok21.com/research) | [Technical projects](https://mashok21.com/tech-stack)

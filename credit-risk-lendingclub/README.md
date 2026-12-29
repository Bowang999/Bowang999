# Consumer credit risk, end to end (Lending Club 2007–2018)

Four questions about an application score, answered on public loan-level data:

1. Does the model still rank borrowers a year after it was trained? (out-of-time validation, scorecard vs LightGBM vs the lender's own grade)
2. How should a score become an approval decision? (approval rate, bad rate and realised profit)
3. When would monitoring have noticed that risk was rising? (PSI, vintage curves, early defaults)
4. What can be said about applicants the lender declined? (reject inference and its limits)

The design was written down before any model was fitted (`docs/项目设计.md`). Results, including the unflattering ones, are in `docs/结果说明.md` (Chinese).

## Run

```
pip install -r requirements.txt
python run_all.py             # everything
python run_all.py --from 02   # once the raw files have been converted (about 4 minutes)
python run_all.py --list
```

Data: download "All Lending Club loan data" (Kaggle, wordsforthewise/lending-club) and put `accepted_2007_to_2018Q4.csv` and
`rejected_2007_to_2018Q4.csv` (or the `.gz` versions) under `data/raw/`. The data are not part of this repository.

## Layout

```
config.py     paths, sample definition, split dates, excluded fields (all fixed before modelling)
run_all.py    runs the steps and writes logs/<step>.log
src/01_prepare.py            raw csv -> parquet parts
src/02_dataset.py            36-month individual loans, outcome, splits, feature availability
src/03_models.py             WOE scorecard and LightGBM; evaluation on 2015 loans
src/04_strategy.py           cut-offs chosen on validation, profit on test
src/05_monitoring.py         PSI by quarter, vintage curves, early-default ranking
src/06_reject_inference.py   approved vs declined applicants, IPW and fuzzy augmentation
src/07_figures.py            three figures
results/      tables (csv) and figures
docs/         design and results
```

## Headline results (2015 out-of-time test, 282,787 loans)

| Model | AUC | KS |
|---|---|---|
| FICO only | 0.602 | 0.154 |
| Lender sub-grade | 0.679 | 0.262 |
| Scorecard, 17 variables | 0.672 | 0.249 |
| LightGBM | 0.694 | 0.280 |

- With risk-based pricing, declining more loans lowers total profit; the profit-maximising LightGBM cut-off declines 1.9% of loans and adds USD 2.9 million (+1.2%).
- Score PSI never exceeded 0.1 between 2013 and 2018, while the 12-month charge-off rate rose from 4.3% to 6.7%.
- 58% of declined applications had a FICO score below the lowest approved one; inside the common range, inverse-propensity weighting changes 2.8% of decisions.

# Consumer credit risk, end to end (Lending Club 2007–2018)

中文项目网页：<https://bowang999.github.io/Bowang999/credit-risk-lendingclub/>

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
python run_all.py --from 02   # once the raw files have been converted
python run_all.py --list
```

Data: download "All Lending Club loan data" (Kaggle, wordsforthewise/lending-club) and put `accepted_2007_to_2018Q4.csv` and
`rejected_2007_to_2018Q4.csv` (or the `.gz` versions) under `data/raw/`. The data are not part of this repository. If they live elsewhere, use any one of:

- `python run_all.py --data <folder>`
- the environment variable `CREDIT_DATA_DIR`
- `configs/local.json`, copied from `configs/local.example.json`

Intermediate files and results can be moved the same way (`--work`, `--out`, or `CREDIT_WORK_DIR`, `CREDIT_RESULTS_DIR`). Without `--out`, a run overwrites the tables in `results/`; steps 02-08 back up the old ones first.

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
src/09-16                    decision layer; shared functions in src/decision_lib.py
src/18                       one-off check on the early-2016 batch
configs/      decision-layer assumptions (json)
tests/        regression tests
results/      tables (csv) and figures; decision_v1/ holds steps 09-16
docs/         design, results, interview notes
```

## Decision layer (steps 09-16)

Steps 09-16 add calibrated default probabilities, an explicit expected-return model, budget-constrained loan selection, a pricing simulation and same-age monitoring. They write to `results/decision_v1/` and leave the tables of steps 02-08 untouched.

```
python run_all.py --smoke            # 5% sample, steps 10-16, about 1 minute; needs steps 01-08 to have been run once
python run_all.py --group decision   # steps 09-16
python -m pytest -q
```

Replay of 2015 loans, each month limited to 80% of requested capital, economic profit after an ASSUMED 4% funding cost, 0.5% servicing and USD 30 per loan:

| Policy | Bad rate | Planned profit (USD m) | Realised profit (USD m) |
|---|---|---|---|
| Random, same budget (expected value) | 14.9% | - | 10.9 |
| Lowest calibrated PD first | 11.2% | 71.9 | 41.6 |
| Highest expected return first | 13.6% | 86.9 | 38.0 |

Ranking by expected return looks better on paper and does worse in replay, because losses on high-rate loans are underestimated and the ranking selects exactly those loans. With a 6% funding cost the order reverses.

**New-batch check.** One further test on 50,060 matured loans issued in January-February 2016, never used for training, calibration or policy replay. The rules were locked before computing (`docs/补充检验方案.md`, `results/extra_2016/LOCK.json`) and the test was run once. Lowest-PD-first beat highest-expected-return by USD 1.71m (95% interval 0.92 to 2.52), also when the 1.1% unresolved loans are assumed all repaid or all lost. Default risk was under-predicted (13.3% against 14.8%), so both policies earned far less than planned. To repeat it, run `python run_all.py --only 18 --out <folder>` on a folder that already holds the results of steps 02-12, after `lock` as described at the top of `src/18_new_batch_2016.py`.

**Range across versions.** The replay was repeated on Windows. Lowest-PD-first earned USD 41.6m with the original blended model (the main result), 41.1m with the blend retrained on Windows and 41.3m with a single LightGBM; the 2015 ranking of the policies is identical in all three. XGBoost 3.2.0 does not reproduce across systems because its row and column sampling differs, so `run_all.py` keeps the blend fixed by default (`--final auto` re-applies the validation rule).

 Full report (Chinese): `docs/决策优化研究报告.md`.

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

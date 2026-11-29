# Lending Club Default Prediction

[![CI](https://github.com/jessicaherrr/lending-club-default-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/jessicaherrr/lending-club-default-prediction/actions/workflows/ci.yml)

This project predicts whether a 36-month Lending Club loan will default (**Charged Off = 1,
Fully Paid = 0**) using **only information available when the borrower applies**. It then turns
the predicted probability of default (PD) into an approval cutoff chosen on realized profit.

## Key findings

* **The model separates risk clearly.** Borrowers in the riskiest 10% default 7 times as
  often as the safest 10% (28.1% vs. 4.1%).
* **The best approval policy depends on the cost of capital.** When funding is free,
  approving every applicant earns the most, because Lending Club's interest rates already
  cover expected losses. At a 5% yearly funding cost, declining the riskiest 24% of
  applicants cuts the loss by $32.7M.
* **The main risk drivers are intuitive.** Lower FICO, small-business loans, recent credit
  inquiries, high card utilization and high debt-to-income all raise default risk.
* **There is a clear path to a better model.** It trails Lending Club's own grade
  (AUC 0.655 vs. 0.679) because newer credit-bureau fields were left out; adding them
  closes most of the gap.

![Default rate by predicted-risk decile on the 2015 test year](reports/figures/06_lift_test.png)

## Data

Lending Club accepted loans from 2007 to 2018 (about 2.26M loans, 151 columns), from Kaggle:
[wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
The raw file (1.6 GB) is not included in this repository. Download
`accepted_2007_to_2018Q4.csv` into `data/raw/` to rerun the pipeline.

## Results on the 2015 test year

| Metric | Value |
| --- | --- |
| Loans in scope | 621,022 matured 36-month loans: train 2007 to 2013 (175k), validate 2014 (163k), test 2015 (283k) |
| Final model | Logistic regression with an L1 penalty, `class_weight="balanced"`, isotonic calibration |
| ROC-AUC | **0.655** (95% bootstrap CI 0.652 to 0.658); train 0.664, validation 0.655 |
| KS / PR-AUC / Brier | 0.223 / 0.231 / 0.122 (a no-skill model scores a Brier of 0.127) |
| Lift | The riskiest decile defaults at 28.1% and the safest at 4.1% (overall 14.9%) |
| Benchmark | Lending Club's own sub-grade reaches ROC-AUC 0.679 on the same loans |
| Profit, base case | Approving everyone is optimal. The break-even PD is 0.31, and Lending Club's rates make every risk decile profitable |
| Profit, 1% fee + 5%/yr funding | Both policies lose money; the cutoff from 2014 approves 76% of 2015 loans and cuts the loss from $80.2M to $47.5M |

The cutoff only starts to matter once capital has a cost: at 5% yearly funding, the 2014 cutoff
approves 76% of 2015 loans and cuts the loss from $80.2M to $47.5M.

![Approval rate and profit gain over approving everyone, by funding cost](reports/figures/07_sensitivity.png)

*Left: share of 2015 loans approved by the cutoff chosen on 2014. Right: 2015 profit compared with
approving everyone. Every scenario except the base case includes a 1% servicing fee.*

**Why this model.** Gradient boosting had the best validation AUC (0.660), but logistic regression
(0.654) was within the 0.01 tolerance, so the simpler model was chosen. Its AUC barely moves
across years (0.664 train, 0.655 validation, 0.655 test), every coefficient reads as an odds
ratio, and the full model is 43 coefficients you can audit by hand.

## Pipeline

The code is split into one script per data mining step. Each script runs on its own, reads the
previous step's output from `data/processed/`, and writes tables and figures to `reports/`.
Paths, years, feature lists, model grids and cost assumptions all live in
[`config.yaml`](config.yaml), so nothing is hard-coded in the scripts.

```text
raw CSV (1.6 GB, 151 columns)
  01  load and audit       profile every column, label each one as feature / target / benchmark /
                           eval-only / drop, load the 71 kept columns with compact dtypes
  02  clean and target     parse text fields, set invalid values to missing, map loan status to 0/1,
                           keep only loans whose 36-month term ended before the snapshot
  03  EDA                  default rate by year, grade and purpose; distributions; correlations
                           (train and validation years only)
  04  features and split   derived features, split by issue year: 2007 to 2013 / 2014 / 2015
  05  train models         5 models, GridSearchCV on yearly folds, pick on 2014 AUC, calibrate
  06  evaluate             score 2015 once: AUC with CI, KS, calibration, lift, partial dependence
  07  business decision    profit curve, cutoff picked on 2014, policy comparison, cost sensitivity
```

Inside step 05 every model shares the same scikit-learn preprocessing. It is fit on the training
fold only and refit in every cross-validation fold:

| Column type | Steps |
| --- | --- |
| Skewed amounts (income, revolving balance, balance-to-income) | median impute, log1p, Tukey clip, standardize |
| Other numeric (16 columns) | median impute, Tukey clip, standardize |
| Missing-value flags (3 columns) | pass through |
| Categorical (purpose, home ownership, income verification) | one-hot encode, levels with fewer than 200 loans grouped |

## Design choices

* **The leakage audit lives in the config.** All 151 columns are listed in `config.yaml` with a
  decision and a reason. Step 01 fails if the file has a column the audit does not cover. Step 05
  fails if any feature, or any raw column a feature is built from, is recorded after the loan was
  issued. `zip_code` and `addr_state` are excluded for fairness.
* **Validation follows time.** Loans are split by issue year, never at random. Only loans whose
  full term ended before the snapshot are kept, which avoids survivorship bias. Hyperparameters are
  tuned on expanding yearly folds, and the test year is scored once.
* **Assumptions are checked against the data.** For example, `total_pymnt` already includes
  recoveries for all 68,192 loans that had a recovery, so the profit formula does not count them
  twice (`reports/02_assumptions.csv`).

## How to run

```bash
pip install -r requirements.txt
# Put accepted_2007_to_2018Q4.csv in data/raw/ (see Data above)
make all     # steps 01 to 07, about 6 minutes on a 10-core laptop
make test    # leakage guard and time-split tests
```

You can also run a single step, for example `python src/03_eda.py`.

| Step | Script | Main outputs |
| --- | --- | --- |
| 01 | `src/01_load_and_audit.py` | `reports/leakage_audit.csv`, `reports/data_quality_report.csv` |
| 02 | `src/02_clean_and_target.py` | `reports/02_scope_funnel.csv`, `reports/02_assumptions.csv` |
| 03 | `src/03_eda.py` | `reports/figures/03_*.png` |
| 04 | `src/04_features_and_split.py` | `data/processed/04_{train,valid,test}.parquet` |
| 05 | `src/05_train_models.py` | `reports/05_model_comparison.csv`, `models/` |
| 06 | `src/06_evaluate.py` | `reports/06_test_metrics.json` |
| 07 | `src/07_business_decision.py` | `reports/07_policy_comparison.csv`, `reports/07_sensitivity.csv` |

**Notebook.** [`notebooks/final_project.ipynb`](notebooks/final_project.ipynb) walks through the
results in the order of the data mining process, from business understanding to limitations. It
only reads `reports/`, which is committed, so it runs in Google Colab without the raw file.

## Course version

`course/` contains a self-contained version of this analysis written for a data mining
course. It downloads the prepared data from the `data-v1` release and runs end to end in
Google Colab.

## Repository layout

```text
config.yaml                 paths, split years, column audit, features, model grids, costs
src/utils.py                shared helpers: config, file I/O, logging, plot style, TukeyClipper
src/01_load_and_audit.py ... src/07_business_decision.py
tests/test_leakage.py       leakage guard, fairness exclusions, audit coverage
tests/test_split.py         time split, CV folds, target mapping, maturity filter
notebooks/final_project.ipynb   results walkthrough (reads reports/)
course/                     self-contained course notebook and HTML export
reports/                    tables, JSON summaries and figures written by the steps
data/, models/              not committed (large, rebuilt by the scripts)
```

## Limitations

* We only observe **funded** loans. Rejected applicants are missing, so the model learns from a
  population Lending Club had already screened. Reject inference is out of scope.
* Default rates drift upward (12.6% for 2007 to 2013, 13.7% in 2014, 14.9% in 2015). A model
  calibrated on 2014 therefore underestimates 2015 (13.4% predicted against 14.9% observed).
* Profit ignores the time value of money and prepayment timing. The sensitivity analysis
  approximates funding cost as an annual rate times 1.5 years of average balance.
* Only 36-month loans are modeled. 60-month loans issued from 2016 on had not matured by the
  snapshot.

## Next steps

* **v2 with bureau fields.** Retrain on a 2012+ window where the 37 bureau fields are populated,
  which the experiment suggests is worth about +0.020 AUC.
* **Champion/challenger against Lending Club's sub-grade.** Run the model as a challenger to the
  sub-grade on new vintages and promote it only if it wins on both AUC and realized profit.
* **Yearly recalibration.** Refit the calibrator and re-pick the cutoff on the latest matured
  year to keep up with default-rate drift.

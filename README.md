# Lending Club Default Prediction

[![CI](https://github.com/jessicaherrr/lending-club-default-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/jessicaherrr/lending-club-default-prediction/actions/workflows/ci.yml)

We predict whether a 36-month Lending Club loan will be charged off, using only the information
the lender has when the borrower applies. We then turn the predicted probability of default (PD)
into an approval policy and measure what it does to realized profit.

## Business Problem

Every application ends in approve or decline. Approving a borrower who stops paying loses most of
the remaining balance, and declining one who would have paid gives up the interest. About 1 in 7
finished 36-month loans in this data was charged off, so where the cutoff sits is worth millions
of dollars.

**Stakeholders**

* **Credit risk team:** needs a risk score and a cutoff to approve or decline applications.
* **Investors who fund the loans:** need expected losses priced correctly so returns stay positive.
* **Borrowers:** deserve fair decisions that do not depend on where they live.
* **Regulators:** require decisions that can be explained and that avoid proxies for protected groups.

**Questions**

* **Q1.** Using only information available at application, can we predict which 36-month loans will default?
* **Q2.** Which borrower characteristics drive default risk?
* **Q3.** What approval policy maximizes profit, and how does it depend on the cost of capital?

## Answers at a Glance

**Q1. Yes, with moderate accuracy.** On 2015 loans the model never saw, ROC-AUC is 0.655, the same
level as training (0.664) and validation (0.655). The riskiest 10% of borrowers default at 28.1%,
about 7 times the safest 10% (4.1%).

**Q2. Small-business loans, low FICO, recent inquiries and high leverage.** Small-business loans have
2.15 times the odds of default, and one standard deviation of FICO lowers the odds by about a third.
More inquiries and a higher loan-to-income ratio, card utilization and
debt-to-income all raise risk.

**Q3. It depends on the cost of capital.** With free capital, approving everyone earns the most
(\$230.3M on 2015 loans), because Lending Club's rates already cover expected losses. At a 1% fee and
5% yearly funding cost, the cutoff chosen on 2014 approves 76% of 2015 loans and cuts the loss from
\$80.2M to \$47.5M.

![Default rate by predicted-risk decile on the 2015 test year](reports/figures/06_lift_test.png)

## Data

* **Source:** Lending Club accepted loans 2007 to 2018 Q4, on Kaggle as
  [wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
  2,260,668 loans, 151 columns, 1.6 GB. The raw file is not in this repository; put
  `accepted_2007_to_2018Q4.csv` in `data/raw/` to rerun the pipeline.
* **Scope:** 621,022 finished 36-month loans issued from 2007 to 2015 (13.9% default).
* **Target:**

| `loan_status` | `default` |
| --- | --- |
| Fully Paid, Does not meet the credit policy. Status:Fully Paid | 0 |
| Charged Off, Default, Does not meet the credit policy. Status:Charged Off | 1 |
| Current, Late, In Grace Period (no final outcome) | dropped |

**Data quality issues**

1. **Footer rows:** 33 rows of summary text left over from stacking 16 quarterly files. Their `id` is not a number, so we drop them.
2. **Invalid values:** 1,668 incomes of 0 and 2,563 debt-to-income ratios outside 0 to 100, set to missing.
3. **Leakage columns:** 42 of the 151 columns are recorded after the loan was issued (payments, recoveries, later credit pulls).
4. **Survivorship bias:** most loans issued after 2015 were still running at the December 2018 snapshot, so we keep only loans whose full term had ended.

## Approach

**Leakage check.** Every column has a decision and a reason in
[`reports/leakage_audit.csv`](reports/leakage_audit.csv), and training stops if any feature, or any raw
column a feature is built from, is recorded after the loan was issued.

**Time split.**

| Set | Issue years | Loans | Default rate |
| --- | --- | --- | --- |
| Train | 2007 to 2013 | 175,426 | 12.6% |
| Validate | 2014 | 162,570 | 13.7% |
| Test | 2015 | 283,026 | 14.9% |

A random 80/20 split would let the model learn from the same years it is tested on, which a lender
never gets, and would hide the upward drift in default rates.

**Preprocessing.** One scikit-learn pipeline, fit on training data only and refit inside every
cross-validation fold: median imputation, log1p for skewed amounts, clipping at Tukey's outer fences
(k = 3), standardization, 0/1 flags for informative missing values, and one-hot encoding of purpose,
home ownership and income verification.

**Models.** Five models, each tuned with GridSearchCV on expanding yearly folds. Rule: take the best
validation AUC, but if a simpler model is within 0.01, choose the simpler one.

| Model | Validation AUC | Train-valid gap |
| --- | --- | --- |
| Naive Bayes | 0.608 | 0.012 |
| Logistic regression | 0.654 | 0.011 |
| Decision tree | 0.624 | 0.023 |
| Random forest | 0.657 | 0.089 |
| Gradient boosting | 0.660 | 0.031 |

Logistic regression is within 0.006 of gradient boosting, has the smallest train-valid gap, and every
coefficient reads as an odds ratio, so it is the final model (L1 penalty, balanced class weights).
Isotonic calibration on 2014 then moves its validation AUC from 0.654 to 0.655.

## Design Choices

* **Leakage audit in `config.yaml`:** all 151 columns have a decision and a reason; steps 01 and 05 fail if a post-issue column becomes a feature.
* **Fairness:** `zip_code` and `addr_state` are excluded.
* **Assumptions are checked against the data:** for example, `total_pymnt` already includes recoveries for all 68,192 loans with a recovery, so profit does not count them twice.

## Results

Scored once on the 2015 test year:

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.655 (95% bootstrap CI 0.652 to 0.658) |
| KS | 0.223 |
| PR-AUC | 0.231 (default rate 0.149) |
| Brier score | 0.122 (no-skill 0.127) |
| Benchmark: Lending Club sub-grade | ROC-AUC 0.679 |

The sub-grade is better because Lending Club also uses newer credit bureau fields that we left out
(see Next Steps).

**Profit.** On 2014 loans a fully paid loan earned \$1,977 on average and a default lost \$4,339, so
the break-even PD is 0.31. Even the riskiest decile defaults below that (28.1%), so without a funding
cost every risk group pays off. The figure shows what the cutoff does once capital has a cost.

![Approval rate and profit gain over approving everyone, by funding cost](reports/figures/07_sensitivity.png)

*Left: share of 2015 loans approved by the cutoff chosen on 2014. Right: 2015 profit compared with
approving everyone. Every scenario except the base case includes a 1% servicing fee.*

## Recommendations

1. **Set the approval cutoff by funding cost:** approve everyone who passes Lending Club's screening when capital is cheap, and decline the riskiest applicants at 3% to 5% a year.
2. **Retrain and re-pick the cutoff every year** on the latest finished loans, because default rates change with the economy.
3. **Add the credit bureau fields in the next version**, trained on loans from 2012 on; in a side experiment they raised validation AUC by about 0.02.

## Limitations

* Only funded loans are observed. Rejected applicants are missing, so the model learns from borrowers Lending Club had already screened.
* Default rates drift upward, so a model calibrated on 2014 underestimates 2015 (13.4% predicted against 14.9% observed).
* Profit ignores the time value of money and prepayment timing, and funding cost is approximated as an annual rate times 1.5 years.
* Only 36-month loans issued up to 2015 can be evaluated; later loans had not finished by the snapshot.

## How to Run

```bash
pip install -r requirements.txt
# Put accepted_2007_to_2018Q4.csv in data/raw/ (see Data above)
make all     # steps 01 to 07, about 6 minutes on a 10-core laptop
make test    # leakage guard and time-split tests
```

You can also run a single step, for example `python src/03_eda.py`. Paths, years, feature lists,
model grids and cost assumptions all live in [`config.yaml`](config.yaml).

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
results. It only reads `reports/`, which is committed, so it runs in Google Colab without the raw file.

## Course Version

`course/` contains a self-contained version of this analysis written for a data mining course
([open in Colab](https://colab.research.google.com/github/jessicaherrr/lending-club-default-prediction/blob/main/course/Jessica_He_FinalProject.ipynb)).
It downloads the prepared data from the `data-v1` release and runs end to end in Google Colab. Its
numbers differ slightly from the pipeline because tuning uses a 30% sample and `TimeSeriesSplit`.

## Repository Layout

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

## Next Steps

* **v2 with bureau fields.** Retrain on a 2012+ window where the 37 bureau fields are populated,
  which the experiment suggests is worth about +0.020 AUC.
* **Champion/challenger against Lending Club's sub-grade.** Run the model as a challenger to the
  sub-grade on new vintages and promote it only if it wins on both AUC and realized profit.
* **Yearly recalibration.** Refit the calibrator and re-pick the cutoff on the latest matured
  year to keep up with default-rate drift.

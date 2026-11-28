# Walkthrough

Each step's printed summary from a run on the full file (about 2.26M loans), followed by short notes in Chinese.

## Step 01: load and audit (`python src/01_load_and_audit.py`)

```text
======================================================================
STEP 01 SUMMARY: load and audit
======================================================================
Raw file:            1,598 MB on disk, 151 columns
Footer rows removed: 33
     32 x 'Total amount funded in policy code N: N'
      1 x 'Loans that do not meet the credit policy'
Loans:               2,260,668
    train     230,716
    valid     235,629
    test      421,095
    later   1,373,228
Duplicate ids:       0
Duplicate rows:      0 (same values under another id)

Column audit (decision -> number of columns):
    drop         80
    experiment   37
    feature      20
    eval_only     7
    key           3
    benchmark     3
    target        1
    42 columns are recorded after issue; only 7 are kept, as eval_only (profit), never as features

Memory of kept columns: 561 MB (pandas defaults would need 2,446 MB)

Feature columns with the most missing values (% of loans):
                column  missing_pct  missing_pct_train  missing_pct_test
mths_since_last_record        84.11              90.84             82.33
mths_since_last_delinq        51.25              58.30             48.44
            emp_length         6.50               3.90              5.66
            revol_util         0.08               0.09              0.04
                   dti         0.08               0.00              0.00
  pub_rec_bankruptcies         0.06               0.59              0.00

Values outside the valid range (set to missing in step 02):
    column  valid_min  valid_max  n_below_min  n_above_max
annual_inc        1.0        NaN       1668.0          0.0
       dti        0.0      100.0          2.0       2561.0
revol_util        0.0      200.0          0.0          2.0

Files written:
    reports/leakage_audit.csv
    reports/data_quality_report.csv
    data/processed/01_loans.parquet
    reports/01_summary.json
```

- **逐列泄漏审计**：151 列中的每一列都在 `config.yaml` 里有一个决定（feature / drop / eval_only 等）和理由，并标明"申请时能否看到"。文件里出现未审计的列、或者放款后才产生的列被标成 feature，脚本会直接 assert 失败。42 个放款后产生的列中，只有 7 个现金流列被保留，且只用于第 7 步计算真实利润，绝不进入模型。
- **大文件分两遍读取**：第一遍分块（每块 25 万行）读取全部 151 列，只保留缺失率和零值比例等统计量，内存几乎不增长；第二遍用 `usecols` 只读需要的列，文本用 category、数值用 float32，内存从 2.4 GB 降到 0.56 GB。
- **脏数据比预想的多**：原始文件由 16 个季度文件拼接而成，共有 33 行页脚/标题行（不是 2 行）。删除后要求每个 id 都能转成整数，否则报错；id 无重复，也没有"换了 id 的重复贷款"。
- **用数据验证审计理由**：近乎常数的列 97% 至 99.7% 是 0；2015 年后新增的征信字段和联名申请字段在训练年份 100% 缺失。2012 年新增的征信字段在训练集中约缺 22%–30%（全是老贷款），在验证/测试集几乎不缺，所以"缺失"其实等于"2012 年前放款"，主模型不用它们，只在第 5 步做对照实验。
- **越界值只统计不修改**：例如 annual_inc < 1 有 1,668 条、dti > 100 有 2,561 条，在第 2 步统一设为缺失。

## Step 02: clean and target (`python src/02_clean_and_target.py`)

```text
======================================================================
STEP 02 SUMMARY: clean and target
======================================================================
Scope funnel:
                         filter    rows
                      all loans 2260668
                  36-month term 1609754
full term ended before snapshot  621169
            has a final outcome  621022

Matured 36-month loans with no final outcome (dropped), by issue year:
 issue_year  Current  In Grace Period  Late (16-30 days)  Late (31-120 days)  total
       2015       72                9                  5                  61    147
    -> 147 of them are from the test year (0.05% of its matured 36-month loans)

Invalid values set to missing:
    annual_inc    1,668
    dti           2,563
    revol_util        2

Default rate after scoping: 13.95% (86,604 defaults out of 621,022 loans)
Default rate by issue year:
    2007  26.20%
    2008  20.73%
    2009  13.69%
    2010  10.92%
    2011  10.63%
    2012  13.58%
    2013  12.33%
    2014  13.73%
    2015  14.89%

Tukey outliers (k = 1.5, training years), most skewed columns:
              column      q1       q3  upper_fence  pct_outside       max  skewness
          annual_inc 42000.0 84386.75   147966.875        4.581 7141778.0    34.185
             pub_rec     0.0     0.00        0.000        8.878      54.0    28.978
           revol_bal  6043.0 18583.75    37394.875        5.180 2568995.0    26.785
         delinq_2yrs     0.0     0.00        0.000       14.704      29.0     6.012
pub_rec_bankruptcies     0.0     0.00        0.000        7.853       8.0     3.875
      inq_last_6mths     0.0     1.00        2.500        8.441      33.0     2.780

Assumption checks (share of loans where it holds):
                                                           assumption                    subset  n_loans  share_holds
          total_pymnt = principal + interest + late fees + recoveries                 all loans   621022       1.0000
          total_pymnt = principal + interest + late fees + recoveries loans with recoveries > 0    68192       1.0000
       total_pymnt = principal + interest + late fees (no recoveries) loans with recoveries > 0    68192       0.0254
               funded_amnt = loan_amnt (cash lent = amount requested)                 all loans   621022       0.9986
fully paid loans repaid all principal (total_rec_prncp = funded_amnt)                fully paid   534418       1.0000
                    charged-off loans repaid less principal than lent     charged off / default    86604       0.9999

Files written:
    data/processed/02_loans_clean.parquet
    reports/02_scope_funnel.csv
    reports/02_unresolved_loans.csv
    reports/02_outlier_report.csv
    reports/02_assumptions.csv
    reports/02_summary.json
```

- **格式解析**：把 `" 36 months"` 转成 36，`"10+ years"` 转成 10、`"< 1 year"` 转成 0，`"Dec-2015"` 转成日期；百分比列在这个 Kaggle 文件里已经是数字，解析函数会原样返回。发行日期无法解析时直接 assert 失败。越界值（如收入为 0、DTI > 100）是录入错误，设为缺失而不是当成极端值。
- **目标变量与范围**：Charged Off / Default 记为 1，Fully Paid 记为 0（包括"不符合信用政策"的老贷款）；Current、Late 等还没有最终结果的贷款删除。只保留 36 期且到 2018-12 快照时已经到期的贷款：如果保留近几年"已结清"的贷款，样本会偏向提前违约和提前还款（幸存者偏差）。最终 621,022 笔，违约率 13.95%。
- **测试年份几乎没有损失**：2015 年到期的 36 期贷款中只有 147 笔（0.05%）在快照时仍是 Current / Late，被删除，对测试集的偏差可以忽略。
- **缺失值与离群值**：`mths_since_last_delinq` 缺失表示"从未逾期"，所以加 0/1 指示列（`never_delinquent` 等），而不是简单填中位数。Tukey 栅栏（只用训练年份计算）显示收入、循环余额的偏度超过 25，所以第 5 步对它们做 log 变换，并在 Pipeline 里用训练集学到的栅栏截尾。
- **验证利润计算的假设**：在有回收款的 68,192 笔贷款中，`total_pymnt` = 本金 + 利息 + 滞纳金 + 回收款，100% 成立；不加回收款时只有 2.5% 成立，说明 `total_pymnt` 已经包含回收款，第 7 步计算利润时不能重复加。另外 99.86% 的贷款放款额等于申请额，所有结清贷款都收回了全部本金。

## Step 03: EDA (`python src/03_eda.py`)

```text
======================================================================
STEP 03 SUMMARY: exploratory data analysis
======================================================================
Loans analyzed: 337,996 (issue years 2007-2014); test year not used
Default rate:   13.16%  (imbalance about 1 default per 7.6 loans)

Default rate by issue year:
 issue_year  loans  defaults  default_rate
       2007    603       158        0.2620
       2008   2393       496        0.2073
       2009   5281       723        0.1369
       2010   9156      1000        0.1092
       2011  14101      1499        0.1063
       2012  43470      5903        0.1358
       2013 100422     12378        0.1233
       2014 162570     22315        0.1373

Default rate by grade (benchmark):
grade  loans  defaults  default_rate
    A  72888      4031        0.0553
    B 120242     12854        0.1069
    C  84979     14074        0.1656
    D  43952      9332        0.2123
    E  12393      3132        0.2527
    F   3104       897        0.2890
    G    438       152        0.3470

Purposes with the highest and lowest default rate:
       purpose  loans  defaults  default_rate
small_business   5126      1165        0.2273
   educational    405        81        0.2000
        moving   2601       474        0.1822
   credit_card  79738      8836        0.1108
major_purchase   7685       847        0.1102
           car   4186       431        0.1030

Spearman correlation with default (strongest first):
int_rate                  0.171
fico_range_low           -0.117
annual_inc               -0.097
dti                       0.071
inq_last_6mths            0.062
revol_util                0.051
revol_bal                -0.034
total_acc                -0.032
loan_amnt                -0.020
emp_length_years         -0.018
pub_rec                   0.018
pub_rec_bankruptcies      0.016
delinq_2yrs               0.011
mths_since_last_delinq   -0.010
open_acc                  0.003

Files written:
    reports/figures/03_target_balance.png
    reports/figures/03_default_rate_by_year.png
    reports/figures/03_default_rate_by_grade.png
    reports/figures/03_default_rate_by_purpose.png
    reports/figures/03_boxplots_by_class.png
    reports/figures/03_correlation_heatmap.png
    reports/03_default_rate_by_issue_year.csv
    reports/03_default_rate_by_grade.csv
    reports/03_default_rate_by_purpose.csv
    reports/03_default_rate_by_home_ownership.csv
    reports/03_default_rate_by_verification_status.csv
    reports/03_stats_by_class.csv
    reports/03_correlations.csv
    reports/03_summary.json
```

- **只看训练 + 验证年份（2007 至 2014）**：测试年份 2015 在第 6 步之前完全不看，否则我们会根据测试集的样子去调整特征或模型，测试分数就不再是"没见过的数据"上的结果。
- **类别不平衡**：违约率 13.16%，大约每 7.6 笔贷款中有 1 笔违约。准确率因此没有意义（全猜"不违约"也有 87% 准确率），后面用 ROC-AUC、PR-AUC、KS 等指标，并比较 `class_weight` 的效果。
- **违约率随时间变化**：2007 至 2008 年（金融危机）的违约率达到 26% 和 21%，2010 至 2011 年降到 11% 左右，之后又回到 13 至 14%。这说明按年份切分是必要的，模型要面对的是"未来的年份"，不是随机抽出的同期样本。
- **单变量信号**：LC 的等级从 A（5.5%）到 G（34.7%）单调上升，说明它确实是很强的风险评分，所以只把它当基准、不当特征。借款用途中 small_business 最高（22.7%），car / credit_card 最低（约 10 至 11%）。与违约相关性最强的申请特征是 FICO（-0.12）和收入（-0.10），单个变量都很弱，需要多变量模型。
- **相关性与冗余**：pub_rec 与 pub_rec_bankruptcies 相关 0.86，delinq_2yrs 与 mths_since_last_delinq 相关 -0.81，open_acc 与 total_acc 相关 0.67。弹性网络逻辑回归可以处理这种共线性；树模型对此不敏感。箱线图显示违约组的 FICO 更低、DTI 和循环额度使用率更高，与直觉一致。

## Step 04: features and split (`python src/04_features_and_split.py`)

```text
======================================================================
STEP 04 SUMMARY: features and time split
======================================================================
Splits (by issue year, never random):
split  loans  defaults  default_rate first_issue last_issue
train 175426     22157        0.1263     2007-06    2013-12
valid 162570     22315        0.1373     2014-01    2014-12
 test 283026     42132        0.1489     2015-01    2015-12

Model features: 19 numeric + 3 binary + 3 categorical
Derived features (training split):
              feature  missing_pct  median    mean                      built_from
             fico_mid        0.000 697.000 701.737 fico_range_low, fico_range_high
credit_history_months        0.017 163.000 178.835       earliest_cr_line, issue_d
       loan_to_income        0.002   0.179   0.194           loan_amnt, annual_inc
  revol_bal_to_income        0.002   0.192   0.230           revol_bal, annual_inc
    open_to_total_acc        0.017   0.471   0.493             open_acc, total_acc

Checks passed:
    every loan is in exactly one split
    train ends before valid starts, valid ends before test starts
    no loan id appears in two splits

Files written:
    data/processed/04_train.parquet
    data/processed/04_valid.parquet
    data/processed/04_test.parquet
    reports/04_split_summary.csv
    reports/04_feature_summary.csv
    reports/04_summary.json
```

- **衍生特征只用申请时的信息**：FICO 区间中点、信用历史长度（按"发放日期 − 最早信用账户日期"计算，而不是"今天 − 最早日期"，否则老贷款的值会被夸大）、贷款额/收入、循环余额/收入、开放账户/总账户。分母为 0 时得到缺失值，而不是无穷大。
- **按发放年份切分，从不随机**：训练 2007 至 2013（175,426 笔）、验证 2014（162,570 笔）、测试 2015（283,026 笔）。随机切分会让模型"偷看"同一时期的经济环境，得到过于乐观的分数。
- **违约率逐年上升**：训练集 12.6%，2014 年 13.7%，2015 年 14.9%。模型在训练集上学到的平均违约率会低于测试年份，这也是第 5 步要在验证年份上做概率校准的原因之一。
- **出错就停止**：脚本断言每笔贷款恰好属于一个集合、训练集最晚日期早于验证集最早日期（验证集与测试集同理），并且任何贷款 id 都不会出现在两个集合中。
- **配置记录特征来源**：每个衍生特征来自哪些原始列都写在 `config.yaml` 的 `derived_from` 中，第 5 步的泄漏检查会顺着这个映射追查到原始列，所以"用放款后的列造出来的特征"也会被拦下。

## Step 05: train models (`python src/05_train_models.py`, about 4 minutes)

```text
======================================================================
STEP 05 SUMMARY: train, tune, select
======================================================================
Train 175,426 loans (2007-2013), validate 162,570 loans (2014); test year not read
CV folds (train years -> validation year): ['2007-2010 -> 2011', '2007-2011 -> 2012', '2007-2012 -> 2013']

Model comparison:
              model  cv_auc  train_auc  valid_auc  valid_pr_auc  valid_brier  train_valid_gap  minutes
        naive_bayes  0.6090     0.6197     0.6082        0.1788       0.1992           0.0115   0.1119
logistic_regression  0.6574     0.6646     0.6540        0.2177       0.2404           0.0106   0.3627
      decision_tree  0.6267     0.6465     0.6239        0.1951       0.2437           0.0226   0.1925
      random_forest  0.6579     0.7460     0.6571        0.2212       0.2198           0.0890   1.5961
  gradient_boosting  0.6569     0.6908     0.6601        0.2234       0.2337           0.0306   0.3573

Class weighting (best CV AUC):
              model  best_cv_auc_unweighted  best_cv_auc_weighted
        naive_bayes                  0.6090                0.6090
logistic_regression                  0.6572                0.6574
      decision_tree                  0.6225                0.6267
      random_forest                  0.6568                0.6579
  gradient_boosting                  0.6564                0.6569

Selected: logistic_regression (best valid AUC 0.6601 by gradient_boosting; tolerance 0.01)
Best params: {'classifier__C': 0.1, 'classifier__class_weight': 'balanced', 'classifier__l1_ratio': 1.0}
Calibration (isotonic, fit on 2014): mean PD 0.4834 -> 0.1373 vs observed 0.1373

2012-era bureau field experiment (train 2012-2013, validate 2014):
              model  train_loans  extra_fields  share_train_rows_without_block  valid_auc_without  valid_auc_with  auc_difference  difference_ci_low  difference_ci_high
logistic_regression       143892            37                           0.157             0.6565          0.6760          0.0196             0.0179              0.0214
  gradient_boosting       143892            37                           0.157             0.6595          0.6779          0.0184             0.0168              0.0200

Files written:
    models/naive_bayes.joblib
    models/logistic_regression.joblib
    models/decision_tree.joblib
    models/random_forest.joblib
    models/gradient_boosting.joblib
    models/final_model.joblib
    data/processed/05_valid_predictions.parquet
    reports/figures/05_roc_validation.png
    reports/figures/05_logreg_odds_ratios.png
    reports/figures/05_rf_feature_importance.png
    reports/figures/05_decision_tree.png
    reports/05_model_comparison.csv
    reports/05_class_weight_comparison.csv
    reports/05_logreg_odds_ratios.csv
    reports/05_rf_feature_importance.csv
    reports/05_bureau_experiment.csv
    reports/05_summary.json
```

- **所有预处理都在 Pipeline 里**：依次是中位数填补、对偏态金额做 log1p、用训练数据学到的 Tukey 外栅栏（k=3）截尾、标准化，类别变量做 one-hot。交叉验证的每一折都只在该折的训练年份上重新学习这些参数，验证年份的信息不会混进来。对 IQR = 0 的"几乎全是 0"的计数列（如 delinq_2yrs），Tukey 栅栏会把所有非零值截成 0，所以改用训练集 99.9% 分位数作为上限。
- **按时间滚动的交叉验证**：用 2007 至 2010 年训练、2011 年验证，用 2007 至 2011 年训练、2012 年验证，用 2007 至 2012 年训练、2013 年验证，验证年份总是晚于训练年份，模拟"用过去预测未来"。5 个模型加起来约 3 分钟，没有需要缩小的网格。
- **选择规则选中了逻辑回归**：验证 AUC 最高的是梯度提升（0.660），逻辑回归（0.654）在 0.01 以内，所以选更简单、可解释的逻辑回归。随机森林训练 AUC 0.746、验证 0.657，差距 0.089，过拟合最明显；逻辑回归差距只有 0.011。最优参数是 L1（l1_ratio = 1）加 `class_weight="balanced"`。
- **类别权重与校准**：balanced 权重对 AUC 几乎没有影响（差异 ≤ 0.004），因为 AUC 只看排序；但它让平均预测违约率变成 48%，远高于真实的 13.7%。所以用 2014 年数据做 isotonic 校准，平均 PD 校准到 13.73%，与真实违约率一致。不使用 SMOTE。
- **2012 年征信字段实验**：只用 2012 至 2013 年训练，加入这 37 个字段后，2014 年 AUC 提升约 0.02（逻辑回归 +0.0196，梯度提升 +0.0184），bootstrap 95% 置信区间都不包含 0，说明提升是真实的。这是后续最值得做的改进：只用 2012 年以后的数据训练一个包含这些字段的模型。

## Step 06: evaluate (`python src/06_evaluate.py`)

```text
======================================================================
STEP 06 SUMMARY: final evaluation on the test year
======================================================================
Model: logistic_regression (calibrated, isotonic); test loans 283,026, default rate 14.89%
ROC-AUC 0.6549  (95% CI 0.6523-0.6576)
KS      0.2226  (95% CI 0.2181-0.2274)
PR-AUC  0.2311   Brier 0.1222   log loss 0.4025
Mean predicted PD 0.1336 vs observed 0.1489
LC sub-grade benchmark AUC 0.6787
AUC train 0.6643 / valid 0.6547 / test 0.6549 (train - test gap 0.0094)

At cutoff 0.151 (max F1 on 2014): approve 63.5%, precision 0.223, recall 0.547, F1 0.317, kappa 0.134
    TN 160,651  FP 80,243  FN 19,074  TP 23,058

Lift by decile (1 = riskiest):
decile  loans  defaults  mean_pd  default_rate   lift  cumulative_share_of_defaults
     1  28303      7945   0.2596        0.2807 1.8857                        0.1886
     2  28303      6305   0.2069        0.2228 1.4965                        0.3382
     3  28302      5521   0.1752        0.1951 1.3104                        0.4693
     4  28303      4940   0.1532        0.1745 1.1725                        0.5865
     5  28302      4339   0.1350        0.1533 1.0299                        0.6895
     6  28303      3771   0.1184        0.1332 0.8950                        0.7790
     7  28302      3299   0.0982        0.1166 0.7830                        0.8573
     8  28303      2740   0.0845        0.0968 0.6503                        0.9223
     9  28302      2118   0.0665        0.0748 0.5027                        0.9726
    10  28303      1154   0.0391        0.0408 0.2739                        1.0000

Files written:
    data/processed/06_test_predictions.parquet
    reports/figures/06_roc_pr_test.png
    reports/figures/06_ks_test.png
    reports/figures/06_calibration_test.png
    reports/figures/06_confusion_test.png
    reports/figures/06_lift_test.png
    reports/figures/06_partial_dependence.png
    reports/06_lift_table.csv
    reports/06_test_metrics.json
    reports/06_summary.json
```

- **测试集只打分一次**：2015 年的 283,026 笔贷款在整个流程里只由这个脚本打分，结果存到 `06_test_predictions.parquet`，第 7 步直接读这个文件，不会再调用模型。
- **排序能力稳定**：测试 AUC 0.655（bootstrap 95% CI 0.652 至 0.658），KS 0.223；训练 / 验证 / 测试 AUC 为 0.664 / 0.655 / 0.655，几乎没有过拟合。风险最高的 10% 贷款违约率 28.1%，是平均水平的 1.9 倍；风险最低的 10% 只有 4.1%。
- **诚实的基准比较**：LC 自己的 sub-grade 在测试集上的 AUC 是 0.679，比我们高 0.024。原因是 LC 能看到完整的征信报告（包括我们主模型排除的 2012 年征信字段），第 5 步的实验也显示这些字段大约能带来 +0.02 的 AUC。
- **校准与数据漂移**：模型在 2014 年做的校准，平均预测违约率 13.4%，而 2015 年实际是 14.9%。校准曲线整体略高于对角线，说明各风险段都有轻微低估，这是违约率逐年上升带来的漂移，实际使用时需要定期重新校准。
- **阈值指标与部分依赖**：在验证集 F1 最优的阈值 0.151 下，测试集召回率 54.7%、精确率 22.3%、kappa 0.134；不平衡数据下 accuracy 没有参考价值。部分依赖图显示 FICO 越高、收入越高，违约概率越低；DTI、循环额度使用率、近 6 个月查询次数越高，违约概率越高。查询次数在 4 次以后变平，是因为 Pipeline 里的 Tukey 截尾。

## Step 07: business decision (`python src/07_business_decision.py`)

```text
======================================================================
STEP 07 SUMMARY: business decision
======================================================================
Validation 2014: best cutoff PD < 1.000 -> approve 100.0%, profit $180.5M vs approve-all $180.5M
Break-even check: average paid loan earns $1,977, average default loses $4,339 -> break-even PD 0.313
Test 2015 at the same cutoff: approve 100.0%, profit $230.3M (-0.0% vs approve-all); best possible cutoff on test would give $230.4M

Policy comparison on 2015 test loans:
                                   policy  approval_rate  default_rate_approved  defaults_avoided  good_loans_declined  profit_$M  vs_all_$M  profit_per_approved_loan
                              approve all          1.000                  0.149                 0                    0     230.27       0.00                   813.598
                        reject grades F-G          0.994                  0.147               690                  916     230.78       0.51                   820.056
LC sub-grade, same approval rate as model          1.000                  0.149                 1                    0     230.27       0.00                   813.607
             model: approve if PD < 1.000          1.000                  0.149                 0                    1     230.27      -0.00                   813.591

Sensitivity (cutoff chosen on 2014, applied to 2015):
                      scenario  break_even_pd_2014  cutoff_from_2014  approval_rate_2015  default_rate_approved_2015  profit_model_$M  profit_approve_all_$M  profit_lc_same_rate_$M  model_vs_all_$M  best_possible_2015_$M
base case (realized cash only)               0.313             1.000               1.000                       0.149          230.267                230.269                 230.271           -0.003                230.405
        1% fee + 0%/yr funding               0.293             1.000               1.000                       0.149          191.649                191.652                 191.654           -0.003                192.089
        1% fee + 2%/yr funding               0.233             0.324               0.995                       0.148           83.460                 82.923                  84.091            0.537                 85.609
        1% fee + 3%/yr funding               0.203             0.276               0.989                       0.147           30.350                 28.559                  30.915            1.792                 37.653
        1% fee + 5%/yr funding               0.142             0.183               0.760                       0.119          -47.475                -80.170                 -45.673           32.695                 -0.269

Files written:
    reports/07_profit_curve_valid.csv
    reports/07_profit_curve_test.csv
    reports/07_policy_comparison.csv
    reports/figures/07_profit_curve.png
    reports/figures/07_policy_comparison.png
    reports/figures/07_risk_vs_volume.png
    reports/07_sensitivity.csv
    reports/figures/07_sensitivity.png
    reports/07_summary.json
```

- **利润定义**：每笔贷款的实际利润 = total_pymnt − funded_amnt − collection_recovery_fee。第 2 步已经验证 total_pymnt 包含回收款，所以不重复加。阈值只在 2014 验证年份上选择，然后原样用于 2015 测试年份。
- **基准情形的结论是"全部批准"**：结清贷款平均赚 $1,977，违约贷款平均亏 $4,339，盈亏平衡 PD = 1977 / (1977 + 4339) = 0.313。但模型几乎没有贷款的 PD 超过 0.31，而且即使风险最高的 10% 贷款（违约率 28%）平均利率也有 15%，每笔仍赚约 $353。原因是 LC 已经用利率给风险定了价，在资金免费的假设下，拒绝任何一组贷款都会减少利润。
- **敏感性分析：资金有成本时阈值才有意义**：加入 1% 服务费和资金成本（年利率 × 1.5 年平均余额）后，盈亏平衡 PD 从 0.31 降到 0.14。资金成本 5%/年时，按 2014 年选出的阈值在 2015 年只批准 76%，比全部批准少亏 $32.7M（−$47.5M vs −$80.2M）；3%/年时多赚 $1.8M。
- **诚实的局限**：在每个情形中，LC sub-grade 按相同批准率排序都略好于我们的模型（与 AUC 0.679 vs 0.655 一致）。在 3% 情形下，2015 年事后最优可以赚 $37.7M，而用 2014 年选出的阈值只赚 $30.4M，因为违约率上升导致阈值偏松（数据漂移）。
- **业务建议**：这个模型的价值不在于"按 LC 现有定价决定拒绝谁"，而在于：(1) 当资金成本较高时，提供一个可解释、稳定的拒绝阈值；(2) 每年重新校准阈值，以应对违约率漂移；(3) 加入 2012 年以后的征信字段（+0.02 AUC），缩小与 LC 自身评分的差距。


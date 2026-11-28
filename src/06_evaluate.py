"""Step 06: Evaluate the final model on the 2015 test year (scored exactly once).

Purpose
    Evaluation. Score the held-out test year once with the calibrated final model and
    report ranking (ROC-AUC with bootstrap CI, KS, PR-AUC, lift by decile), probability
    quality (Brier score, calibration curve), classification at a cutoff (confusion matrix,
    precision, recall, F1, kappa), the train / valid / test AUC gap, Lending Club's own
    sub-grade as a benchmark, and partial dependence plots.

Inputs
    models/final_model.joblib, models/final_model.json
    data/processed/04_train.parquet, 04_test.parquet, 05_valid_predictions.parquet
    config.yaml  (evaluation, features, plots)

Outputs
    data/processed/06_test_predictions.parquet   test PDs + columns step 07 needs for profit
    reports/06_test_metrics.json
    reports/06_lift_table.csv
    reports/figures/06_*.png    ROC/PR, KS, calibration, confusion matrix, lift, partial dependence
    reports/06_summary.json

Run
    python src/06_evaluate.py
"""

import joblib
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils import (
    apply_plot_style,
    get_path,
    load_config,
    load_json,
    load_parquet,
    log,
    relative,
    save_csv,
    save_figure,
    save_json,
    save_parquet,
    silence_false_matmul_warnings,
)

PROFIT_COLUMNS = ["funded_amnt", "total_pymnt", "collection_recovery_fee"]


def prepare_X(loans, features, categorical):
    """Same feature preparation as step 05: categories become plain text."""
    X = loans[features].copy()
    for column in categorical:
        X[column] = X[column].astype(str)
    return X


def ks_statistic(y, probabilities):
    """Largest gap between the cumulative score distributions of defaulters and payers."""
    fpr, tpr, _ = roc_curve(y, probabilities)
    return float(np.max(tpr - fpr))


def bootstrap_interval(metric, y, probabilities, n_samples, level, seed):
    """Percentile bootstrap: resample loans with replacement and recompute the metric."""
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_samples):
        index = rng.integers(0, n, n)
        values.append(metric(y[index], probabilities[index]))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return {"estimate": float(metric(y, probabilities)), "ci_low": float(low),
            "ci_high": float(high)}


def best_f1_threshold(y, probabilities):
    """Cutoff with the highest F1 on the given data (used on the validation year)."""
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def classification_metrics(y, probabilities, threshold):
    """Predict default when PD >= threshold (that loan would be declined)."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {"threshold": threshold, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "accuracy": float((tp + tn) / len(y)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "kappa": float(cohen_kappa_score(y, predicted)),
            "approval_rate": float((predicted == 0).mean())}


def lift_table(y, probabilities, n_deciles):
    """Decile 1 = the 10% of loans with the highest predicted PD."""
    table = pd.DataFrame({"y": y, "pd": probabilities})
    riskiest_first = table["pd"].rank(method="first", ascending=False)
    table["decile"] = pd.qcut(riskiest_first, n_deciles, labels=range(1, n_deciles + 1))
    grouped = table.groupby("decile", observed=True).agg(
        loans=("y", "size"), defaults=("y", "sum"), mean_pd=("pd", "mean"))
    grouped["default_rate"] = grouped["defaults"] / grouped["loans"]
    grouped["lift"] = grouped["default_rate"] / table["y"].mean()
    grouped["cumulative_share_of_defaults"] = grouped["defaults"].cumsum() / table["y"].sum()
    return grouped.reset_index().round(4)


def sub_grade_score(sub_grade):
    """A1 -> 1 ... G5 -> 35, so Lending Club's grade can be scored like a PD."""
    order = [f"{letter}{number}" for letter in "ABCDEFG" for number in range(1, 6)]
    rank = {grade: position + 1 for position, grade in enumerate(order)}
    return sub_grade.astype(str).map(rank).astype(float)


def plot_roc_pr(y, model_pd, benchmark_score, colors, path, plt):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    curves = [("Final model", model_pd, colors["color_paid"]),
              ("LC sub-grade (benchmark)", benchmark_score, colors["color_default"])]
    for label, score, color in curves:
        fpr, tpr, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        left.plot(fpr, tpr, color=color, linewidth=2,
                  label=f"{label} (AUC {roc_auc_score(y, score):.3f})")
        right.plot(recall, precision, color=color, linewidth=2,
                   label=f"{label} (AP {average_precision_score(y, score):.3f})")
    left.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=colors["color_neutral"])
    right.axhline(y.mean(), linestyle="--", linewidth=1, color=colors["color_neutral"],
                  label=f"no skill ({y.mean():.3f})")
    left.set(title="ROC curve (test 2015)", xlabel="False positive rate",
             ylabel="True positive rate")
    right.set(title="Precision-recall curve (test 2015)", xlabel="Recall", ylabel="Precision")
    left.legend(loc="lower right", fontsize=8)
    right.legend(loc="upper right", fontsize=8)
    return save_figure(fig, path)


def plot_ks(y, probabilities, ks, colors, path, plt):
    """Cumulative share of payers and defaulters below each PD; KS is the widest gap."""
    grid = np.linspace(0, np.quantile(probabilities, 0.999), 400)
    payers = np.searchsorted(np.sort(probabilities[y == 0]), grid) / (y == 0).sum()
    defaulters = np.searchsorted(np.sort(probabilities[y == 1]), grid) / (y == 1).sum()
    widest = np.argmax(payers - defaulters)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(grid, payers, color=colors["color_paid"], linewidth=2, label="Fully paid")
    ax.plot(grid, defaulters, color=colors["color_default"], linewidth=2, label="Default")
    ax.vlines(grid[widest], defaulters[widest], payers[widest],
              color=colors["color_text"], linewidth=1.5, label=f"KS = {ks:.3f}")
    ax.set(title="KS: cumulative distribution of predicted PD (test 2015)",
           xlabel="Predicted PD", ylabel="Cumulative share of loans")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="lower right")
    return save_figure(fig, path)


def plot_calibration(y, probabilities, n_bins, colors, path, plt):
    observed, predicted = calibration_curve(y, probabilities, n_bins=n_bins, strategy="quantile")
    limit = max(observed.max(), predicted.max()) * 1.1
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, limit], [0, limit], linestyle="--", linewidth=1, color=colors["color_neutral"],
            label="perfect calibration")
    ax.plot(predicted, observed, marker="o", markersize=6, linewidth=2,
            color=colors["color_paid"], label="final model (deciles)")
    ax.set(xlim=(0, limit), ylim=(0, limit), title="Calibration (test 2015)",
           xlabel="Mean predicted PD", ylabel="Observed default rate")
    ax.legend(loc="upper left", fontsize=8)
    return save_figure(fig, path)


def plot_confusion(metrics, colors, path, plt):
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(matrix, cmap="Blues")
    for (row, column), count in np.ndenumerate(matrix):
        share = count / matrix.sum()
        text_color = "white" if count > matrix.max() / 2 else colors["color_text"]
        ax.text(column, row, f"{count:,}\n({share:.1%})", ha="center", va="center",
                color=text_color)
    ax.set_xticks([0, 1], ["Approve (PD < cutoff)", "Decline"])
    ax.set_yticks([0, 1], ["Fully paid", "Default"])
    ax.set(xlabel="Decision", ylabel="Actual outcome",
           title=f"Confusion matrix (cutoff {metrics['threshold']:.3f}, max F1 on 2014)")
    ax.grid(False)
    return save_figure(fig, path)


def plot_lift(lift, overall_rate, colors, path, plt):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(lift["decile"].astype(str), lift["default_rate"], width=0.6,
           color=colors["color_default"])
    ax.axhline(overall_rate, linestyle="--", linewidth=1, color=colors["color_text_secondary"],
               label=f"overall {overall_rate:.1%}")
    for x, (rate, lift_value) in enumerate(zip(lift["default_rate"], lift["lift"])):
        ax.text(x, rate, f"{lift_value:.1f}x", ha="center", va="bottom", fontsize=8)
    ax.set(title="Default rate by predicted-risk decile (labels = lift)",
           xlabel="Decile (1 = riskiest 10%)", ylabel="Observed default rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    return save_figure(fig, path)


def plot_partial_dependence(model, X_sample, features, colors, path, plt):
    """Average predicted PD as one feature varies, others held at their observed values."""
    fig, ax = plt.subplots(figsize=(11, 6.5))
    display = PartialDependenceDisplay.from_estimator(
        model, X_sample, features, kind="average", grid_resolution=30,
        percentiles=(0.02, 0.98), ax=ax, n_cols=3,
        line_kw={"color": colors["color_paid"], "linewidth": 2})
    for axis in display.axes_.flat:
        axis.set_ylabel("Predicted PD")
    fig.suptitle("Partial dependence of the calibrated PD (training sample)",
                 fontweight="bold")
    return save_figure(fig, path)


def print_summary(summary, lift):
    m = summary["metrics"]
    print("\n" + "=" * 70)
    print("STEP 06 SUMMARY: final evaluation on the test year")
    print("=" * 70)
    print(f"Model: {summary['model']} (calibrated, {summary['calibration']}); "
          f"test loans {summary['test_loans']:,}, default rate {m['observed_default_rate']:.2%}")
    auc = m["roc_auc"]
    ks = m["ks"]
    print(f"ROC-AUC {auc['estimate']:.4f}  (95% CI {auc['ci_low']:.4f}-{auc['ci_high']:.4f})")
    print(f"KS      {ks['estimate']:.4f}  (95% CI {ks['ci_low']:.4f}-{ks['ci_high']:.4f})")
    print(f"PR-AUC  {m['pr_auc']:.4f}   Brier {m['brier']:.4f}   log loss {m['log_loss']:.4f}")
    print(f"Mean predicted PD {m['mean_pd']:.4f} vs observed {m['observed_default_rate']:.4f}")
    print(f"LC sub-grade benchmark AUC {m['benchmark_sub_grade_auc']:.4f}")
    gap = summary["auc_by_split"]
    print(f"AUC train {gap['train']:.4f} / valid {gap['valid']:.4f} / test {gap['test']:.4f} "
          f"(train - test gap {gap['train'] - gap['test']:.4f})")
    c = summary["at_cutoff"]
    print(f"\nAt cutoff {c['threshold']:.3f} (max F1 on 2014): approve {c['approval_rate']:.1%}, "
          f"precision {c['precision']:.3f}, recall {c['recall']:.3f}, F1 {c['f1']:.3f}, "
          f"kappa {c['kappa']:.3f}")
    print(f"    TN {c['tn']:,}  FP {c['fp']:,}  FN {c['fn']:,}  TP {c['tp']:,}")
    print("\nLift by decile (1 = riskiest):")
    print(lift.to_string(index=False))
    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    silence_false_matmul_warnings()
    config = load_config()
    eval_config = config["evaluation"]
    processed_dir = get_path(config, "processed_dir")
    reports_dir = get_path(config, "reports_dir")
    figures_dir = get_path(config, "figures_dir")
    models_dir = get_path(config, "models_dir")
    target = config["target"]["name"]
    colors = config["plots"]
    plt = apply_plot_style(config)

    model = joblib.load(models_dir / "final_model.joblib")
    model_info = load_json(models_dir / "final_model.json")
    features = model_info["features"]
    categorical = config["features"]["categorical"]
    expected = (config["features"]["numeric"] + config["features"]["binary"]
                + config["features"]["categorical"])
    assert sorted(features) == sorted(expected), "Saved model features differ from config.yaml"

    test = load_parquet(processed_dir / "04_test.parquet")
    train = load_parquet(processed_dir / "04_train.parquet")
    valid_predictions = load_parquet(processed_dir / "05_valid_predictions.parquet")

    # The one and only time the test year is scored.
    test_pd = model.predict_proba(prepare_X(test, features, categorical))[:, 1]
    y_test = test[target].to_numpy()
    log(f"scored {len(test):,} test loans once")

    train_pd = model.predict_proba(prepare_X(train, features, categorical))[:, 1]
    y_valid = valid_predictions[target].to_numpy()
    valid_pd = valid_predictions["pd_final"].to_numpy()
    threshold = best_f1_threshold(y_valid, valid_pd)

    n_boot = eval_config["bootstrap_samples"]
    level = eval_config["ci_level"]
    benchmark = sub_grade_score(test["sub_grade"]).to_numpy()
    metrics = {
        "roc_auc": bootstrap_interval(roc_auc_score, y_test, test_pd, n_boot, level,
                                      config["seed"]),
        "ks": bootstrap_interval(ks_statistic, y_test, test_pd, n_boot, level, config["seed"]),
        "pr_auc": float(average_precision_score(y_test, test_pd)),
        "brier": float(brier_score_loss(y_test, test_pd)),
        "brier_no_skill": float(y_test.mean() * (1 - y_test.mean())),
        "log_loss": float(log_loss(y_test, test_pd)),
        "mean_pd": float(test_pd.mean()),
        "observed_default_rate": float(y_test.mean()),
        "benchmark_sub_grade_auc": float(roc_auc_score(y_test, benchmark)),
    }
    at_cutoff = classification_metrics(y_test, test_pd, threshold)
    auc_by_split = {"train": float(roc_auc_score(train[target], train_pd)),
                    "valid": float(roc_auc_score(y_valid, valid_pd)),
                    "test": metrics["roc_auc"]["estimate"]}
    lift = lift_table(y_test, test_pd, eval_config["n_deciles"])
    log("metrics and bootstrap intervals done")

    predictions = test[["id", "issue_date", "grade", "sub_grade", "int_rate", target]
                       + PROFIT_COLUMNS].copy()
    predictions["pd_final"] = test_pd
    written = [save_parquet(predictions, processed_dir / "06_test_predictions.parquet")]

    X_sample = prepare_X(train.sample(eval_config["pdp_sample_size"], random_state=config["seed"]),
                         features, categorical)
    written.append(plot_roc_pr(y_test, test_pd, benchmark, colors,
                               figures_dir / "06_roc_pr_test.png", plt))
    written.append(plot_ks(y_test, test_pd, metrics["ks"]["estimate"], colors,
                           figures_dir / "06_ks_test.png", plt))
    written.append(plot_calibration(y_test, test_pd, eval_config["calibration_bins"], colors,
                                    figures_dir / "06_calibration_test.png", plt))
    written.append(plot_confusion(at_cutoff, colors, figures_dir / "06_confusion_test.png", plt))
    written.append(plot_lift(lift, y_test.mean(), colors, figures_dir / "06_lift_test.png", plt))
    written.append(plot_partial_dependence(model, X_sample, eval_config["pdp_features"], colors,
                                           figures_dir / "06_partial_dependence.png", plt))
    log("figures done")

    written.append(save_csv(lift, reports_dir / "06_lift_table.csv"))
    test_metrics = {"model": model_info["model"], "metrics": metrics, "at_cutoff": at_cutoff,
                    "cutoff_rule": "max F1 on the validation year", "auc_by_split": auc_by_split}
    written.append(save_json(test_metrics, reports_dir / "06_test_metrics.json"))

    summary = {"model": model_info["model"], "calibration": model_info["calibration"],
               "test_loans": len(test), **test_metrics}
    summary_path = reports_dir / "06_summary.json"
    summary["files_written"] = [relative(p) for p in written + [summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, lift)


if __name__ == "__main__":
    main()

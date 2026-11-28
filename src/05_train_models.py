"""Step 05: Train, tune and compare five models; select and calibrate the final one.

Purpose
    Modeling. Every model is a scikit-learn Pipeline that imputes, log transforms, clips,
    scales and one-hot encodes before the classifier, so all preprocessing is learned from
    training data only.
    Hyperparameters are tuned with GridSearchCV on time-ordered folds inside 2007-2013
    (train on earlier years, validate on the next year). Models are compared on the 2014
    validation year; a simpler model wins if it is within 0.01 AUC of the best. The winner's
    probabilities are calibrated on 2014. The 2015 test year is NOT read here.
    Also runs the 2012-era bureau field experiment.

Inputs
    data/processed/04_train.parquet, 04_valid.parquet
    config.yaml  (features, column_audit, pipeline, cv, models, selection, experiment)

Outputs
    models/<model>.joblib + models/<model>.json       each tuned model, its params and metrics
    models/final_model.joblib + final_model.json      selected, calibrated model
    data/processed/05_valid_predictions.parquet       validation-year PDs of every model
    reports/05_model_comparison.csv                   one row per model
    reports/05_class_weight_comparison.csv            CV AUC with and without class weights
    reports/05_logreg_odds_ratios.csv, 05_rf_feature_importance.csv
    reports/05_bureau_experiment.csv
    reports/figures/05_*.png                          ROC curves, odds ratios, importance, tree
    reports/05_summary.json

Run
    python src/05_train_models.py
"""

import importlib.util
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

from utils import (
    TukeyClipper,
    apply_plot_style,
    get_path,
    load_config,
    load_parquet,
    log,
    relative,
    save_csv,
    save_figure,
    save_json,
    save_parquet,
    silence_false_matmul_warnings,
)


def model_feature_lists(feature_config, extra_numeric=None):
    """(log-transformed numeric, other numeric, binary, categorical) feature names."""
    numeric = feature_config["numeric"] + (extra_numeric or [])
    log_numeric = [c for c in numeric if c in feature_config["log_transform"]]
    plain_numeric = [c for c in numeric if c not in feature_config["log_transform"]]
    return log_numeric, plain_numeric, feature_config["binary"], feature_config["categorical"]


def all_features(feature_lists):
    log_numeric, plain_numeric, binary, categorical = feature_lists
    return log_numeric + plain_numeric + binary + categorical


def audit_lookup(config):
    """column -> (decision, known_at_application), from the column_audit in config.yaml."""
    lookup = {}
    for group in config["column_audit"]:
        for column in group["columns"]:
            lookup[column] = (group["decision"], group["known_at_application"])
    return lookup


def check_features_are_leak_free(features, config, allowed_decisions=("feature",)):
    """Fail if a model feature, or any raw column it is built from, was recorded after issue.

    Derived features may also use 'key' columns (issue_d is the reference date for credit
    history length); raw features must be audited with an allowed decision.
    """
    audit = audit_lookup(config)
    derived_from = config["features"]["derived_from"]
    for feature in features:
        sources = derived_from.get(feature, [feature])
        allowed = set(allowed_decisions)
        if feature in derived_from:
            allowed.add("key")
        for source in sources:
            assert source in audit, f"{feature} <- {source}: column is not in column_audit"
            decision, known_at_application = audit[source]
            assert known_at_application, (
                f"LEAKAGE: {feature} <- {source} is only known after the loan was issued")
            assert decision in allowed, (
                f"{feature} <- {source}: audit decision '{decision}' is not allowed as a feature")


def prepare_X(loans, features, categorical):
    """Select the feature columns; categories become plain text for the one-hot encoder."""
    X = loans[features].copy()
    for column in categorical:
        X[column] = X[column].astype(str)
    return X


def build_preprocessor(feature_lists, pipeline_config):
    """Median imputation, log for skewed amounts, Tukey clipping, scaling, one-hot encoding.

    All of these learn something (medians, fences, means, categories), so they live in the
    pipeline and are fit on the training rows of each fold only.
    """
    log_numeric, plain_numeric, binary, categorical = feature_lists
    clipper = TukeyClipper(k=pipeline_config["tukey_k"],
                           fallback_quantile=pipeline_config["fallback_quantile"])
    log_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("clip", clipper),
        ("scale", StandardScaler()),
    ])
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", clone(clipper)),
        ("scale", StandardScaler()),
    ])
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                           min_frequency=pipeline_config["min_category_frequency"])
    return ColumnTransformer([
        ("log", log_steps, log_numeric),
        ("num", numeric_steps, plain_numeric),
        ("bin", "passthrough", binary),
        ("cat", onehot, categorical),
    ])


def build_classifier(name, params, seed):
    if name == "naive_bayes":
        return GaussianNB(**params)
    if name == "logistic_regression":
        return LogisticRegression(random_state=seed, **params)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, **params)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(name, model_config, feature_lists, config):
    return Pipeline([
        ("preprocess", build_preprocessor(feature_lists, config["pipeline"])),
        ("classifier", build_classifier(name, model_config["params"], config["seed"])),
    ])


def expanding_year_folds(issue_years, n_folds):
    """Train on all years before Y, validate on Y, for each of the last n_folds years.

    With training years 2007-2013 and 3 folds: train 2007-2010 and validate 2011, train
    2007-2011 and validate 2012, train 2007-2012 and validate 2013. Validation is always
    later than training, as it would be in production.
    """
    issue_years = np.asarray(issue_years)
    years = np.sort(np.unique(issue_years))
    folds = []
    for validation_year in years[-n_folds:]:
        train_index = np.where(issue_years < validation_year)[0]
        validation_index = np.where(issue_years == validation_year)[0]
        folds.append((train_index, validation_index))
    return folds


def available_models(config):
    """Model names from config, skipping xgboost when it is not installed."""
    names = []
    for name in config["models"]:
        if name == "xgboost" and importlib.util.find_spec("xgboost") is None:
            log("xgboost is not installed; skipping it")
            continue
        names.append(name)
    return names


def tune_model(name, config, feature_lists, X_train, y_train, folds):
    """GridSearchCV over the model's grid with time-ordered folds; refit on all training years."""
    model_config = config["models"][name]
    search = GridSearchCV(build_pipeline(name, model_config, feature_lists, config),
                          param_grid=model_config["grid"], scoring="roc_auc", cv=folds,
                          n_jobs=-1, refit=True)
    start = time.perf_counter()
    search.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    log(f"{name}: {len(search.cv_results_['params'])} candidates x {len(folds)} folds "
        f"in {seconds / 60:.1f} min, CV AUC {search.best_score_:.4f}")
    return search, seconds


def best_cv_auc_by_weighting(name, search):
    """Best CV AUC with and without class weighting (equal priors for naive Bayes)."""
    results = pd.DataFrame(search.cv_results_)
    if "param_classifier__class_weight" in results:
        weighting = results["param_classifier__class_weight"].astype(str)
        is_weighted = weighting == "balanced"
    elif "param_classifier__priors" in results:
        is_weighted = results["param_classifier__priors"].astype(str) != "None"
    else:
        return None
    return {"model": name,
            "best_cv_auc_unweighted": results.loc[~is_weighted, "mean_test_score"].max(),
            "best_cv_auc_weighted": results.loc[is_weighted, "mean_test_score"].max()}


def evaluate_on(model, X, y):
    """Threshold-free metrics on one dataset."""
    probabilities = model.predict_proba(X)[:, 1]
    metrics = {"auc": roc_auc_score(y, probabilities),
               "pr_auc": average_precision_score(y, probabilities),
               "brier": brier_score_loss(y, probabilities),
               "mean_pd": float(probabilities.mean())}
    return metrics, probabilities


def select_model(comparison, selection_config):
    """Best validation AUC, unless a simpler model is within the tolerance."""
    best_auc = comparison["valid_auc"].max()
    close_enough = comparison[comparison["valid_auc"] >= best_auc - selection_config["auc_tolerance"]]
    for name in selection_config["simplicity_order"]:
        if name in close_enough["model"].values:
            return name
    raise AssertionError("No model met the selection rule")


def calibrate(model, X_valid, y_valid, method):
    """Fit one probability calibrator on the validation year, keeping the tuned model frozen."""
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method, ensemble=False)
    return calibrated.fit(X_valid, y_valid)


def logreg_odds_ratios(search):
    """exp(coefficient) per feature. Numeric features are standardized, so the odds ratio is
    the change in default odds for a one standard deviation increase."""
    pipeline = search.best_estimator_
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coefficients,
                          "odds_ratio": np.exp(coefficients)})
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False).drop(columns="abs_coefficient")


def forest_importance(search):
    """Mean decrease in impurity per transformed feature."""
    pipeline = search.best_estimator_
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importance = pipeline.named_steps["classifier"].feature_importances_
    table = pd.DataFrame({"feature": names, "importance": importance})
    return table.sort_values("importance", ascending=False)


def run_bureau_experiment(config, searches, train, valid, target):
    """Train on 2012-2013 with and without the 2012-era bureau fields; compare 2014 AUC."""
    experiment_config = config["experiment"]
    extra = [g for g in config["column_audit"]
             if g["group"] == experiment_config["audit_group"]][0]["columns"]
    first_year, last_year = experiment_config["train_years"]
    recent = train[train["issue_year"].between(first_year, last_year)]
    # A few of these fields are missing for most loans by design ("never happened"), so
    # "not collected" is measured as most of the block being empty.
    without_bureau_block = recent[extra].isna().mean(axis=1) > 0.5
    missing_share = float(without_bureau_block.mean())

    rng = np.random.default_rng(config["seed"])
    n_valid = len(valid)
    resamples = [rng.integers(0, n_valid, n_valid)
                 for _ in range(experiment_config["bootstrap_samples"])]

    rows = []
    for name in experiment_config["models"]:
        predictions = {}
        for label, extra_numeric in [("without", []), ("with", extra)]:
            feature_lists = model_feature_lists(config["features"], extra_numeric)
            features = all_features(feature_lists)
            check_features_are_leak_free(features, config, ("feature", "experiment"))
            pipeline = build_pipeline(name, config["models"][name], feature_lists, config)
            pipeline.set_params(**searches[name].best_params_)
            categorical = feature_lists[3]
            pipeline.fit(prepare_X(recent, features, categorical), recent[target])
            predictions[label] = pipeline.predict_proba(
                prepare_X(valid, features, categorical))[:, 1]

        y_valid = valid[target].to_numpy()
        auc_without = roc_auc_score(y_valid, predictions["without"])
        auc_with = roc_auc_score(y_valid, predictions["with"])
        differences = [roc_auc_score(y_valid[i], predictions["with"][i])
                       - roc_auc_score(y_valid[i], predictions["without"][i]) for i in resamples]
        rows.append({"model": name, "train_years": f"{first_year}-{last_year}",
                     "train_loans": len(recent), "extra_fields": len(extra),
                     "share_train_rows_without_block": round(missing_share, 3),
                     "valid_auc_without": round(auc_without, 4),
                     "valid_auc_with": round(auc_with, 4),
                     "auc_difference": round(auc_with - auc_without, 4),
                     "difference_ci_low": round(np.percentile(differences, 2.5), 4),
                     "difference_ci_high": round(np.percentile(differences, 97.5), 4)})
        log(f"experiment {name}: AUC without {auc_without:.4f}, with {auc_with:.4f}")
    return pd.DataFrame(rows)


def plot_roc_curves(y_valid, probabilities_by_model, selected, colors, path, plt):
    """Validation ROC of every model, one fixed color per model; the selected one is thicker."""
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    for color, (name, probabilities) in zip(colors["categorical"], probabilities_by_model.items()):
        fpr, tpr, _ = roc_curve(y_valid, probabilities)
        auc = roc_auc_score(y_valid, probabilities)
        is_selected = name == selected
        ax.plot(fpr, tpr, color=color, linewidth=2.5 if is_selected else 1.2,
                zorder=3 if is_selected else 2,
                label=f"{name} ({auc:.3f})" + ("  <- selected" if is_selected else ""))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=colors["color_neutral"])
    ax.set_xlabel("False positive rate (paid loans flagged)")
    ax.set_ylabel("True positive rate (defaults caught)")
    ax.set_title("ROC on the 2014 validation year (AUC)")
    ax.legend(loc="lower right", fontsize=8)
    return save_figure(fig, path)


def plot_odds_ratios(odds_table, top_n, colors, path, plt):
    table = odds_table.head(top_n).iloc[::-1]
    bar_colors = [colors["color_default"] if ratio > 1 else colors["color_paid"]
                  for ratio in table["odds_ratio"]]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(table["feature"], table["odds_ratio"] - 1, left=1, height=0.6, color=bar_colors)
    ax.axvline(1, color=colors["color_text_secondary"], linewidth=1)
    for y, ratio in enumerate(table["odds_ratio"]):
        ax.text(ratio, y, f" {ratio:.2f} ", va="center", fontsize=8,
                ha="left" if ratio > 1 else "right")
    ax.set_xlim(table["odds_ratio"].min() - 0.2, table["odds_ratio"].max() + 0.2)
    ax.set_xlabel("Odds ratio (orange raises default odds, blue lowers them)")
    ax.set_title(f"Logistic regression: top {top_n} odds ratios")
    ax.grid(axis="y", visible=False)
    return save_figure(fig, path)


def plot_importance(importance_table, top_n, colors, path, plt):
    table = importance_table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(table["feature"], table["importance"], height=0.6, color=colors["color_paid"])
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title(f"Random forest: top {top_n} features")
    ax.grid(axis="y", visible=False)
    return save_figure(fig, path)


def plot_decision_tree(search, depth, path, plt):
    pipeline = search.best_estimator_
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(pipeline.named_steps["classifier"], max_depth=depth, feature_names=names,
              class_names=["paid", "default"], filled=False, proportion=True,
              impurity=False, rounded=True, fontsize=8, ax=ax)
    ax.set_title(f"Decision tree, first {depth} levels (values = class shares; "
                 "numeric features are scaled)")
    return save_figure(fig, path)


def save_model(model, info, models_dir, name):
    joblib.dump(model, models_dir / f"{name}.joblib", compress=3)
    save_json(info, models_dir / f"{name}.json")
    return models_dir / f"{name}.joblib"


def print_summary(summary, comparison, weighting, experiment):
    print("\n" + "=" * 70)
    print("STEP 05 SUMMARY: train, tune, select")
    print("=" * 70)
    print(f"Train {summary['train_loans']:,} loans (2007-2013), validate "
          f"{summary['valid_loans']:,} loans (2014); test year not read")
    print(f"CV folds (train years -> validation year): {summary['folds']}")
    print("\nModel comparison:")
    columns = ["model", "cv_auc", "train_auc", "valid_auc", "valid_pr_auc", "valid_brier",
               "train_valid_gap", "minutes"]
    print(comparison[columns].to_string(index=False))
    print("\nClass weighting (best CV AUC):")
    print(weighting.to_string(index=False))
    print(f"\nSelected: {summary['selected_model']} "
          f"(best valid AUC {summary['best_valid_auc']:.4f} by {summary['best_model']}; "
          f"tolerance {summary['auc_tolerance']})")
    print(f"Best params: {summary['selected_params']}")
    print(f"Calibration ({summary['calibration']}, fit on 2014): mean PD "
          f"{summary['mean_pd_before_calibration']:.4f} -> {summary['mean_pd_after_calibration']:.4f}"
          f" vs observed {summary['valid_default_rate']:.4f}")
    print("\n2012-era bureau field experiment (train 2012-2013, validate 2014):")
    print(experiment.drop(columns=["train_years"]).to_string(index=False))
    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    silence_false_matmul_warnings()
    config = load_config()
    processed_dir = get_path(config, "processed_dir")
    reports_dir = get_path(config, "reports_dir")
    figures_dir = get_path(config, "figures_dir")
    models_dir = get_path(config, "models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    target = config["target"]["name"]
    colors = config["plots"]
    plt = apply_plot_style(config)

    train = load_parquet(processed_dir / "04_train.parquet")
    valid = load_parquet(processed_dir / "04_valid.parquet")
    # Folds are positions in the training table, so it must be in time order.
    train = train.sort_values("issue_date").reset_index(drop=True)

    feature_lists = model_feature_lists(config["features"])
    features = all_features(feature_lists)
    check_features_are_leak_free(features, config)
    categorical = feature_lists[3]
    X_train = prepare_X(train, features, categorical)
    X_valid = prepare_X(valid, features, categorical)
    assert list(X_train.columns) == features, "Unexpected columns reached the model"
    y_train = train[target].to_numpy()
    y_valid = valid[target].to_numpy()
    folds = expanding_year_folds(train["issue_year"], config["cv"]["n_folds"])
    fold_text = [f"{int(train['issue_year'].iloc[tr].min())}-"
                 f"{int(train['issue_year'].iloc[tr].max())} -> "
                 f"{int(train['issue_year'].iloc[va].min())}" for tr, va in folds]
    log(f"{len(features)} features passed the leakage check; folds {fold_text}")

    searches = {}
    rows = []
    weighting_rows = []
    valid_probabilities = {}
    written = []
    for name in available_models(config):
        search, seconds = tune_model(name, config, feature_lists, X_train, y_train, folds)
        searches[name] = search
        train_metrics, _ = evaluate_on(search.best_estimator_, X_train, y_train)
        valid_metrics, valid_probabilities[name] = evaluate_on(search.best_estimator_,
                                                               X_valid, y_valid)
        row = {"model": name, "cv_auc": search.best_score_,
               "train_auc": train_metrics["auc"], "valid_auc": valid_metrics["auc"],
               "valid_pr_auc": valid_metrics["pr_auc"], "valid_brier": valid_metrics["brier"],
               "train_valid_gap": train_metrics["auc"] - valid_metrics["auc"],
               "minutes": seconds / 60, "best_params": str(search.best_params_)}
        rows.append(row)
        weighting = best_cv_auc_by_weighting(name, search)
        if weighting is not None:
            weighting_rows.append(weighting)
        info = {"model": name, "best_params": search.best_params_, "metrics": row,
                "features": features, "seed": config["seed"],
                "sklearn_version": sklearn.__version__}
        written.append(save_model(search.best_estimator_, info, models_dir, name))

    comparison = pd.DataFrame(rows)
    rounded = ["cv_auc", "train_auc", "valid_auc", "valid_pr_auc", "valid_brier",
               "train_valid_gap", "minutes"]
    comparison[rounded] = comparison[rounded].round(4)
    weighting_table = pd.DataFrame(weighting_rows).round(4)

    selected = select_model(comparison, config["selection"])
    best_model = comparison.loc[comparison["valid_auc"].idxmax(), "model"]
    final_model = calibrate(searches[selected].best_estimator_, X_valid, y_valid,
                            config["selection"]["calibration"])
    calibrated_valid = final_model.predict_proba(X_valid)[:, 1]
    final_info = {"model": selected, "calibration": config["selection"]["calibration"],
                  "calibrated_on": "validation year",
                  "best_params": searches[selected].best_params_,
                  "valid_auc": float(roc_auc_score(y_valid, calibrated_valid)),
                  "features": features, "seed": config["seed"],
                  "sklearn_version": sklearn.__version__}
    written.append(save_model(final_model, final_info, models_dir, "final_model"))
    log(f"selected {selected}, calibrated on the validation year")

    predictions = valid[["id", "issue_date", "grade", target]].copy()
    for name, probabilities in valid_probabilities.items():
        predictions[f"pd_{name}"] = probabilities
    predictions["pd_final"] = calibrated_valid
    written.append(save_parquet(predictions, processed_dir / "05_valid_predictions.parquet"))

    odds = logreg_odds_ratios(searches["logistic_regression"])
    importance = forest_importance(searches["random_forest"])
    experiment = run_bureau_experiment(config, searches, train, valid, target)

    top_n = config["importance"]["top_n"]
    written.append(plot_roc_curves(y_valid, valid_probabilities, selected, colors,
                                   figures_dir / "05_roc_validation.png", plt))
    written.append(plot_odds_ratios(odds, top_n, colors,
                                    figures_dir / "05_logreg_odds_ratios.png", plt))
    written.append(plot_importance(importance, top_n, colors,
                                   figures_dir / "05_rf_feature_importance.png", plt))
    written.append(plot_decision_tree(searches["decision_tree"],
                                      config["importance"]["tree_plot_depth"],
                                      figures_dir / "05_decision_tree.png", plt))

    written.append(save_csv(comparison, reports_dir / "05_model_comparison.csv"))
    written.append(save_csv(weighting_table, reports_dir / "05_class_weight_comparison.csv"))
    written.append(save_csv(odds.round(4), reports_dir / "05_logreg_odds_ratios.csv"))
    written.append(save_csv(importance.round(4), reports_dir / "05_rf_feature_importance.csv"))
    written.append(save_csv(experiment, reports_dir / "05_bureau_experiment.csv"))

    summary = {
        "train_loans": len(train),
        "valid_loans": len(valid),
        "folds": fold_text,
        "selected_model": selected,
        "best_model": best_model,
        "best_valid_auc": float(comparison["valid_auc"].max()),
        "auc_tolerance": config["selection"]["auc_tolerance"],
        "selected_params": str(searches[selected].best_params_),
        "calibration": config["selection"]["calibration"],
        "mean_pd_before_calibration": float(valid_probabilities[selected].mean()),
        "mean_pd_after_calibration": float(calibrated_valid.mean()),
        "valid_default_rate": float(y_valid.mean()),
        "comparison": comparison.to_dict(orient="records"),
        "experiment": experiment.to_dict(orient="records"),
    }
    summary_path = reports_dir / "05_summary.json"
    summary["files_written"] = [relative(p) for p in written + [summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, comparison, weighting_table, experiment)


if __name__ == "__main__":
    main()

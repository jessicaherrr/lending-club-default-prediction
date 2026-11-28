"""Step 04: Build derived features and split the loans by issue year.

Purpose
    Add features that combine raw columns (FICO midpoint, credit history length at issue,
    debt ratios), then split by issue year: train 2007-2013, validate 2014, test 2015.
    Never randomly: the model will always score loans from years it has not seen, so the
    evaluation must do the same. Fails if the splits overlap in time or share a loan.

Inputs
    data/processed/02_loans_clean.parquet
    config.yaml  (split, features, target)

Outputs
    data/processed/04_train.parquet, 04_valid.parquet, 04_test.parquet
    reports/04_split_summary.csv     rows, defaults, default rate and date range per split
    reports/04_feature_summary.csv   missing %, median and mean of each model feature (train)
    reports/04_summary.json

Run
    python src/04_features_and_split.py
"""

import numpy as np
import pandas as pd

from utils import (
    get_path,
    load_config,
    load_parquet,
    log,
    relative,
    save_csv,
    save_json,
    save_parquet,
)

SPLIT_NAMES = ["train", "valid", "test"]


def safe_ratio(numerator, denominator):
    """numerator / denominator, with NaN instead of infinity when the denominator is 0."""
    return numerator / denominator.where(denominator > 0)


def months_between(start, end):
    """Whole months from start to end (both month-level dates)."""
    return (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)


def add_derived_features(loans):
    """Features computed from application-time columns only."""
    loans["fico_mid"] = (loans["fico_range_low"] + loans["fico_range_high"]) / 2

    # Measured at the issue date, not today, so it is what the lender saw.
    history = months_between(loans["earliest_cr_line_date"], loans["issue_date"])
    loans["credit_history_months"] = history.where(history >= 0)

    loans["loan_to_income"] = safe_ratio(loans["loan_amnt"], loans["annual_inc"])
    loans["revol_bal_to_income"] = safe_ratio(loans["revol_bal"], loans["annual_inc"])
    loans["open_to_total_acc"] = safe_ratio(loans["open_acc"], loans["total_acc"])
    return loans.replace([np.inf, -np.inf], np.nan)


def assign_split(issue_year, split_config):
    """'train' / 'valid' / 'test' from the issue year; years outside all ranges stay missing."""
    split = pd.Series(None, index=issue_year.index, dtype=object)
    for name in SPLIT_NAMES:
        first_year, last_year = split_config[name]
        split[issue_year.between(first_year, last_year)] = name
    return split


def split_by_year(loans, split_config):
    """Return a dict name -> DataFrame, using issue year only."""
    split = assign_split(loans["issue_year"], split_config)
    splits = {}
    for name in SPLIT_NAMES:
        splits[name] = loans[split == name].reset_index(drop=True)
    return splits


def check_no_time_overlap(splits, id_column):
    """Fail if any loan in an earlier split was issued on or after a loan in a later split,
    or if the same loan appears in two splits."""
    for earlier, later in zip(SPLIT_NAMES, SPLIT_NAMES[1:]):
        last_earlier = splits[earlier]["issue_date"].max()
        first_later = splits[later]["issue_date"].min()
        assert last_earlier < first_later, (
            f"Time overlap: {earlier} ends {last_earlier.date()}, "
            f"{later} starts {first_later.date()}"
        )
    for i, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[i + 1:]:
            shared = set(splits[first][id_column]) & set(splits[second][id_column])
            assert not shared, f"{len(shared)} loans appear in both {first} and {second}"


def summarize_splits(splits, target):
    rows = []
    for name in SPLIT_NAMES:
        part = splits[name]
        rows.append({"split": name, "loans": len(part),
                     "defaults": int(part[target].sum()),
                     "default_rate": round(float(part[target].mean()), 4),
                     "first_issue": part["issue_date"].min().strftime("%Y-%m"),
                     "last_issue": part["issue_date"].max().strftime("%Y-%m")})
    return pd.DataFrame(rows)


def summarize_features(train, feature_config):
    """Missing %, median and mean of each numeric/binary model feature on the training split."""
    columns = feature_config["numeric"] + feature_config["binary"]
    table = pd.DataFrame({
        "feature": columns,
        "missing_pct": [100 * train[c].isna().mean() for c in columns],
        "median": [train[c].median() for c in columns],
        "mean": [train[c].mean() for c in columns],
        "built_from": [", ".join(feature_config["derived_from"].get(c, [c])) for c in columns],
    })
    return table.round(3)


def print_summary(summary, split_table, feature_table):
    print("\n" + "=" * 70)
    print("STEP 04 SUMMARY: features and time split")
    print("=" * 70)
    print("Splits (by issue year, never random):")
    print(split_table.to_string(index=False))
    print(f"\nModel features: {summary['n_numeric']} numeric + {summary['n_binary']} binary "
          f"+ {summary['n_categorical']} categorical")
    print("Derived features (training split):")
    derived = feature_table[feature_table["feature"].isin(summary["derived_features"])]
    print(derived.to_string(index=False))
    print("\nChecks passed:")
    for check in summary["checks_passed"]:
        print(f"    {check}")
    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    config = load_config()
    processed_dir = get_path(config, "processed_dir")
    reports_dir = get_path(config, "reports_dir")
    target = config["target"]["name"]
    id_column = config["load"]["id_column"]

    loans = load_parquet(processed_dir / "02_loans_clean.parquet")
    loans = add_derived_features(loans)
    log(f"added derived features to {len(loans):,} loans")

    splits = split_by_year(loans, config["split"])
    assert sum(len(part) for part in splits.values()) == len(loans), "Some loans got no split"
    check_no_time_overlap(splits, id_column)
    log("time split checked")

    written = []
    for name in SPLIT_NAMES:
        written.append(save_parquet(splits[name], processed_dir / f"04_{name}.parquet"))
    split_table = summarize_splits(splits, target)
    feature_table = summarize_features(splits["train"], config["features"])
    written.append(save_csv(split_table, reports_dir / "04_split_summary.csv"))
    written.append(save_csv(feature_table, reports_dir / "04_feature_summary.csv"))

    feature_config = config["features"]
    summary = {
        "splits": split_table.to_dict(orient="records"),
        "n_numeric": len(feature_config["numeric"]),
        "n_binary": len(feature_config["binary"]),
        "n_categorical": len(feature_config["categorical"]),
        "derived_features": ["fico_mid", "credit_history_months", "loan_to_income",
                             "revol_bal_to_income", "open_to_total_acc"],
        "checks_passed": [
            "every loan is in exactly one split",
            "train ends before valid starts, valid ends before test starts",
            "no loan id appears in two splits",
        ],
    }
    summary_path = reports_dir / "04_summary.json"
    summary["files_written"] = [relative(p) for p in written + [summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, split_table, feature_table)


if __name__ == "__main__":
    main()

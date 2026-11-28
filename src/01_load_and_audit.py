"""Step 01: Load the raw data, profile its quality, and audit every column for leakage.

Purpose
    Data understanding (shape, dtypes, missing values, duplicates, invalid ranges) and the
    leakage audit: for each of the 151 raw columns, record whether a lender could see it at
    application time, what we do with it, and why. Only audited, kept columns are saved.

Inputs
    data/raw/accepted_2007_to_2018Q4.csv
    config.yaml  (paths, load, split, valid_ranges, column_audit)

Outputs
    reports/leakage_audit.csv         one row per raw column: decision + reason
    reports/data_quality_report.csv   one row per raw column: dtype, missing %, zero %, invalid counts
    reports/01_summary.json           row counts, memory use, checks that passed
    data/processed/01_loans.parquet   kept columns only, footer rows removed, formats still raw

Run
    python src/01_load_and_audit.py
"""

import pandas as pd

from utils import (
    get_path,
    load_config,
    log,
    memory_mb,
    relative,
    save_csv,
    save_json,
    save_parquet,
)

PERIODS = ["train", "valid", "test", "later"]
KEPT_DECISIONS = ["feature", "target", "key", "benchmark", "eval_only", "experiment"]


def build_audit_table(config):
    """Expand the grouped column_audit in config.yaml into one row per column."""
    rows = []
    for group in config["column_audit"]:
        for column in group["columns"]:
            rows.append({
                "column": column,
                "group": group["group"],
                "decision": group["decision"],
                "known_at_application": group["known_at_application"],
                "reason": " ".join(group["reason"].split()),
            })
    audit = pd.DataFrame(rows)

    duplicated = audit.loc[audit["column"].duplicated(), "column"].tolist()
    assert not duplicated, f"Columns audited more than once in config.yaml: {duplicated}"
    return audit


def check_audit_covers_file(audit, file_columns):
    """Fail if the file has a column nobody reviewed, because it could be a new leak."""
    unaudited = sorted(set(file_columns) - set(audit["column"]))
    not_in_file = sorted(set(audit["column"]) - set(file_columns))
    assert not unaudited, f"Columns in the file but not in column_audit: {unaudited}"
    assert not not_in_file, f"Columns in column_audit but not in the file: {not_in_file}"


def check_no_leaky_features(audit):
    """Fail if a column recorded after the loan was issued is marked as a feature."""
    usable = audit["decision"].isin(["feature", "experiment"])
    leaky = audit[usable & ~audit["known_at_application"]]
    assert leaky.empty, f"Post-issue columns marked as features: {leaky['column'].tolist()}"


def is_footer_row(chunk):
    """True for the summary lines at the end of each quarterly file (they have no loan amount)."""
    return chunk["loan_amnt"].isna()


def label_period(issue_d, split_years):
    """Map each loan's issue month (e.g. 'Dec-2015') to train / valid / test / later."""
    issue_year = pd.to_numeric(issue_d.str[-4:], errors="coerce")
    period = pd.Series("later", index=issue_d.index)
    for name in ["train", "valid", "test"]:
        first_year, last_year = split_years[name]
        period[issue_year.between(first_year, last_year)] = name
    return period


def first_non_missing_value(column):
    """An example value for the quality report, shortened to 40 characters."""
    values = column.dropna()
    if values.empty:
        return ""
    return str(values.iloc[0])[:40]


def profile_full_file(csv_path, config):
    """Count missing values and zeros for all 151 columns by streaming the file in chunks.

    Loading every column at once would need well over 10 GB because of the text columns,
    so only the counts are kept from each chunk.
    """
    id_column = config["load"]["id_column"]
    file_columns = None
    dtypes = None
    examples = None
    footer_texts = []
    rows_per_period = pd.Series(0, index=PERIODS)
    missing_per_period = None
    zero_counts = None

    reader = pd.read_csv(csv_path, chunksize=config["load"]["chunk_size"],
                         dtype={id_column: str}, low_memory=False)
    for chunk_number, chunk in enumerate(reader):
        footer = is_footer_row(chunk)
        footer_texts += chunk.loc[footer, id_column].tolist()
        chunk = chunk[~footer]

        if file_columns is None:
            file_columns = list(chunk.columns)
            dtypes = chunk.dtypes.astype(str)
            examples = chunk.apply(first_non_missing_value)
            missing_per_period = pd.DataFrame(0, index=PERIODS, columns=file_columns)
            zero_counts = pd.Series(0, index=file_columns)

        period = label_period(chunk["issue_d"], config["split"])
        rows_per_period += period.value_counts().reindex(PERIODS, fill_value=0)
        missing = chunk.isna().groupby(period).sum()
        missing_per_period += missing.reindex(PERIODS, fill_value=0)
        numeric_part = chunk.select_dtypes("number")
        zero_counts[numeric_part.columns] += (numeric_part == 0).sum()

        log(f"profiled chunk {chunk_number + 1} ({rows_per_period.sum():,} loans so far)")

    profile = pd.DataFrame({"column": file_columns})
    profile["dtype_in_file"] = dtypes.values
    profile["example"] = examples.values
    total_loans = rows_per_period.sum()
    profile["missing_pct"] = (missing_per_period.sum() / total_loans * 100).values
    for name in ["train", "valid", "test"]:
        share = missing_per_period.loc[name] / rows_per_period[name] * 100
        profile[f"missing_pct_{name}"] = share.values
    is_numeric = profile["dtype_in_file"].str.startswith(("float", "int"))
    profile["zero_pct"] = (zero_counts / total_loans * 100).values
    profile.loc[~is_numeric, "zero_pct"] = float("nan")

    return profile, rows_per_period, footer_texts


def build_dtypes(kept_columns, config):
    """Compact dtypes: category for repeated text, float32 for numbers, text for the id."""
    dtypes = {}
    for column in kept_columns:
        if column == config["load"]["id_column"]:
            dtypes[column] = str
        elif column in config["load"]["category_columns"]:
            dtypes[column] = "category"
        else:
            dtypes[column] = "float32"
    return dtypes


def load_kept_columns(csv_path, kept_columns, config):
    """Read only the kept columns, with compact dtypes."""
    dtypes = build_dtypes(kept_columns, config)
    return pd.read_csv(csv_path, usecols=kept_columns, dtype=dtypes)


def remove_footer_rows(loans, id_column):
    """Drop footer rows, then convert the id to an integer (fails if any junk row is left)."""
    footer = is_footer_row(loans)
    removed_texts = loans.loc[footer, id_column].tolist()
    loans = loans[~footer].reset_index(drop=True)
    loans[id_column] = pd.to_numeric(loans[id_column], errors="raise").astype("int64")
    return loans, removed_texts


def describe_footer_rows(texts):
    """Collapse the footer lines into patterns by replacing digits with N."""
    patterns = pd.Series(texts, dtype=str).str.replace(r"\d+", "N", regex=True)
    return {pattern: int(count) for pattern, count in patterns.value_counts().items()}


def default_dtype_memory_mb(loans):
    """Memory the same data would need with pandas' defaults (float64, Python-object text).

    Computed one column at a time so we never hold a second full copy of the data.
    """
    total_bytes = 0
    for column in loans.columns:
        values = loans[column]
        if values.dtype == "float32":
            total_bytes += values.astype("float64").memory_usage(deep=True, index=False)
        elif values.dtype == "category":
            total_bytes += values.astype(object).memory_usage(deep=True, index=False)
        else:
            total_bytes += values.memory_usage(deep=True, index=False)
    return total_bytes / 1024**2


def count_duplicates(loans, id_column):
    """Duplicate ids, and identical rows under different ids (the same loan entered twice)."""
    duplicate_ids = int(loans[id_column].duplicated().sum())
    other_columns = [c for c in loans.columns if c != id_column]
    duplicate_rows = int(loans.duplicated(subset=other_columns).sum())
    return duplicate_ids, duplicate_rows


def count_invalid_values(loans, valid_ranges):
    """Count values outside the plausible range for each column with a rule in config.yaml."""
    rows = []
    for column, (low, high) in valid_ranges.items():
        if column not in loans.columns:
            continue
        values = loans[column]
        below = int((values < low).sum()) if low is not None else 0
        above = int((values > high).sum()) if high is not None else 0
        rows.append({"column": column, "valid_min": low, "valid_max": high,
                     "n_below_min": below, "n_above_max": above})
    return pd.DataFrame(rows)


def count_unique_values(loans):
    """Number of distinct values per kept column."""
    return pd.DataFrame({"column": loans.columns,
                         "n_unique": [loans[c].nunique() for c in loans.columns]})


def build_quality_report(profile, audit, invalid, unique_counts):
    """Combine the profile, audit decision, distinct counts and invalid counts per column."""
    report = profile.merge(audit[["column", "decision"]], on="column", how="left")
    report = report.merge(unique_counts, on="column", how="left")
    report = report.merge(invalid, on="column", how="left")
    columns_in_order = ["column", "decision", "dtype_in_file", "example", "n_unique",
                        "missing_pct", "missing_pct_train", "missing_pct_valid",
                        "missing_pct_test", "zero_pct", "valid_min", "valid_max",
                        "n_below_min", "n_above_max"]
    report = report[columns_in_order]
    for column in ["missing_pct", "missing_pct_train", "missing_pct_valid",
                   "missing_pct_test", "zero_pct"]:
        report[column] = report[column].round(2)
    return report


def print_summary(summary, quality, audit):
    print("\n" + "=" * 70)
    print("STEP 01 SUMMARY: load and audit")
    print("=" * 70)
    print(f"Raw file:            {summary['raw_file_mb']:,.0f} MB on disk, "
          f"{summary['columns_in_file']} columns")
    print(f"Footer rows removed: {summary['footer_rows_removed']}")
    for pattern, count in summary["footer_patterns"].items():
        print(f"    {count:>3} x '{pattern}'")
    print(f"Loans:               {summary['loans']:,}")
    for period, count in summary["loans_per_period"].items():
        print(f"    {period:<6} {count:>10,}")
    print(f"Duplicate ids:       {summary['duplicate_ids']}")
    print(f"Duplicate rows:      {summary['duplicate_rows']} (same values under another id)")

    print("\nColumn audit (decision -> number of columns):")
    for decision, count in audit["decision"].value_counts().items():
        print(f"    {decision:<10} {count:>4}")
    leak_count = int((~audit["known_at_application"]).sum())
    print(f"    {leak_count} columns are recorded after issue; only "
          f"{summary['eval_only_columns']} are kept, as eval_only (profit), never as features")

    print(f"\nMemory of kept columns: {summary['memory_mb']:,.0f} MB "
          f"(pandas defaults would need {summary['default_memory_mb']:,.0f} MB)")

    model_columns = quality[quality["decision"] == "feature"]
    print("\nFeature columns with the most missing values (% of loans):")
    top_missing = model_columns.sort_values("missing_pct", ascending=False).head(6)
    print(top_missing[["column", "missing_pct", "missing_pct_train",
                       "missing_pct_test"]].to_string(index=False))

    print("\nValues outside the valid range (set to missing in step 02):")
    has_invalid = (quality["n_below_min"] > 0) | (quality["n_above_max"] > 0)
    print(quality.loc[has_invalid, ["column", "valid_min", "valid_max", "n_below_min",
                                    "n_above_max"]].to_string(index=False))

    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    config = load_config()
    csv_path = get_path(config, "raw_loans")
    reports_dir = get_path(config, "reports_dir")
    id_column = config["load"]["id_column"]

    audit = build_audit_table(config)
    file_columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    check_audit_covers_file(audit, file_columns)
    check_no_leaky_features(audit)
    log(f"column audit covers all {len(file_columns)} columns in the file")

    profile, rows_per_period, footer_texts = profile_full_file(csv_path, config)

    decision_of = dict(zip(audit["column"], audit["decision"]))
    kept_columns = [c for c in file_columns if decision_of[c] in KEPT_DECISIONS]
    loans = load_kept_columns(csv_path, kept_columns, config)
    log(f"loaded {len(kept_columns)} kept columns")
    loans, removed_texts = remove_footer_rows(loans, id_column)
    assert len(loans) == rows_per_period.sum(), "Profile and load disagree on the row count"

    duplicate_ids, duplicate_rows = count_duplicates(loans, id_column)
    assert duplicate_ids == 0, f"{duplicate_ids} duplicate loan ids"
    invalid = count_invalid_values(loans, config["valid_ranges"])
    unique_counts = count_unique_values(loans)
    quality = build_quality_report(profile, audit, invalid, unique_counts)
    log("quality checks done")

    audit["kept_in_processed_file"] = audit["column"].isin(kept_columns)
    audit_path = save_csv(audit, reports_dir / "leakage_audit.csv")
    quality_path = save_csv(quality, reports_dir / "data_quality_report.csv")
    loans_path = save_parquet(loans, get_path(config, "processed_dir") / "01_loans.parquet")

    summary = {
        "raw_file_mb": csv_path.stat().st_size / 1024**2,
        "columns_in_file": len(file_columns),
        "columns_kept": len(kept_columns),
        "eval_only_columns": int((audit["decision"] == "eval_only").sum()),
        "footer_rows_removed": len(removed_texts),
        "footer_patterns": describe_footer_rows(removed_texts),
        "loans": len(loans),
        "loans_per_period": {k: int(v) for k, v in rows_per_period.items()},
        "duplicate_ids": duplicate_ids,
        "duplicate_rows": duplicate_rows,
        "memory_mb": memory_mb(loans),
        "default_memory_mb": default_dtype_memory_mb(loans),
        "checks_passed": [
            "every raw column has exactly one audit decision",
            "no post-issue column is marked as a feature",
            "footer rows removed; every remaining id is numeric",
            "loan ids are unique",
        ],
    }
    summary_path = reports_dir / "01_summary.json"
    summary["files_written"] = [relative(p) for p in
                                [audit_path, quality_path, loans_path, summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, quality, audit)


if __name__ == "__main__":
    main()

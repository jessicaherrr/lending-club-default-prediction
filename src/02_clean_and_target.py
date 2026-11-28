"""Step 02: Parse formats, define the target, and keep only matured loans.

Purpose
    Data preparation: turn the raw text formats into numbers and dates, set impossible
    values to missing, map loan_status to the binary target, and keep only 36-month loans
    whose full term ended before the data snapshot (to avoid survivorship bias).
    Also verifies the assumptions that step 07's profit calculation relies on.

Inputs
    data/processed/01_loans.parquet
    config.yaml  (target, scope, cleaning, valid_ranges, split)

Outputs
    data/processed/02_loans_clean.parquet   matured, labeled, cleaned loans
    reports/02_scope_funnel.csv             rows left after each filter
    reports/02_unresolved_loans.csv         matured loans with no final outcome, by year and status
    reports/02_outlier_report.csv           Tukey fences per numeric column (training years)
    reports/02_assumptions.csv              each assumption and the share of loans where it holds
    reports/02_summary.json

Run
    python src/02_clean_and_target.py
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


def parse_term(values):
    """' 36 months' -> 36."""
    return pd.to_numeric(values.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def parse_percent(values):
    """'13.5%' -> 13.5. Columns that are already numeric are returned unchanged."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype("float32")
    text = values.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce").astype("float32")


def parse_emp_length(values):
    """'10+ years' -> 10, '< 1 year' -> 0, '3 years' -> 3, 'n/a' or missing -> NaN."""
    text = values.astype("string").str.strip()
    years = pd.to_numeric(text.str.extract(r"(\d+)")[0], errors="coerce")
    years = years.where(~text.str.startswith("<", na=False), 0.0)
    return years.astype("float32")


def parse_month(values):
    """'Dec-2015' -> Timestamp('2015-12-01')."""
    return pd.to_datetime(values.astype(str), format="%b-%Y", errors="coerce")


def parse_formats(loans):
    """Add parsed columns and drop the raw text versions they replace."""
    loans["term_months"] = parse_term(loans["term"])
    loans["emp_length_years"] = parse_emp_length(loans["emp_length"])
    loans["issue_date"] = parse_month(loans["issue_d"])
    loans["issue_year"] = loans["issue_date"].dt.year
    loans["earliest_cr_line_date"] = parse_month(loans["earliest_cr_line"])
    for column in ["int_rate", "revol_util"]:
        loans[column] = parse_percent(loans[column])

    unparsed_issue = int(loans["issue_date"].isna().sum())
    assert unparsed_issue == 0, f"{unparsed_issue} loans have an unreadable issue date"
    return loans


def set_invalid_to_missing(loans, valid_ranges):
    """Values outside the plausible range are data errors: treat them as unknown, not as extremes."""
    counts = {}
    for column, (low, high) in valid_ranges.items():
        invalid = pd.Series(False, index=loans.index)
        if low is not None:
            invalid = invalid | (loans[column] < low)
        if high is not None:
            invalid = invalid | (loans[column] > high)
        loans.loc[invalid, column] = np.nan
        counts[column] = int(invalid.sum())
    return loans, counts


def clean_categories(loans, cleaning_config):
    """Merge rare home_ownership values into OTHER."""
    home = loans["home_ownership"].astype(str).str.upper()
    home = home.where(~home.isin(cleaning_config["home_ownership_other"]), "OTHER")
    loans["home_ownership"] = home.astype("category")
    return loans


def add_target(loans, target_config):
    """1 = charged off / default, 0 = fully paid, NaN = no final outcome yet."""
    status = loans["loan_status"].astype(str).str.strip()
    target = pd.Series(np.nan, index=loans.index)
    target[status.isin(target_config["positive_statuses"])] = 1.0
    target[status.isin(target_config["negative_statuses"])] = 0.0
    loans[target_config["name"]] = target
    return loans


def is_matured(loans, scope_config):
    """True when the loan's last scheduled payment falls on or before the data snapshot."""
    end_of_term = loans["issue_date"] + pd.DateOffset(months=scope_config["term_months"])
    return end_of_term <= pd.Timestamp(scope_config["data_snapshot"])


def apply_scope(loans, config):
    """Keep 36-month, matured loans with a final outcome; record rows left after each filter.

    Recent loans that are already resolved are mostly early defaults or early payoffs, so
    keeping them would bias the default rate. Requiring the full term to have ended avoids that.
    """
    target = config["target"]["name"]
    funnel = [{"filter": "all loans", "rows": len(loans)}]

    loans = loans[loans["term_months"] == config["scope"]["term_months"]]
    funnel.append({"filter": "36-month term", "rows": len(loans)})

    loans = loans[is_matured(loans, config["scope"])]
    funnel.append({"filter": "full term ended before snapshot", "rows": len(loans)})

    unresolved = loans[loans[target].isna()]
    loans = loans[loans[target].notna()].copy()
    loans[target] = loans[target].astype("int8")
    funnel.append({"filter": "has a final outcome", "rows": len(loans)})

    return loans.reset_index(drop=True), pd.DataFrame(funnel), unresolved


def count_unresolved(unresolved):
    """Matured loans that are still Current / Late at the snapshot, by issue year and status."""
    table = pd.crosstab(unresolved["issue_year"], unresolved["loan_status"].astype(str))
    table["total"] = table.sum(axis=1)
    return table.reset_index()


def add_missing_indicators(loans, indicator_map):
    """Add a 0/1 flag for each column where being missing carries information."""
    for flag_name, source in indicator_map.items():
        loans[flag_name] = loans[source].isna().astype("int8")
    return loans


def tukey_outlier_report(loans, columns, k):
    """Quartiles, Tukey fences and the share of values outside them, per column.

    Computed on training years only. This report is descriptive; the fences the model
    actually uses are learned again on the training data inside the pipeline (step 05).
    """
    rows = []
    for column in columns:
        values = loans[column].dropna().astype("float64")
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        outside = (values < lower) | (values > upper)
        rows.append({"column": column, "q1": q1, "median": values.median(), "q3": q3,
                     "lower_fence": lower, "upper_fence": upper,
                     "pct_outside": 100 * outside.mean(), "max": values.max(),
                     "skewness": values.skew()})
    return pd.DataFrame(rows).round(3)


def share_within(a, b, tolerance):
    """Share of rows where two dollar amounts agree within the tolerance."""
    difference = (a.astype("float64") - b.astype("float64")).abs()
    return float((difference <= tolerance).mean())


def verify_assumptions(loans, tolerance):
    """Check, on the data, the assumptions that the realized-profit calculation relies on."""
    paid_parts = loans["total_rec_prncp"] + loans["total_rec_int"] + loans["total_rec_late_fee"]
    with_recoveries = paid_parts + loans["recoveries"]
    recovered = loans["recoveries"] > 0
    paid_off = loans["loan_status"].astype(str).str.endswith("Fully Paid")
    charged_off = loans["default"] == 1

    rows = [
        {"check": "identity_all",
         "assumption": "total_pymnt = principal + interest + late fees + recoveries",
         "subset": "all loans", "n_loans": len(loans),
         "share_holds": share_within(loans["total_pymnt"], with_recoveries, tolerance)},
        {"check": "includes_recoveries",
         "assumption": "total_pymnt = principal + interest + late fees + recoveries",
         "subset": "loans with recoveries > 0", "n_loans": int(recovered.sum()),
         "share_holds": share_within(loans.loc[recovered, "total_pymnt"],
                                     with_recoveries[recovered], tolerance)},
        {"check": "excludes_recoveries",
         "assumption": "total_pymnt = principal + interest + late fees (no recoveries)",
         "subset": "loans with recoveries > 0", "n_loans": int(recovered.sum()),
         "share_holds": share_within(loans.loc[recovered, "total_pymnt"],
                                     paid_parts[recovered], tolerance)},
        {"check": "funded_equals_requested",
         "assumption": "funded_amnt = loan_amnt (cash lent = amount requested)",
         "subset": "all loans", "n_loans": len(loans),
         "share_holds": share_within(loans["funded_amnt"], loans["loan_amnt"], tolerance)},
        {"check": "paid_off_full_principal",
         "assumption": "fully paid loans repaid all principal (total_rec_prncp = funded_amnt)",
         "subset": "fully paid", "n_loans": int(paid_off.sum()),
         "share_holds": share_within(loans.loc[paid_off, "total_rec_prncp"],
                                     loans.loc[paid_off, "funded_amnt"], tolerance)},
        {"check": "charged_off_short_principal",
         "assumption": "charged-off loans repaid less principal than lent",
         "subset": "charged off / default", "n_loans": int(charged_off.sum()),
         "share_holds": float((loans.loc[charged_off, "total_rec_prncp"]
                               < loans.loc[charged_off, "funded_amnt"] - tolerance).mean())},
    ]
    table = pd.DataFrame(rows)
    table["share_holds"] = table["share_holds"].round(4)
    return table


def drop_raw_text_columns(loans):
    """The parsed versions replace these."""
    return loans.drop(columns=["term", "emp_length", "issue_d", "earliest_cr_line"])


def print_summary(summary, funnel, unresolved_table, invalid_counts, outliers, assumptions):
    print("\n" + "=" * 70)
    print("STEP 02 SUMMARY: clean and target")
    print("=" * 70)
    print("Scope funnel:")
    print(funnel.to_string(index=False))

    print("\nMatured 36-month loans with no final outcome (dropped), by issue year:")
    print(unresolved_table.to_string(index=False))
    print(f"    -> {summary['unresolved_test_year']:,} of them are from the test year "
          f"({summary['unresolved_test_year_pct']:.2f}% of its matured 36-month loans)")

    print("\nInvalid values set to missing:")
    for column, count in invalid_counts.items():
        if count > 0:
            print(f"    {column:<12} {count:>6,}")

    print(f"\nDefault rate after scoping: {summary['default_rate']:.2%} "
          f"({summary['defaults']:,} defaults out of {summary['loans']:,} loans)")
    print("Default rate by issue year:")
    for year, rate in summary["default_rate_by_year"].items():
        print(f"    {year}  {rate:.2%}")

    print("\nTukey outliers (k = 1.5, training years), most skewed columns:")
    top = outliers.sort_values("skewness", ascending=False).head(6)
    print(top[["column", "q1", "q3", "upper_fence", "pct_outside", "max",
               "skewness"]].to_string(index=False))

    print("\nAssumption checks (share of loans where it holds):")
    print(assumptions[["assumption", "subset", "n_loans", "share_holds"]].to_string(index=False))

    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    config = load_config()
    processed_dir = get_path(config, "processed_dir")
    reports_dir = get_path(config, "reports_dir")
    target = config["target"]["name"]

    loans = load_parquet(processed_dir / "01_loans.parquet")
    log(f"loaded {len(loans):,} loans")

    loans = parse_formats(loans)
    loans, invalid_counts = set_invalid_to_missing(loans, config["valid_ranges"])
    loans = clean_categories(loans, config["cleaning"])
    loans = add_target(loans, config["target"])
    log("parsed formats, cleaned values, added target")

    loans, funnel, unresolved = apply_scope(loans, config)
    unresolved_table = count_unresolved(unresolved)
    loans = add_missing_indicators(loans, config["cleaning"]["missing_indicators"])

    first_train, last_train = config["split"]["train"]
    train_years = loans[loans["issue_year"].between(first_train, last_train)]
    outliers = tukey_outlier_report(train_years, config["cleaning"]["outlier_report_columns"],
                                    config["cleaning"]["tukey_k"])
    assumptions = verify_assumptions(loans, config["cleaning"]["payment_tolerance"])
    includes_recoveries = assumptions.set_index("check").loc["includes_recoveries", "share_holds"]
    assert includes_recoveries > 0.99, "total_pymnt does not include recoveries"
    log("scope, outliers and assumption checks done")

    loans = drop_raw_text_columns(loans)
    clean_path = save_parquet(loans, processed_dir / "02_loans_clean.parquet")
    funnel_path = save_csv(funnel, reports_dir / "02_scope_funnel.csv")
    unresolved_path = save_csv(unresolved_table, reports_dir / "02_unresolved_loans.csv")
    outlier_path = save_csv(outliers, reports_dir / "02_outlier_report.csv")
    assumption_path = save_csv(assumptions, reports_dir / "02_assumptions.csv")

    test_year = config["split"]["test"][0]
    unresolved_test = int((unresolved["issue_year"] == test_year).sum())
    matured_test = unresolved_test + int((loans["issue_year"] == test_year).sum())
    by_year = loans.groupby("issue_year")[target].mean()
    summary = {
        "loans": len(loans),
        "defaults": int(loans[target].sum()),
        "default_rate": float(loans[target].mean()),
        "default_rate_by_year": {int(y): float(r) for y, r in by_year.items()},
        "invalid_values_set_to_missing": invalid_counts,
        "unresolved_test_year": unresolved_test,
        "unresolved_test_year_pct": 100 * unresolved_test / matured_test,
        "funnel": funnel.to_dict(orient="records"),
    }
    summary_path = reports_dir / "02_summary.json"
    summary["files_written"] = [relative(p) for p in [clean_path, funnel_path, unresolved_path,
                                                       outlier_path, assumption_path,
                                                       summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, funnel, unresolved_table, invalid_counts, outliers, assumptions)


if __name__ == "__main__":
    main()

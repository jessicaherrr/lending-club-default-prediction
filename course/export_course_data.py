"""Rebuild the data-v1 release files for the course notebook: python course/export_course_data.py <out_dir>"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Run from the repository root after `make all`, which writes data/processed/ and reports/.
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
PROCESSED = Path("data/processed")

# Raw application columns: derived features and missing-value flags are rebuilt in the notebook.
MODEL_COLUMNS = [
    "id", "issue_date", "issue_year", "default", "loan_status",
    "loan_amnt", "annual_inc", "dti", "emp_length_years", "delinq_2yrs",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "mths_since_last_delinq",
    "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "pub_rec_bankruptcies", "earliest_cr_line_date",
    "home_ownership", "verification_status", "purpose",
    "grade", "sub_grade", "int_rate",                                  # benchmark only
    "funded_amnt", "total_pymnt", "collection_recovery_fee",          # profit only
]

for split in ["train", "valid", "test"]:
    loans = pd.read_parquet(PROCESSED / f"04_{split}.parquet")
    if split == "train":
        # Same row order as step 05, so the results match the pipeline.
        loans = loans.sort_values("issue_date").reset_index(drop=True)
    loans[MODEL_COLUMNS].to_parquet(OUT / f"lc_{split}.parquet", index=False,
                                    compression="zstd")

raw = pd.read_parquet(PROCESSED / "01_loans.parquet")
sample = raw.sample(n=1000, random_state=42)
for column in sample.columns:
    if sample[column].dtype == "category":
        sample[column] = sample[column].astype(str).replace("nan", np.nan)
    elif sample[column].dtype == "float32":
        # float32 to float64 adds noise digits (16.059999); the original CSV had 2 decimals.
        sample[column] = sample[column].astype("float64").round(4)
sample.to_csv(OUT / "lc_raw_sample.csv.gz", index=False, compression="gzip")

shutil.copy("reports/leakage_audit.csv", OUT / "leakage_audit.csv")

for path in sorted(OUT.iterdir()):
    print(f"{path.name:28s} {path.stat().st_size / 1e6:7.2f} MB")

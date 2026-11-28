"""Time-based split, target definition and maturity filter."""

import numpy as np
import pandas as pd
import pytest

import utils


@pytest.fixture(scope="module")
def step02(load_step):
    return load_step("02_clean_and_target")


@pytest.fixture(scope="module")
def step04(load_step):
    return load_step("04_features_and_split")


@pytest.fixture(scope="module")
def step05(load_step):
    return load_step("05_train_models")


def make_splits(train_dates, valid_dates, test_dates, ids=None):
    splits = {}
    for name, dates in [("train", train_dates), ("valid", valid_dates), ("test", test_dates)]:
        splits[name] = pd.DataFrame({"issue_date": pd.to_datetime(dates)})
    start = 0
    for name in ["train", "valid", "test"]:
        n = len(splits[name])
        splits[name]["id"] = ids[name] if ids else range(start, start + n)
        start += n
    return splits


def test_assign_split_uses_issue_year(config, step04):
    years = pd.Series([2007, 2013, 2014, 2015, 2016])
    split = step04.assign_split(years, config["split"])
    assert split.iloc[:4].tolist() == ["train", "train", "valid", "test"]
    assert pd.isna(split.iloc[4])


def test_ordered_splits_pass(step04):
    splits = make_splits(["2013-12-01"], ["2014-01-01"], ["2015-01-01"])
    step04.check_no_time_overlap(splits, "id")


def test_time_overlap_fails(step04):
    splits = make_splits(["2014-03-01"], ["2014-01-01"], ["2015-01-01"])
    with pytest.raises(AssertionError, match="Time overlap"):
        step04.check_no_time_overlap(splits, "id")


def test_shared_loan_fails(step04):
    ids = {"train": [1], "valid": [1], "test": [2]}
    splits = make_splits(["2013-01-01"], ["2014-01-01"], ["2015-01-01"], ids)
    with pytest.raises(AssertionError, match="appear in both"):
        step04.check_no_time_overlap(splits, "id")


def test_cv_folds_validate_on_later_years(step05):
    years = pd.Series([2009] * 4 + [2010] * 4 + [2011] * 4 + [2012] * 4 + [2013] * 4)
    folds = step05.expanding_year_folds(years, 3)
    assert len(folds) == 3
    for train_index, validation_index in folds:
        assert years.iloc[train_index].max() < years.iloc[validation_index].min()
        assert years.iloc[validation_index].nunique() == 1


def test_target_mapping(config, step02):
    loans = pd.DataFrame({"loan_status": [
        "Fully Paid", "Charged Off", "Default", "Current", "Late (31-120 days)",
        "Does not meet the credit policy. Status:Charged Off"]})
    target = step02.add_target(loans, config["target"])["default"]
    assert target.iloc[:3].tolist() == [0, 1, 1]
    assert target.iloc[3:5].isna().all()
    assert target.iloc[5] == 1


def test_maturity_filter(config, step02):
    loans = pd.DataFrame({"issue_date": pd.to_datetime(["2015-12-01", "2016-01-01"])})
    # Dec-2015 + 36 months = Dec-2018, the snapshot month; Jan-2016 has not finished its term.
    assert step02.is_matured(loans, config["scope"]).tolist() == [True, False]


def test_parsers(step02):
    assert step02.parse_term(pd.Series([" 36 months", " 60 months"])).tolist() == [36, 60]
    years = step02.parse_emp_length(pd.Series(["10+ years", "< 1 year", "3 years", "n/a"]))
    assert years.iloc[:3].tolist() == [10, 0, 3] and np.isnan(years.iloc[3])
    assert step02.parse_percent(pd.Series(["13.5%"])).iloc[0] == pytest.approx(13.5)
    assert step02.parse_month(pd.Series(["Dec-2015"])).iloc[0] == pd.Timestamp("2015-12-01")


def test_saved_splits_respect_years(config, processed_dir, step04):
    if not (processed_dir / "04_test.parquet").exists():
        pytest.skip("run step 04 first")
    columns = ["id", "issue_date", "issue_year"]
    splits = {name: pd.read_parquet(processed_dir / f"04_{name}.parquet", columns=columns)
              for name in ["train", "valid", "test"]}
    for name, part in splits.items():
        first_year, last_year = config["split"][name]
        assert part["issue_year"].between(first_year, last_year).all()
    step04.check_no_time_overlap(splits, "id")


def test_test_predictions_cover_exactly_the_test_split(processed_dir):
    predictions_path = processed_dir / "06_test_predictions.parquet"
    if not predictions_path.exists():
        pytest.skip("run step 06 first")
    test_ids = pd.read_parquet(processed_dir / "04_test.parquet", columns=["id"])["id"]
    predicted_ids = pd.read_parquet(predictions_path, columns=["id"])["id"]
    assert set(test_ids) == set(predicted_ids)
    assert len(predicted_ids) == len(test_ids)


def test_config_is_loadable():
    assert "column_audit" in utils.load_config()

"""The leakage guard: no column recorded after the loan was issued may reach a model."""

import copy

import pandas as pd
import pytest

import utils

POST_ISSUE_COLUMNS = ["total_pymnt", "recoveries", "collection_recovery_fee", "total_rec_prncp",
                      "out_prncp", "last_pymnt_d", "last_fico_range_high", "last_credit_pull_d",
                      "hardship_flag", "debt_settlement_flag", "settlement_amount",
                      "funded_amnt_inv", "loan_status"]


@pytest.fixture(scope="module")
def step01(load_step):
    return load_step("01_load_and_audit")


@pytest.fixture(scope="module")
def step05(load_step):
    return load_step("05_train_models")


@pytest.fixture(scope="module")
def model_features(config, step05):
    return step05.all_features(step05.model_feature_lists(config["features"]))


def test_configured_features_pass(config, step05, model_features):
    step05.check_features_are_leak_free(model_features, config)


@pytest.mark.parametrize("column", POST_ISSUE_COLUMNS)
def test_post_issue_columns_are_blocked(config, step05, column):
    with pytest.raises(AssertionError):
        step05.check_features_are_leak_free([column], config)


def test_derived_feature_from_a_leaked_column_is_blocked(config, step05):
    leaky_config = copy.deepcopy(config)
    leaky_config["features"]["derived_from"]["share_repaid"] = ["total_pymnt", "loan_amnt"]
    with pytest.raises(AssertionError, match="LEAKAGE"):
        step05.check_features_are_leak_free(["share_repaid"], leaky_config)


@pytest.mark.parametrize("column", ["int_rate", "grade", "sub_grade"])
def test_lending_club_pricing_is_benchmark_only(config, step05, column):
    with pytest.raises(AssertionError):
        step05.check_features_are_leak_free([column], config)


@pytest.mark.parametrize("column", ["zip_code", "addr_state"])
def test_location_is_excluded_for_fairness(config, step05, column):
    with pytest.raises(AssertionError):
        step05.check_features_are_leak_free([column], config)


def test_experiment_fields_only_allowed_in_the_experiment(config, step05):
    with pytest.raises(AssertionError):
        step05.check_features_are_leak_free(["mort_acc"], config)
    step05.check_features_are_leak_free(["mort_acc"], config, ("feature", "experiment"))


def test_unaudited_column_is_rejected(config, step05):
    with pytest.raises(AssertionError, match="not in column_audit"):
        step05.check_features_are_leak_free(["brand_new_column"], config)


def test_audit_never_marks_post_issue_columns_as_usable(config, step01):
    audit = step01.build_audit_table(config)
    step01.check_no_leaky_features(audit)
    post_issue = audit[~audit["known_at_application"]]
    assert set(post_issue["decision"]) <= {"drop", "eval_only", "target"}


def test_audit_covers_every_raw_column(config, step01):
    raw_path = utils.get_path(config, "raw_loans")
    if not raw_path.exists():
        pytest.skip("raw file not available")
    header = pd.read_csv(raw_path, nrows=0).columns.tolist()
    step01.check_audit_covers_file(step01.build_audit_table(config), header)


def test_saved_final_model_uses_only_allowed_features(config, step05):
    info_path = utils.get_path(config, "models_dir") / "final_model.json"
    if not info_path.exists():
        pytest.skip("final model not trained yet")
    features = utils.load_json(info_path)["features"]
    step05.check_features_are_leak_free(features, config)
    assert not set(features) & set(POST_ISSUE_COLUMNS)

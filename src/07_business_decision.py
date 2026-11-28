"""Step 07: Turn predicted PDs into an approval policy that maximizes realized profit.

Purpose
    Business recommendation. For each candidate cutoff, approve loans with PD below it and
    add up the realized profit of the approved loans. The cutoff is chosen on the 2014
    validation year and then applied unchanged to the 2015 test year, where the model policy
    is compared with "approve everyone", "reject grades F-G", and Lending Club's own
    sub-grade at the same approval rate.

    The base case counts only realized cash flows. A sensitivity analysis adds the costs it
    leaves out (servicing fee, cost of funds) and repeats the cutoff choice per scenario.

Inputs
    data/processed/05_valid_predictions.parquet, 04_valid.parquet (profit columns)
    data/processed/06_test_predictions.parquet
    config.yaml  (business, plots)

Outputs
    reports/07_profit_curve_valid.csv, 07_profit_curve_test.csv
    reports/07_policy_comparison.csv
    reports/07_sensitivity.csv    cutoff and profit per funding-cost scenario
    reports/figures/07_*.png      profit curves, policies, risk vs volume, sensitivity
    reports/07_summary.json

Run
    python src/07_business_decision.py
"""

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from utils import (
    apply_plot_style,
    get_path,
    load_config,
    load_parquet,
    log,
    relative,
    save_csv,
    save_figure,
    save_json,
)

PROFIT_COLUMNS = ["funded_amnt", "total_pymnt", "collection_recovery_fee"]


def realized_profit(loans, servicing_fee=0.0, funding_rate=0.0, balance_years=0.0):
    """Cash collected minus cash lent minus collection fees, in dollars (float64 for sums).

    The base case uses the defaults (no extra costs). The sensitivity analysis passes a
    servicing fee (share of collected payments) and a cost of funds (annual rate on the
    average balance the lender carries).
    """
    collected = loans["total_pymnt"].astype("float64")
    lent = loans["funded_amnt"].astype("float64")
    collection_fees = loans["collection_recovery_fee"].astype("float64")
    servicing = servicing_fee * collected
    funding = funding_rate * balance_years * lent
    return collected - lent - collection_fees - servicing - funding


def candidate_thresholds(probabilities, grid_size):
    """Cutoffs at evenly spaced quantiles of the PDs, plus one above 1 (= approve everyone)."""
    quantiles = np.quantile(probabilities, np.linspace(0.01, 1.0, grid_size))
    return np.append(np.unique(quantiles), 1.0 + 1e-9)


def profit_curve(probabilities, profit, defaults, thresholds):
    """Portfolio outcome when loans with PD < threshold are approved."""
    rows = []
    for threshold in thresholds:
        approved = probabilities < threshold
        rows.append({"threshold": min(float(threshold), 1.0),
                     "approval_rate": float(approved.mean()),
                     "approved_loans": int(approved.sum()),
                     "default_rate_approved": float(defaults[approved].mean())
                     if approved.any() else 0.0,
                     "total_profit": float(profit[approved].sum())})
    return pd.DataFrame(rows)


def break_even_pd(profit, defaults):
    """PD at which a loan's expected profit is zero: gain / (gain + loss).

    gain = average profit of a fully paid loan, loss = average loss of a defaulted loan.
    Approving a loan pays off on average when PD * loss < (1 - PD) * gain.
    """
    gain = float(profit[defaults == 0].mean())
    loss = float(-profit[defaults == 1].mean())
    return gain / (gain + loss), gain, loss


def policy_row(name, approved, profit, defaults, approve_all_profit):
    return {"policy": name,
            "approval_rate": float(approved.mean()),
            "approved_loans": int(approved.sum()),
            "default_rate_approved": float(defaults[approved].mean()),
            "defaults_avoided": int(defaults[~approved].sum()),
            "good_loans_declined": int((defaults[~approved] == 0).sum()),
            "total_profit": float(profit[approved].sum()),
            "profit_per_approved_loan": float(profit[approved].mean()),
            "profit_vs_approve_all": float(profit[approved].sum() - approve_all_profit)}


def sub_grade_rank(sub_grade):
    """A1 -> 1 ... G5 -> 35 (higher = riskier, like a PD)."""
    order = [f"{letter}{number}" for letter in "ABCDEFG" for number in range(1, 6)]
    rank = {grade: position + 1 for position, grade in enumerate(order)}
    return sub_grade.astype(str).map(rank).astype(float).to_numpy()


def approve_lowest_ranks(score, approval_rate):
    """Approve the given share of loans with the lowest risk score (ties broken by order)."""
    n_approved = int(round(approval_rate * len(score)))
    order = np.argsort(score, kind="stable")
    approved = np.zeros(len(score), dtype=bool)
    approved[order[:n_approved]] = True
    return approved


def compare_policies(test, threshold, rejected_grades):
    """Profit of each policy on the same test loans."""
    profit = test["profit"].to_numpy()
    defaults = test["default"].to_numpy()
    approve_all = np.ones(len(test), dtype=bool)
    model_policy = test["pd_final"].to_numpy() < threshold
    grade_rule = ~test["grade"].astype(str).isin(rejected_grades).to_numpy()
    same_rate_lc = approve_lowest_ranks(sub_grade_rank(test["sub_grade"]), model_policy.mean())

    approve_all_profit = profit.sum()
    rows = [
        policy_row("approve all", approve_all, profit, defaults, approve_all_profit),
        policy_row(f"reject grades {'-'.join(rejected_grades)}", grade_rule, profit, defaults,
                   approve_all_profit),
        policy_row("LC sub-grade, same approval rate as model", same_rate_lc, profit, defaults,
                   approve_all_profit),
        policy_row(f"model: approve if PD < {threshold:.3f}", model_policy, profit, defaults,
                   approve_all_profit),
    ]
    return pd.DataFrame(rows)


def run_sensitivity(valid, test, business, target):
    """For each funding-cost scenario: break-even PD, cutoff chosen on 2014, outcome on 2015."""
    scenarios = [("base case (realized cash only)", 0.0, 0.0)]
    for rate in business["funding_cost_scenarios"]:
        label = f"{business['servicing_fee']:.0%} fee + {rate:.0%}/yr funding"
        scenarios.append((label, business["servicing_fee"], rate))

    valid_pd = valid["pd_final"].to_numpy()
    test_pd = test["pd_final"].to_numpy()
    thresholds = candidate_thresholds(valid_pd, business["threshold_grid_size"])
    lc_rank = sub_grade_rank(test["sub_grade"])
    rows = []
    for label, fee, rate in scenarios:
        valid_profit = realized_profit(valid, fee, rate, business["average_balance_years"])
        test_profit = realized_profit(test, fee, rate, business["average_balance_years"])
        valid_profit = valid_profit.to_numpy()
        test_profit = test_profit.to_numpy()
        curve = profit_curve(valid_pd, valid_profit, valid[target].to_numpy(), thresholds)
        cutoff = curve.loc[curve["total_profit"].idxmax(), "threshold"]
        model_approved = test_pd < cutoff
        lc_approved = approve_lowest_ranks(lc_rank, model_approved.mean())
        break_even, _, _ = break_even_pd(valid_profit, valid[target].to_numpy())
        test_curve = profit_curve(test_pd, test_profit, test[target].to_numpy(),
                                  candidate_thresholds(test_pd, business["threshold_grid_size"]))
        rows.append({"scenario": label, "servicing_fee": fee, "funding_cost": rate,
                     "break_even_pd_2014": break_even, "cutoff_from_2014": cutoff,
                     "approval_rate_2015": float(model_approved.mean()),
                     "default_rate_approved_2015": float(test[target].to_numpy()[model_approved]
                                                         .mean()),
                     "profit_model_$M": test_profit[model_approved].sum() / 1e6,
                     "profit_approve_all_$M": test_profit.sum() / 1e6,
                     "profit_lc_same_rate_$M": test_profit[lc_approved].sum() / 1e6,
                     "model_vs_all_$M": (test_profit[model_approved].sum()
                                         - test_profit.sum()) / 1e6,
                     "best_possible_2015_$M": test_curve["total_profit"].max() / 1e6})
    return pd.DataFrame(rows)


def plot_sensitivity(sensitivity, colors, path, plt):
    """Two panels with one unit each: approval rate chosen on 2014, profit gain on 2015."""
    labels = [f"{rate:.0%}" for rate in sensitivity["funding_cost"]]
    labels[0] = "base"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.bar(labels, sensitivity["approval_rate_2015"], width=0.6, color=colors["color_paid"])
    for x, rate in enumerate(sensitivity["approval_rate_2015"]):
        left.text(x, rate, f"{rate:.0%}", ha="center", va="bottom", fontsize=8)
    left.set(title="Approval rate (cutoff chosen on 2014)", xlabel="Funding cost per year",
             ylabel="Approval rate on 2015")
    left.yaxis.set_major_formatter(PercentFormatter(1.0))

    gains = sensitivity["model_vs_all_$M"]
    bar_colors = [colors["color_paid"] if gain >= 0 else colors["color_default"] for gain in gains]
    right.bar(labels, gains, width=0.6, color=bar_colors)
    right.axhline(0, color=colors["color_text_secondary"], linewidth=1)
    for x, gain in enumerate(gains):
        right.text(x, gain, f"{gain:+.1f}", ha="center", va="bottom" if gain >= 0 else "top",
                   fontsize=8)
    right.set(title="Model policy vs. approve-all on 2015 ($M)", xlabel="Funding cost per year",
              ylabel="Profit difference ($ millions)")
    for axis in (left, right):
        axis.grid(axis="x", visible=False)
    fig.suptitle("Sensitivity: the cutoff matters once capital is not free "
                 "(all scenarios except base include a 1% servicing fee)", fontweight="bold")
    return save_figure(fig, path)


def plot_profit_curves(valid_curve, test_curve, chosen, colors, path, plt):
    """Both years in the same unit ($M) on one axis; the chosen cutoff comes from validation."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(valid_curve["approval_rate"], valid_curve["total_profit"] / 1e6, linewidth=2,
            color=colors["color_neutral"], label="2014 validation (cutoff chosen here)")
    ax.plot(test_curve["approval_rate"], test_curve["total_profit"] / 1e6, linewidth=2,
            color=colors["color_paid"], label="2015 test")
    ax.axvline(chosen["approval_rate"], linestyle="--", linewidth=1,
               color=colors["color_text_secondary"],
               label=f"chosen cutoff PD < {chosen['threshold']:.3f}")
    ax.set(title="Total realized profit vs. approval rate",
           xlabel="Approval rate (share of applicants approved)",
           ylabel="Total realized profit ($ millions)")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="lower right", fontsize=8)
    return save_figure(fig, path)


def plot_policy_comparison(policies, colors, path, plt):
    table = policies.iloc[::-1]
    is_model = table["policy"].str.startswith("model")
    bar_colors = [colors["color_paid"] if flag else colors["color_neutral"] for flag in is_model]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(table["policy"], table["total_profit"] / 1e6, height=0.55, color=bar_colors)
    for y, (value, rate) in enumerate(zip(table["total_profit"], table["approval_rate"])):
        ax.text(value / 1e6, y, f" ${value / 1e6:,.1f}M  (approve {rate:.0%})",
                va="center", fontsize=8)
    ax.set(title="Total realized profit on the 2015 test loans (base case: no cost of funds)",
           xlabel="Total realized profit ($ millions)")
    ax.set_xlim(0, table["total_profit"].max() / 1e6 * 1.35)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", visible=False)
    return save_figure(fig, path)


def plot_tradeoff(test_curve, sensitivity, colors, path, plt):
    """Approval rate vs. default rate of approved loans, with the cutoff each cost scenario
    picks. Scenarios that approve (almost) everyone share one point, so a legend is used."""
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(test_curve["approval_rate"], test_curve["default_rate_approved"], linewidth=2,
            color=colors["color_neutral"], label="model, every possible cutoff")
    for color, (_, row) in zip(colors["categorical"], sensitivity.iterrows()):
        ax.scatter(row["approval_rate_2015"], row["default_rate_approved_2015"], s=70,
                   zorder=3, color=color, edgecolor="white", linewidth=1.5,
                   label=f"{row['scenario']}: approve {row['approval_rate_2015']:.0%}")
    ax.set(title="Risk vs. volume on 2015, with each scenario's cutoff",
           xlabel="Approval rate", ylabel="Default rate of approved loans")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="upper left", fontsize=7.5)
    return save_figure(fig, path)


def print_summary(summary, policies, sensitivity):
    print("\n" + "=" * 70)
    print("STEP 07 SUMMARY: business decision")
    print("=" * 70)
    v = summary["validation"]
    print(f"Validation 2014: best cutoff PD < {v['threshold']:.3f} -> approve "
          f"{v['approval_rate']:.1%}, profit ${v['total_profit'] / 1e6:,.1f}M "
          f"vs approve-all ${v['approve_all_profit'] / 1e6:,.1f}M")
    b = summary["break_even"]
    print(f"Break-even check: average paid loan earns ${b['gain']:,.0f}, average default "
          f"loses ${b['loss']:,.0f} -> break-even PD {b['pd']:.3f}")
    t = summary["test"]
    print(f"Test 2015 at the same cutoff: approve {t['approval_rate']:.1%}, profit "
          f"${t['total_profit'] / 1e6:,.1f}M ({t['uplift_pct']:+.1f}% vs approve-all); "
          f"best possible cutoff on test would give ${t['best_possible_profit'] / 1e6:,.1f}M")
    print("\nPolicy comparison on 2015 test loans:")
    shown = policies.copy()
    shown["total_profit"] = (shown["total_profit"] / 1e6).round(2)
    shown["profit_vs_approve_all"] = (shown["profit_vs_approve_all"] / 1e6).round(2)
    shown = shown.rename(columns={"total_profit": "profit_$M",
                                  "profit_vs_approve_all": "vs_all_$M"})
    columns = ["policy", "approval_rate", "default_rate_approved", "defaults_avoided",
               "good_loans_declined", "profit_$M", "vs_all_$M", "profit_per_approved_loan"]
    print(shown[columns].round(3).to_string(index=False))
    print("\nSensitivity (cutoff chosen on 2014, applied to 2015):")
    print(sensitivity.drop(columns=["servicing_fee", "funding_cost"]).round(3)
          .to_string(index=False))
    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    config = load_config()
    business = config["business"]
    processed_dir = get_path(config, "processed_dir")
    reports_dir = get_path(config, "reports_dir")
    figures_dir = get_path(config, "figures_dir")
    target = config["target"]["name"]
    colors = config["plots"]
    plt = apply_plot_style(config)

    valid = load_parquet(processed_dir / "05_valid_predictions.parquet")
    valid_cash = load_parquet(processed_dir / "04_valid.parquet")[["id"] + PROFIT_COLUMNS]
    valid = valid.merge(valid_cash, on="id", how="left", validate="one_to_one")
    test = load_parquet(processed_dir / "06_test_predictions.parquet")
    valid["profit"] = realized_profit(valid)
    test["profit"] = realized_profit(test)
    assert valid["profit"].notna().all() and test["profit"].notna().all(), "Missing cash flows"
    log(f"loaded {len(valid):,} validation and {len(test):,} test loans with realized profit")

    valid_pd = valid["pd_final"].to_numpy()
    thresholds = candidate_thresholds(valid_pd, business["threshold_grid_size"])
    valid_curve = profit_curve(valid_pd, valid["profit"].to_numpy(),
                               valid[target].to_numpy(), thresholds)
    chosen = valid_curve.loc[valid_curve["total_profit"].idxmax()].to_dict()
    threshold = chosen["threshold"]

    test_pd = test["pd_final"].to_numpy()
    test_curve = profit_curve(test_pd, test["profit"].to_numpy(), test[target].to_numpy(),
                              candidate_thresholds(test_pd, business["threshold_grid_size"]))
    policies = compare_policies(test, threshold, business["rejected_grades"])
    break_even, gain, loss = break_even_pd(valid["profit"].to_numpy(), valid[target].to_numpy())
    sensitivity = run_sensitivity(valid, test, business, target)
    log("profit curves, policy comparison and sensitivity done")

    written = [
        save_csv(valid_curve.round(4), reports_dir / "07_profit_curve_valid.csv"),
        save_csv(test_curve.round(4), reports_dir / "07_profit_curve_test.csv"),
        save_csv(policies.round(4), reports_dir / "07_policy_comparison.csv"),
        plot_profit_curves(valid_curve, test_curve, chosen, colors,
                           figures_dir / "07_profit_curve.png", plt),
        plot_policy_comparison(policies, colors, figures_dir / "07_policy_comparison.png", plt),
        plot_tradeoff(test_curve, sensitivity, colors, figures_dir / "07_risk_vs_volume.png",
                      plt),
        save_csv(sensitivity.round(4), reports_dir / "07_sensitivity.csv"),
        plot_sensitivity(sensitivity, colors, figures_dir / "07_sensitivity.png", plt),
    ]

    model_row = policies[policies["policy"].str.startswith("model")].iloc[0]
    all_row = policies[policies["policy"] == "approve all"].iloc[0]
    summary = {
        "validation": {"threshold": threshold, "approval_rate": chosen["approval_rate"],
                       "total_profit": chosen["total_profit"],
                       "approve_all_profit": float(valid["profit"].sum())},
        "break_even": {"pd": break_even, "gain": gain, "loss": loss},
        "test": {"approval_rate": float(model_row["approval_rate"]),
                 "total_profit": float(model_row["total_profit"]),
                 "uplift_pct": float(100 * model_row["profit_vs_approve_all"]
                                     / all_row["total_profit"]),
                 "best_possible_profit": float(test_curve["total_profit"].max())},
        "policies": policies.to_dict(orient="records"),
        "sensitivity": sensitivity.to_dict(orient="records"),
    }
    summary_path = reports_dir / "07_summary.json"
    summary["files_written"] = [relative(p) for p in written + [summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, policies, sensitivity)


if __name__ == "__main__":
    main()

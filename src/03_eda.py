"""Step 03: Exploratory data analysis with descriptive statistics and figures.

Purpose
    Understand the target and its relationship with the main variables before modeling:
    class balance, default rate by year / grade / purpose, distributions by class, and
    correlations. Uses the training and validation years only, so the test year stays
    unseen until the final evaluation in step 06.

Inputs
    data/processed/02_loans_clean.parquet
    config.yaml  (split, eda, plots)

Outputs
    reports/figures/03_*.png             six figures
    reports/03_default_rate_by_*.csv     default rate tables (year, grade, purpose, home, verification)
    reports/03_stats_by_class.csv        median and mean of numeric columns per class
    reports/03_correlations.csv          Spearman correlation matrix
    reports/03_summary.json

Run
    python src/03_eda.py
"""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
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


def select_eda_years(loans, split_config):
    """Keep train + valid years. Looking at the test year now would bias later choices."""
    first_year = split_config["train"][0]
    last_year = split_config["valid"][1]
    return loans[loans["issue_year"].between(first_year, last_year)].copy()


def default_rate_by(loans, column, target):
    """Loans, defaults and default rate for each value of a column."""
    table = loans.groupby(column, observed=True)[target].agg(["size", "sum", "mean"])
    table.columns = ["loans", "defaults", "default_rate"]
    table["default_rate"] = table["default_rate"].round(4)
    return table.reset_index()


def stats_by_class(loans, columns, target):
    """Median and mean of each numeric column for paid (0) and defaulted (1) loans."""
    grouped = loans.groupby(target)[columns]
    medians = grouped.median().T.add_prefix("median_class_")
    means = grouped.mean().T.add_prefix("mean_class_")
    table = pd.concat([medians, means], axis=1).round(3)
    return table.reset_index(names="column")


def plot_target_balance(loans, target, colors, path, plt):
    counts = loans[target].value_counts().sort_index()
    shares = counts / counts.sum()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar(["Fully paid (0)", "Default (1)"], counts.values, width=0.55,
                  color=[colors["color_paid"], colors["color_default"]])
    for bar, count, share in zip(bars, counts.values, shares.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{count:,}\n({share:.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Loans")
    ax.set_title("Target balance (2007-2014 issues)")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="x", visible=False)
    return save_figure(fig, path)


def plot_by_year(year_table, overall_rate, colors, path, plt):
    """Two stacked panels rather than a dual axis: volume on top, default rate below."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.3]})
    years = year_table["issue_year"].astype(str)
    top.bar(years, year_table["loans"], width=0.6, color=colors["color_neutral"])
    top.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    top.set_ylabel("Loans issued")
    top.set_title("Volume and default rate by issue year (36-month, matured)")
    top.grid(axis="x", visible=False)

    bottom.bar(years, year_table["default_rate"], width=0.6, color=colors["color_default"])
    bottom.axhline(overall_rate, color=colors["color_text_secondary"], linewidth=1,
                   linestyle="--", label=f"overall {overall_rate:.1%}")
    bottom.legend(loc="upper right", fontsize=8)
    for x, rate in enumerate(year_table["default_rate"]):
        bottom.text(x, rate, f"{rate:.1%}", ha="center", va="bottom", fontsize=8)
    bottom.set_ylabel("Default rate")
    bottom.yaxis.set_major_formatter(PercentFormatter(1.0))
    bottom.grid(axis="x", visible=False)
    return save_figure(fig, path)


def plot_by_grade(grade_table, colors, path, plt):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(grade_table["grade"].astype(str), grade_table["default_rate"], width=0.6,
           color=colors["color_default"])
    for x, rate in enumerate(grade_table["default_rate"]):
        ax.text(x, rate, f"{rate:.0%}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Lending Club grade (benchmark, not a model feature)")
    ax.set_ylabel("Default rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Default rate by Lending Club grade")
    ax.grid(axis="x", visible=False)
    return save_figure(fig, path)


def plot_by_purpose(purpose_table, overall_rate, min_loans, colors, path, plt):
    table = purpose_table.sort_values("default_rate")
    fig, ax = plt.subplots(figsize=(7, 5))
    small = table["loans"] < min_loans
    bar_colors = [colors["color_neutral"] if is_small else colors["color_default"]
                  for is_small in small]
    ax.barh(table["purpose"].astype(str), table["default_rate"], height=0.6, color=bar_colors)
    ax.axvline(overall_rate, color=colors["color_text_secondary"], linewidth=1, linestyle="--")
    for y, (rate, n) in enumerate(zip(table["default_rate"], table["loans"])):
        ax.text(rate, y, f" {rate:.1%}  (n={n:,})", va="center", fontsize=8)
    ax.set_xlabel("Default rate (dashed line = overall; gray bars = fewer than "
                  f"{min_loans} loans)")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, table["default_rate"].max() * 1.45)
    ax.set_title("Default rate by loan purpose")
    ax.grid(axis="y", visible=False)
    return save_figure(fig, path)


def plot_boxplots(loans, columns, log_columns, target, colors, path, plt):
    """Box plots without individual outlier points: with 400k loans they would be a solid smear."""
    n_cols = 3
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 3.4 * n_rows))
    for ax, column in zip(axes.flat, columns):
        groups = [loans.loc[loans[target] == label, column].dropna() for label in [0, 1]]
        box = ax.boxplot(groups, tick_labels=["Paid", "Default"], showfliers=False,
                         patch_artist=True, widths=0.5,
                         medianprops={"color": colors["color_text"], "linewidth": 1.5})
        for patch, color in zip(box["boxes"], [colors["color_paid"], colors["color_default"]]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            patch.set_edgecolor(color)
        if column in log_columns:
            ax.set_yscale("log")
        ax.set_title(column + (" (log scale)" if column in log_columns else ""), fontsize=10)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Distribution by class (whiskers = 1.5 IQR, outlier points hidden)",
                 fontweight="bold")
    return save_figure(fig, path)


def plot_correlation_heatmap(correlations, target, colors, path, plt):
    """Diagonal hidden (always 1); the target row and column are always labeled."""
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", colors["diverging"])
    values = correlations.values.copy()
    np.fill_diagonal(values, np.nan)
    labels = correlations.columns.tolist()
    target_index = labels.index(target)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    image = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i == j:
                continue
            on_target = target_index in (i, j)
            if abs(values[i, j]) >= 0.2 or on_target:
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Spearman correlation")
    ax.set_title(f"Spearman correlation (|r| >= 0.2 and the '{target}' row labeled)")
    return save_figure(fig, path)


def print_summary(summary, year_table, grade_table, purpose_table, target_correlations):
    print("\n" + "=" * 70)
    print("STEP 03 SUMMARY: exploratory data analysis")
    print("=" * 70)
    print(f"Loans analyzed: {summary['loans']:,} (issue years {summary['years']}); "
          f"test year not used")
    print(f"Default rate:   {summary['default_rate']:.2%}  "
          f"(imbalance about 1 default per {1 / summary['default_rate']:.1f} loans)")
    print("\nDefault rate by issue year:")
    print(year_table.to_string(index=False))
    print("\nDefault rate by grade (benchmark):")
    print(grade_table.to_string(index=False))
    print("\nPurposes with the highest and lowest default rate:")
    ordered = purpose_table.sort_values("default_rate", ascending=False)
    print(pd.concat([ordered.head(3), ordered.tail(3)]).to_string(index=False))
    print("\nSpearman correlation with default (strongest first):")
    print(target_correlations.to_string())
    print("\nFiles written:")
    for path in summary["files_written"]:
        print(f"    {path}")


def main():
    config = load_config()
    eda_config = config["eda"]
    colors = config["plots"]
    target = config["target"]["name"]
    reports_dir = get_path(config, "reports_dir")
    figures_dir = get_path(config, "figures_dir")
    plt = apply_plot_style(config)

    loans = load_parquet(get_path(config, "processed_dir") / "02_loans_clean.parquet")
    loans = select_eda_years(loans, config["split"])
    overall_rate = float(loans[target].mean())
    log(f"loaded {len(loans):,} loans from the train + valid years")

    tables = {}
    for column in ["issue_year", "grade", "purpose", "home_ownership", "verification_status"]:
        tables[column] = default_rate_by(loans, column, target)
    class_stats = stats_by_class(loans, eda_config["correlation_columns"][:-1], target)
    correlations = loans[eda_config["correlation_columns"]].corr(method="spearman").round(3)
    target_correlations = correlations[target].drop(target)
    target_correlations = target_correlations.reindex(
        target_correlations.abs().sort_values(ascending=False).index)
    log("tables done")

    written = []
    written.append(plot_target_balance(loans, target, colors,
                                       figures_dir / "03_target_balance.png", plt))
    written.append(plot_by_year(tables["issue_year"], overall_rate, colors,
                                figures_dir / "03_default_rate_by_year.png", plt))
    written.append(plot_by_grade(tables["grade"], colors,
                                 figures_dir / "03_default_rate_by_grade.png", plt))
    written.append(plot_by_purpose(tables["purpose"], overall_rate,
                                   eda_config["min_loans_per_group"], colors,
                                   figures_dir / "03_default_rate_by_purpose.png", plt))
    written.append(plot_boxplots(loans, eda_config["boxplot_columns"],
                                 eda_config["log_scale_columns"], target, colors,
                                 figures_dir / "03_boxplots_by_class.png", plt))
    written.append(plot_correlation_heatmap(correlations, target, colors,
                                            figures_dir / "03_correlation_heatmap.png", plt))
    log("figures done")

    for column, table in tables.items():
        written.append(save_csv(table, reports_dir / f"03_default_rate_by_{column}.csv"))
    written.append(save_csv(class_stats, reports_dir / "03_stats_by_class.csv"))
    written.append(save_csv(correlations.reset_index(names="column"),
                            reports_dir / "03_correlations.csv"))

    first_year = config["split"]["train"][0]
    last_year = config["split"]["valid"][1]
    summary = {
        "loans": len(loans),
        "years": f"{first_year}-{last_year}",
        "default_rate": overall_rate,
        "correlation_with_default": target_correlations.to_dict(),
    }
    summary_path = reports_dir / "03_summary.json"
    summary["files_written"] = [relative(p) for p in written + [summary_path]]
    save_json(summary, summary_path)

    print_summary(summary, tables["issue_year"], tables["grade"], tables["purpose"],
                  target_correlations)


if __name__ == "__main__":
    main()

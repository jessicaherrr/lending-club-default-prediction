"""Shared helpers used by every step script.

Purpose: load config.yaml, build paths, save/load tables and JSON files, print progress.
Inputs:  config.yaml at the repository root.
Outputs: none (helper functions only).

Kept deliberately small: anything specific to one step lives in that step's script.
The one exception is TukeyClipper: saved pipelines contain it, and pickle can only load
them in steps 06 and 07 if the class lives in an importable module.
"""

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

_START_TIME = time.perf_counter()


def load_config():
    """Read config.yaml into a dictionary."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path(config, key):
    """Absolute path for an entry of config['paths'] (paths in the config are relative)."""
    return PROJECT_ROOT / config["paths"][key]


def log(message):
    """Print a message with the seconds elapsed since the script started."""
    elapsed = time.perf_counter() - _START_TIME
    print(f"[{elapsed:7.1f}s] {message}", flush=True)


def save_parquet(df, path):
    """Save a DataFrame as Parquet (keeps dtypes such as category and datetime)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_parquet(path):
    """Load a Parquet file written by an earlier step, with a helpful error if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the previous step script first.")
    return pd.read_parquet(path)


def save_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return path


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def memory_mb(df):
    """Memory used by a DataFrame in megabytes, counting the contents of text columns."""
    return df.memory_usage(deep=True).sum() / 1024**2


def relative(path):
    """Path shown relative to the repo root, for shorter printed summaries."""
    return str(Path(path).relative_to(PROJECT_ROOT))


def apply_plot_style(config):
    """Shared matplotlib look: recessive grid and axes, text in neutral inks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = config["plots"]
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": colors["dpi"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": colors["color_text_secondary"],
        "axes.labelcolor": colors["color_text"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": colors["color_grid"],
        "grid.linewidth": 0.8,
        "xtick.color": colors["color_text_secondary"],
        "ytick.color": colors["color_text_secondary"],
        "text.color": colors["color_text"],
        "legend.frameon": False,
        "font.size": 10,
    })
    return plt


def save_figure(fig, path):
    """Save a figure as PNG and close it so long scripts do not keep figures in memory."""
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def silence_false_matmul_warnings():
    """numpy 2 with Apple's Accelerate BLAS reports false 'divide by zero / overflow in matmul'
    warnings on macOS. Results were checked to be finite and equal to a plain einsum.

    GridSearchCV runs fits in worker processes, which do not inherit warning filters but do
    inherit environment variables, so the filter is set in both places.
    """
    messages = ["divide by zero encountered in matmul", "overflow encountered in matmul",
                "invalid value encountered in matmul"]
    for message in messages:
        warnings.filterwarnings("ignore", message=message, category=RuntimeWarning)
    os.environ["PYTHONWARNINGS"] = ",".join(f"ignore:{m}:RuntimeWarning" for m in messages)


class TukeyClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each column to Tukey's fences [Q1 - k*IQR, Q3 + k*IQR] learned in fit().

    For mostly-zero columns (IQR = 0) the fences would turn every non-zero value into 0,
    so those columns are capped at a high quantile of the training data instead.
    """

    def __init__(self, k=3.0, fallback_quantile=0.999):
        self.k = k
        self.fallback_quantile = fallback_quantile

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr

        no_spread = iqr == 0
        self.lower_[no_spread] = np.nanmin(X, axis=0)[no_spread]
        high_quantile = np.nanpercentile(X, 100 * self.fallback_quantile, axis=0)
        self.upper_[no_spread] = high_quantile[no_spread]

        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

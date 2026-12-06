"""Steps 4 and 5 of the workflow: Explore and Visualize.

Each function returns numbers (for the summary) or a matplotlib Figure (for the app and the
report), never both, so the same plots appear in Streamlit, in ``docs/figures`` and in tests.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data_io import OCC_SENSORS  # noqa: E402

BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})


def describe(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Descriptive statistics for the given numeric columns."""
    return df[columns].describe().T.round(3)


def occupancy_summary(df: pd.DataFrame) -> dict:
    s = {"rows": int(len(df))}
    if "date" in df.columns:
        s["from"] = str(df["date"].min())
        s["to"] = str(df["date"].max())
    if "Occupancy" in df.columns:
        s["occupied_share"] = round(float(df["Occupancy"].mean()), 3)
        s["mean_by_class"] = df.groupby("Occupancy")[OCC_SENSORS].mean().round(2).to_dict()
    return s


def booking_summary(df: pd.DataFrame) -> dict:
    s = {"rows": int(len(df)),
         "no_show_rate": round(float(df["is_canceled"].mean()), 3) if "is_canceled" in df else None}
    if "is_canceled" in df:
        s["no_show_rate_by_deposit"] = df.groupby("deposit_type")["is_canceled"].mean().round(3)\
            .to_dict()
        s["no_show_rate_repeat_vs_new"] = df.groupby("is_repeated_guest")["is_canceled"].mean()\
            .round(3).to_dict()
    return s


# ------------------------------------------------------------------ sensor plots
def plot_class_balance(y: pd.Series, labels=("Empty", "Occupied"), title="Class balance"):
    fig, ax = plt.subplots(figsize=(4, 3))
    counts = y.value_counts().sort_index()
    ax.bar([labels[int(i)] for i in counts.index], counts.values, color=[GREY, BLUE][:len(counts)])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / counts.sum():.0%})", ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel("rows")
    ax.margins(y=0.2)
    fig.tight_layout()
    return fig


def plot_sensor_distributions(df: pd.DataFrame):
    """Histogram of each sensor, split by occupancy when the label exists."""
    fig, axes = plt.subplots(1, len(OCC_SENSORS), figsize=(13, 2.8))
    for ax, col in zip(axes, OCC_SENSORS):
        if "Occupancy" in df.columns:
            for val, colour, name in [(0, GREY, "Empty"), (1, BLUE, "Occupied")]:
                ax.hist(df.loc[df["Occupancy"] == val, col], bins=40, alpha=0.7, color=colour,
                        label=name)
        else:
            ax.hist(df[col], bins=40, color=BLUE)
        ax.set_title(col)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_correlation(df: pd.DataFrame, columns: list[str]):
    corr = df[columns].corr()
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation between variables")
    fig.tight_layout()
    return fig


def plot_timeline(df: pd.DataFrame, pred: np.ndarray | None = None, max_points: int = 4000):
    """CO2 and light over time with true (and optionally predicted) occupancy shaded."""
    d = df.iloc[:max_points]
    fig, ax1 = plt.subplots(figsize=(11, 3.2))
    x = d["date"] if "date" in d.columns else np.arange(len(d))
    ax1.plot(x, d["CO2"], color=ORANGE, lw=0.8, label="CO2 (ppm)")
    ax1.set_ylabel("CO2 (ppm)")
    ax2 = ax1.twinx()
    ax2.plot(x, d["Light"], color=BLUE, lw=0.8, label="Light (lux)")
    ax2.set_ylabel("Light (lux)")
    ymax = ax1.get_ylim()[1]
    if "Occupancy" in d.columns:
        ax1.fill_between(x, 0, ymax, where=d["Occupancy"].values == 1, color="green", alpha=0.10,
                         label="Actually occupied", step="mid")
    if pred is not None:
        p = np.asarray(pred)[:len(d)]
        ax1.fill_between(x, 0, ymax * 0.08, where=p == 1, color="purple", alpha=0.6,
                         label="Predicted occupied", step="mid")
    ax1.set_ylim(0, ymax)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7, ncol=4)
    ax1.set_title("Room sensors over time")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- booking plots
def plot_noshow_by_lead_time(df: pd.DataFrame):
    bins = [-1, 0, 7, 30, 90, 180, 365, 10_000]
    labels = ["same day", "1-7", "8-30", "31-90", "91-180", "181-365", ">365"]
    grp = df.groupby(pd.cut(df["lead_time"], bins=bins, labels=labels), observed=False)
    rate = grp["is_canceled"].mean()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(rate.index.astype(str), rate.values, color=BLUE)
    for i, v in enumerate(rate.values):
        ax.text(i, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("days booked in advance")
    ax.set_ylabel("share not used")
    ax.set_title("No-show / cancellation rate by lead time")
    ax.margins(y=0.15)
    fig.tight_layout()
    return fig


def plot_noshow_by_category(df: pd.DataFrame, column: str):
    rate = df.groupby(column)["is_canceled"].agg(["mean", "size"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(rate.index.astype(str), rate["mean"], color=BLUE)
    for i, (m, n) in enumerate(zip(rate["mean"], rate["size"])):
        ax.text(m, i, f" {m:.0%} (n={n:,})", va="center", fontsize=7)
    ax.set_xlabel("share not used")
    ax.set_title(f"No-show rate by {column}")
    ax.set_xlim(0, 1.15)
    fig.tight_layout()
    return fig


def plot_noshow_by_history(df: pd.DataFrame):
    d = df.assign(history=np.select(
        [df["previous_cancellations"] > 0, df["previous_bookings_not_canceled"] > 0],
        ["has cancelled before", "attended before"], "no history"))
    return plot_noshow_by_category(d, "history")

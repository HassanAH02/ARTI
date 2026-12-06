"""AI functionality: train, compare, evaluate, explain and use two classifiers.

**Occupancy detector** (is anyone in the room right now?). Input: one minute of sensor readings
plus trend features. Validation leaves whole *days* out (``GroupKFold`` by date): neighbouring minutes are near
copies, so a random split would leak and overstate accuracy.

**No-show predictor** (will this booking go unused?). Bookings are split by arrival date: the
model is trained on older bookings and tested on the most recent 20 %, which is how it would be
used in practice.

For both tasks four models are compared, from simple to complex:

* ``Baseline``: always predicts the most frequent class. Any useful model must beat it.
* ``LogisticRegression``: linear and easy to explain.
* ``RandomForest``: many decision trees, handles non-linear thresholds (e.g. "light > 300 lux").
* ``GradientBoosting``: trees built one after another to fix earlier errors.

The model with the best cross-validated F1 is selected. F1 is used because classes are
imbalanced (rooms are empty ~79 % of the time), where accuracy alone is misleading.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .eda import BLUE, GREY, ORANGE
from .features import add_occupancy_features, booking_preprocessor, occupancy_feature_names

log = logging.getLogger("campus_ai.models")


class ModelNotTrainedError(RuntimeError):
    """Raised when a saved model file is missing or unreadable."""


@dataclass
class TrainedModel:
    """Everything needed to use and explain a trained model."""

    task: str
    name: str
    pipeline: Any
    features: list[str]
    cv_scores: dict[str, float]
    test_metrics: dict[str, dict] = field(default_factory=dict)
    threshold: float = 0.5
    trained_at: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X[self.features])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


# ------------------------------------------------------------------ helpers
def evaluate(y_true, proba, threshold: float = 0.5) -> dict[str, Any]:
    """Standard classification metrics + confusion matrix as plain Python types."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "precision": precision_score(y_true, y_pred, zero_division=0),
           "recall": recall_score(y_true, y_pred, zero_division=0),
           "f1": f1_score(y_true, y_pred, zero_division=0)}
    try:
        out["roc_auc"] = roc_auc_score(y_true, proba)
    except ValueError:  # only one class present
        out["roc_auc"] = float("nan")
    out = {k: round(float(v), 4) for k, v in out.items()}
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    out["n"] = int(len(y_true))
    return out


def _candidates(seed: int, n_estimators: int, max_depth, scale_all: bool, pre=None):
    """The four models, each wrapped in a Pipeline with its preprocessing."""
    def wrap(model, scale):
        steps = []
        if pre is not None:
            steps.append(("pre", clone(pre)))
        elif scale:
            steps.append(("scale", StandardScaler()))
        steps.append(("model", model))
        return Pipeline(steps)

    return {
        "Baseline": wrap(DummyClassifier(strategy="most_frequent"), False),
        "LogisticRegression": wrap(LogisticRegression(max_iter=2000, class_weight="balanced"),
                                   True),
        "RandomForest": wrap(RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=3, n_jobs=-1,
            class_weight="balanced_subsample", random_state=seed), scale_all),
        "GradientBoosting": wrap(HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, random_state=seed), scale_all),
    }


def _compare(cands: dict, X, y, cv, groups=None) -> tuple[pd.DataFrame, str]:
    """Out-of-fold comparison: every row is predicted by a model that never saw it.

    F1 and ROC AUC are computed on all out-of-fold predictions together (robust when a single
    fold, e.g. a weekend day, contains only one class); the std is over folds that have both.
    """
    rows = []
    X, y = X.reset_index(drop=True), pd.Series(np.asarray(y))
    splits = list(cv.split(X, y, groups))
    for name, pipe in cands.items():
        t0 = time.time()
        oof = np.full(len(y), np.nan)
        fold_f1 = []
        for tr_idx, te_idx in splits:
            m = clone(pipe).fit(X.iloc[tr_idx], y.iloc[tr_idx])
            oof[te_idx] = m.predict_proba(X.iloc[te_idx])[:, 1]
            yt = y.iloc[te_idx]
            if yt.nunique() == 2:
                fold_f1.append(f1_score(yt, oof[te_idx] >= 0.5, zero_division=0))
        ok = ~np.isnan(oof)
        f1 = f1_score(y[ok], oof[ok] >= 0.5, zero_division=0)
        auc = roc_auc_score(y[ok], oof[ok]) if y[ok].nunique() == 2 else float("nan")
        rows.append({"model": name, "cv_f1_mean": f1, "cv_f1_std": float(np.std(fold_f1)),
                     "cv_roc_auc": auc, "seconds": time.time() - t0})
        log.info("  %-18s CV F1 = %.3f (fold std %.3f)  AUC = %.3f", name, f1,
                 np.std(fold_f1), auc)
    table = pd.DataFrame(rows).round(4).sort_values("cv_f1_mean", ascending=False)
    return table.reset_index(drop=True), str(table.iloc[0]["model"])


def tune_threshold(y_true, proba) -> float:
    """Threshold between 0.2 and 0.8 that maximises F1 on a validation set."""
    grid = np.arange(0.2, 0.81, 0.02)
    scores = [f1_score(y_true, np.asarray(proba) >= t, zero_division=0) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 2)


# ------------------------------------------------------------------ occupancy
def prepare_occupancy(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    return add_occupancy_features(df, window)


def train_occupancy(train: pd.DataFrame, tests: dict[str, pd.DataFrame], cfg: dict
                    ) -> tuple[TrainedModel, pd.DataFrame]:
    """Compare models with time-ordered CV, refit the best one, evaluate on each test set."""
    occ, mcfg, seed = cfg["occupancy"], cfg["models"], cfg["project"]["random_seed"]
    feats = occupancy_feature_names()
    tr = prepare_occupancy(train, occ["rolling_window"])
    X, y = tr[feats], tr[occ["target"]]
    log.info("Occupancy: comparing models on %d training minutes", len(X))
    cands = _candidates(seed, mcfg["n_estimators"], mcfg["max_depth"], scale_all=False)
    # leave-whole-days-out CV: neighbouring minutes are near copies, so a random split would
    # leak; each fold tests on complete days the model has never seen.
    days = tr["date"].dt.date if "date" in tr.columns else np.arange(len(tr)) // 1440
    table, best = _compare(cands, X, y, GroupKFold(n_splits=occ["cv_folds"]), groups=days)

    pipe = cands[best].fit(X, y)
    model = TrainedModel("occupancy", best, pipe, feats,
                         cv_scores=table.set_index("model")["cv_f1_mean"].to_dict(),
                         trained_at=time.strftime("%Y-%m-%d %H:%M"))
    # evaluate every candidate on each held-out set (for the comparison chart)
    all_test = {}
    for tname, tdf in tests.items():
        te = prepare_occupancy(tdf, occ["rolling_window"])
        model.test_metrics[tname] = evaluate(te[occ["target"]], model.predict_proba(te))
        for name, cand in cands.items():
            p = pipe if name == best else clone(cand).fit(X, y)
            all_test.setdefault(name, {})[tname] = round(f1_score(
                te[occ["target"]], p.predict(te[feats]), zero_division=0), 4)
    for name in table["model"]:
        for tname in tests:
            table.loc[table["model"] == name, f"test_f1_{tname}"] = all_test[name][tname]
    model.extra["comparison"] = table.to_dict(orient="records")
    log.info("Occupancy: selected %s, test metrics %s", best,
             {k: v["f1"] for k, v in model.test_metrics.items()})
    return model, table


# ------------------------------------------------------------------ no-show
def split_bookings_by_time(df: pd.DataFrame, test_size: float = 0.2):
    """Older bookings train, newest ``test_size`` share test (no peeking into the future)."""
    d = df.sort_values("arrival_date")
    cut = int(len(d) * (1 - test_size))
    return d.iloc[:cut].reset_index(drop=True), d.iloc[cut:].reset_index(drop=True)


def train_noshow(df: pd.DataFrame, cfg: dict) -> tuple[TrainedModel, pd.DataFrame]:
    ns, mcfg, seed = cfg["noshow"], cfg["models"], cfg["project"]["random_seed"]
    feats = ns["numeric_features"] + ns["categorical_features"]
    train, test = split_bookings_by_time(df, ns["test_size"])
    log.info("No-show: %d train / %d test bookings (time split at %s)", len(train), len(test),
             test["arrival_date"].min().date())
    pre = booking_preprocessor(ns["numeric_features"], ns["categorical_features"])
    cands = _candidates(seed, mcfg["n_estimators"], 14, scale_all=True, pre=pre)
    # CV on a subsample keeps the comparison quick; the final model uses all training rows
    cv_rows = train.sample(min(len(train), 30_000), random_state=seed)
    table, best = _compare(cands, cv_rows[feats], cv_rows[ns["target"]],
                           StratifiedKFold(3, shuffle=True, random_state=seed))
    threshold = ns["decision_threshold"]
    if threshold == "auto":
        # tune on the most recent 15 % of the training period, never on the test set
        early, late = split_bookings_by_time(train, 0.15)
        tmp = clone(cands[best]).fit(early[feats], early[ns["target"]])
        threshold = tune_threshold(late[ns["target"]], tmp.predict_proba(late[feats])[:, 1])
        log.info("No-show: tuned decision threshold = %.2f", threshold)
    pipe = cands[best].fit(train[feats], train[ns["target"]])
    model = TrainedModel("noshow", best, pipe, feats,
                         cv_scores=table.set_index("model")["cv_f1_mean"].to_dict(),
                         threshold=float(threshold),
                         trained_at=time.strftime("%Y-%m-%d %H:%M"))
    model.test_metrics["recent_bookings"] = evaluate(test[ns["target"]],
                                                     model.predict_proba(test), model.threshold)
    for name, cand in cands.items():
        p = pipe if name == best else clone(cand).fit(train[feats], train[ns["target"]])
        table.loc[table["model"] == name, "test_f1_recent_bookings"] = round(f1_score(
            test[ns["target"]], p.predict_proba(test[feats])[:, 1] >= model.threshold,
            zero_division=0), 4)
    model.extra["comparison"] = table.to_dict(orient="records")
    model.extra["train_rows"], model.extra["test_rows"] = len(train), len(test)
    model.extra["base_rate"] = round(float(df[ns["target"]].mean()), 4)
    log.info("No-show: selected %s, test F1 %.3f AUC %.3f", best,
             model.test_metrics["recent_bookings"]["f1"],
             model.test_metrics["recent_bookings"]["roc_auc"])
    return model, table


# ------------------------------------------------------------------ explain / persist
def importance(model: TrainedModel, X: pd.DataFrame, y: pd.Series, seed: int = 42,
               max_rows: int = 4000) -> pd.Series:
    """Permutation importance: how much F1 drops when one feature is shuffled."""
    if len(X) > max_rows:
        idx = X.sample(max_rows, random_state=seed).index
        X, y = X.loc[idx], y.loc[idx]
    r = permutation_importance(model.pipeline, X[model.features], y, scoring="f1", n_repeats=5,
                               random_state=seed, n_jobs=1)
    return pd.Series(r.importances_mean, index=model.features).sort_values()


def save_model(model: TrainedModel, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    log.info("Saved %s model to %s", model.task, path)
    return path


def load_model(path: str | Path) -> TrainedModel:
    path = Path(path)
    if not path.exists():
        raise ModelNotTrainedError(f"No trained model at {path}. Run scripts/run_pipeline.py.")
    try:
        return joblib.load(path)
    except Exception as exc:  # corrupted / incompatible file
        raise ModelNotTrainedError(f"Could not load model {path}: {exc}") from exc


# ------------------------------------------------------------------ evaluation plots
def plot_confusion(cm: list[list[int]], labels=("Empty", "Occupied"), title="Confusion matrix"):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum():.1%})", ha="center",
                    va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], [f"pred {labels[0]}", f"pred {labels[1]}"])
    ax.set_yticks([0, 1], [f"true {labels[0]}", f"true {labels[1]}"])
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_comparison(table: pd.DataFrame, title: str):
    cols = [c for c in table.columns if c.startswith("test_f1")]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    x = np.arange(len(table))
    width = 0.8 / (len(cols) + 1)
    ax.bar(x, table["cv_f1_mean"], width, yerr=table["cv_f1_std"], color=GREY, label="CV F1")
    colours = [BLUE, ORANGE, "#38a169"]
    for k, c in enumerate(cols):
        ax.bar(x + width * (k + 1), table[c], width, color=colours[k % 3],
               label=c.replace("test_f1_", "test F1: ").replace("_", " "))
    ax.set_xticks(x + width * len(cols) / 2, table["model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def plot_importance(imp: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(5.5, 0.32 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set_xlabel("drop in F1 when shuffled")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], title="ROC curve"):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GREY)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig

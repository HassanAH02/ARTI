"""Run the whole workflow end to end:

Load -> Validate -> Clean -> Explore -> Visualize -> Transform -> (Train/Evaluate) -> Export
-> Summary.

Used by ``scripts/run_pipeline.py`` and by the Streamlit app when no trained model exists yet.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import cleaning, data_io, eda, models
from .config import load_config
from .features import add_occupancy_features, occupancy_feature_names
from .logging_setup import get_logger

log = logging.getLogger("campus_ai.pipeline")


def _save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def load_clean_occupancy(cfg: dict) -> dict[str, pd.DataFrame]:
    """Load, validate and clean the three UCI files. Returns train / closed / open frames."""
    out, reports = {}, {}
    for key, name in [("occupancy_train", "train"), ("occupancy_test_closed", "door_closed"),
                      ("occupancy_test_open", "door_open")]:
        df = data_io.load_occupancy(cfg["paths"][key])
        reports[name] = data_io.validate_occupancy(df, cfg["occupancy"]["valid_ranges"],
                                                   require_target=True).to_dict()
        out[name], clog = cleaning.clean_occupancy(df, cfg["occupancy"]["valid_ranges"])
        reports[name]["cleaning"] = clog.to_dict()
    out["_reports"] = reports
    return out


def load_clean_bookings(cfg: dict) -> tuple[pd.DataFrame, dict]:
    raw = data_io.load_bookings(cfg["paths"]["bookings"], cfg["noshow"].get("sample_rows"),
                                cfg["project"]["random_seed"])
    rep = data_io.validate_bookings(raw).to_dict()
    df, clog = cleaning.clean_bookings(raw)
    rep["cleaning"] = clog.to_dict()
    return df, rep


def run(config_path: str | None = None, make_figures: bool = True) -> dict:
    t0 = time.time()
    cfg = load_config(config_path)
    get_logger("campus_ai", cfg["paths"]["log_file"])
    outdir, figdir = Path(cfg["paths"]["outputs"]), Path(cfg["paths"]["figures"])
    (outdir / "exports").mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    seed = cfg["project"]["random_seed"]

    # ---------------- occupancy
    log.info("=== Occupancy detector ===")
    occ = load_clean_occupancy(cfg)
    occ_model, occ_table = models.train_occupancy(
        occ["train"], {"door_closed": occ["door_closed"], "door_open": occ["door_open"]}, cfg)
    models.save_model(occ_model, outdir / "occupancy_model.joblib")
    occ_table.to_csv(outdir / "occupancy_model_comparison.csv", index=False)
    feat_train = add_occupancy_features(occ["train"], cfg["occupancy"]["rolling_window"])
    feat_train.to_csv(outdir / "exports" / "occupancy_train_clean_features.csv", index=False)

    # ---------------- no-show
    log.info("=== No-show predictor ===")
    book, book_rep = load_clean_bookings(cfg)
    ns_model, ns_table = models.train_noshow(book, cfg)
    models.save_model(ns_model, outdir / "noshow_model.joblib")
    ns_table.to_csv(outdir / "noshow_model_comparison.csv", index=False)
    cols = ns_model.features + ["arrival_date", "is_canceled"]
    book[cols].to_csv(outdir / "exports" / "bookings_clean.csv.gz", index=False,
                      compression="gzip")

    if make_figures:
        log.info("Writing figures to %s", figdir)
        tr = occ["train"]
        _save(eda.plot_class_balance(tr["Occupancy"], title="Occupancy: class balance (train)"),
              figdir, "occ_class_balance")
        _save(eda.plot_sensor_distributions(tr), figdir, "occ_distributions")
        _save(eda.plot_correlation(tr, data_io.OCC_SENSORS + ["Occupancy"]), figdir,
              "occ_correlation")
        te = add_occupancy_features(occ["door_open"], cfg["occupancy"]["rolling_window"])
        _save(eda.plot_timeline(occ["door_open"], occ_model.predict(te), 3000), figdir,
              "occ_timeline")
        _save(models.plot_comparison(occ_table, "Occupancy detector: model comparison"), figdir,
              "occ_model_comparison")
        for tname, m in occ_model.test_metrics.items():
            _save(models.plot_confusion(m["confusion_matrix"],
                                        title=f"Occupancy ({tname.replace('_', ' ')})"),
                  figdir, f"occ_confusion_{tname}")
        te_closed = add_occupancy_features(occ["door_closed"], cfg["occupancy"]["rolling_window"])
        _save(models.plot_roc({"door closed": (te_closed["Occupancy"],
                                               occ_model.predict_proba(te_closed)),
                               "door open": (te["Occupancy"], occ_model.predict_proba(te))},
                              "Occupancy ROC"), figdir, "occ_roc")
        imp = models.importance(occ_model, te, te["Occupancy"], seed)
        _save(models.plot_importance(imp, "Occupancy: what the model relies on"), figdir,
              "occ_importance")
        occ_model.extra["importance"] = imp.round(4).to_dict()

        _save(eda.plot_class_balance(book["is_canceled"], ("Used", "Not used"),
                                     "Bookings: used vs not used"), figdir, "ns_class_balance")
        _save(eda.plot_noshow_by_lead_time(book), figdir, "ns_by_lead_time")
        _save(eda.plot_noshow_by_history(book), figdir, "ns_by_history")
        _save(eda.plot_noshow_by_category(book, "customer_type"), figdir, "ns_by_customer_type")
        _save(models.plot_comparison(ns_table, "No-show predictor: model comparison"), figdir,
              "ns_model_comparison")
        m = ns_model.test_metrics["recent_bookings"]
        _save(models.plot_confusion(m["confusion_matrix"], ("Used", "Not used"),
                                    "No-show (recent bookings)"), figdir, "ns_confusion")
        _, test = models.split_bookings_by_time(book, cfg["noshow"]["test_size"])
        _save(models.plot_roc({ns_model.name: (test["is_canceled"],
                                               ns_model.predict_proba(test))},
                              "No-show ROC (recent bookings)"), figdir, "ns_roc")
        imp = models.importance(ns_model, test, test["is_canceled"], seed)
        _save(models.plot_importance(imp, "No-show: what the model relies on"), figdir,
              "ns_importance")
        ns_model.extra["importance"] = imp.round(4).to_dict()
        models.save_model(occ_model, outdir / "occupancy_model.joblib")
        models.save_model(ns_model, outdir / "noshow_model.joblib")

    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "runtime_seconds": round(time.time() - t0, 1),
        "occupancy": {"validation": occ["_reports"],
                      "eda": eda.occupancy_summary(occ["train"]),
                      "selected_model": occ_model.name,
                      "features": occupancy_feature_names(),
                      "comparison": occ_table.to_dict(orient="records"),
                      "test_metrics": occ_model.test_metrics,
                      "importance": occ_model.extra.get("importance")},
        "noshow": {"validation": book_rep,
                   "eda": eda.booking_summary(book),
                   "selected_model": ns_model.name,
                   "features": ns_model.features,
                   "train_rows": ns_model.extra["train_rows"],
                   "test_rows": ns_model.extra["test_rows"],
                   "comparison": ns_table.to_dict(orient="records"),
                   "test_metrics": ns_model.test_metrics,
                   "importance": ns_model.extra.get("importance")},
    }
    with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    log.info("Pipeline finished in %.1f s. Summary: %s", summary["runtime_seconds"],
             outdir / "summary.json")
    return summary

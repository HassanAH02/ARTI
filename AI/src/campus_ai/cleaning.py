"""Step 3 of the workflow: Clean.

Every cleaning action is counted in a :class:`CleaningLog` so the app and report can show
exactly what changed and why.

Sensor data is a *time series*, so cleaning respects time: readings are sorted, duplicate
timestamps are dropped, and gaps or impossible values are filled by **time interpolation**
from neighbouring minutes (a CO2 level of -5 ppm is a sensor glitch, and the reading a minute
before and after is the best estimate). Rows where every sensor is missing are dropped.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_io import OCC_SENSORS

log = logging.getLogger("campus_ai.cleaning")

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date", "assigned_room_type",
                   "booking_changes", "days_in_waiting_list"]


@dataclass
class CleaningLog:
    rows_before: int
    rows_after: int = 0
    actions: dict[str, int] = field(default_factory=dict)

    def add(self, action: str, count: int) -> None:
        if count:
            self.actions[action] = self.actions.get(action, 0) + int(count)

    def to_dict(self) -> dict:
        return {"rows_before": self.rows_before, "rows_after": self.rows_after,
                "actions": self.actions}


def clean_occupancy(df: pd.DataFrame, valid_ranges: dict[str, list[float]]
                    ) -> tuple[pd.DataFrame, CleaningLog]:
    """Return a cleaned copy of the sensor data and a log of what was done."""
    out = df.copy()
    clog = CleaningLog(len(out))

    for col in OCC_SENSORS:
        before = out[col].isna().sum()
        out[col] = pd.to_numeric(out[col], errors="coerce")
        clog.add(f"{col}: non-numeric -> missing", out[col].isna().sum() - before)

    if "date" in out.columns:
        n = out["date"].isna().sum()
        out = out.dropna(subset=["date"])
        clog.add("dropped rows without a valid timestamp", n)
        out = out.sort_values("date")
        n = out.duplicated(subset=["date"]).sum()
        out = out.drop_duplicates(subset=["date"], keep="first")
        clog.add("dropped duplicate timestamps", n)
    else:
        n = out.duplicated().sum()
        out = out.drop_duplicates()
        clog.add("dropped duplicate rows", n)

    all_missing = out[OCC_SENSORS].isna().all(axis=1)
    out = out.loc[~all_missing]
    clog.add("dropped rows with no sensor values", all_missing.sum())

    for col in OCC_SENSORS:
        lo, hi = valid_ranges.get(col, (-np.inf, np.inf))
        bad = (out[col] < lo) | (out[col] > hi)
        out.loc[bad, col] = np.nan
        clog.add(f"{col}: impossible value -> missing", bad.sum())

    n_missing = int(out[OCC_SENSORS].isna().sum().sum())
    if n_missing:
        if "date" in out.columns:
            out = out.set_index("date")
            out[OCC_SENSORS] = out[OCC_SENSORS].interpolate(method="time", limit_direction="both")
            out = out.reset_index()
        else:
            out[OCC_SENSORS] = out[OCC_SENSORS].interpolate(limit_direction="both")
        out[OCC_SENSORS] = out[OCC_SENSORS].fillna(out[OCC_SENSORS].median())
        clog.add("filled missing sensor values by time interpolation", n_missing)

    if "Occupancy" in out.columns:
        bad = ~out["Occupancy"].isin([0, 1])
        out = out.loc[~bad]
        clog.add("dropped rows with invalid label", bad.sum())
        out["Occupancy"] = out["Occupancy"].astype(int)

    out = out.reset_index(drop=True)
    clog.rows_after = len(out)
    log.info("Cleaned sensors: %d -> %d rows, actions=%s", clog.rows_before, clog.rows_after,
             clog.actions)
    return out, clog


def clean_bookings(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningLog]:
    """Clean bookings and derive the campus-compatible columns used by the model.

    * drop columns that are only known *after* the outcome (target leakage)
    * fill missing ``children`` with 0 (4 rows; absence means no children)
    * drop bookings with zero people or zero nights (data-entry errors)
    * derive ``duration_nights``, ``group_size``, ``month`` and ``weekday`` of arrival
    """
    out = df.copy()
    clog = CleaningLog(len(out))

    leak = [c for c in LEAKAGE_COLUMNS if c in out.columns]
    out = out.drop(columns=leak)
    clog.add("dropped leakage columns", len(leak))

    for col in ["children", "babies", "adults", "previous_cancellations",
                "previous_bookings_not_canceled", "total_of_special_requests", "lead_time",
                "stays_in_weekend_nights", "stays_in_week_nights", "is_repeated_guest"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    n = out["children"].isna().sum()
    out["children"] = out["children"].fillna(0)
    clog.add("children missing -> 0", n)

    out["duration_nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["group_size"] = out["adults"] + out["children"] + out["babies"]
    bad = (out["duration_nights"] <= 0) | (out["group_size"] <= 0) | (out["lead_time"] < 0)
    out = out.loc[~bad]
    clog.add("dropped zero-length / zero-people / negative lead-time bookings", bad.sum())

    num_cols = ["lead_time", "previous_cancellations", "previous_bookings_not_canceled",
                "total_of_special_requests", "is_repeated_guest"]
    n = int(out[num_cols].isna().any(axis=1).sum())
    out = out.dropna(subset=num_cols)
    clog.add("dropped rows with missing numeric fields", n)

    month = out["arrival_date_month"].map(MONTHS)
    if month.isna().any():  # numeric months are accepted too
        month = month.fillna(pd.to_numeric(out["arrival_date_month"], errors="coerce"))
    out["month"] = month
    out["arrival_date"] = pd.to_datetime(
        dict(year=out["arrival_date_year"], month=out["month"],
             day=out["arrival_date_day_of_month"]), errors="coerce")
    n = out["arrival_date"].isna().sum()
    out = out.dropna(subset=["arrival_date"])
    clog.add("dropped rows with an invalid arrival date", n)
    out["weekday"] = out["arrival_date"].dt.weekday
    out["month"] = out["month"].astype(int)

    for col in ["deposit_type", "customer_type", "market_segment"]:
        out[col] = out[col].astype(str).str.strip()

    out = out.reset_index(drop=True)
    clog.rows_after = len(out)
    log.info("Cleaned bookings: %d -> %d rows, actions=%s", clog.rows_before, clog.rows_after,
             clog.actions)
    return out, clog

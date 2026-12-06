"""Step 1 and 2 of the workflow: Load and Validate.

Two data sources are used:

* **Room sensor readings** (UCI Occupancy Detection, one reading per minute): temperature,
  humidity, light, CO2 and humidity ratio, with a ground-truth ``Occupancy`` label.
* **Room bookings** (Hotel Booking Demand, 119k bookings): whether a booked room was
  cancelled or not used (``is_canceled``), plus what was known when the booking was made.

Loading accepts a path *or* an uploaded file object (Streamlit), so the same code serves the
pipeline, the tests and the app. Validation never silently fixes data: it reports problems in a
:class:`ValidationReport`, and raises :class:`DataValidationError` only for problems that make the
data unusable (missing required columns, empty file, unreadable file).
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import pandas as pd

log = logging.getLogger("campus_ai.data_io")

OCC_SENSORS = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
BOOKING_REQUIRED = ["is_canceled", "lead_time", "arrival_date_year", "arrival_date_month",
                    "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
                    "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
                    "previous_bookings_not_canceled", "deposit_type", "customer_type",
                    "market_segment", "total_of_special_requests"]


class DataValidationError(ValueError):
    """The data cannot be used at all (wrong file, missing columns, no rows)."""


@dataclass
class ValidationReport:
    """What validation found. ``ok`` is False when any issue was recorded."""

    dataset: str
    n_rows: int
    n_columns: int
    missing_values: dict[str, int] = field(default_factory=dict)
    out_of_range: dict[str, int] = field(default_factory=dict)
    non_numeric: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {"dataset": self.dataset, "rows": self.n_rows, "columns": self.n_columns,
                "missing_values": self.missing_values, "out_of_range": self.out_of_range,
                "non_numeric": self.non_numeric, "duplicate_rows": self.duplicate_rows,
                "issues": self.issues, "ok": self.ok}


def _read_csv(source: str | Path | IO, **kwargs) -> pd.DataFrame:
    """Read CSV from a path or file-like object, turning low-level errors into clear ones."""
    try:
        if hasattr(source, "read"):
            raw = source.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            if not str(raw).strip():
                raise DataValidationError("The file is empty.")
            df = pd.read_csv(io.StringIO(raw), **kwargs)
        else:
            path = Path(source)
            if not path.exists():
                raise DataValidationError(f"File not found: {path}")
            df = pd.read_csv(path, **kwargs)
    except DataValidationError:
        raise
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not read the file as CSV: {exc}") from exc
    if df.empty:
        raise DataValidationError("The file has a header but no data rows.")
    return df


# --------------------------------------------------------------------------- sensors
def load_occupancy(source: str | Path | IO) -> pd.DataFrame:
    """Load sensor readings. Accepts the UCI ``.txt`` files and plain CSV uploads.

    The UCI files have an unnamed first column (row id) and a ``date`` column; both are handled.
    """
    df = _read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.lower().startswith("unnamed")]]
    lower = {c.lower(): c for c in df.columns}
    for name in ("date", "timestamp", "datetime", "time"):
        if name in lower:
            df = df.rename(columns={lower[name]: "date"})
            break
    # accept case differences in sensor names, e.g. "co2" or "light"
    rename = {lower[s.lower()]: s for s in OCC_SENSORS + ["Occupancy"]
              if s.lower() in lower and lower[s.lower()] != s}
    df = df.rename(columns=rename)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    log.info("Loaded %d sensor rows with columns %s", len(df), list(df.columns))
    return df


def validate_occupancy(df: pd.DataFrame, valid_ranges: dict[str, list[float]],
                       require_target: bool = False) -> ValidationReport:
    """Check columns, types, missing values, physical ranges, duplicates and time order."""
    required = OCC_SENSORS + (["Occupancy"] if require_target else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        found = [c for c in df.columns if c != "date"][:8]
        raise DataValidationError(
            f"This is not a sensor file. Missing columns: {', '.join(missing_cols)}. "
            f"The file has: {', '.join(map(str, found)) or 'no columns'}.")

    rep = ValidationReport("sensor readings", len(df), df.shape[1])
    for col in OCC_SENSORS:
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad_type = int(numeric.isna().sum() - df[col].isna().sum())
        if bad_type:
            rep.non_numeric[col] = bad_type
        n_missing = int(df[col].isna().sum())
        if n_missing:
            rep.missing_values[col] = n_missing
        lo, hi = valid_ranges.get(col, (None, None))
        if lo is not None:
            n_out = int(((numeric < lo) | (numeric > hi)).sum())
            if n_out:
                rep.out_of_range[col] = n_out
    if "Occupancy" in df.columns:
        bad = ~df["Occupancy"].isin([0, 1])
        if bad.any():
            rep.issues.append(f"{int(bad.sum())} Occupancy labels are not 0/1")
    if "date" in df.columns:
        n_bad_dates = int(df["date"].isna().sum())
        if n_bad_dates:
            rep.issues.append(f"{n_bad_dates} timestamps could not be parsed")
        rep.duplicate_rows = int(df.duplicated(subset=["date"]).sum())
        if not df["date"].dropna().is_monotonic_increasing:
            rep.issues.append("Timestamps are not in time order (will be sorted)")
    else:
        rep.duplicate_rows = int(df.duplicated().sum())
        rep.issues.append("No timestamp column: time-based features will be skipped")

    if rep.non_numeric:
        rep.issues.append(f"Non-numeric sensor values: {rep.non_numeric}")
    if rep.missing_values:
        rep.issues.append(f"Missing sensor values: {rep.missing_values}")
    if rep.out_of_range:
        rep.issues.append(f"Physically impossible values: {rep.out_of_range}")
    if rep.duplicate_rows:
        rep.issues.append(f"{rep.duplicate_rows} duplicate readings")
    log.info("Sensor validation: %d rows, %d issues", rep.n_rows, len(rep.issues))
    return rep


# --------------------------------------------------------------------------- bookings
def load_bookings(source: str | Path | IO, sample_rows: int | None = None,
                  seed: int = 42) -> pd.DataFrame:
    """Load the booking table (``.csv`` or ``.csv.gz``). Optionally down-sample for speed."""
    if not hasattr(source, "read") and str(source).endswith(".gz"):
        path = Path(source)
        if not path.exists():
            raise DataValidationError(f"File not found: {path}")
        df = pd.read_csv(path, compression="gzip")
    else:
        df = _read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    if sample_rows and len(df) > sample_rows:
        df = df.sample(sample_rows, random_state=seed).reset_index(drop=True)
    log.info("Loaded %d booking rows", len(df))
    return df


def validate_bookings(df: pd.DataFrame, require_target: bool = True) -> ValidationReport:
    """Check the booking table for required columns, types, impossible values and duplicates."""
    required = [c for c in BOOKING_REQUIRED if require_target or c != "is_canceled"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required booking columns: {missing_cols}")

    rep = ValidationReport("bookings", len(df), df.shape[1])
    na = df[required].isna().sum()
    rep.missing_values = {k: int(v) for k, v in na[na > 0].items()}
    numeric_cols = ["lead_time", "adults", "children", "babies", "stays_in_weekend_nights",
                    "stays_in_week_nights", "previous_cancellations",
                    "previous_bookings_not_canceled", "total_of_special_requests"]
    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        n_neg = int((values < 0).sum())
        if n_neg:
            rep.out_of_range[col] = n_neg
    nights = (pd.to_numeric(df["stays_in_weekend_nights"], errors="coerce")
              + pd.to_numeric(df["stays_in_week_nights"], errors="coerce"))
    people = (pd.to_numeric(df["adults"], errors="coerce").fillna(0)
              + pd.to_numeric(df["children"], errors="coerce").fillna(0)
              + pd.to_numeric(df["babies"], errors="coerce").fillna(0))
    if (nights == 0).any():
        rep.out_of_range["zero_length_booking"] = int((nights == 0).sum())
    if (people == 0).any():
        rep.out_of_range["zero_people"] = int((people == 0).sum())
    if "adr" in df.columns and (df["adr"] < 0).any():
        rep.out_of_range["negative_price"] = int((df["adr"] < 0).sum())
    if require_target:
        bad = ~df["is_canceled"].isin([0, 1])
        if bad.any():
            rep.issues.append(f"{int(bad.sum())} target labels are not 0/1")
    rep.duplicate_rows = int(df.duplicated().sum())

    if rep.missing_values:
        rep.issues.append(f"Missing values: {rep.missing_values}")
    if rep.out_of_range:
        rep.issues.append(f"Impossible values: {rep.out_of_range}")
    if rep.duplicate_rows:
        rep.issues.append(f"{rep.duplicate_rows} exact duplicate rows "
                          "(kept: identical bookings can be genuine, e.g. group bookings)")
    log.info("Booking validation: %d rows, %d issues", rep.n_rows, len(rep.issues))
    return rep

"""Step 6 of the workflow: Transform (feature engineering and model inputs).

**Sensors.** A single reading is ambiguous (light can come from the sun, CO2 lingers after people
leave). People change the room *over time*, so we add short-term trend features over a few
minutes: the CO2 change and rolling means of CO2 and light. Hour of day is deliberately **not**
used: the training data covers only a few weeks of one office, and a model that learns "occupied
at 10 am" would not transfer to a campus room with a different timetable.

**Bookings.** Only information a campus booking system also has when a booking is made is used
(how far ahead, how long, how many people, the user's history, equipment requests, day and
month). Categorical fields are one-hot encoded and numeric fields standardised inside a
scikit-learn ``ColumnTransformer`` so the same transform is applied at training and prediction
time and cannot leak test statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_io import OCC_SENSORS

OCC_ENGINEERED = ["CO2_diff", "CO2_roll", "Light_roll", "Temperature_diff"]


def add_occupancy_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Add trend features. Works on time-sorted data; without timestamps uses row order."""
    out = df.copy()
    if "date" in out.columns:
        out = out.sort_values("date")
    out["CO2_diff"] = out["CO2"].diff().fillna(0.0)
    out["Temperature_diff"] = out["Temperature"].diff().fillna(0.0)
    out["CO2_roll"] = out["CO2"].rolling(window, min_periods=1).mean()
    out["Light_roll"] = out["Light"].rolling(window, min_periods=1).mean()
    return out


def occupancy_feature_names() -> list[str]:
    return list(OCC_SENSORS) + OCC_ENGINEERED


def booking_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scaler for numbers, one-hot for categories; unseen categories at prediction are ignored."""
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
    ])


# ----------------------------------------------------------------- campus mapping
ROLE_TO_CUSTOMER = {"student": "Transient", "faculty": "Contract",
                    "group": "Group", "student group": "Transient-Party"}


def campus_booking_to_features(campus: pd.DataFrame) -> pd.DataFrame:
    """Translate campus booking fields (CSC-305 room booking app) to the model's feature names.

    ===========================  ==================================  =====================
    Campus field                 Model feature                       Why it is comparable
    ===========================  ==================================  =====================
    ``lead_time_days``           ``lead_time``                       days booked in advance
    ``slots``                    ``duration_nights``                 length of the booking
    ``group_size``               ``group_size``                      people expected
    ``user_past_cancellations``  ``previous_cancellations``          user history
    ``user_past_attended``       ``previous_bookings_not_canceled``  user history
    ``equipment_requests``       ``total_of_special_requests``       extra requests = commitment
    ``role``                     ``customer_type``                   who books (see table)
    start date                   ``weekday`` and ``month``           seasonality
    (no deposit on campus)       ``deposit_type`` = "No Deposit"
    (booked in the app)          ``market_segment`` = "Direct"
    ===========================  ==================================  =====================
    """
    def col(name: str, default) -> pd.Series:
        if name in campus.columns:
            return pd.to_numeric(campus[name], errors="coerce")
        return pd.Series(default, index=campus.index, dtype=float)

    if "start" not in campus.columns or "lead_time_days" not in campus.columns:
        raise ValueError("Bookings need at least 'start' and 'lead_time_days'")
    start = pd.to_datetime(campus["start"], errors="coerce")
    if start.isna().any():
        raise ValueError("Some bookings have an invalid 'start' time")
    past_cancel = col("user_past_cancellations", 0)
    past_attend = col("user_past_attended", 0)
    role = campus["role"] if "role" in campus.columns else pd.Series("student", index=campus.index)
    feats = pd.DataFrame({
        "lead_time": col("lead_time_days", np.nan),
        "duration_nights": col("slots", 1),
        "group_size": col("group_size", 1),
        "previous_cancellations": past_cancel,
        "previous_bookings_not_canceled": past_attend,
        "is_repeated_guest": ((past_cancel + past_attend) > 0).astype(int),
        "total_of_special_requests": col("equipment_requests", 0),
        "weekday": start.dt.weekday,
        "month": start.dt.month,
        "deposit_type": "No Deposit",
        "customer_type": role.astype(str).str.lower().map(ROLE_TO_CUSTOMER).fillna("Transient"),
        "market_segment": "Direct",
    }, index=campus.index)
    if feats[["lead_time", "duration_nights", "group_size", "previous_cancellations",
              "previous_bookings_not_canceled", "total_of_special_requests"]].isna().any().any():
        raise ValueError("lead_time_days, slots, group_size and history fields must be numbers")
    if (feats[["lead_time", "duration_nights", "group_size", "previous_cancellations",
               "previous_bookings_not_canceled"]] < 0).any().any():
        raise ValueError("Booking numbers cannot be negative")
    return feats

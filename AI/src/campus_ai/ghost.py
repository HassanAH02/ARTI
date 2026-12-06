"""Combine both models into a **study-room audit** for the campus booking system.

Before a booking starts, the no-show model gives a *risk* that it will go unused, so the
booking office can send a reminder or allow over-booking of popular study rooms.
After the slot, the occupancy model reads the room sensors for each minute of the booking and
decides whether anybody actually came:

* **Used**: at least ``min_occupied_fraction`` of the booked minutes were occupied.
* **Ghost booking**: booked, but the room stayed empty (a seat another student could have used).
* **Unbooked use**: the room was occupied for a while with no booking (lost booking data, or
  rooms used informally).
* **No sensor data**: nothing to judge with.

Energy waste is estimated as ghost-booking hours x ``room_power_kw`` (lights + HVAC share).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .features import campus_booking_to_features
from .models import TrainedModel, prepare_occupancy

log = logging.getLogger("campus_ai.ghost")

SCHEDULE_REQUIRED = ["booking_id", "room", "start", "end", "lead_time_days"]


def validate_schedule(schedule: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in SCHEDULE_REQUIRED if c not in schedule.columns]
    if missing:
        raise ValueError(f"Booking schedule is missing columns: {missing}")
    s = schedule.copy()
    s["start"] = pd.to_datetime(s["start"], errors="coerce")
    s["end"] = pd.to_datetime(s["end"], errors="coerce")
    if s[["start", "end"]].isna().any().any():
        raise ValueError("Some bookings have a start or end time that is not a valid date")
    if (s["end"] <= s["start"]).any():
        raise ValueError("Every booking must end after it starts")
    return s


def score_noshow_risk(schedule: pd.DataFrame, model: TrainedModel) -> pd.DataFrame:
    """Add ``noshow_risk`` (0-1) to each campus booking."""
    s = validate_schedule(schedule)
    s["noshow_risk"] = model.predict_proba(campus_booking_to_features(s)).round(3)
    return s


def audit(schedule: pd.DataFrame, sensors: pd.DataFrame, occ_model: TrainedModel,
          noshow_model: TrainedModel | None, cfg: dict, window: int = 5
          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return (bookings with verdicts, unbooked-use periods, sensor rows with predictions, totals).

    ``sensors`` needs a ``date`` column; if it has a ``room`` column each booking is matched to
    its own room, otherwise all readings are treated as coming from the booked room.
    """
    g = cfg["ghost_audit"]
    s = validate_schedule(schedule)
    if noshow_model is not None:
        s["noshow_risk"] = noshow_model.predict_proba(campus_booking_to_features(s)).round(3)
    if "date" not in sensors.columns:
        raise ValueError("Sensor readings need a timestamp column ('date') for the audit")

    rooms = sensors["room"].unique() if "room" in sensors.columns else [None]
    scored = []
    for room in rooms:
        part = sensors if room is None else sensors[sensors["room"] == room]
        part = prepare_occupancy(part.sort_values("date"), window)
        part["pred_occupied"] = occ_model.predict(part)
        part["room"] = room if room is not None else (s["room"].iloc[0] if len(s) else "room")
        scored.append(part)
    readings = pd.concat(scored, ignore_index=True)

    verdicts, fractions, minutes = [], [], []
    readings["booked"] = False
    for _, b in s.iterrows():
        mask = (readings["date"] >= b["start"]) & (readings["date"] < b["end"])
        if "room" in sensors.columns:
            mask &= readings["room"] == b["room"]
        readings.loc[mask, "booked"] = True
        n = int(mask.sum())
        if n == 0:
            verdicts.append("No sensor data")
            fractions.append(np.nan)
        else:
            frac = float(readings.loc[mask, "pred_occupied"].mean())
            fractions.append(round(frac, 3))
            verdicts.append("Used" if frac >= g["min_occupied_fraction"] else "Ghost booking")
        minutes.append(n)
    s["sensor_minutes"] = minutes
    s["occupied_fraction"] = fractions
    s["verdict"] = verdicts
    if "noshow_risk" in s.columns:
        s["risk_flag"] = np.where(s["noshow_risk"] >= g["high_risk_threshold"], "high", "low")

    # unbooked use: consecutive occupied minutes outside bookings
    r = readings.sort_values(["room", "date"]).reset_index(drop=True)
    flag = (r["pred_occupied"] == 1) & (~r["booked"])
    block = (flag != flag.shift()).cumsum()
    periods = []
    for _, grp in r[flag].groupby(block[flag]):
        if len(grp) >= g["min_unbooked_minutes"]:
            periods.append({"room": grp["room"].iloc[0], "start": grp["date"].min(),
                            "end": grp["date"].max(), "minutes": len(grp)})
    unbooked = pd.DataFrame(periods, columns=["room", "start", "end", "minutes"])

    ghost = s[s["verdict"] == "Ghost booking"]
    ghost_hours = float(((ghost["end"] - ghost["start"]).dt.total_seconds() / 3600).sum())
    totals = {"bookings": int(len(s)),
              "used": int((s["verdict"] == "Used").sum()),
              "ghost_bookings": int(len(ghost)),
              "no_sensor_data": int((s["verdict"] == "No sensor data").sum()),
              "ghost_hours": round(ghost_hours, 2),
              "wasted_kwh": round(ghost_hours * g["room_power_kw"], 2),
              "unbooked_use_periods": int(len(unbooked)),
              "unbooked_use_hours": round(float(unbooked["minutes"].sum()) / 60, 2)}
    if "noshow_risk" in s.columns and len(s):
        judged = s[s["verdict"] != "No sensor data"]
        if len(judged):
            totals["ghosts_flagged_high_risk"] = int(
                ((judged["verdict"] == "Ghost booking") & (judged["risk_flag"] == "high")).sum())
    log.info("Audit: %s", totals)
    return s, unbooked, readings, totals


def plot_audit(readings: pd.DataFrame, schedule: pd.DataFrame, room=None):
    """Timeline: predicted occupancy with bookings drawn as coloured bars."""
    import matplotlib.pyplot as plt

    from .eda import BLUE

    r = readings if room is None else readings[readings["room"] == room]
    s = schedule if room is None else schedule[schedule["room"] == room]
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.fill_between(r["date"], 0, r["pred_occupied"], step="mid", color=BLUE, alpha=0.5,
                    label="AI: room occupied")
    colours = {"Used": "#38a169", "Ghost booking": "#e53e3e", "No sensor data": "#a0aec0"}
    for _, b in s.iterrows():
        ax.axvspan(b["start"], b["end"], ymin=1.02, ymax=1.12, clip_on=False,
                   color=colours.get(b.get("verdict"), "grey"))
        ax.axvspan(b["start"], b["end"], color=colours.get(b.get("verdict"), "grey"), alpha=0.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.6) for c in colours.values()]
    h, _ = ax.get_legend_handles_labels()
    ax.legend(h + handles, ["AI: room occupied"] + list(colours), fontsize=7,
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.set_yticks([0, 1], ["empty", "occupied"])
    ax.set_title("Bookings (bars on top) vs. what the sensors say", pad=18)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig

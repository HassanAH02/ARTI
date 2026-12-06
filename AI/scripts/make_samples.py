"""Create the small example files in data/sample/ (re-runnable, fixed random seed).

* sensor_readings_labelled.csv   - 2 days of real UCI readings, with the true label
* sensor_readings_unlabelled.csv - one week of real UCI readings for one room, no label
                                   (what a campus deployment would send to the AI)
* sensor_readings_dirty.csv      - the labelled sample with injected problems, to demo cleaning
* sensor_readings_invalid.csv    - wrong columns, must be rejected gracefully
* bookings_sample.csv            - 2,000 rows of the booking dataset
* campus_bookings_demo.csv       - SYNTHETIC campus study-room bookings over the same week as
                                   the unlabelled readings, for the ghost-booking audit demo
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from campus_ai.data_io import load_occupancy  # noqa: E402

rng = np.random.default_rng(42)
out = ROOT / "data" / "sample"
out.mkdir(parents=True, exist_ok=True)

test2 = load_occupancy(ROOT / "data/raw/datatest2.txt")
lab = test2[(test2["date"] >= "2015-02-12") & (test2["date"] < "2015-02-14")]
lab.to_csv(out / "sensor_readings_labelled.csv", index=False)

week = test2.drop(columns="Occupancy").assign(room="B-204 Study Room")
week.to_csv(out / "sensor_readings_unlabelled.csv", index=False)

dirty = lab.copy().reset_index(drop=True)
idx = rng.choice(len(dirty), 40, replace=False)
dirty.loc[idx[:10], "CO2"] = np.nan
dirty.loc[idx[10:15], "Temperature"] = -999          # sensor error code
dirty.loc[idx[15:20], "Light"] = 99999               # saturated light sensor
dirty["Humidity"] = dirty["Humidity"].astype(object)
dirty.loc[idx[20:25], "Humidity"] = "error"          # text in a numeric column
dirty = pd.concat([dirty, dirty.iloc[idx[25:40]]])   # 15 duplicated readings
dirty = dirty.sample(frac=1, random_state=1)          # shuffled time order
dirty.to_csv(out / "sensor_readings_dirty.csv", index=False)

pd.DataFrame({"name": ["a", "b"], "score": [1, 2]}).to_csv(
    out / "sensor_readings_invalid.csv", index=False)

pd.read_csv(ROOT / "data/raw/hotel_bookings.csv.gz").sample(2000, random_state=42).to_csv(
    out / "bookings_sample.csv", index=False)

# ---- synthetic campus schedule: real occupied periods become bookings (mostly), plus some
# bookings in periods where the room was in fact empty (ghost bookings). The booking attributes
# (lead time, group size, history) are drawn at random and do NOT depend on the outcome.
occ = test2.set_index("date")["Occupancy"]
blocks = (occ != occ.shift()).cumsum()
periods = [(g.index.min(), g.index.max()) for _, g in occ.groupby(blocks) if g.iloc[0] == 1
           and len(g) >= 30]
rows = []
for i, (s, e) in enumerate(periods):
    if i == 2:            # leave one real occupied period unbooked -> "unbooked use"
        continue
    start = s.floor("30min")
    end = min(e.ceil("30min"), start + pd.Timedelta(hours=4))
    rows.append((start, end))
days = sorted({d.normalize() for d in occ.index})
for d in days:
    for hour in (8, 19):  # early-morning and evening bookings when the office was empty
        start = d + pd.Timedelta(hours=hour)
        if start > occ.index.min() and start + pd.Timedelta(hours=1) < occ.index.max() \
                and occ[start:start + pd.Timedelta(hours=1)].mean() < 0.05:
            rows.append((start, start + pd.Timedelta(hours=1)))
rows.sort()
merged = []                       # a room cannot be booked twice at once: merge overlaps
for s_, e_ in rows:
    if merged and s_ < merged[-1][1]:
        merged[-1] = (merged[-1][0], max(merged[-1][1], e_))
    else:
        merged.append((s_, e_))
rows = merged
roles = ["student", "student", "student", "student group", "faculty"]
camp = pd.DataFrame({
    "booking_id": [f"BK{1000 + i}" for i in range(len(rows))],
    "room": "B-204 Study Room",
    "booked_by": [f"user{rng.integers(1, 40):02d}" for _ in rows],
    "role": [roles[rng.integers(len(roles))] for _ in rows],
    "start": [r[0] for r in rows],
    "end": [r[1] for r in rows],
    "lead_time_days": rng.integers(0, 21, len(rows)),
    "slots": [max(1, int(round((r[1] - r[0]).total_seconds() / 3600))) for r in rows],
    "group_size": rng.integers(1, 7, len(rows)),
    "user_past_cancellations": rng.poisson(0.6, len(rows)),
    "user_past_attended": rng.poisson(3, len(rows)),
    "equipment_requests": rng.integers(0, 3, len(rows)),
})
camp.to_csv(out / "campus_bookings_demo.csv", index=False)
print(f"Wrote samples to {out}: {len(camp)} demo bookings")

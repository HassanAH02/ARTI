# Why and how: the Ghost Booking Detector explained

This guide explains every part of the project: **what** it does, **how** it works, and **why** it
was built that way. Read it before the demo so every team member can answer questions.

---

## 1. The problem (why this project)

* Students at our university often can't find a free study room or lab during busy hours.
* Our CSC-305 app (*Smart University Resource Optimizer*) handles bookings, but a booking only
  says a room is *reserved*, not that it is *used*.
* When someone books and never comes, the room is a **ghost booking**: another student was turned
  away, and lights/AC ran for nobody.

**Why AI?** Whether a person will turn up and whether a room is occupied are not things simple
rules answer well. "CO2 above 800 ppm" fails when a window is open; "lights on" fails on sunny
days. Machine learning combines many weak signals and learns the thresholds from labelled data.

**Users:** the booking office / facilities team (audit, energy), and students (reminders, more
free rooms).

**Existing solutions** (for the report's comparison):

| Solution | What it does | Gap we fill |
|---|---|---|
| Plain booking systems (e.g. our CSC-305 app, LibCal, Outlook rooms) | reserve rooms | no idea if the room is used |
| Check-in buttons / QR codes at the door | auto-release if nobody checks in | students forget; needs hardware at every door; no prediction |
| Commercial occupancy sensors (people counters, Wi-Fi analytics) | count people | expensive, privacy concerns (Wi-Fi/cameras) |
| **Ours** | predicts no-show risk *before* and detects ghost bookings *after* with cheap environmental sensors, no cameras | |

---

## 2. Data (what and why)

| | Occupancy data | Booking data |
|---|---|---|
| Dataset | UCI Occupancy Detection | Hotel Booking Demand |
| Size | 20,560 minutes (3 files) | 119,390 bookings |
| Label | `Occupancy` 0/1 (from timestamped photos) | `is_canceled` 0/1 (cancelled or no-show) |
| License | CC BY 4.0 | CC BY 4.0 |

**Why a hotel dataset?** There is no public dataset of university study-room bookings with their
outcome. Hotel bookings are the largest public dataset of *room bookings with known no-show
outcome*. We only use fields that a campus booking app also has, and translate campus fields to
them (`features.campus_booking_to_features`). This is a limitation we state openly.

**Why the three occupancy files?** The dataset authors provide one training file and two test
files recorded on different days (one with the door closed, one with it open). Testing on *other
days* is closer to real use than a random split.

---

## 3. The data workflow (how each step works)

Code: `src/campus_ai/`. Run all steps with `python scripts/run_pipeline.py`, or one file at a time
on app page 1.

| Step | Module | How | Why |
|---|---|---|---|
| **Load** | `data_io.load_*` | reads a path *or* an uploaded file; handles the UCI files' unnamed index column; case-insensitive column names | one function for pipeline, tests and app |
| **Validate** | `data_io.validate_*` | checks required columns, numbers, physical ranges (e.g. CO2 300–5000 ppm), duplicates, time order; returns a `ValidationReport` | report problems rather than silently fixing; crash only when data is unusable (`DataValidationError`) |
| **Clean** | `cleaning.clean_*` | sensors: sort by time, drop duplicate timestamps, impossible values → missing → **time interpolation**. Bookings: drop leakage columns, fill 4 missing `children` with 0, drop 825 zero-night / zero-people rows | sensors change smoothly, so the neighbouring minutes are the best estimate of a glitch; leakage columns would let the model "cheat" |
| **Explore** | `eda.describe`, `*_summary` | statistics, occupied share (21 %), no-show rate (37 %), rate by deposit/repeat guest | understand class imbalance and strong signals before modelling |
| **Visualize** | `eda.plot_*` | class balance, distributions by class, correlation heatmap, sensor timeline, no-show by lead time / history / user type | same plots used in the app, report and slides |
| **Transform** | `features.py` | sensors: CO2 change, 5-min rolling CO2 and light, temperature change. Bookings: duration, group size, weekday, month; scaling + one-hot inside a scikit-learn `ColumnTransformer` | trends tell "people just arrived" better than one reading; transforms inside the pipeline cannot leak test data |
| **Export** | `pipeline.run` | `outputs/exports/*.csv`, model comparison CSVs, saved models; app has download buttons | reproducibility and reuse |
| **Summary** | `outputs/summary.json` | validation + cleaning counts, statistics, metrics, feature importance | one file with every number in the report |

**Leakage, explained simply:** `reservation_status` says "Canceled" or "Check-Out", which *is*
the answer. `assigned_room_type`, `booking_changes` and `days_in_waiting_list` are also written
after the booking evolves. Keeping them gives near-perfect but fake scores, so they are removed.

**Why we also removed `deposit_type` and `market_segment`:** they were the strongest predictors
for hotels (non-refundable deposits are 99 % cancelled in this data!) but campus bookings have no
deposit and are all made in the app. Keeping them would make the hotel score look better and the
campus predictions worse. Honest beats impressive.

**Why no "hour of day" for occupancy:** the training data is one office over a few weeks; a model
that learns "occupied at 10 am" would break on a campus timetable.

---

## 4. The AI models (how and why)

Code: `src/campus_ai/models.py`.

**Four candidates per task**, simple to complex:
1. `Baseline`: always predicts the majority class. A model must beat this to be useful.
2. `LogisticRegression`: a weighted sum of features → probability; very explainable.
3. `RandomForest`: 200 decision trees vote; captures thresholds and interactions.
4. `GradientBoosting`: trees added one by one to fix the previous errors.

**Why F1 for selection:** classes are imbalanced (rooms are empty 79 % of the time). A model that
always says "empty" has 79 % accuracy but is useless; its F1 is 0.

**How we validated (no cheating):**
* *Occupancy:* **leave-whole-days-out** cross-validation (`GroupKFold` by date). Neighbouring
  minutes are almost identical, so a random split would test on near-copies of training rows.
  Then final test on the two separate test files.
* *No-show:* **time split**: train on older bookings, test on the newest 20 % (after
  23 April 2017), the way the model would really be used. The decision threshold (0.34) was tuned
  on the last 15 % of the *training* period, never on the test set.

**Results**

| | Selected | CV F1 | Test F1 | Test ROC AUC |
|---|---|---|---|---|
| Occupancy | Logistic Regression | 0.955 | 0.972 / 0.981 | 0.992 / 0.997 |
| No-show | Random Forest | 0.709 | 0.663 | 0.774 |

**Interpretation**
* Occupancy is an easy, physical problem: **light** is by far the strongest signal (permutation
  importance 0.70), then the rolling light average and temperature. The simple linear model wins
  on unseen days because it does not over-fit to one week. Errors happen mostly in the minute
  people arrive or leave.
* No-show is a hard, human problem. The most important features are **equipment / special
  requests** (people who ask for something are committed), **lead time** (bookings made far
  ahead are forgotten), and **user type**. Repeat users cancel far less (16 % vs 38 %). The model
  ranks risk well (AUC 0.77, chance = 0.5) but is not certain, so it should trigger reminders,
  never penalties. The score dropped from CV to the newest bookings: behaviour drifts over
  time, so retrain each term.

---

## 5. The ghost-booking audit (how both models work together)

Code: `src/campus_ai/ghost.py`, app page 4.

1. For each booking, the no-show model gives a **risk** (`noshow_risk`).
2. The occupancy model predicts occupied/empty for each minute of the room's sensor data.
3. For each booking, it computes the share of booked minutes that were occupied:
   ≥ 20 % → **Used**, otherwise **Ghost booking** (no readings → **No sensor data**).
4. Occupied stretches of ≥ 15 minutes with no booking → **Unbooked use**.
5. Wasted energy = ghost-booking hours × 1.5 kW (assumption in `config.yaml`).

The demo uses a real week of sensor readings (labels removed) and a **synthetic** schedule of 21
bookings: 10 used, 11 ghosts, 16.5 kWh wasted, 4.3 h of unbooked use.

---

## 6. Software engineering (how we meet the code-quality criteria)

* **Modules and functions:** one module per workflow step; no logic in the app that isn't in
  `src/`.
* **Exception handling:** custom `DataValidationError`, `ConfigError`, `ModelNotTrainedError`; the
  app catches them and shows a friendly message.
* **Logging:** `logging_setup.get_logger` writes to the console and `outputs/pipeline.log`.
* **Configuration:** `config.yaml` (and `config.example.yaml`), no hard-coded paths or numbers.
* **Tests:** 30 pytest tests: loading, validation of dirty/invalid/empty files, interpolation,
  leakage removal, model quality vs baseline, obvious-case predictions, campus mapping errors,
  save/load, a hand-made audit with a known answer, and every Streamlit page.
* **Reproducibility:** fixed random seed, pinned minimum versions, one command rebuilds every
  number and figure.

---

## 7. Questions the instructor may ask (and answers)

* *Why not deep learning?* Tabular data with ~10 features; tree models and logistic regression
  are the standard, faster, and explainable. The guidelines also stress workflow over complex
  models.
* *Isn't 98 % suspicious?* We checked for leakage: no timestamps or hour features, day-level CV,
  separate test files recorded on other days. The task is physically easy (lights on = people).
* *Why is the no-show model weaker?* Human behaviour is noisy, we deliberately removed
  hotel-only features, and we tested on future bookings.
* *How would this run on campus?* A cheap CO2/light sensor per room posts readings to the CSC-305
  database every minute; the audit runs nightly; high-risk bookings get a reminder.
* *What about privacy?* No cameras or microphones, no personal data in training; predictions are
  advice, not automatic penalties.

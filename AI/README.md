# Ghost Booking Detector: AI for Smart Campus Learning Spaces

**ARTI303 Programming for Artificial Intelligence, Final Project** · Topic area: **AI for Education**
Group 5MA2 · **Team 2**: Hassan Adnan ALHashim, Anas Almaghshi, Mishary Al-Khalb, Hilan Alajmi,
Turki Al Sugair, Salman Al Safwan.

Students often can't find a free study room, yet many booked rooms sit empty because the person
who booked never came (a **ghost booking**). This project adds the AI part to our CSC-305
*Smart University Resource Optimizer* (room booking app):

| | Before a booking | After a booking |
|---|---|---|
| Question | Will this booking go unused? | Did anybody actually come? |
| AI model | **No-show predictor** (Random Forest) | **Occupancy detector** (Logistic Regression) |
| Input | booking details (lead time, length, group size, user history, role, day) | room sensors every minute (CO₂, light, temperature, humidity) |
| Result | risk 0–1, reminder for high-risk bookings | ghost bookings, unbooked use, wasted energy (kWh) |

## Results (held-out data)

| Model | Test data | Accuracy | F1 | ROC AUC |
|---|---|---|---|---|
| Occupancy detector | week 1, door closed (2,665 min) | 0.979 | 0.972 | 0.992 |
| Occupancy detector | week 2, door open (9,752 min) | 0.992 | 0.981 | 0.997 |
| No-show predictor | newest 20 % of bookings (23,713) | 0.651 | 0.663 | 0.774 |

Each model was picked from four candidates (baseline, logistic regression, random forest,
gradient boosting) by cross-validated F1. Details, charts and limitations are in the
[report](docs/ARTI303_Project_Report.pdf) and the [why-and-how guide](docs/WHY_AND_HOW.md).

## Quick start

Python 3.10 or newer.

```bash
cd AI
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_pipeline.py       # full workflow + training + evaluation (~30 s), writes outputs/ and docs/figures/
streamlit run app.py                 # opens http://localhost:8501
python -m pytest                     # 30 tests (~25 s)
```

The app trains the models by itself on first start if `outputs/*.joblib` is missing.

## App pages

| Page | What it does |
|---|---|
| Overview | Problem, users, the two AI models, headline results |
| 1. Data workflow | Pick a sample or upload a CSV; runs Load → Validate → Clean → Explore → Visualize → Transform → Export → Summary with downloads |
| 2. Occupancy detector | Metrics and model comparison; score one reading; upload sensor CSV and get predictions + timeline |
| 3. No-show predictor | Score one campus booking from a form; score a booking CSV; evaluation |
| 4. Ghost booking audit | Booking schedule + sensor readings → verdict per booking, unbooked use, wasted energy |
| 5. Limitations & ethics | What the models can't do, and privacy |

Invalid input (empty file, wrong columns, text in number columns, end before start) shows a clear
message instead of crashing. Try `data/sample/sensor_readings_invalid.csv` and
`data/sample/sensor_readings_dirty.csv`.

## Example inputs and expected behaviour

| Input (in `data/sample/`) | Where to use it | Expected behaviour |
|---|---|---|
| `sensor_readings_labelled.csv` | page 1 or 2 | passes validation; page 2 shows accuracy ≈ 0.99 against the true labels |
| `sensor_readings_dirty.csv` | page 1 | yellow warnings (missing, impossible, text values, 15 duplicates); cleaning fixes all of them |
| `sensor_readings_invalid.csv` | page 1 | red message "This file can't be used: This is not a sensor file…"; the app does not crash |
| `bookings_sample.csv` | page 1 (Room bookings) | 2 validation warnings (impossible values, duplicates), leakage columns removed, charts by lead time and history |
| `campus_bookings_demo.csv` + `sensor_readings_unlabelled.csv` | page 4 (default) | 21 bookings: 10 used, 11 ghost bookings, 16.5 kWh wasted, 4.3 h unbooked use |
| No-show form: 60 days ahead, 3 past cancellations | page 3 | risk ≈ 51 % (high) vs ≈ 6 % for 7 days ahead and no cancellations |

All of these are also checked automatically by `python -m pytest`.

## Project structure

```
AI/
├── app.py                       Streamlit interface (entry point)
├── config.yaml                  all settings: paths, valid sensor ranges, model options
├── config.example.yaml          copy of the default config
├── requirements.txt
├── src/campus_ai/
│   ├── config.py                load + check config
│   ├── logging_setup.py         console + file logging (outputs/pipeline.log)
│   ├── data_io.py               Load + Validate (ValidationReport, DataValidationError)
│   ├── cleaning.py              Clean (CleaningLog)
│   ├── eda.py                   Explore + Visualize
│   ├── features.py              Transform + campus-booking mapping
│   ├── models.py                train, compare, evaluate, explain, save/load
│   ├── ghost.py                 ghost-booking audit combining both models
│   └── pipeline.py              end-to-end run + Export + Summary
├── scripts/run_pipeline.py      run everything from the command line
├── scripts/make_samples.py      rebuild data/sample/
├── tests/                       pytest: data, models, audit, every app page
├── data/raw/                    the two public datasets (see below)
├── data/sample/                 small example inputs, including dirty and invalid files
├── outputs/                     summary.json, model comparison CSVs, exports, models (generated)
└── docs/                        report PDF, slides, AI usage report, why-and-how guide, figures
```

## Data sources

| Dataset | Use | Source | License |
|---|---|---|---|
| Occupancy Detection (Candanedo & Feldheim, 2016) | occupancy detector, 20,560 labelled minutes from one office | [UCI ML Repository](https://archive.ics.uci.edu/dataset/357/occupancy+detection) | CC BY 4.0 |
| Hotel Booking Demand (Antonio, Almeida & Nunes, 2019) | no-show predictor, 119,390 bookings with outcome | [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), [paper](https://doi.org/10.1016/j.dib.2018.11.126) | CC BY 4.0 |

No personal data: the sensor data measures a room, and the booking data is anonymised. The campus
booking schedule in `data/sample/campus_bookings_demo.csv` is **synthetic** and only used for the
demo. Hotel bookings are a proxy for study-room bookings; see the limitations page.

## Configuration

Edit `config.yaml` to change paths, valid sensor ranges, the rolling window, the number of
trees, the decision threshold (`auto` = tuned on a validation period), the minimum occupied share
for a booking to count as "used", or the assumed room power for energy estimates.

## Documents

* [docs/ARTI303_Project_Report.pdf](docs/ARTI303_Project_Report.pdf): full report
* [docs/presentation/index.html](docs/presentation/index.html): **animated HTML slides** (open in any browser; → next, ← back, F full screen, O overview, N speaker notes)
* [docs/ARTI303_Presentation.pptx](docs/ARTI303_Presentation.pptx): the same slides as PowerPoint
* [docs/AI_Usage_Report.md](docs/AI_Usage_Report.md) (also as [PDF](docs/AI_Usage_Report.pdf)): AI tool usage log
* [docs/WHY_AND_HOW.md](docs/WHY_AND_HOW.md): every design decision explained, for the demo
* [TOPIC_REGISTRATION.md](TOPIC_REGISTRATION.md): entry for the course topic sheet

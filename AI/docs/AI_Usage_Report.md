# AI Usage Report

**Project:** Ghost Booking Detector: AI for Smart Campus Learning Spaces  
**Course:** ARTI303 · Group 5MA2 · Team 2  
**Date:** 6 December 2026

## 1. Tools used

| Tool | Version / model | Used for |
|---|---|---|
| Claude Code (Anthropic) | Claude Opus 5.5 | planning, writing the Python code, tests, Streamlit app, report, slides and this document |

No AI model is used *inside* the application: both classifiers are trained with scikit-learn on
public data by our own pipeline.

## 2. Prompt log (main prompts)

| # | Prompt (summary of what we asked) | What the AI produced |
|---|---|---|
| 1 | "Help me work out a plan for this project" with the ARTI303 guidelines PDF and our CSC-305 repository | a 4-step plan; questions about topic, location, team and deadline |
| 2 | "Must be in the same topic [as CSC-305], make it work in both, we only want the AI part; local and GitHub; due today" | idea combining no-show prediction and occupancy detection for the CSC-305 booking app |
| 3 | "The topic is about Education", "the team is 2, not 6" | framing as AI for Education, team name fixed |
| 4 | (implementation) build the pipeline, models, app, tests and documents | the code in `src/`, `app.py`, `tests/`, `docs/` |
| 5 | "Try GitHub now", "push to main" | pushed the project to the ARTI repository |
| 6 | "Run the app" | installed the requirements on our laptop, trained the models and started the Streamlit app |
| 7 | "Make slides active ... using HTML" | the animated presentation `docs/presentation/index.html` |

## 3. Verification and corrections

The AI-generated code was run and checked, and these problems were found and fixed during
development:

| Problem found | How it was found | Correction |
|---|---|---|
| Occupancy cross-validation with `TimeSeriesSplit` gave folds with only one class (weekend days), so F1/AUC were undefined | warnings in the pipeline log | switched to leave-whole-days-out `GroupKFold` and computed F1 on all out-of-fold predictions |
| `deposit_type` was the top no-show feature, but campus bookings have no deposit | feature-importance check | removed `deposit_type` and `market_segment`; AUC fell from 0.82 to 0.77 but the model now transfers to campus |
| Comparison table used threshold 0.5 instead of the tuned threshold | numbers in table didn't match the selected model's metric | fixed to use the tuned threshold |
| Campus mapping crashed when optional columns were missing | failing unit test | added safe defaults per column |
| Test "obvious cases" failed because two unrelated readings were treated as a time series | failing unit test, investigated probabilities | test scores each reading separately |
| Demo schedule had overlapping bookings in one room | manual review of the CSV | overlapping bookings are merged |
| Leakage columns (`reservation_status`, etc.) present in hotel data | data review | dropped in `cleaning.clean_bookings` |

All metrics in the report come from `outputs/summary.json`, produced by running
`python scripts/run_pipeline.py`. The test suite (30 tests) passes.

## 4. What the team did independently

> Roles follow the team vote. Each member should read their line and correct it if anything is
> not accurate before submission.

**Before and around the AI assistance**
* **Built the system this project extends.** The CSC-305 *Smart University Resource Optimizer*
  (room booking app with NL2SQL search, booking rules, hardware matching and an audit log) was
  designed and built by our team in CSC-305. The idea of detecting ghost bookings comes from
  that app's real gap: it knows a room is booked, but not whether it is used.
* **Chose the problem and scope.** We decided the project must stay in the same topic as our
  CSC-305 work, that it falls under *AI for Education*, and that this course only needs the AI
  part (not the booking app itself).
* **Registered the topic** in the course topic-selection sheet under Team 2.
* **Directed and corrected the AI.** We rejected or changed its output where it did not match
  our situation, for example correcting the team number (Team 2, not Team 6), requiring the
  project in a separate `AI` folder both locally and on GitHub, and asking for an interactive
  HTML presentation instead of only PowerPoint.

**Verification we did ourselves**
* Installed the requirements and ran the app on our own Windows laptop
  (`streamlit run app.py`); the pipeline retrained the models and reproduced the reported
  results (occupancy F1 0.97 / 0.98, no-show ROC AUC 0.77).
* Checked the app pages, including the invalid and dirty sample files.
* Each member is responsible for reviewing, checking and explaining the part assigned by the
  team vote:
  * **Anas Almaghshi**: data loading, validation and cleaning (`data_io.py`, `cleaning.py`),
    including the dirty and invalid sample files and the dataset licenses.
  * **Salman Al Safwan**: exploration and visualizations (`eda.py`) and the figures in the report
    and slides.
  * **Mishary Al-Khalb**: the occupancy detector (features, model comparison, evaluation) in
    `features.py` and `models.py`.
  * **Hilan Alajmi**: the no-show predictor (campus field mapping, model comparison, threshold
    and evaluation).
  * **Turki Al Sugair**: the Streamlit app, the ghost-booking audit page and the test suite
    (`app.py`, `ghost.py`, `tests/`).
  * **Hassan Adnan ALHashim**: team lead; the report, this AI usage report and the slides, and
    the overall demo.

**Roles (agreed by team vote)**
* Hassan Adnan ALHashim: Team lead · report · AI usage report · slides and presentation
* Anas Almaghshi: Data loading, validation and cleaning (data_io.py, cleaning.py)
* Mishary Al-Khalb: Occupancy detector: features, training, evaluation (models.py)
* Hilan Alajmi: No-show predictor: campus mapping, training, evaluation
* Turki Al Sugair: Streamlit app, ghost-booking audit page and testing (app.py, tests/)
* Salman Al Safwan: Exploration and visualizations (eda.py), report figures

**Understanding and presentation**
* Each member uses `docs/WHY_AND_HOW.md` and `docs/DEMO_SCRIPT.md` to prepare their part of the
  demo and must be able to explain it without the AI.

**Statement.** The code, report and slides were generated with Claude Code under our direction.
The project idea, the CSC-305 system it builds on, the scope decisions, the topic registration,
the testing on our own machine and the live presentation are our own work.

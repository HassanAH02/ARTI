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

*To be completed by the team before submission:* describe what each member reviewed, changed,
tested or presented (e.g. checked the dataset licenses, ran the app on their own laptop, wrote
parts of the report, prepared the demo). The table in the report's "Individual contributions"
section should match this.

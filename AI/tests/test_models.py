"""AI models: they must beat the baseline and behave sensibly on clear cases."""
import numpy as np
import pandas as pd
import pytest

from campus_ai import models
from campus_ai.features import add_occupancy_features, campus_booking_to_features


def test_occupancy_beats_baseline(trained):
    occ_model, _ = trained
    m = occ_model.test_metrics["door_open"]
    assert m["f1"] > 0.85 and m["roc_auc"] > 0.95
    comp = pd.DataFrame(occ_model.extra["comparison"]).set_index("model")
    assert comp.loc[occ_model.name, "cv_f1_mean"] > comp.loc["Baseline", "cv_f1_mean"]


def test_occupancy_obvious_cases(trained):
    occ_model, _ = trained
    rows = pd.DataFrame([
        {"Temperature": 23, "Humidity": 27, "Light": 500, "CO2": 1100, "HumidityRatio": 0.0047},
        {"Temperature": 20, "Humidity": 25, "Light": 0, "CO2": 440, "HumidityRatio": 0.0036}])
    # each row is a separate single reading (not a time series), so score them one by one
    pred = [int(occ_model.predict(add_occupancy_features(rows.iloc[[i]]))[0]) for i in range(2)]
    assert pred == [1, 0]


def test_noshow_ranks_better_than_chance(trained):
    _, ns_model = trained
    assert ns_model.test_metrics["recent_bookings"]["roc_auc"] > 0.7
    assert 0.2 <= ns_model.threshold <= 0.8


def test_campus_mapping_and_risk_range(trained):
    _, ns_model = trained
    b = pd.DataFrame([{"start": "2026-12-10 10:00", "role": "student", "lead_time_days": 3,
                       "slots": 2, "group_size": 4, "user_past_cancellations": 0,
                       "user_past_attended": 5, "equipment_requests": 1}])
    f = campus_booking_to_features(b)
    assert f.loc[0, "customer_type"] == "Transient" and f.loc[0, "weekday"] == 3
    p = ns_model.predict_proba(f)
    assert 0 <= p[0] <= 1


def test_campus_mapping_rejects_bad_values():
    bad = pd.DataFrame([{"start": "not a date", "lead_time_days": 1}])
    with pytest.raises(ValueError):
        campus_booking_to_features(bad)
    neg = pd.DataFrame([{"start": "2026-01-01", "lead_time_days": -3}])
    with pytest.raises(ValueError, match="negative"):
        campus_booking_to_features(neg)


def test_evaluate_perfect_and_threshold():
    m = models.evaluate([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m["f1"] == 1.0 and m["confusion_matrix"] == [[2, 0], [0, 2]]
    assert models.tune_threshold(np.array([0, 1, 1, 0]), np.array([0.1, 0.45, 0.5, 0.3])) <= 0.45


def test_save_and_load_roundtrip(trained, tmp_path):
    occ_model, _ = trained
    path = models.save_model(occ_model, tmp_path / "m.joblib")
    assert models.load_model(path).name == occ_model.name
    with pytest.raises(models.ModelNotTrainedError):
        models.load_model(tmp_path / "missing.joblib")

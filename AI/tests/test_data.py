"""Load, validate and clean: expected behaviour on good, dirty and invalid input."""
import io

import numpy as np
import pandas as pd
import pytest

from campus_ai import cleaning, data_io
from campus_ai.config import ConfigError, load_config


def test_config_paths_are_absolute(cfg):
    assert all(p.startswith("/") or ":" in p for p in cfg["paths"].values())


def test_missing_config_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_load_uci_file(cfg):
    df = data_io.load_occupancy(cfg["paths"]["occupancy_train"])
    assert list(df.columns) == ["date"] + data_io.OCC_SENSORS + ["Occupancy"]
    assert len(df) == 8143
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_clean_labelled_sample_passes(cfg, sample_dir):
    df = data_io.load_occupancy(sample_dir / "sensor_readings_labelled.csv")
    rep = data_io.validate_occupancy(df, cfg["occupancy"]["valid_ranges"], require_target=True)
    assert rep.ok, rep.issues


def test_dirty_sample_is_detected_and_fixed(cfg, sample_dir):
    df = data_io.load_occupancy(sample_dir / "sensor_readings_dirty.csv")
    rep = data_io.validate_occupancy(df, cfg["occupancy"]["valid_ranges"])
    assert not rep.ok
    assert rep.duplicate_rows == 15
    assert rep.out_of_range["Temperature"] == 5
    assert rep.non_numeric["Humidity"] == 5
    clean, clog = cleaning.clean_occupancy(df, cfg["occupancy"]["valid_ranges"])
    assert clean[data_io.OCC_SENSORS].isna().sum().sum() == 0
    assert clean["date"].is_monotonic_increasing
    assert not clean["date"].duplicated().any()
    assert clean["Temperature"].between(10, 40).all()
    assert clog.rows_after == clog.rows_before - 15


def test_invalid_file_rejected(cfg, sample_dir):
    df = data_io.load_occupancy(sample_dir / "sensor_readings_invalid.csv")
    with pytest.raises(data_io.DataValidationError, match="Missing required"):
        data_io.validate_occupancy(df, cfg["occupancy"]["valid_ranges"])


@pytest.mark.parametrize("content", [b"", b"   \n", b"a,b\n"])
def test_empty_upload_rejected(content):
    with pytest.raises(data_io.DataValidationError):
        data_io.load_occupancy(io.BytesIO(content))


def test_missing_file_rejected(tmp_path):
    with pytest.raises(data_io.DataValidationError, match="not found"):
        data_io.load_occupancy(tmp_path / "missing.csv")


def test_bookings_cleaning_removes_leakage(sample_dir):
    raw = data_io.load_bookings(sample_dir / "bookings_sample.csv")
    rep = data_io.validate_bookings(raw)
    assert rep.n_rows == 2000
    clean, _ = cleaning.clean_bookings(raw)
    for col in cleaning.LEAKAGE_COLUMNS:
        assert col not in clean.columns
    assert (clean["duration_nights"] > 0).all() and (clean["group_size"] > 0).all()
    assert clean["weekday"].between(0, 6).all() and clean["month"].between(1, 12).all()


def test_bookings_missing_columns():
    with pytest.raises(data_io.DataValidationError):
        data_io.validate_bookings(pd.DataFrame({"lead_time": [1, 2]}))


def test_interpolation_fills_gap(cfg):
    dates = pd.date_range("2026-01-01 09:00", periods=5, freq="min")
    df = pd.DataFrame({"date": dates, "Temperature": [20, 21, np.nan, 23, 24],
                       "Humidity": 30.0, "Light": 400.0, "CO2": [500, 600, 700, 9999, 900],
                       "HumidityRatio": 0.004})
    clean, _ = cleaning.clean_occupancy(df, cfg["occupancy"]["valid_ranges"])
    assert clean.loc[2, "Temperature"] == pytest.approx(22)
    assert clean.loc[3, "CO2"] == pytest.approx(800)  # 9999 ppm is impossible -> interpolated

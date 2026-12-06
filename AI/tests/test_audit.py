"""Ghost-booking audit on a tiny hand-made example with a known answer."""
import pandas as pd
import pytest

from campus_ai.ghost import audit, validate_schedule


def _readings():
    dates = pd.date_range("2026-03-01 08:00", "2026-03-01 12:00", freq="min", inclusive="left")
    occupied = (dates >= "2026-03-01 09:00") & (dates < "2026-03-01 10:00") | \
               (dates >= "2026-03-01 11:00")
    return pd.DataFrame({"date": dates,
                         "Temperature": [22.5 if o else 20.5 for o in occupied],
                         "Humidity": 27.0,
                         "Light": [480 if o else 0 for o in occupied],
                         "CO2": [950 if o else 450 for o in occupied],
                         "HumidityRatio": 0.0042})


def test_audit_finds_ghost_and_unbooked_use(trained, cfg):
    occ_model, ns_model = trained
    schedule = pd.DataFrame({
        "booking_id": ["A", "B"], "room": "R1",
        "start": ["2026-03-01 09:00", "2026-03-01 10:00"],
        "end": ["2026-03-01 10:00", "2026-03-01 11:00"],
        "lead_time_days": [2, 30]})
    result, unbooked, _, totals = audit(schedule, _readings(), occ_model, ns_model, cfg)
    verdict = dict(zip(result["booking_id"], result["verdict"]))
    assert verdict == {"A": "Used", "B": "Ghost booking"}
    assert totals["ghost_hours"] == 1.0
    assert totals["wasted_kwh"] == pytest.approx(cfg["ghost_audit"]["room_power_kw"])
    assert len(unbooked) == 1 and unbooked.iloc[0]["minutes"] >= 55
    assert result["noshow_risk"].between(0, 1).all()


def test_schedule_validation():
    with pytest.raises(ValueError, match="missing columns"):
        validate_schedule(pd.DataFrame({"room": ["x"]}))
    bad = pd.DataFrame({"booking_id": ["A"], "room": ["R"], "start": ["2026-01-01 10:00"],
                        "end": ["2026-01-01 09:00"], "lead_time_days": [1]})
    with pytest.raises(ValueError, match="end after"):
        validate_schedule(bad)

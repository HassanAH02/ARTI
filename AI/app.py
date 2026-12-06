"""Ghost Booking Detector: Streamlit interface (ARTI303 Final Project).

Run with:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from campus_ai import cleaning, data_io, eda, models  # noqa: E402
from campus_ai.config import ConfigError, load_config  # noqa: E402
from campus_ai.features import add_occupancy_features, campus_booking_to_features  # noqa: E402
from campus_ai.ghost import audit, plot_audit, score_noshow_risk  # noqa: E402
from campus_ai.logging_setup import get_logger  # noqa: E402

st.set_page_config(page_title="Ghost Booking Detector", page_icon="🏫", layout="wide")
SAMPLE = ROOT / "data" / "sample"


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner=False)
def get_config():
    cfg = load_config()
    get_logger("campus_ai", cfg["paths"]["log_file"])
    return cfg


@st.cache_resource(show_spinner="Training the AI models for the first time (about 30 s)...")
def get_models(_cfg):
    out = Path(_cfg["paths"]["outputs"])
    try:
        return (models.load_model(out / "occupancy_model.joblib"),
                models.load_model(out / "noshow_model.joblib"))
    except models.ModelNotTrainedError:
        from campus_ai.pipeline import run
        run(make_figures=False)
        return (models.load_model(out / "occupancy_model.joblib"),
                models.load_model(out / "noshow_model.joblib"))


def show_fig(fig):
    st.pyplot(fig, clear_figure=True, use_container_width=False)


def csv_download(df: pd.DataFrame, label: str, name: str):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name,
                       mime="text/csv")


def metric_row(m: dict):
    c = st.columns(5)
    for col, key in zip(c, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        col.metric(key.replace("_", " ").upper() if key == "roc_auc" else key.title(),
                   f"{m[key]:.3f}")


try:
    cfg = get_config()
    occ_model, ns_model = get_models(cfg)
except (ConfigError, models.ModelNotTrainedError) as exc:
    st.error(f"The app could not start: {exc}")
    st.stop()

page = st.sidebar.radio("Pages", ["Overview", "1. Data workflow", "2. Occupancy detector",
                                  "3. No-show predictor", "4. Ghost booking audit",
                                  "5. Limitations & ethics"])
st.sidebar.caption("ARTI303 Final Project · AI for Education\nGroup 5FA02 · Team 2")


# ====================================================================== OVERVIEW
if page == "Overview":
    st.title("🏫 Ghost Booking Detector")
    st.subheader("AI for smart campus learning spaces")
    st.markdown("""
Students often can't find a free study room, yet many booked rooms sit **empty**: the person
who booked never came. These are **ghost bookings**. They block other students from a place to
study and waste lighting and air-conditioning energy.

**Who it is for:** the university facilities / booking office and the students using the
CSC-305 *Smart University Resource Optimizer* booking app.

**What the AI does**
| | Before the booking | After the booking |
|---|---|---|
| Question | Will this booking go unused? | Did anybody actually come? |
| AI model | **No-show predictor** (booking details → risk 0–1) | **Occupancy detector** (CO₂, light, temperature, humidity → occupied yes/no each minute) |
| Action | remind the student, release or over-book risky slots | flag ghost bookings and unbooked use, estimate wasted energy |
""")
    a, b = st.columns(2)
    om = occ_model.test_metrics
    a.metric("Occupancy detector F1 (unseen week)", f"{om['door_open']['f1']:.3f}",
             help=f"Model: {occ_model.name}")
    nm = ns_model.test_metrics["recent_bookings"]
    b.metric("No-show predictor ROC AUC (newest bookings)", f"{nm['roc_auc']:.3f}",
             help=f"Model: {ns_model.name}, threshold {ns_model.threshold}")
    st.info("Use the pages on the left: run the data workflow, try both models, then run the "
            "full ghost-booking audit on a demo week of real sensor data.")

# ====================================================================== DATA WORKFLOW
elif page == "1. Data workflow":
    st.title("Data workflow")
    st.caption("Load → Validate → Clean → Explore → Visualize → Transform → Export → Summary")
    kind = st.radio("Dataset type", ["Room sensor readings", "Room bookings"], horizontal=True)
    if kind == "Room sensor readings":
        choices = {"Labelled sample (2 days, real UCI data)": "sensor_readings_labelled.csv",
                   "Dirty sample (injected errors, to see cleaning)": "sensor_readings_dirty.csv",
                   "Invalid file (wrong columns)": "sensor_readings_invalid.csv",
                   "Upload my own CSV": None}
    else:
        choices = {"Booking sample (2,000 bookings)": "bookings_sample.csv",
                   "Upload my own CSV": None}
    choice = st.selectbox("Data source", list(choices))
    source = None
    if choices[choice] is None:
        up = st.file_uploader("CSV file", type=["csv", "txt"])
        if up is None:
            st.stop()
        source = io.BytesIO(up.getvalue())
    else:
        source = SAMPLE / choices[choice]

    try:
        # 1. Load + 2. Validate
        if kind == "Room sensor readings":
            raw = data_io.load_occupancy(source)
            rep = data_io.validate_occupancy(raw, cfg["occupancy"]["valid_ranges"])
        else:
            raw = data_io.load_bookings(source)
            rep = data_io.validate_bookings(raw)
    except data_io.DataValidationError as exc:
        st.error(f"❌ This file can't be used: {exc}")
        st.stop()

    st.header("1. Load")
    st.write(f"{len(raw):,} rows × {raw.shape[1]} columns")
    st.dataframe(raw.head(20), use_container_width=True)

    st.header("2. Validate")
    if rep.ok:
        st.success("No problems found.")
    else:
        for issue in rep.issues:
            st.warning(issue)

    # 3. Clean
    st.header("3. Clean")
    if kind == "Room sensor readings":
        clean, clog = cleaning.clean_occupancy(raw, cfg["occupancy"]["valid_ranges"])
    else:
        try:
            clean, clog = cleaning.clean_bookings(raw)
        except Exception as exc:  # malformed uploaded values
            st.error(f"Cleaning failed: {exc}")
            st.stop()
    st.write(f"Rows: {clog.rows_before:,} → {clog.rows_after:,}")
    st.table(pd.DataFrame(clog.actions.items(), columns=["action", "count"])
             if clog.actions else pd.DataFrame({"action": ["nothing needed"]}))

    # 4. Explore + 5. Visualize
    st.header("4. Explore")
    if kind == "Room sensor readings":
        st.dataframe(eda.describe(clean, data_io.OCC_SENSORS), use_container_width=True)
        summ = eda.occupancy_summary(clean)
        st.header("5. Visualize")
        if "Occupancy" in clean.columns:
            c1, c2 = st.columns([1, 2])
            with c1:
                show_fig(eda.plot_class_balance(clean["Occupancy"]))
            with c2:
                show_fig(eda.plot_correlation(clean, data_io.OCC_SENSORS + ["Occupancy"]))
        show_fig(eda.plot_sensor_distributions(clean))
        if "date" in clean.columns:
            show_fig(eda.plot_timeline(clean))
        # 6. Transform
        st.header("6. Transform")
        feats = add_occupancy_features(clean, cfg["occupancy"]["rolling_window"])
        st.write("Added trend features: CO2 change per minute, 5-minute rolling CO2 and light, "
                 "temperature change.")
        st.dataframe(feats.head(10), use_container_width=True)
        export = feats
    else:
        st.dataframe(eda.describe(clean, ["lead_time", "duration_nights", "group_size",
                                          "previous_cancellations", "total_of_special_requests"]),
                     use_container_width=True)
        summ = eda.booking_summary(clean)
        st.header("5. Visualize")
        c1, c2 = st.columns(2)
        with c1:
            show_fig(eda.plot_noshow_by_lead_time(clean))
            show_fig(eda.plot_noshow_by_category(clean, "customer_type"))
        with c2:
            show_fig(eda.plot_class_balance(clean["is_canceled"], ("Used", "Not used"),
                                            "Used vs not used"))
            show_fig(eda.plot_noshow_by_history(clean))
        st.header("6. Transform")
        st.write("Derived duration, group size, weekday and month; removed columns only known "
                 "after the outcome (leakage). Numbers are scaled and categories one-hot encoded "
                 "inside the model pipeline.")
        export = clean[ns_model.features + ["is_canceled"]]
        st.dataframe(export.head(10), use_container_width=True)

    st.header("7. Export")
    csv_download(export, "⬇️ Download cleaned + transformed data", "cleaned_data.csv")
    st.header("8. Summary")
    summary = {"validation": rep.to_dict(), "cleaning": clog.to_dict(), "statistics": summ}
    st.json(summary, expanded=False)
    st.download_button("⬇️ Download summary (JSON)", json.dumps(summary, indent=2, default=str),
                       file_name="summary.json", mime="application/json")

# ====================================================================== OCCUPANCY
elif page == "2. Occupancy detector":
    st.title("Occupancy detector")
    st.markdown(f"""Is anybody in the room? The model reads one minute of sensor values plus short
trends and answers **occupied** or **empty**. Selected model: **{occ_model.name}** (best
leave-days-out cross-validated F1 of four models).""")
    t1, t2, t3 = st.tabs(["Evaluation", "Try one reading", "Predict a CSV"])
    with t1:
        for tname, label in [("door_closed", "Test week 1 (door closed)"),
                             ("door_open", "Test week 2 (door open, harder)")]:
            st.subheader(label)
            m = occ_model.test_metrics[tname]
            metric_row(m)
        comp = pd.DataFrame(occ_model.extra["comparison"])
        st.subheader("Model comparison")
        st.dataframe(comp, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            show_fig(models.plot_comparison(comp, "F1 by model"))
        with c2:
            show_fig(models.plot_confusion(occ_model.test_metrics["door_open"]["confusion_matrix"],
                                           title="Confusion matrix (week 2)"))
        if occ_model.extra.get("importance"):
            show_fig(models.plot_importance(pd.Series(occ_model.extra["importance"]).sort_values(),
                                            "What the model relies on"))
    with t2:
        c = st.columns(5)
        vals = {"Temperature": c[0].number_input("Temperature °C", 10.0, 40.0, 21.5),
                "Humidity": c[1].number_input("Humidity %", 0.0, 100.0, 27.0),
                "Light": c[2].number_input("Light lux", 0.0, 2000.0, 450.0),
                "CO2": c[3].number_input("CO2 ppm", 300.0, 5000.0, 900.0),
                "HumidityRatio": c[4].number_input("Humidity ratio", 0.0, 0.03, 0.0043,
                                                   format="%.4f")}
        one = add_occupancy_features(pd.DataFrame([vals]))
        p = float(occ_model.predict_proba(one)[0])
        st.metric("Probability the room is occupied", f"{p:.0%}",
                  "occupied" if p >= occ_model.threshold else "empty")
        st.caption("A single reading has no trend, so CO2 change is 0 here. Uploading a time "
                   "series gives better results.")
    with t3:
        up = st.file_uploader("Sensor CSV (columns Temperature, Humidity, Light, CO2, "
                              "HumidityRatio; optional date, Occupancy)", type=["csv", "txt"])
        use_sample = st.checkbox("Use the labelled 2-day sample instead", value=up is None)
        src = SAMPLE / "sensor_readings_labelled.csv" if use_sample or up is None \
            else io.BytesIO(up.getvalue())
        try:
            raw = data_io.load_occupancy(src)
            data_io.validate_occupancy(raw, cfg["occupancy"]["valid_ranges"])
        except data_io.DataValidationError as exc:
            st.error(f"❌ {exc}")
            st.stop()
        clean, _ = cleaning.clean_occupancy(raw, cfg["occupancy"]["valid_ranges"])
        feats = add_occupancy_features(clean, cfg["occupancy"]["rolling_window"])
        feats["occupied_probability"] = occ_model.predict_proba(feats).round(3)
        feats["predicted"] = occ_model.predict(feats)
        if "Occupancy" in feats.columns:
            metric_row(models.evaluate(feats["Occupancy"], feats["occupied_probability"]))
        if "date" in feats.columns:
            show_fig(eda.plot_timeline(feats, feats["predicted"].values))
        st.dataframe(feats.head(200), use_container_width=True)
        csv_download(feats, "⬇️ Download predictions", "occupancy_predictions.csv")

# ====================================================================== NO-SHOW
elif page == "3. No-show predictor":
    st.title("No-show predictor")
    m = ns_model.test_metrics["recent_bookings"]
    st.markdown(f"""Will a booking go unused? Trained on {ns_model.extra['train_rows']:,} real
bookings and tested on the newest {ns_model.extra['test_rows']:,}. Selected model:
**{ns_model.name}**, decision threshold **{ns_model.threshold}** (tuned for F1 on a
validation period).""")
    t1, t2, t3 = st.tabs(["Score one campus booking", "Score a booking CSV", "Evaluation"])
    with t1:
        c1, c2, c3 = st.columns(3)
        start = c1.date_input("Booking date", pd.Timestamp("2026-12-10"))
        role = c1.selectbox("Booked by", ["student", "student group", "faculty"])
        lead = c2.number_input("Days booked in advance", 0, 365, 7)
        slots = c2.number_input("Length (time slots)", 1, 8, 2)
        size = c2.number_input("Group size", 1, 50, 3)
        past_c = c3.number_input("User's past cancellations / no-shows", 0, 50, 0)
        past_a = c3.number_input("User's past attended bookings", 0, 200, 4)
        equip = c3.number_input("Equipment requests (projector, GPU PC, ...)", 0, 5, 0)
        b = pd.DataFrame([{"start": str(start), "role": role, "lead_time_days": lead,
                           "slots": slots, "group_size": size,
                           "user_past_cancellations": past_c, "user_past_attended": past_a,
                           "equipment_requests": equip}])
        risk = float(ns_model.predict_proba(campus_booking_to_features(b))[0])
        level = "HIGH" if risk >= ns_model.threshold else "low"
        st.metric("No-show risk", f"{risk:.0%}", f"{level} risk",
                  delta_color="inverse" if level == "HIGH" else "normal")
        if level == "HIGH":
            st.warning("Suggested action: send a reminder 2 hours before and ask the student to "
                       "confirm, or release the room if not confirmed.")
        with st.expander("How campus fields map to the model"):
            st.dataframe(campus_booking_to_features(b), use_container_width=True)
    with t2:
        st.write("Columns: booking_id, room, start, end, lead_time_days, and optionally slots, "
                 "group_size, role, user_past_cancellations, user_past_attended, "
                 "equipment_requests.")
        up = st.file_uploader("Campus booking CSV", type=["csv"])
        src = SAMPLE / "campus_bookings_demo.csv" if up is None else io.BytesIO(up.getvalue())
        try:
            sched = pd.read_csv(src)
            scored = score_noshow_risk(sched, ns_model)
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            st.error(f"❌ {exc}")
            st.stop()
        scored = scored.sort_values("noshow_risk", ascending=False)
        st.dataframe(scored, use_container_width=True)
        csv_download(scored, "⬇️ Download risk scores", "noshow_risk.csv")
    with t3:
        metric_row(m)
        comp = pd.DataFrame(ns_model.extra["comparison"])
        st.dataframe(comp, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            show_fig(models.plot_comparison(comp, "F1 by model"))
            show_fig(models.plot_confusion(m["confusion_matrix"], ("Used", "Not used")))
        with c2:
            if ns_model.extra.get("importance"):
                show_fig(models.plot_importance(
                    pd.Series(ns_model.extra["importance"]).sort_values(),
                    "What the model relies on"))
        st.info(f"Base rate: {ns_model.extra['base_rate']:.0%} of bookings were not used. The "
                "model is useful for ranking risk (AUC well above 0.5) but not certain; use it "
                "for reminders, never to punish a student automatically.")

# ====================================================================== AUDIT
elif page == "4. Ghost booking audit":
    st.title("Ghost booking audit")
    st.markdown("Upload a booking schedule and the room's sensor readings. Both AI models run: "
                "the no-show risk per booking, then the occupancy detector checks every booked "
                "minute.")
    c1, c2 = st.columns(2)
    up_s = c1.file_uploader("Booking schedule CSV", type=["csv"], key="s")
    up_r = c2.file_uploader("Sensor readings CSV (with date column)", type=["csv", "txt"],
                            key="r")
    if up_s is None or up_r is None:
        st.info("Using the demo: one real week of sensor readings (UCI dataset, labels removed) "
                "and a **synthetic** schedule of 21 study-room bookings for that week.")
    try:
        sched = pd.read_csv(SAMPLE / "campus_bookings_demo.csv" if up_s is None
                            else io.BytesIO(up_s.getvalue()))
        readings = data_io.load_occupancy(SAMPLE / "sensor_readings_unlabelled.csv"
                                          if up_r is None else io.BytesIO(up_r.getvalue()))
        data_io.validate_occupancy(readings, cfg["occupancy"]["valid_ranges"])
        readings, _ = cleaning.clean_occupancy(readings, cfg["occupancy"]["valid_ranges"])
        result, unbooked, scored, totals = audit(sched, readings, occ_model, ns_model, cfg)
    except (ValueError, data_io.DataValidationError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as exc:
        st.error(f"❌ {exc}")
        st.stop()

    k = st.columns(5)
    k[0].metric("Bookings", totals["bookings"])
    k[1].metric("Used", totals["used"])
    k[2].metric("Ghost bookings", totals["ghost_bookings"])
    k[3].metric("Wasted energy", f"{totals['wasted_kwh']} kWh",
                help=f"{totals['ghost_hours']} empty booked hours × "
                     f"{cfg['ghost_audit']['room_power_kw']} kW")
    k[4].metric("Unbooked use", f"{totals['unbooked_use_hours']} h")
    show_fig(plot_audit(scored, result))
    st.subheader("Bookings")

    def colour(v):
        return {"Ghost booking": "background-color:#fed7d7", "Used": "background-color:#c6f6d5"
                }.get(v, "")
    st.dataframe(result.style.map(colour, subset=["verdict"]), use_container_width=True)
    csv_download(result, "⬇️ Download audit", "ghost_booking_audit.csv")
    st.subheader("Room used without a booking")
    st.dataframe(unbooked, use_container_width=True)

# ====================================================================== LIMITS
else:
    st.title("Limitations & ethics")
    st.markdown(Path(ROOT / "docs" / "limitations.md").read_text(encoding="utf-8"))

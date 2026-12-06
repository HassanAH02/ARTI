"""Build docs/ARTI303_Project_Report.pdf from outputs/summary.json and docs/figures/.

    python scripts/run_pipeline.py && python scripts/make_report.py
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
S = json.loads((ROOT / "outputs" / "summary.json").read_text())
occ, ns = S["occupancy"], S["noshow"]
om, nm = occ["test_metrics"], ns["test_metrics"]["recent_bookings"]

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceBefore=10, spaceAfter=6,
                    textColor=colors.HexColor("#1a365d"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#2b6cb0"))
P = ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.6, leading=13.5, spaceAfter=5)
CAP = ParagraphStyle("cap", parent=P, fontSize=8.2, textColor=colors.HexColor("#4a5568"),
                     alignment=TA_CENTER)
B = ParagraphStyle("b", parent=P, leftIndent=12, bulletIndent=2)
story = []


def h1(t): story.append(Paragraph(t, H1))
def h2(t): story.append(Paragraph(t, H2))
def p(t): story.append(Paragraph(t, P))
def bullets(items):
    for it in items:
        story.append(Paragraph(it, B, bulletText="•"))


def fig(name, width_cm, caption):
    path = FIG / name
    from PIL import Image as PI
    w, h = PI.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    story.append(KeepTogether([img, Paragraph(caption, CAP), Spacer(1, 6)]))


def table(rows, widths=None, header=True, font=8.4):
    data = [[Paragraph(str(c), ParagraphStyle("t", parent=P, fontSize=font, leading=font + 2.5,
                                              spaceAfter=0)) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ebf4ff")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 7))


def f3(x): return f"{x:.3f}"


# ------------------------------------------------------------------ title page
story += [Spacer(1, 3 * cm),
          Paragraph("ARTI303 Programming for Artificial Intelligence · Final Project",
                    ParagraphStyle("s", parent=P, alignment=TA_CENTER, fontSize=11)),
          Spacer(1, 0.6 * cm),
          Paragraph("Ghost Booking Detector", ParagraphStyle(
              "t", parent=H1, fontSize=28, alignment=TA_CENTER, leading=34)),
          Paragraph("AI for Smart Campus Learning Spaces", ParagraphStyle(
              "t2", parent=H2, fontSize=16, alignment=TA_CENTER)),
          Spacer(1, 0.5 * cm),
          Paragraph("Topic area: <b>AI for Education</b>",
                    ParagraphStyle("c", parent=P, alignment=TA_CENTER, fontSize=11)),
          Spacer(1, 1.2 * cm),
          Paragraph("<b>Group 5MA2 · Team 2</b>", ParagraphStyle("c2", parent=P,
                                                              alignment=TA_CENTER, fontSize=12)),
          Paragraph("Hassan Adnan ALHashim · Anas Almaghshi · Mishary Al-Khalb<br/>"
                    "Hilan Alajmi · Turki Al Sugair · Salman Al Safwan",
                    ParagraphStyle("c3", parent=P, alignment=TA_CENTER, fontSize=11,
                                   leading=16)),
          Spacer(1, 1.2 * cm),
          Paragraph("Imam Abdulrahman Bin Faisal University (IAU)<br/>College of Computer "
                    "Science and Information Technology<br/>December 2026",
                    ParagraphStyle("c4", parent=P, alignment=TA_CENTER, fontSize=10,
                                   leading=15)),
          PageBreak()]

# ------------------------------------------------------------------ 1 intro
h1("1. Introduction")
p("Students often struggle to find a free study room or lab during busy hours, while rooms that "
  "are <i>booked</i> stand empty because the person who booked never came. We call these "
  "<b>ghost bookings</b>. They take learning space away from other students and waste lighting "
  "and air-conditioning energy. In the CSC-305 course our team built the <i>Smart University "
  "Resource Optimizer</i>, a room booking application. A booking system knows that a room is "
  "reserved, but not whether it is used. This project adds the missing intelligence with two "
  "machine-learning models and a Streamlit application.")

h1("2. Target user and client requirements")
table([["User", "Need", "How the system helps"],
       ["Booking office / facilities", "Know which bookings are wasted and how much energy is lost",
        "Ghost-booking audit with verdict per booking and wasted kWh"],
       ["Students", "Find a free room; be reminded of their own bookings",
        "High-risk bookings get a reminder or are released early, freeing rooms"],
       ["Faculty / IT", "Trustworthy, explainable, privacy-friendly tool",
        "Simple models with feature importance; no cameras, no personal data"]],
      [3.5, 6, 7])
p("<b>Why AI is appropriate.</b> Neither question has a reliable fixed rule. \"CO2 above 800 ppm\" "
  "fails when a window is open, \"lights on\" fails on sunny days, and no single booking field "
  "predicts a no-show. Machine learning combines several weak signals and learns the thresholds "
  "from labelled examples, and it can be re-trained when the rooms or the students change. "
  "<b>Expected outputs:</b> a no-show risk (0–1) per booking, an occupied/empty prediction per "
  "minute, and a per-booking verdict (Used, Ghost booking, No sensor data) with wasted kWh.")
p("<b>Requirements:</b> accept booking and sensor files (CSV); validate and reject bad files "
  "with a clear message; predict no-show risk for a booking; detect whether a room is occupied "
  "from environmental sensors; combine both into an audit; show charts and allow downloads.")

h1("3. Objectives")
bullets([
    "Implement the full data workflow (Load → Validate → Clean → Explore → Visualize → Transform "
    "→ Export → Summary) for two public datasets.",
    "Train and compare four classifiers per task and select the best by cross-validated F1.",
    f"Detect room occupancy with F1 above 0.95 on unseen days (achieved: "
    f"{f3(om['door_closed']['f1'])} and {f3(om['door_open']['f1'])}).",
    f"Rank bookings by no-show risk clearly better than chance (achieved ROC AUC "
    f"{f3(nm['roc_auc'])} on the newest bookings).",
    "Deliver a Streamlit app with uploads, graceful error handling and visualizations, plus "
    "tests and reproducible setup."])

h1("4. Existing solutions")
table([["Solution", "Strength", "Limitation"],
       ["Plain booking systems (our CSC-305 app, LibCal, Outlook rooms)", "Easy reservations",
        "No information about real use"],
       ["Check-in buttons / QR codes", "Auto-release unclaimed rooms",
        "Students forget to check in; hardware at every door; no prediction"],
       ["People counters, Wi-Fi or camera analytics", "Accurate counts",
        "Costly; privacy concerns"],
       ["<b>Ghost Booking Detector (ours)</b>",
        "Predicts risk before, detects ghosts after; cheap CO2/light sensors; no cameras",
        "Needs a sensor per room and local re-validation (Section 10)"]], [5, 5.5, 6])

# ------------------------------------------------------------------ 5 data
h1("5. Datasets and ethics")
table([["", "Occupancy Detection", "Hotel Booking Demand"],
       ["Source", "UCI ML Repository, Candanedo & Feldheim (2016)",
        "Kaggle; Antonio, Almeida & Nunes (2019), Data in Brief"],
       ["License", "CC BY 4.0", "CC BY 4.0"],
       ["Size", "20,560 one-minute readings in 3 files (train 8,143; test 2,665 and 9,752)",
        "119,390 bookings, 32 columns"],
       ["Label", "Occupancy (0/1) from time-stamped photos", "is_canceled (cancelled or no-show)"],
       ["Use", "Occupancy detector", "No-show predictor"],
       ["Limitations", "One office in Belgium, February 2015", "Hotels, not study rooms "
        "(used as a proxy: no public study-room booking data with outcomes exists)"]],
      [2.5, 7, 7])
p("Neither dataset contains personal information. The campus booking schedule used in the audit "
  "demo is synthetic and labelled as such in the app. All sources are cited in Section 12.")

# ------------------------------------------------------------------ 6 design
h1("6. Design and architecture")
fig("architecture.png", 16, "Figure 1. Architecture: two data sources flow through the same "
    "workflow into two models, which are combined in the ghost-booking audit.")
p("The code is a Python package <font face='Courier'>campus_ai</font> with one module per "
  "workflow step (config, logging_setup, data_io, cleaning, eda, features, models, ghost, "
  "pipeline). The Streamlit app (<font face='Courier'>app.py</font>) only calls these modules. "
  "All settings live in <font face='Courier'>config.yaml</font>; custom exceptions "
  "(DataValidationError, ConfigError, ModelNotTrainedError) are caught by the app and shown as "
  "messages; every step logs to the console and <font face='Courier'>outputs/pipeline.log</font>.")

# ------------------------------------------------------------------ 7 processing
h1("7. Data processing workflow")
ov, bv = occ["validation"], ns["validation"]
table([["Step", "Sensor readings (time series)", "Bookings (tabular)"],
       ["Load", "Reads UCI .txt or uploaded CSV; drops the unnamed index; parses timestamps",
        "Reads .csv or .csv.gz; optional sampling"],
       ["Validate", "Required columns, numeric types, physical ranges (e.g. CO2 300–5000 ppm), "
        "duplicate timestamps, time order. The three UCI files passed with 0 issues; the dirty "
        "sample triggers all checks",
        "Required columns, negative values, zero-night and zero-people bookings, duplicates. "
        "Found: 4 missing children, 715 zero-night and 180 zero-people bookings, 31,994 exact "
        "duplicates (kept: identical group bookings are genuine)"],
       ["Clean", "Sort by time; drop duplicate timestamps; impossible values → missing → time "
        "interpolation from neighbouring minutes",
        f"Drop 5 leakage columns; children → 0; drop 825 invalid rows "
        f"({bv['cleaning']['rows_before']:,} → {bv['cleaning']['rows_after']:,})"],
       ["Explore", f"Occupied share {occ['eda']['occupied_share']:.0%}; mean light 28 lux empty "
        "vs 460 lux occupied; CO2 490 vs 1,038 ppm",
        f"No-show rate {ns['eda']['no_show_rate']:.0%}; repeat users 16 % vs 38 %"],
       ["Visualize", "Class balance, distributions by class, correlation, timeline",
        "Rate by lead time, by history, by user type"],
       ["Transform", "CO2 change, 5-minute rolling CO2 and light, temperature change",
        "Duration, group size, weekday, month; scaling and one-hot in a ColumnTransformer"],
       ["Export / Summary", "Cleaned feature CSV; summary.json", "Cleaned CSV (gzip); summary.json"]],
      [2.3, 7.2, 7])
p("<b>Adapting to the modality.</b> Sensor data is a time series, so cleaning interpolates over "
  "time instead of using a global mean, and features describe short-term trends. Hour-of-day was "
  "left out on purpose: one office's timetable would not transfer to campus rooms. For bookings, "
  "columns written after the outcome (reservation_status, assigned_room_type, booking_changes, "
  "days_in_waiting_list) are <b>target leakage</b> and were removed. Deposit type and sales "
  "channel were also removed because campus bookings have no deposit and are all made in the app.")
fig("occ_distributions.png", 16.5, "Figure 2. Sensor distributions: light and CO2 separate "
    "occupied from empty minutes clearly; humidity barely does.")
story.append(Table([[Image(str(FIG / "occ_correlation.png"), 7.5 * cm, 6 * cm),
                     Image(str(FIG / "ns_by_lead_time.png"), 8.5 * cm, 4.25 * cm)]]))
story.append(Paragraph("Figure 3. Left: correlation (light 0.91 with occupancy). Right: bookings "
                       "made further ahead are far more likely to go unused.", CAP))
fig("occ_timeline.png", 16.5, "Figure 4. Two days of the door-open test week: true occupancy "
    "(green) and the model's prediction (purple) almost coincide.")

# ------------------------------------------------------------------ 8 AI
h1("8. AI method and evaluation")
p("<b>Models.</b> For each task we compare a majority-class baseline, logistic regression, a "
  "random forest (200 trees) and histogram gradient boosting, each wrapped in a scikit-learn "
  "Pipeline with its preprocessing. The model with the best cross-validated F1 is selected; F1 is "
  "used because both tasks are imbalanced.")
p("<b>Validation without leakage.</b> Occupancy: leave-whole-days-out cross-validation "
  "(GroupKFold by date), because neighbouring minutes are near copies; then the two separate "
  "test files recorded on other days. No-show: a time split, training on older bookings and "
  f"testing on the newest {ns['test_rows']:,} (after 23 April 2017). The no-show decision "
  "threshold was tuned for F1 on the last 15 % of the training period, never on the test set.")
h2("8.1 Occupancy detector")
rows = [["Model", "CV F1", "CV ROC AUC", "Test F1 (door closed)", "Test F1 (door open)"]]
for r in occ["comparison"]:
    rows.append([r["model"], f3(r["cv_f1_mean"]), f3(r["cv_roc_auc"]),
                 f3(r["test_f1_door_closed"]), f3(r["test_f1_door_open"])])
table(rows, [4.5, 2.5, 2.8, 3.4, 3.4])
table([["Selected: " + occ["selected_model"], "Accuracy", "Precision", "Recall", "F1", "ROC AUC"],
       ["Test, door closed"] + [f3(om["door_closed"][k]) for k in
                                ["accuracy", "precision", "recall", "f1", "roc_auc"]],
       ["Test, door open"] + [f3(om["door_open"][k]) for k in
                              ["accuracy", "precision", "recall", "f1", "roc_auc"]]],
      [4.5, 2.4, 2.4, 2.4, 2.4, 2.4])
story.append(Table([[Image(str(FIG / "occ_confusion_door_open.png"), 6 * cm, 5.3 * cm),
                     Image(str(FIG / "occ_importance.png"), 8 * cm, 5.3 * cm)]]))
story.append(Paragraph("Figure 5. Door-open week confusion matrix (80 wrong minutes of 9,752) and "
                       "permutation importance: the model relies mainly on light.", CAP))
p("<b>Error analysis.</b> Of the 137 wrong minutes across both test weeks, 111 (81 %) fall within "
  "10 minutes of a moment when people arrived or left. 123 are false alarms (predicted occupied, "
  "really empty) with an average light level of about 440 lux, i.e. the lights were still on just "
  "after people left; only 14 are missed occupied minutes. For the audit this is harmless: a few "
  "extra occupied minutes at the edge of a booking do not change its verdict.")
p("<b>Interpretation.</b> Logistic regression won: the problem is close to linear in light, CO2 "
  "and temperature, and the simpler model generalised best to unseen days, while the tree models "
  "fitted the training week more closely. Its fold scores varied more (one fold, two days with "
  "only a few occupied minutes, scored low), which shows that quiet days are the hardest. "
  "Remaining errors are mostly in the minutes when people arrive or leave and when lights are "
  "left on in an empty room.")
h2("8.2 No-show predictor")
rows = [["Model", "CV F1", "CV ROC AUC", "Test F1 (newest bookings)"]]
for r in ns["comparison"]:
    rows.append([r["model"], f3(r["cv_f1_mean"]), f3(r["cv_roc_auc"]),
                 f3(r["test_f1_recent_bookings"])])
table(rows, [4.5, 3, 3, 4.5])
table([["Selected: " + ns["selected_model"], "Accuracy", "Precision", "Recall", "F1", "ROC AUC"],
       ["Newest 20 % of bookings"] + [f3(nm[k]) for k in
                                      ["accuracy", "precision", "recall", "f1", "roc_auc"]]],
      [4.5, 2.4, 2.4, 2.4, 2.4, 2.4])
story.append(Table([[Image(str(FIG / "ns_roc.png"), 6.2 * cm, 5.4 * cm),
                     Image(str(FIG / "ns_importance.png"), 8.5 * cm, 5.4 * cm)]]))
story.append(Paragraph("Figure 6. ROC curve on the newest bookings and permutation importance.",
                       CAP))
p("<b>Interpretation.</b> The random forest ranks bookings well (AUC 0.77; chance is 0.5) and, "
  "with the tuned threshold of 0.34, catches 84 % of unused bookings at 55 % precision. That "
  "trade-off suits a reminder system, where a false alarm only costs a notification. The most "
  "important signals are special/equipment requests (committed users), lead time and user type. "
  "Performance fell from cross-validation (F1 0.71) to the newest bookings (0.66): behaviour "
  "drifts over time, so the model should be retrained every term. Removing hotel-only features "
  "lowered AUC from 0.82 to 0.77, a price we accepted so that the model transfers to campus.")
h2("8.3 Ghost-booking audit")
p("The audit runs both models on a booking schedule and the room's sensor readings. A booking is "
  "<b>Used</b> if at least 20 % of its minutes are predicted occupied, otherwise it is a "
  "<b>Ghost booking</b>; occupied stretches of 15 minutes or more without a booking are "
  "<b>Unbooked use</b>; wasted energy is ghost hours × 1.5 kW. On the demo week (real sensor data, "
  "synthetic schedule of 21 bookings) it found 10 used and 11 ghost bookings (16.5 kWh) and "
  "4.3 hours of unbooked use. A unit test with a hand-made case checks that the verdicts are "
  "correct.")

# ------------------------------------------------------------------ 9 screenshots
story.append(PageBreak())
h1("9. Application screenshots")
for name, cap in [("shot_01_overview.png", "Overview page"),
                  ("shot_02_data_workflow.png", "Data workflow page (load, validate, clean ...)"),
                  ("shot_04_noshow.png", "No-show predictor: score one campus booking"),
                  ("shot_05_audit.png", "Ghost booking audit")]:
    fig(name, 15, f"Figure. {cap}")
p("Invalid input is handled: an empty file, a file without the sensor columns, text in numeric "
  "columns, or a booking that ends before it starts produce a clear red message instead of a "
  "crash (tested automatically in tests/test_app.py).")
h2("Testing and reproducibility")
p("30 pytest tests cover loading, validation of dirty, invalid and empty files, interpolation, "
  "leakage removal, model quality against the baseline, obvious-case predictions, campus mapping "
  "errors, model save/load, the audit on a known example, and every Streamlit page (Streamlit "
  "AppTest). One command, <font face='Courier'>python scripts/run_pipeline.py</font>, rebuilds "
  "every number and figure in this report with a fixed random seed.")

# ------------------------------------------------------------------ 10 limitations
h1("10. Limitations")
bullets([
    "The occupancy data comes from one office over a few weeks; campus rooms are larger and "
    "busier, so a few days of labelled campus data are needed to re-validate.",
    "Light dominates the occupancy model: lights left on in an empty room, or students working "
    "with lights off, cause errors.",
    "Hotel bookings are a proxy for study-room bookings; the campus field mapping (Table in "
    "features.py) is an assumption that must be checked on real CSC-305 booking history.",
    "The audit demo schedule is synthetic; its booking details are random, so the no-show risk "
    "there cannot match the ghost verdicts.",
    "No-show predictions are uncertain (AUC 0.77) and drift over time; they should trigger "
    "friendly reminders, never automatic penalties.",
    "Energy waste uses an assumed 1.5 kW per room."])

h1("11. Conclusion")
p("We built a complete, tested AI application that answers two questions a booking system "
  "cannot: <i>will this booking be used?</i> and <i>was it used?</i>. The occupancy detector is "
  "highly accurate on unseen days (F1 0.97–0.98), and the no-show predictor ranks risk usefully "
  "while being honest about what transfers from hotels to campus. Together they turn the CSC-305 "
  "booking app into a tool that frees study space for students and reduces wasted energy. Next "
  "steps: install sensors in a pilot room, collect a few weeks of labelled campus data, retrain "
  "the no-show model on real campus bookings, and connect the audit to the booking database.")

h1("12. References")
for r in [
    "Candanedo, L. M., & Feldheim, V. (2016). Accurate occupancy detection of an office room from "
    "light, temperature, humidity and CO2 measurements using statistical learning models. "
    "<i>Energy and Buildings</i>, 112, 28–39. Dataset: UCI ML Repository, "
    "https://archive.ics.uci.edu/dataset/357/occupancy+detection (CC BY 4.0).",
    "Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. "
    "<i>Data in Brief</i>, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126. Kaggle: "
    "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand (CC BY 4.0).",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. <i>JMLR</i>, 12, "
    "2825–2830.",
    "Streamlit documentation, https://docs.streamlit.io.",
    "Team 2 (2026). Smart University Resource Optimizer, CSC-305 project, "
    "https://github.com/HassanAH02/CSC-305."]:
    story.append(Paragraph(r, B, bulletText="•"))

h1("13. Individual contributions")
p("Roles as agreed by team vote.")
table([["Member", "Contribution"],
       ["Hassan Adnan ALHashim", "Team lead · report · AI usage report · slides and presentation"],
       ["Anas Almaghshi", "Data loading, validation and cleaning (data_io.py, cleaning.py)"],
       ["Mishary Al-Khalb", "Occupancy detector: features, training, evaluation (models.py)"],
       ["Hilan Alajmi", "No-show predictor: campus mapping, training, evaluation"],
       ["Turki Al Sugair", "Streamlit app, ghost-booking audit page and testing (app.py, tests/)"],
       ["Salman Al Safwan", "Exploration and visualizations (eda.py), report figures"]], [5, 11.5])
p("Generative AI assistance (Claude Code) was used; see docs/AI_Usage_Report.md.")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#718096"))
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, "Ghost Booking Detector · ARTI303 · Team 2")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


out = ROOT / "docs" / "ARTI303_Project_Report.pdf"
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="Ghost Booking Detector - ARTI303 Project Report",
                  author="Team 2").build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", out)

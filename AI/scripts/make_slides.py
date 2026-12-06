"""Build docs/ARTI303_Presentation.pptx from outputs/summary.json and docs/figures/."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
S = json.loads((ROOT / "outputs" / "summary.json").read_text())
om = S["occupancy"]["test_metrics"]
nm = S["noshow"]["test_metrics"]["recent_bookings"]
NAVY, BLUE, GREY, WHITE = (RGBColor(0x1A, 0x36, 0x5D), RGBColor(0x2B, 0x6C, 0xB0),
                           RGBColor(0x4A, 0x55, 0x68), RGBColor(0xFF, 0xFF, 0xFF))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=18, color=GREY, bold_first=False, bullet=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = ("• " if bullet else "") + line
        para.font.size = Pt(size)
        para.font.color.rgb = color
        para.font.bold = bold_first and i == 0
        para.space_after = Pt(8)
    return tb


def slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    text(s, 0.5, 0.18, 12.3, 0.8, [title], 30, WHITE, True)
    if subtitle:
        text(s, 0.5, 1.2, 12.3, 0.5, [subtitle], 15, BLUE)
    text(s, 0.5, 7.0, 12.3, 0.4, ["Ghost Booking Detector · ARTI303 · Team 2"], 10)
    return s


def pic(s, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kw)


def table(s, rows, x, y, w, col_w=None, size=13):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                             Inches(0.4 * len(rows)))
    t = shp.table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j)
            c.text = str(v)
            for para in c.text_frame.paragraphs:
                para.font.size = Pt(size)
                para.font.bold = i == 0
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)


# 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
text(s, 0.8, 1.8, 11.5, 1.2, ["Ghost Booking Detector"], 54, WHITE, True)
text(s, 0.8, 3.0, 11.5, 0.8, ["AI for Smart Campus Learning Spaces"], 28,
     RGBColor(0xBE, 0xE3, 0xF8))
text(s, 0.8, 4.2, 11.5, 1.8, ["ARTI303 Final Project · AI for Education · Group 5MA2 · Team 2",
                              "Hassan Adnan ALHashim · Anas Almaghshi · Mishary Al-Khalb · "
                              "Hilan Alajmi · Turki Al Sugair · Salman Al Safwan"], 16, WHITE)

# 2 problem
s = slide("The problem: booked, but empty")
text(s, 0.6, 1.5, 6.4, 5, [
    "Students can't find a free study room at busy hours",
    "Yet many booked rooms stay empty: the person never came",
    "These ghost bookings block other students and waste lights + AC",
    "Our CSC-305 booking app knows a room is reserved, not whether it is used",
    "Users: booking office / facilities, and students"], 20, bullet=True)
table(s, [["Existing solution", "Gap"],
          ["Booking systems (CSC-305, LibCal)", "No idea of real use"],
          ["Check-in buttons / QR", "Students forget; hardware per door"],
          ["Cameras / Wi-Fi counters", "Costly, privacy concerns"],
          ["Ours", "Predict before + detect after, cheap sensors, no cameras"]],
      7.3, 1.6, 5.5, [2.6, 2.9], 13)

# 3 solution
s = slide("Our solution: two AI models working together")
pic(s, "architecture.png", 0.6, 1.4, w=8.3)
text(s, 9.1, 1.6, 3.9, 5, [
    "Before: No-show predictor gives each booking a risk 0-1 → reminder or early release",
    "After: Occupancy detector reads CO2, light, temperature, humidity every minute",
    "Audit: used / ghost / unbooked use + wasted kWh"], 17, bullet=True)

# 4 data
s = slide("Data sources (public, CC BY 4.0)")
table(s, [["", "Occupancy Detection (UCI)", "Hotel Booking Demand (Kaggle)"],
          ["Size", "20,560 one-minute readings", "119,390 bookings"],
          ["Label", "Room occupied 0/1", "Booking not used (cancel / no-show)"],
          ["Used for", "Occupancy detector", "No-show predictor"],
          ["Limitation", "One office, Feb 2015", "Hotels as proxy for study rooms"]],
      0.6, 1.6, 12.1, [2.2, 4.9, 5.0], 15)
text(s, 0.6, 4.2, 12, 2.5, [
    "Why hotels? No public study-room booking data with outcomes exists; we keep only fields "
    "that campus bookings also have",
    "No personal data; the demo campus schedule is synthetic and labelled as such"], 17,
     bullet=True)

# 5 workflow
s = slide("Data workflow", "Load → Validate → Clean → Explore → Visualize → Transform → Export → "
          "Summary")
text(s, 0.6, 1.8, 6.3, 5, [
    "Validate: columns, types, physical ranges, duplicates, time order",
    "Clean sensors: impossible values → time interpolation",
    "Clean bookings: removed 825 invalid rows and 5 leakage columns",
    "Also removed deposit type and sales channel: they don't exist on campus",
    "Transform: CO2 trend, 5-min rolling light/CO2; scaling + one-hot",
    "Export: cleaned CSV + summary.json; downloads in the app"], 16, bullet=True)
pic(s, "occ_distributions.png", 6.9, 1.9, w=6.1)
pic(s, "ns_by_lead_time.png", 7.6, 3.9, w=4.8)

# 6 occupancy
s = slide("Occupancy detector: is anybody in the room?",
          f"Selected: {S['occupancy']['selected_model']} (best of 4, leave-days-out CV)")
table(s, [["Test set", "Accuracy", "F1", "ROC AUC"],
          ["Week 1, door closed", f"{om['door_closed']['accuracy']:.3f}",
           f"{om['door_closed']['f1']:.3f}", f"{om['door_closed']['roc_auc']:.3f}"],
          ["Week 2, door open", f"{om['door_open']['accuracy']:.3f}",
           f"{om['door_open']['f1']:.3f}", f"{om['door_open']['roc_auc']:.3f}"]],
      0.6, 1.8, 6.2, [2.6, 1.2, 1.2, 1.2], 15)
pic(s, "occ_model_comparison.png", 0.6, 3.3, w=6.0)
pic(s, "occ_timeline.png", 6.9, 1.8, w=6.1)
pic(s, "occ_importance.png", 7.6, 3.9, w=4.6)

# 7 no-show
s = slide("No-show predictor: will this booking be used?",
          f"Selected: {S['noshow']['selected_model']} · trained on older bookings, tested on "
          f"the newest {S['noshow']['test_rows']:,}")
table(s, [["Metric", "Value"], ["ROC AUC", f"{nm['roc_auc']:.3f}"],
          ["Recall (unused bookings caught)", f"{nm['recall']:.0%}"],
          ["Precision", f"{nm['precision']:.0%}"], ["F1", f"{nm['f1']:.3f}"]],
      0.6, 1.8, 5.2, [3.6, 1.6], 15)
text(s, 0.6, 4.1, 5.6, 2.8, [
    "Top signals: equipment requests, lead time, user type",
    "Repeat users skip far less (16 % vs 38 %)",
    "Good for reminders, not for penalties"], 16, bullet=True)
pic(s, "ns_importance.png", 6.5, 1.8, h=5.0)

# 8 audit
s = slide("Ghost booking audit (live demo)", "Real week of sensor data + synthetic schedule of "
          "21 study-room bookings")
pic(s, "shot_05_audit.png", 0.6, 1.8, h=5.1)
text(s, 8.2, 1.9, 4.8, 5, ["10 bookings used", "11 ghost bookings",
                           "16.5 kWh wasted", "4.3 h of unbooked use",
                           "Demo: streamlit run app.py"], 20, bullet=True)

# 9 app
s = slide("Streamlit app: 6 pages")
pic(s, "shot_02_data_workflow.png", 0.5, 1.4, w=6.1)
pic(s, "shot_04_noshow.png", 6.8, 1.4, w=6.1)
text(s, 0.6, 5.7, 12, 1.2, [
    "Upload CSV or use samples · every workflow step visible · downloads · invalid files give "
    "a clear message · 30 automated tests including every page"], 15)

# 10 limitations
s = slide("Limitations and ethics")
text(s, 0.6, 1.5, 12, 5.3, [
    "Occupancy data from one office: re-validate with a few days of campus data",
    "Light dominates: lights left on in an empty room fool the model",
    "Hotel bookings are a proxy; campus mapping must be checked on real CSC-305 history",
    "No-show risk is uncertain (AUC 0.77) and drifts: retrain each term",
    "No cameras, no personal data; predictions trigger reminders, never penalties",
    "Energy figure assumes 1.5 kW per room (configurable)"], 19, bullet=True)

# 11 team
s = slide("Team contributions", "Suggested split: edit before presenting")
table(s, [["Member", "Contribution"],
          ["Hassan Adnan ALHashim", "Lead, problem definition, CSC-305 integration, demo"],
          ["Anas Almaghshi", "Loading and validation, dataset licenses"],
          ["Mishary Al-Khalb", "Cleaning and feature engineering"],
          ["Hilan Alajmi", "Exploration and visualizations"],
          ["Turki Al Sugair", "Models, evaluation, ghost-booking audit"],
          ["Salman Al Safwan", "Streamlit app, tests, presentation"]],
      0.6, 1.8, 12, [4, 8], 16)

# 12 thanks
s = slide("Conclusion")
text(s, 0.6, 1.6, 12, 4.5, [
    "We answer two questions a booking system can't: will it be used? was it used?",
    f"Occupancy detector F1 {om['door_closed']['f1']:.2f}–{om['door_open']['f1']:.2f} on unseen "
    "days; no-show ranking AUC 0.77",
    "Next: pilot sensor in one study room, retrain on real campus bookings, connect to CSC-305",
    "Code: github.com/HassanAH02/ARTI (AI folder) · Questions?"], 20, bullet=True)

out = ROOT / "docs" / "ARTI303_Presentation.pptx"
prs.save(out)
print("wrote", out)

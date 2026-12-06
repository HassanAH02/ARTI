"""Build the animated HTML presentation docs/presentation/index.html (one self-contained file).

    python scripts/make_html_slides.py
Open the file in any browser. Keys: → / Space next, ← back, F full screen, O overview,
N speaker notes, Home/End first/last.
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from campus_ai.config import load_config  # noqa: E402
from campus_ai.data_io import load_occupancy  # noqa: E402
from campus_ai.ghost import audit  # noqa: E402
from campus_ai.models import load_model  # noqa: E402

S = json.loads((ROOT / "outputs" / "summary.json").read_text())
FIG = ROOT / "docs" / "figures"


def img(name):
    return "data:image/png;base64," + base64.b64encode((FIG / name).read_bytes()).decode()


# ---- audit data for the animated timeline
cfg = load_config()
occ_m = load_model(ROOT / "outputs" / "occupancy_model.joblib")
ns_m = load_model(ROOT / "outputs" / "noshow_model.joblib")
sched = pd.read_csv(ROOT / "data" / "sample" / "campus_bookings_demo.csv")
reads = load_occupancy(ROOT / "data" / "sample" / "sensor_readings_unlabelled.csv")
res, unb, scored, totals = audit(sched, reads, occ_m, ns_m, cfg)
t0 = scored["date"].min()
span = (scored["date"].max() - t0).total_seconds()
occ10 = scored.set_index("date")["pred_occupied"].resample("10min").mean().fillna(0)
data = {
    "occ": [[round((t - t0).total_seconds() / span, 5), round(float(v), 2)]
            for t, v in occ10.items()],
    "bookings": [{"id": r.booking_id, "a": round((r.start - t0).total_seconds() / span, 5),
                  "b": round((r.end - t0).total_seconds() / span, 5), "v": r.verdict,
                  "risk": float(r.noshow_risk), "when": r.start.strftime("%a %H:%M")}
                 for r in res.itertuples()],
    "days": [{"x": round((d - t0).total_seconds() / span, 5), "label": d.strftime("%a %d %b")}
             for d in pd.date_range(t0.normalize() + pd.Timedelta(days=1),
                                    scored["date"].max(), freq="D")],
    "totals": totals,
    "occ_cmp": S["occupancy"]["comparison"],
    "ns_cmp": S["noshow"]["comparison"],
    "occ_imp": S["occupancy"]["importance"],
    "ns_imp": S["noshow"]["importance"],
    "om": S["occupancy"]["test_metrics"],
    "nm": S["noshow"]["test_metrics"]["recent_bookings"],
    "lead": None,
}
book = pd.read_csv(ROOT / "outputs" / "exports" / "bookings_clean.csv.gz")
bins = [-1, 0, 7, 30, 90, 180, 365, 10_000]
labels = ["same day", "1-7", "8-30", "31-90", "91-180", "181-365", ">365"]
rate = book.groupby(pd.cut(book["lead_time"], bins=bins, labels=labels),
                    observed=False)["is_canceled"].mean()
data["lead"] = [[k, round(float(v), 3)] for k, v in rate.items()]

html = (Path(__file__).with_name("slides_template.html").read_text(encoding="utf-8")
        .replace("/*__DATA__*/null", json.dumps(data))
        .replace("__IMG_TIMELINE__", img("occ_timeline.png"))
        .replace("__IMG_SHOT_WORKFLOW__", img("shot_02_data_workflow.png"))
        .replace("__IMG_SHOT_NOSHOW__", img("shot_04_noshow.png"))
        .replace("__IMG_SHOT_AUDIT__", img("shot_05_audit.png"))
        .replace("__IMG_SHOT_OVERVIEW__", img("shot_01_overview.png")))
out = ROOT / "docs" / "presentation" / "index.html"
out.write_text(html, encoding="utf-8")
print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")

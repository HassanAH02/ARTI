"""Run the full data + AI workflow and write models, metrics, exports and figures.

    python scripts/run_pipeline.py [--config config.yaml] [--no-figures]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campus_ai.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    s = run(a.config, make_figures=not a.no_figures)
    print("\nOccupancy:", s["occupancy"]["selected_model"], s["occupancy"]["test_metrics"])
    print("No-show:  ", s["noshow"]["selected_model"], s["noshow"]["test_metrics"])

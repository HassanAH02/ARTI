import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from campus_ai.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def sample_dir():
    return ROOT / "data" / "sample"


@pytest.fixture(scope="session")
def trained(cfg):
    """Train both models once (on a booking subsample) for the tests that need them."""
    from campus_ai import models
    from campus_ai.pipeline import load_clean_bookings, load_clean_occupancy

    occ = load_clean_occupancy(cfg)
    occ_model, _ = models.train_occupancy(occ["train"], {"door_open": occ["door_open"]}, cfg)
    small = dict(cfg, noshow=dict(cfg["noshow"], sample_rows=15000))
    book, _ = load_clean_bookings(small)
    ns_model, _ = models.train_noshow(book, small)
    return occ_model, ns_model

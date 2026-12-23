"""Locate the shared proposed implementation from the existing NDTVS folder."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROPOSED = HERE.parents[1] / "proposed"

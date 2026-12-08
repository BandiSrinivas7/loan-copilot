"""Paths and shared constants. Everything dataset-specific lives in app/profiles.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
POLICIES = ROOT / "policies"
SAMPLES = ROOT / "samples"
DATASETS = ROOT / "datasets"
ANNUAL_RATE = 0.13  # assumed interest rate for the proposed EMI (bank_docs profile only)

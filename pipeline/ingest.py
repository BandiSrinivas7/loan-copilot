"""Load and validate training data for a profile."""
import hashlib

import numpy as np
import pandas as pd

from app.profiles import DataError  # noqa: F401  (re-exported)


def validate(profile, df: pd.DataFrame, min_rows: int = 2000) -> dict:
    missing = [c for c in profile.required if c not in df.columns]
    if missing:
        raise DataError(f"Missing columns: {missing}")
    problems = []
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows, need {min_rows}")
    if df[profile.required].isna().any().any():
        problems.append("missing values in required columns")
    if df.applicant_id.duplicated().any():
        problems.append("duplicate applicant_id")
    for col, (lo, hi) in profile.ranges.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"{col} is not numeric")
        elif not df[col].dropna().between(lo, hi).all():
            problems.append(f"{col} outside [{lo}, {hi}]")
    for col, allowed in profile.categories.items():
        unknown = set(df[col].dropna().unique()) - allowed
        if unknown:
            problems.append(f"{col} has unexpected values {sorted(unknown)[:5]}")
    t = profile.target
    if not set(df[t].dropna().unique()) <= {0, 1}:
        problems.append(f"{t} must be 0 or 1")
    elif not 0.01 <= df[t].mean() <= 0.6:
        problems.append(f"default rate {df[t].mean():.1%} is implausible")
    if problems:
        raise DataError("; ".join(problems))
    return {"rows": len(df), "default_rate": round(float(df[t].mean()), 4)}


def load(profile, csv: str | None = None, rows: int = 20000, demo: bool = False):
    """Return (engineered frame, source label). Never silently falls back to made-up data
    for a profile that expects a real file."""
    if csv:
        df, source = profile.read_csv(csv), str(csv)
    elif not demo and profile.default_csv and profile.default_csv.exists():
        df, source = profile.read_csv(profile.default_csv), str(profile.default_csv)
    elif demo or profile.demo_by_default:
        df, source = profile.demo(rows), "demo"
    else:
        raise DataError(f"No data set found. Put the file at {profile.default_csv}, pass --csv PATH, "
                        "or use --demo for a synthetic stand-in (for testing only).")
    validate(profile, df)
    return profile.engineer_frame(df), source


def split(df: pd.DataFrame):
    """60/20/20 by hash of applicant_id, so a row never moves between sets across retrains."""
    bucket = np.array([int(hashlib.sha256(str(i).encode()).hexdigest()[:8], 16) % 100
                       for i in df.applicant_id])
    return df[bucket < 60], df[(bucket >= 60) & (bucket < 80)], df[bucket >= 80]

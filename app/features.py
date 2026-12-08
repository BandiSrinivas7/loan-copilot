"""Feature engineering shared by training and inference (avoids train/serve skew)."""
from .config import ANNUAL_RATE


def emi(amount: float, months: int, annual_rate: float = ANNUAL_RATE) -> float:
    r = annual_rate / 12
    return amount * r * (1 + r) ** months / ((1 + r) ** months - 1)


def add_features(row: dict) -> dict:
    out = dict(row)
    new_emi = emi(row["loan_amount"], row["tenure_months"])
    out["foir"] = (row["existing_emi"] + new_emi) / row["monthly_income"]
    out["loan_to_income"] = row["loan_amount"] / (row["monthly_income"] * 12)
    return out

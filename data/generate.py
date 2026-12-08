"""Generate a SYNTHETIC loan book. No real customer data is used anywhere."""
import numpy as np
import pandas as pd

from app.features import add_features, emi


def generate(n: int = 20000, seed: int = 42, shift: float = 0.0) -> pd.DataFrame:
    """shift > 0 simulates a weaker economy (used to demonstrate drift detection)."""
    rng = np.random.default_rng(seed)
    income = np.clip(rng.lognormal(10.8, 0.5, n) * (1 - 0.25 * shift), 15000, 600000)
    score = np.clip(rng.normal(720 - 50 * shift, 65, n), 300, 900)
    df = pd.DataFrame({
        "age": rng.integers(21, 61, n),
        "monthly_income": income.round(),
        "employment_years": np.clip(rng.gamma(2.0, 2.5, n), 0, 35).round(1),
        "credit_score": score.round(),
        "existing_emi": (income * rng.beta(1.5, 7, n)).round(),
        "tenure_months": rng.choice([12, 24, 36, 48, 60], n),
        "bounced_payments": rng.poisson(np.clip((750 - score) / 90, 0.05, None)),
        "avg_bank_balance": (income * rng.gamma(2.0, 0.4, n)).round(),
        "gender": rng.choice(["female", "male"], n, p=[0.35, 0.65]),
        "region": rng.choice(["urban", "semi_urban", "rural"], n, p=[0.55, 0.28, 0.17]),
    })
    # size each loan from the share of income its EMI takes (typically about a quarter)
    per_rupee = emi(1.0, df.tenure_months.to_numpy())
    df["loan_amount"] = np.clip(income * rng.gamma(3.0, 0.08, n) / per_rupee, 50000, 5000000).round(-3)
    df = pd.DataFrame([add_features(r) for r in df.to_dict("records")])
    logit = (
        -2.7
        - 0.011 * (df.credit_score - 720)
        + 3.2 * (df.foir - 0.40).clip(-0.4, 1.5)
        + 0.38 * df.bounced_payments
        - 0.07 * df.employment_years
        - 0.45 * np.log(df.avg_bank_balance / df.monthly_income + 0.1)
        + 0.18 * df.loan_to_income
        + 0.5 * shift
        + rng.normal(0, 0.35, n)
    )
    df["true_pd"] = 1 / (1 + np.exp(-logit))  # known only because data is synthetic
    df["defaulted"] = rng.binomial(1, df.true_pd)
    df.insert(0, "applicant_id", [f"S{seed}-{i:07d}" for i in range(n)])
    return df

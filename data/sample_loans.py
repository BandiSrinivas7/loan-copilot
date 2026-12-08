"""A SYNTHETIC stand-in with exactly the columns of the Kaggle file Loan_default.csv.

It exists so tests, CI and quick demos run without the real file. Relationships are loosely
modelled on what the real file shows and are NOT a substitute for it; results on this data say
nothing about real-world performance.
"""
import numpy as np
import pandas as pd


def generate_kaggle_like(n: int = 20000, seed: int = 11, target_rate: float = 0.116) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yn = lambda p: np.where(rng.random(n) < p, "Yes", "No")
    df = pd.DataFrame({
        "LoanID": [f"D{seed}-{i:08d}" for i in range(n)],
        "Age": rng.integers(18, 70, n),
        "Income": rng.integers(15000, 150000, n),
        "LoanAmount": rng.integers(5000, 250000, n),
        "CreditScore": rng.integers(300, 850, n),
        "MonthsEmployed": rng.integers(0, 120, n),
        "NumCreditLines": rng.integers(1, 5, n),
        "InterestRate": rng.uniform(2, 25, n).round(2),
        "LoanTerm": rng.choice([12, 24, 36, 48, 60], n),
        "DTIRatio": rng.uniform(0.1, 0.9, n).round(2),
        "Education": rng.choice(["High School", "Bachelor's", "Master's", "PhD"], n),
        "EmploymentType": rng.choice(["Full-time", "Part-time", "Self-employed", "Unemployed"], n),
        "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n),
        "HasMortgage": yn(0.5), "HasDependents": yn(0.5),
        "LoanPurpose": rng.choice(["Home", "Auto", "Education", "Business", "Other"], n),
        "HasCoSigner": yn(0.5)})
    emp = df.EmploymentType.map({"Full-time": 0.0, "Part-time": 0.35, "Self-employed": 0.3, "Unemployed": 0.55})
    logit = (-0.031 * (df.Age - 43) + 0.052 * (df.InterestRate - 13.5)
             + 0.5 * np.log(df.LoanAmount / df.Income / 1.6) - 0.012 * (df.MonthsEmployed - 60)
             - 0.0008 * (df.CreditScore - 575) + 0.4 * (df.DTIRatio - 0.5) + 0.12 * (df.NumCreditLines - 2.5)
             - 0.3 * (df.HasCoSigner == "Yes") - 0.2 * (df.HasDependents == "Yes")
             - 0.15 * (df.HasMortgage == "Yes") - 0.15 * (df.LoanPurpose == "Home") + emp
             + rng.normal(0, 0.3, n)).to_numpy()
    lo, hi = -10.0, 10.0
    for _ in range(40):  # find the intercept that gives the target default rate
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(logit + mid)))).mean() < target_rate else (lo, mid)
    df["Default"] = rng.binomial(1, 1 / (1 + np.exp(-(logit + mid))))
    return df

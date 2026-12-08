"""Model profiles: everything that differs between the two supported data sets.

bank_docs     applicants described by salary slip, bank statement and KYC (synthetic data)
loan_default  the Kaggle "Loan Default Prediction" file (Loan_default.csv), entered through a form

Pick one per deployment with MODEL_PROFILE (default loan_default). Each profile has its own
model registry, so switching never mixes models.
"""
import os
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from . import rules
from .config import DATASETS
from .features import add_features, emi


class DataError(ValueError):
    pass


# --------------------------------------------------------------------------- bank_docs
class BankDocsApplicant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    loan_amount: float = Field(ge=10000, le=10_000_000)
    tenure_months: int = Field(ge=6, le=84)
    credit_score: int = Field(ge=300, le=900)
    age: int = Field(ge=18, le=100)
    monthly_income: float = Field(gt=0, le=1e7)
    employment_years: float = Field(ge=0, le=60)
    existing_emi: float = Field(ge=0, le=1e7)
    bounced_payments: int = Field(ge=0, le=200)
    avg_bank_balance: float = Field(ge=0, le=1e9)


def _bank_frame(df: pd.DataFrame) -> pd.DataFrame:
    new = emi(df.loan_amount, df.tenure_months)
    return df.assign(foir=(df.existing_emi + new) / df.monthly_income,
                     loan_to_income=df.loan_amount / (df.monthly_income * 12))


def _bank_read(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"applicant_id": str})


def _bank_demo(rows: int) -> pd.DataFrame:
    from data.generate import generate
    return generate(rows)


def _bank_scenarios(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    from data.generate import generate
    return {"same_population": generate(4000, seed=7), "stressed_economy": generate(4000, seed=8, shift=1.0)}


BANK_RANGES = {"age": (18, 100), "monthly_income": (1000, 1e7), "employment_years": (0, 60),
               "credit_score": (300, 900), "existing_emi": (0, 1e7), "loan_amount": (1000, 1e8),
               "tenure_months": (1, 360), "bounced_payments": (0, 200), "avg_bank_balance": (0, 1e9)}


def _bank_memo(a: dict, h: dict) -> list:
    return [f"Request: INR {a['loan_amount']:,.0f} over {a['tenure_months']} months",
            f"Net monthly income INR {a['monthly_income']:,.0f}; credit score {a['credit_score']}; "
            f"FOIR {h['foir']:.0%}"]


BANK_DOCS = dict(
    name="bank_docs", title="Bank documents (synthetic data)",
    inputs=["age", "monthly_income", "employment_years", "existing_emi", "bounced_payments",
            "avg_bank_balance", "loan_amount", "tenure_months", "credit_score"],
    features=["monthly_income", "employment_years", "credit_score", "existing_emi", "loan_amount",
              "tenure_months", "bounced_payments", "avg_bank_balance", "foir", "loan_to_income"],
    monotone={"credit_score": -1, "bounced_payments": 1, "foir": 1, "employment_years": -1,
              "avg_bank_balance": -1, "loan_to_income": 1},
    log_features=frozenset({"monthly_income", "existing_emi", "loan_amount", "avg_bank_balance"}),
    protected=["gender", "region"], target="defaulted", pd_low=0.10, pd_high=0.25,
    gates={"min_auc": 0.74, "max_ece": 0.025, "min_disparate_impact": 0.80, "max_p95_ms": 20.0,
           "max_auc_drop_vs_champion": 0.005},
    policy_file="personal_loan_policy.md",
    clauses={"human": "LP-5.1", "override": "LP-5.2", "band": "LP-4.1"},
    labels={"foir": "Fixed obligation to income ratio", "loan_to_income": "Loan to annual income"},
    input_model=BankDocsApplicant, form_fields=[],
    engineer=add_features, engineer_frame=_bank_frame, headline=lambda r: {
        "foir": round(r["foir"], 3), "loan_to_income": round(r["loan_to_income"], 2)},
    rules=rules.bank_docs, memo_lines=_bank_memo,
    neutral_checks={"name_match": True, "salary_gap": 0.0, "statement_months": 6},
    read_csv=_bank_read, demo=_bank_demo, scenarios=_bank_scenarios, default_csv=None, demo_by_default=True,
    ranges=BANK_RANGES, categories={},
    required=["applicant_id", *BANK_RANGES, "gender", "region", "defaulted"],
    ablation=[], currency="INR",
    notes=["All data is synthetic.", "Gender, region and age are not model inputs."],
)

# ------------------------------------------------------------------------ loan_default
EMPLOYMENT = ["full_time", "part_time", "self_employed", "unemployed"]
PURPOSE = ["auto", "business", "education", "home", "other"]
EMP_COLS = {"part_time": "emp_part_time", "self_employed": "emp_self_employed", "unemployed": "emp_unemployed"}
PURPOSE_COLS = {"business": "purpose_business", "education": "purpose_education",
                "home": "purpose_home", "other": "purpose_other"}  # base categories: full_time, auto


class LoanForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: str = Field(default="Applicant", max_length=80)
    age: int = Field(ge=18, le=100)
    annual_income: float = Field(ge=1000, le=1e8)
    loan_amount: float = Field(ge=100, le=1e8)
    tenure_months: int = Field(ge=1, le=360)
    credit_score: int = Field(ge=300, le=900)
    employment_years: float = Field(ge=0, le=60)
    dti_ratio: float = Field(ge=0, le=5)
    num_credit_lines: int = Field(ge=0, le=50)
    has_mortgage: bool
    has_dependents: bool
    has_cosigner: bool
    employment_type: Literal["full_time", "part_time", "self_employed", "unemployed"]
    loan_purpose: Literal["auto", "business", "education", "home", "other"]


def _loan_engineer(r: dict) -> dict:
    out = dict(r)
    out["loan_to_income"] = r["loan_amount"] / r["annual_income"]
    for k in ("has_mortgage", "has_dependents", "has_cosigner"):
        out[k] = float(bool(r[k]))
    for k, col in EMP_COLS.items():
        out[col] = 1.0 if r["employment_type"] == k else 0.0
    for k, col in PURPOSE_COLS.items():
        out[col] = 1.0 if r["loan_purpose"] == k else 0.0
    return out


def _loan_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.assign(loan_to_income=df.loan_amount / df.annual_income)
    for k in ("has_mortgage", "has_dependents", "has_cosigner"):
        out[k] = out[k].astype(float)
    for k, col in EMP_COLS.items():
        out[col] = (df.employment_type == k).astype(float)
    for k, col in PURPOSE_COLS.items():
        out[col] = (df.loan_purpose == k).astype(float)
    return out


KAGGLE_COLUMNS = ["LoanID", "Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed", "NumCreditLines",
                  "InterestRate", "LoanTerm", "DTIRatio", "Education", "EmploymentType", "MaritalStatus",
                  "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner", "Default"]


def _snake(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.lower().str.replace("'", "", regex=False)
            .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))


def from_kaggle(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert the Kaggle file's layout into this project's column names and units."""
    missing = [c for c in KAGGLE_COLUMNS if c not in raw.columns]
    if missing:
        raise DataError(f"Not the Kaggle Loan_default.csv layout; missing columns: {missing}")
    yes_no = lambda s: _snake(s).map({"yes": 1.0, "no": 0.0, "1": 1.0, "0": 0.0})
    out = pd.DataFrame({
        "applicant_id": raw.LoanID.astype(str),
        "age": raw.Age, "annual_income": raw.Income.astype(float), "loan_amount": raw.LoanAmount.astype(float),
        "credit_score": raw.CreditScore, "employment_years": raw.MonthsEmployed / 12,
        "tenure_months": raw.LoanTerm, "dti_ratio": raw.DTIRatio, "num_credit_lines": raw.NumCreditLines,
        "has_mortgage": yes_no(raw.HasMortgage), "has_dependents": yes_no(raw.HasDependents),
        "has_cosigner": yes_no(raw.HasCoSigner),
        "employment_type": _snake(raw.EmploymentType), "loan_purpose": _snake(raw.LoanPurpose),
        # kept for fairness testing and the ablation report only; never model inputs
        "marital_status": _snake(raw.MaritalStatus), "education": _snake(raw.Education),
        "interest_rate": raw.InterestRate, "defaulted": raw.Default})
    out["age_band"] = pd.cut(out.age, [0, 29, 44, 59, 1000], labels=["18-29", "30-44", "45-59", "60+"]).astype(str)
    return out


def _loan_read(path) -> pd.DataFrame:
    return from_kaggle(pd.read_csv(path))


def _loan_demo(rows: int) -> pd.DataFrame:
    from data.sample_loans import generate_kaggle_like
    return from_kaggle(generate_kaggle_like(rows))


def _loan_scenarios(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    base = test.sample(min(4000, len(test)), random_state=3)
    stressed = base.assign(annual_income=base.annual_income * 0.75,
                           credit_score=(base.credit_score - 50).clip(lower=300),
                           dti_ratio=(base.dti_ratio + 0.15).clip(upper=0.9))
    return {"same_population": base, "stressed_portfolio": _loan_frame(stressed)}


def _loan_memo(a: dict, h: dict) -> list:
    return [f"Request: {a['loan_amount']:,.0f} over {a['tenure_months']} months for {a['loan_purpose']} "
            f"(amounts in the data set's currency units)",
            f"Annual income {a['annual_income']:,.0f}; credit score {a['credit_score']}; "
            f"debt-to-income {h['dti_ratio']:.2f}; loan to income {h['loan_to_income']:.2f}"]


LOAN_RANGES = {"age": (18, 100), "annual_income": (1, 1e9), "loan_amount": (1, 1e9), "credit_score": (300, 900),
               "employment_years": (0, 60), "tenure_months": (1, 360), "dti_ratio": (0, 5),
               "num_credit_lines": (0, 50), "has_mortgage": (0, 1), "has_dependents": (0, 1),
               "has_cosigner": (0, 1), "interest_rate": (0, 100)}
LOAN_CATEGORIES = {"employment_type": set(EMPLOYMENT), "loan_purpose": set(PURPOSE)}

LOAN_FIELDS = [
    {"name": "reference", "label": "Applicant reference (no real names)", "type": "text", "default": "Applicant"},
    {"name": "age", "label": "Age (policy only, not a model input)", "type": "number", "default": 35,
     "min": 18, "max": 100},
    {"name": "annual_income", "label": "Annual income", "type": "number", "default": 80000, "min": 1},
    {"name": "loan_amount", "label": "Loan amount", "type": "number", "default": 100000, "min": 1},
    {"name": "tenure_months", "label": "Tenure (months)", "type": "number", "default": 36, "min": 1, "max": 360},
    {"name": "credit_score", "label": "Credit score (300-900)", "type": "number", "default": 650,
     "min": 300, "max": 900},
    {"name": "employment_years", "label": "Years employed", "type": "number", "default": 5, "min": 0, "step": 0.5},
    {"name": "dti_ratio", "label": "Debt-to-income ratio", "type": "number", "default": 0.4,
     "min": 0, "max": 5, "step": 0.01},
    {"name": "num_credit_lines", "label": "Open credit lines", "type": "number", "default": 2, "min": 0},
    {"name": "employment_type", "label": "Employment type", "type": "select", "options": EMPLOYMENT,
     "default": "full_time"},
    {"name": "loan_purpose", "label": "Loan purpose", "type": "select", "options": PURPOSE,
     "default": "other"},
    {"name": "has_mortgage", "label": "Has a mortgage", "type": "checkbox", "default": False},
    {"name": "has_dependents", "label": "Has dependents", "type": "checkbox", "default": False},
    {"name": "has_cosigner", "label": "Has a co-signer", "type": "checkbox", "default": False},
]

LOAN_DEFAULT = dict(
    name="loan_default", title="Kaggle Loan Default Prediction data",
    inputs=["age", "annual_income", "loan_amount", "tenure_months", "credit_score", "employment_years",
            "dti_ratio", "num_credit_lines", "has_mortgage", "has_dependents", "has_cosigner",
            "employment_type", "loan_purpose"],
    features=["annual_income", "loan_amount", "loan_to_income", "credit_score", "employment_years",
              "tenure_months", "dti_ratio", "num_credit_lines", "has_mortgage", "has_dependents",
              "has_cosigner", "emp_part_time", "emp_self_employed", "emp_unemployed", "purpose_business",
              "purpose_education", "purpose_home", "purpose_other"],
    monotone={"credit_score": -1, "employment_years": -1, "dti_ratio": 1, "loan_to_income": 1},
    log_features=frozenset({"annual_income", "loan_amount"}),
    protected=["age_band", "marital_status"], target="defaulted", pd_low=0.15, pd_high=0.25,
    # AUC gate is lower than bank_docs on purpose: age and interest rate are excluded (see docs/DATA_CARD.md)
    gates={"min_auc": 0.65, "max_ece": 0.025, "min_disparate_impact": 0.80, "max_p95_ms": 20.0,
           "max_auc_drop_vs_champion": 0.005},
    policy_file="loan_default_policy.md",
    clauses={"human": "LD-5.1", "override": "LD-5.2", "band": "LD-4.1"},
    labels={"annual_income": "Annual income", "loan_amount": "Loan amount", "loan_to_income": "Loan to income",
            "credit_score": "Credit score", "employment_years": "Years employed", "tenure_months": "Tenure",
            "dti_ratio": "Debt-to-income ratio", "num_credit_lines": "Open credit lines",
            "has_mortgage": "Has mortgage", "has_dependents": "Has dependents", "has_cosigner": "Has co-signer",
            "emp_part_time": "Part-time employment", "emp_self_employed": "Self-employed",
            "emp_unemployed": "Unemployed", "purpose_business": "Purpose: business",
            "purpose_education": "Purpose: education", "purpose_home": "Purpose: home",
            "purpose_other": "Purpose: other"},
    input_model=LoanForm, form_fields=LOAN_FIELDS,
    engineer=_loan_engineer, engineer_frame=_loan_frame,
    headline=lambda r: {"dti_ratio": round(r["dti_ratio"], 3), "loan_to_income": round(r["loan_to_income"], 2)},
    rules=rules.loan_default, memo_lines=_loan_memo, neutral_checks={},
    read_csv=_loan_read, demo=_loan_demo, scenarios=_loan_scenarios,
    default_csv=DATASETS / "Loan_default.csv", demo_by_default=False,
    ranges=LOAN_RANGES, categories=LOAN_CATEGORIES,
    required=["applicant_id", *LOAN_RANGES, *LOAN_CATEGORIES, "age_band", "marital_status", "defaulted"],
    ablation=["interest_rate", "age"], currency=None,
    notes=["Age, marital status, education and gender are not model inputs.",
           "Interest rate is excluded because lenders usually set it after judging risk (leakage).",
           "Amounts are in the data set's own currency units; the currency is not stated."],
)


@dataclass(frozen=True)
class Profile:
    name: str
    title: str
    inputs: list
    features: list
    monotone: dict
    log_features: frozenset
    protected: list
    target: str
    pd_low: float
    pd_high: float
    gates: dict
    policy_file: str
    clauses: dict
    labels: dict
    input_model: type
    form_fields: list
    engineer: Callable
    engineer_frame: Callable
    headline: Callable
    rules: Callable
    memo_lines: Callable
    neutral_checks: dict
    read_csv: Callable
    demo: Callable
    scenarios: Callable
    default_csv: object
    demo_by_default: bool
    ranges: dict
    categories: dict
    required: list
    ablation: list
    currency: object
    notes: list

    @property
    def log_idx(self) -> list:
        return [i for i, f in enumerate(self.features) if f in self.log_features]

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.features].to_numpy(float)


PROFILES = {p["name"]: Profile(**p) for p in (BANK_DOCS, LOAN_DEFAULT)}


def get(name: str) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Choose from {sorted(PROFILES)}")
    return PROFILES[name]


def active() -> Profile:
    """Read at call time so tests and scripts can switch profile through the environment."""
    return get(os.getenv("MODEL_PROFILE", "loan_default"))

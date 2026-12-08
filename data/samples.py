"""Create fictional sample applicants.  python -m data.samples"""
import json

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.config import SAMPLES

# bank_docs: name, age, net pay, salary credited, years, EMI, bounces, opening balance, loan, tenure, score
CASES = {
    "strong": ("Asha Verma", 34, 95000, 95000, 8.5, 6000, 0, 180000, 600000, 36, 790),
    "borderline": ("Rohan Mehta", 29, 48000, 48000, 2.0, 11000, 1, 30000, 500000, 48, 688),
    "risky": ("Kiran Patel", 42, 32000, 32000, 0.8, 14000, 5, 4000, 700000, 36, 590),
    "mismatch": ("Neha Shah", 31, 80000, 52000, 4.0, 5000, 0, 60000, 400000, 36, 742),
}

# loan_default: values in the Kaggle file's own units
LOAN_CASES = {
    "strong": dict(reference="Sample A", age=38, annual_income=120000, loan_amount=40000, tenure_months=36,
                   credit_score=760, employment_years=12, dti_ratio=0.2, num_credit_lines=1, has_mortgage=True,
                   has_dependents=True, has_cosigner=True, employment_type="full_time", loan_purpose="home"),
    "borderline": dict(reference="Sample B", age=31, annual_income=62000, loan_amount=95000, tenure_months=48,
                       credit_score=540, employment_years=2.5, dti_ratio=0.55, num_credit_lines=3,
                       has_mortgage=False, has_dependents=False, has_cosigner=False,
                       employment_type="part_time", loan_purpose="business"),
    "risky": dict(reference="Sample C", age=24, annual_income=28000, loan_amount=60000, tenure_months=60,
                  credit_score=330, employment_years=0.5, dti_ratio=0.8, num_credit_lines=4, has_mortgage=False,
                  has_dependents=False, has_cosigner=False, employment_type="unemployed", loan_purpose="other"),
    "age_limit": dict(reference="Sample D", age=66, annual_income=110000, loan_amount=40000, tenure_months=60,
                      credit_score=740, employment_years=20, dti_ratio=0.25, num_credit_lines=1,
                      has_mortgage=True, has_dependents=True, has_cosigner=True,
                      employment_type="full_time", loan_purpose="home"),
}


def _pdf(path, title, lines):
    c = canvas.Canvas(str(path), pagesize=A4)
    y = 800
    for line in [title, "FICTIONAL SAMPLE - NOT A REAL DOCUMENT", ""] + lines:
        if y < 60:
            c.showPage()
            y = 800
        c.setFont("Courier", 10)
        c.drawString(40, y, line)
        y -= 15
    c.save()


def build_bank_docs():
    for key, (name, age, net, credit, yrs, emi, bounces, bal, loan, tenure, score) in CASES.items():
        d = SAMPLES / "bank_docs" / key
        d.mkdir(parents=True, exist_ok=True)
        _pdf(d / "salary_slip.pdf", "SALARY SLIP",
             [f"Employee Name: {name}", f"Years of Service: {yrs}", f"Net Pay: INR {net:,}"])
        _pdf(d / "kyc.pdf", "KYC SUMMARY (MOCK)", [f"Full Name: {name}", f"Age: {age}"])
        lines = [f"Account Holder: {name}", "", "Date       Description      Type Amount Balance"]
        balance, left = bal, bounces
        for m in range(6, 12):
            spend = credit - emi
            rows = [("01", "SALARY CREDIT", "CR", credit, balance + credit)]
            if emi:
                rows.append(("05", "LOAN EMI DEBIT", "DR", emi, balance + credit - emi))
            if left:
                rows.append(("09", "CHEQUE BOUNCE CHARGE", "DR", 0, balance + spend))
                left -= 1
            rows.append(("25", "HOUSEHOLD SPEND", "DR", spend, balance))
            lines += [f"2026-{m:02d}-{day} {desc} {t} {amt:,} {b:,}" for day, desc, t, amt, b in rows]
        _pdf(d / "bank_statement.pdf", "BANK STATEMENT", lines)
        (d / "application.json").write_text(json.dumps(
            {"loan_amount": loan, "tenure_months": tenure, "credit_score": score}, indent=2))


def build_loan_default():
    d = SAMPLES / "loan_default"
    d.mkdir(parents=True, exist_ok=True)
    for key, body in LOAN_CASES.items():
        (d / f"{key}.json").write_text(json.dumps(body, indent=2))


def build(profile: str | None = None):
    if profile in (None, "bank_docs"):
        build_bank_docs()
    if profile in (None, "loan_default"):
        build_loan_default()
    print("Samples written to", SAMPLES)


if __name__ == "__main__":
    build()

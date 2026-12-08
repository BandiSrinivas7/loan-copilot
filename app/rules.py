"""Deterministic policy checks. Each finding cites a clause in policies/.

Both functions take (applicant, document_checks, ratios) and return a list of findings.
"""


def _collector():
    found = []

    def add(cond, clause, severity, message):
        if cond:
            found.append({"clause": clause, "severity": severity, "message": message})
    return found, add


def bank_docs(a: dict, checks: dict, h: dict) -> list:
    found, add = _collector()
    add(not 21 <= a["age"] <= 60, "LP-1.1", "decline", f"Age {a['age']} is outside 21-60")
    add(a["monthly_income"] < 20000, "LP-1.2", "decline", "Net monthly income is below INR 20,000")
    add(h["foir"] > 0.65, "LP-2.1", "decline", f"FOIR {h['foir']:.0%} is above 65%")
    add(0.50 < h["foir"] <= 0.65, "LP-2.1", "refer", f"FOIR {h['foir']:.0%} is above 50%")
    add(a["credit_score"] < 650, "LP-2.2", "decline", f"Credit score {a['credit_score']} is below 650")
    add(650 <= a["credit_score"] < 700, "LP-2.2", "refer", f"Credit score {a['credit_score']} is in 650-699")
    add(h["loan_to_income"] > 2, "LP-2.3", "refer", f"Loan is {h['loan_to_income']:.1f} times annual income")
    add(a["bounced_payments"] >= 3, "LP-3.1", "refer", f"{a['bounced_payments']} bounced payments")
    add(checks["salary_gap"] > 0.10, "LP-3.2", "refer",
        f"Salary slip and bank credit differ by {checks['salary_gap']:.0%}")
    add(not checks["name_match"], "LP-3.3", "refer", "Names do not match across documents")
    add(checks["statement_months"] < 6, "LP-3.4", "refer", f"Only {checks['statement_months']} months of statements")
    return found


def loan_default(a: dict, checks: dict, h: dict) -> list:
    found, add = _collector()
    maturity = a["age"] + a["tenure_months"] / 12
    add(a["age"] < 18, "LD-1.1", "decline", f"Age {a['age']} is below the legal minimum of 18")
    add(a["age"] >= 18 and maturity > 70, "LD-1.2", "refer",
        f"Loan would end at age {maturity:.0f}, after the limit of 70")
    add(a["annual_income"] < 20000, "LD-1.3", "refer", "Annual income is below 20,000")
    add(h["dti_ratio"] > 0.85, "LD-2.1", "refer", f"Debt-to-income ratio {h['dti_ratio']:.2f} is above 0.85")
    add(a["credit_score"] < 350, "LD-2.2", "refer", f"Credit score {a['credit_score']} is below 350")
    add(h["loan_to_income"] > 3, "LD-2.3", "refer", f"Loan is {h['loan_to_income']:.1f} times annual income")
    add(a["employment_type"] == "unemployed" and not a["has_cosigner"], "LD-3.1", "refer",
        "Unemployed applicant without a co-signer")
    return found

"""Measure policy retrieval, document extraction (bank_docs) and request latency.  python -m app.evaluate"""
import json
import statistics
import time

from data.samples import CASES, LOAN_CASES

from . import documents, model, policy, profiles, rag
from .config import ARTIFACTS, SAMPLES

QUESTIONS = {
    "bank_docs": [
        ("What is the age limit for applicants?", "LP-1.1"),
        ("Minimum salary required to apply", "LP-1.2"),
        ("When is FOIR too high?", "LP-2.1"),
        ("What credit score is declined?", "LP-2.2"),
        ("How big can the loan be compared with annual income?", "LP-2.3"),
        ("What happens if cheques bounced?", "LP-3.1"),
        ("Salary slip does not match bank statement", "LP-3.2"),
        ("Name is different on the KYC document", "LP-3.3"),
        ("How many months of bank statement are needed?", "LP-3.4"),
        ("What probability of default is high risk?", "LP-4.1"),
        ("Can the system approve a loan automatically?", "LP-5.1"),
        ("Does an officer need to give a reason to override?", "LP-5.2"),
        ("Is gender used in the model?", "LP-5.3"),
        ("Can an old person of 65 years borrow?", "LP-1.1"),
        ("Is my caste considered?", "LP-5.3"),
        ("How much existing debt is acceptable?", "LP-2.1"),
    ],
    "loan_default": [
        ("What is the minimum age to borrow?", "LD-1.1"),
        ("Can a 68 year old take a five year loan?", "LD-1.2"),
        ("What is the minimum annual income?", "LD-1.3"),
        ("When is the debt-to-income ratio too high?", "LD-2.1"),
        ("Which credit score is referred for review?", "LD-2.2"),
        ("How large can the loan be compared with income?", "LD-2.3"),
        ("What if the applicant is unemployed with no co-signer?", "LD-3.1"),
        ("What probability of default means high risk?", "LD-4.1"),
        ("Can the system approve a loan automatically?", "LD-5.1"),
        ("Does the officer need a reason to override the recommendation?", "LD-5.2"),
        ("Is marital status used in the model?", "LD-5.3"),
        ("Why is the interest rate not a model input?", "LD-5.4"),
    ],
}


def main():
    profile = profiles.active()
    qs = QUESTIONS[profile.name]
    top1 = top3 = 0
    misses = []
    for q, expected in qs:
        ids = [h["clause"] for h in rag.index().search(q)]
        top1 += ids[:1] == [expected]
        top3 += expected in ids
        if expected not in ids:
            misses.append(q)
    result = {"profile": profile.name, "retrieval_questions": len(qs),
              "retrieval_top1": round(top1 / len(qs), 3), "retrieval_top3": round(top3 / len(qs), 3),
              "retrieval_misses": misses}

    times = []
    if profile.name == "bank_docs":
        right = total = 0
        for key, c in CASES.items():
            name, age, net, credit, yrs, emi, bounces, _, loan, tenure, score = c
            d = SAMPLES / "bank_docs" / key
            start = time.perf_counter()
            info = documents.intake(d / "salary_slip.pdf", d / "bank_statement.pdf", d / "kyc.pdf")
            a = {**info["fields"], "loan_amount": loan, "tenure_months": tenure, "credit_score": score}
            r = model.score(a)
            policy.recommend(profile, a, info["checks"], r["pd"], r["ratios"])
            times.append((time.perf_counter() - start) * 1000)
            truth = {"age": age, "monthly_income": net, "employment_years": yrs,
                     "existing_emi": emi, "bounced_payments": bounces}
            for field, value in truth.items():
                total += 1
                right += abs(info["fields"][field] - value) < 0.01
        result.update(extraction_fields=total, extraction_accuracy_template_docs=round(right / total, 3))
    else:
        for body in LOAN_CASES.values():
            a = {k: v for k, v in body.items() if k != "reference"}
            start = time.perf_counter()
            r = model.score(a)
            policy.recommend(profile, a, profile.neutral_checks, r["pd"], r["ratios"])
            times.append((time.perf_counter() - start) * 1000)
    result["median_score_and_policy_ms_no_llm"] = round(statistics.median(times), 3)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / f"evaluation_{profile.name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Tests specific to the Kaggle loan-default profile."""
import json

import pandas as pd
import pytest

from app import agent, model, profiles, rag, registry, rules
from app.config import ARTIFACTS
from data.sample_loans import generate_kaggle_like
from data.samples import LOAN_CASES

P = profiles.get("loan_default")
BODY = {k: v for k, v in LOAN_CASES["strong"].items() if k != "reference"}
NO_CHECKS = {}


@pytest.fixture(autouse=True)
def loan_profile(monkeypatch):
    monkeypatch.setenv("MODEL_PROFILE", "loan_default")


def test_excluded_attributes_are_not_model_inputs():
    banned = {"age", "interest_rate", "marital_status", "education", "age_band", "gender"}
    assert not banned & set(P.features) and not banned & set(P.inputs) - {"age"}
    assert "age" in P.inputs  # policy only
    manifest = registry.manifest()
    assert manifest["profile"] == "loan_default" and not banned & set(manifest["features"])


def test_kaggle_converter_units_and_flags():
    raw = generate_kaggle_like(3000)
    out = profiles.from_kaggle(raw)
    assert (out.annual_income == raw.Income).all() and (out.loan_amount == raw.LoanAmount).all()
    assert (out.employment_years == raw.MonthsEmployed / 12).all()
    assert set(out.has_mortgage.unique()) <= {0.0, 1.0} and out.has_mortgage.eq(raw.HasMortgage.eq("Yes")).all()
    assert set(out.employment_type) == {"full_time", "part_time", "self_employed", "unemployed"}
    assert set(out.education) == {"high_school", "bachelors", "masters", "phd"}
    assert set(out.age_band) == {"18-29", "30-44", "45-59", "60+"}
    assert out.defaulted.equals(raw.Default)
    with pytest.raises(profiles.DataError, match="layout"):
        profiles.from_kaggle(raw.drop(columns=["CreditScore"]))


@pytest.mark.parametrize("sample,expected,clause", [
    ("strong", "APPROVE", None), ("borderline", "REFER", "LD-4.1"),
    ("risky", "DECLINE", "LD-4.1"), ("age_limit", "REFER", "LD-1.2")])
def test_samples_end_to_end(client, sample, expected, clause):
    r = client.post(f"/applications/sample/{sample}")
    assert r.status_code == 200, r.text
    case = r.json()
    assert case["recommendation"] == expected and case["status"] == "awaiting_review"
    assert clause is None or clause in [f["clause"] for f in case["findings"]]
    assert "LP-" not in json.dumps(case)  # never cites the other profile's policy


def test_age_limit_case_is_flagged_by_policy_not_by_the_model(client):
    case = client.post("/applications/sample/age_limit").json()
    assert case["risk"]["band"] == "low"  # model cannot see age
    assert [f["clause"] for f in case["findings"]] == ["LD-1.2"]


def test_form_validation(client):
    ok = client.post("/applications/form", json={**BODY, "reference": "REF-1"})
    assert ok.status_code == 200 and ok.json()["applicant_name"] == "REF-1"
    assert "reference" not in ok.json()["applicant"]  # free text is not stored with the inputs
    assert client.post("/applications/form", json={**BODY, "credit_score": 5000}).status_code == 422
    assert client.post("/applications/form", json={**BODY, "employment_type": "astronaut"}).status_code == 422
    assert client.post("/applications/form", json={**BODY, "surprise": 1}).status_code == 422
    assert client.post("/applications/form", json={k: v for k, v in BODY.items() if k != "age"}).status_code == 422
    assert client.post("/applications/form", json={**BODY, "has_mortgage": "maybe"}).status_code == 422
    docs = client.post("/applications", data={"loan_amount": 1, "tenure_months": 1, "credit_score": 300})
    assert docs.status_code in (409, 422)


def test_profile_endpoint_and_batch(client):
    info = client.get("/profile").json()
    assert info["name"] == "loan_default" and not info["documents"]
    assert {"strong", "borderline", "risky", "age_limit"} <= set(info["samples"])
    assert {f["name"] for f in info["fields"]} >= set(P.inputs)
    r = client.post("/score/batch", json={"applicants": [BODY, {**BODY, "credit_score": 320}]})
    assert r.status_code == 200 and r.json()["pd"][1] > r.json()["pd"][0]
    bad = client.post("/score/batch", json={"applicants": [BODY, {**BODY, "age": 3}]})
    assert bad.status_code == 422 and "applicants[1]" in bad.json()["detail"]


def test_monotonic_effects():
    pd_ = lambda **kw: model.score({**BODY, **kw})["pd"]
    assert pd_(dti_ratio=0.2) <= pd_(dti_ratio=0.5) <= pd_(dti_ratio=0.9)
    assert pd_(employment_years=15) <= pd_(employment_years=5) <= pd_(employment_years=0.5)
    assert pd_(loan_amount=20000) <= pd_(loan_amount=90000) <= pd_(loan_amount=240000)
    assert pd_(age=20) == pd_(age=65)  # age is not a model input


def test_human_decision_and_audit(client):
    cid = client.post("/applications/sample/risky").json()["case_id"]
    url = f"/cases/{cid}/decision"
    assert client.post(url, json={"officer": "A", "decision": "APPROVE"}).status_code == 422
    done = client.post(url, json={"officer": "A", "decision": "APPROVE", "reason": "Verified collateral offline"})
    assert done.status_code == 200 and done.json()["decision"]["override"]
    assert [e["event"] for e in client.get(f"/cases/{cid}/audit").json()] == ["recommendation", "decision"]
    fresh = agent.Copilot(ARTIFACTS / "loan_default")
    assert fresh.get(cid)["status"] == "decided"


def test_fairness_attributes_reported():
    fairness = json.loads((registry.version_dir() / "fairness.json").read_text())
    assert set(fairness) == {"age_band", "marital_status"}
    assert all(r["disparate_impact_ratio"] <= 1 for r in fairness.values())


def test_policy_search_uses_this_profile_only():
    hit = rag.ask("What is the minimum age to borrow?")
    assert hit["citations"][0]["clause"] == "LD-1.1"
    assert all(c["clause"].startswith("LD-") for c in hit["citations"])
    assert rag.ask("pizza recipe with pineapple")["mode"] == "none"


def test_rule_boundaries():
    h = {"dti_ratio": 0.3, "loan_to_income": 0.5}
    clauses = lambda **kw: [x["clause"] for x in rules.loan_default({**BODY, **kw}, NO_CHECKS, h)]
    assert clauses() == []
    assert clauses(age=17) == ["LD-1.1"] and clauses(age=18) == []
    assert clauses(age=65, tenure_months=60) == [] and clauses(age=66, tenure_months=60) == ["LD-1.2"]
    assert clauses(credit_score=349) == ["LD-2.2"] and clauses(credit_score=350) == []
    assert clauses(annual_income=19999) == ["LD-1.3"]
    assert clauses(employment_type="unemployed", has_cosigner=False) == ["LD-3.1"]
    assert [x["clause"] for x in rules.loan_default(BODY, NO_CHECKS, {**h, "dti_ratio": 0.86})] == ["LD-2.1"]
    assert rules.loan_default(BODY, NO_CHECKS, {**h, "dti_ratio": 0.85}) == []
    assert [x["clause"] for x in rules.loan_default(BODY, NO_CHECKS, {**h, "loan_to_income": 3.1})] == ["LD-2.3"]


def test_reference_sample_matches_features():
    ref = pd.read_csv(registry.version_dir() / "reference.csv")
    assert list(ref.columns) == P.features


def test_referral_decision_is_not_an_override(client):
    case = client.post("/applications/sample/borderline").json()
    assert case["recommendation"] == "REFER"
    done = client.post(f"/cases/{case['case_id']}/decision", json={"officer": "A", "decision": "DECLINE"})
    assert done.status_code == 200 and done.json()["decision"]["override"] is False
    agreed = client.post("/applications/sample/strong").json()
    flip = client.post(f"/cases/{agreed['case_id']}/decision", json={"officer": "A", "decision": "DECLINE"})
    assert flip.status_code == 422  # overriding an APPROVE still needs a written reason


def test_extreme_inputs_are_rejected_or_handled(client):
    assert client.post("/applications/form", json={**BODY, "annual_income": 1e-300}).status_code == 422
    assert client.post("/applications/form", json={**BODY, "loan_amount": 1e300}).status_code == 422
    extreme = client.post("/applications/form", json={**BODY, "annual_income": 1000, "loan_amount": 1e8})
    assert extreme.status_code == 200 and extreme.json()["risk"]["pd"] <= 1
    assert client.get(f"/cases/{extreme.json()['case_id']}").status_code == 200

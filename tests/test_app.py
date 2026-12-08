import json

import numpy as np
import pytest

from app import agent, documents, governance, llm, model, profiles, rag, registry, rules, security
from app.config import ARTIFACTS, SAMPLES

BANK = profiles.get("bank_docs")


@pytest.fixture(autouse=True)
def bank_docs_profile(monkeypatch):
    monkeypatch.setenv("MODEL_PROFILE", "bank_docs")


GOOD = {"age": 34, "monthly_income": 95000, "employment_years": 8, "existing_emi": 6000,
        "bounced_payments": 0, "avg_bank_balance": 180000, "loan_amount": 600000,
        "tenure_months": 36, "credit_score": 790}
CHECKS = {"name_match": True, "salary_gap": 0.0, "statement_months": 6}


def test_model_quality_and_no_protected_features():
    assert json.loads((registry.version_dir() / "metrics.json").read_text())["auc"] > 0.74
    assert not set(BANK.protected + ["age"]) & set(BANK.features)


def test_risk_is_monotonic_in_credit_score():
    pds = [model.score({**GOOD, "credit_score": s})["pd"] for s in (600, 700, 800)]
    assert pds[0] >= pds[1] >= pds[2]


@pytest.mark.parametrize("sample,expected", [("strong", "APPROVE"), ("borderline", "REFER"),
                                             ("risky", "DECLINE"), ("mismatch", "REFER")])
def test_samples_end_to_end(client, sample, expected):
    r = client.post(f"/applications/sample/{sample}")
    assert r.status_code == 200, r.text
    assert r.json()["recommendation"] == expected
    assert r.json()["status"] == "awaiting_review"


def test_human_decision_rules(client):
    cid = client.post("/applications/sample/risky").json()["case_id"]
    url = f"/cases/{cid}/decision"
    assert client.post(url, json={"officer": "A", "decision": "APPROVE"}).status_code == 422
    assert client.post(url, json={"officer": "  ", "decision": "DECLINE"}).status_code == 422
    ok = client.post(url, json={"officer": "A", "decision": "APPROVE", "reason": "Collateral verified offline"})
    assert ok.status_code == 200 and ok.json()["decision"]["override"]
    assert client.post(url, json={"officer": "A", "decision": "DECLINE"}).status_code == 409
    assert [e["event"] for e in client.get(f"/cases/{cid}/audit").json()] == ["recommendation", "decision"]


def test_case_survives_restart(client):
    cid = client.post("/applications/sample/strong").json()["case_id"]
    fresh = agent.Copilot(ARTIFACTS / "bank_docs")
    assert fresh.get(cid)["status"] == "awaiting_review"
    assert fresh.decide(cid, "B", "APPROVE")["status"] == "decided"


def test_upload_and_bad_input(client):
    d = SAMPLES / "bank_docs" / "strong"
    files = {k: (f"{k}.pdf", (d / f"{k}.pdf").read_bytes()) for k in ("salary_slip", "bank_statement", "kyc")}
    data = {"loan_amount": 600000, "tenure_months": 36, "credit_score": 790}
    assert client.post("/applications", data=data, files=files).status_code == 200
    assert client.post("/applications", data={**data, "credit_score": 5000}, files=files).status_code == 422
    assert client.post("/applications", data=data, files={**files, "kyc": ("k.exe", b"x")}).status_code == 415
    assert client.post("/applications", data=data, files={**files, "kyc": ("k.pdf", b"junk")}).status_code == 422
    assert client.get("/cases/nope").status_code == 404
    assert client.post("/applications/form", json={}).status_code == 409  # wrong intake route for this profile


KEYS = "vik:viewer:viewer-key,asha:officer:officer-key,root:admin:admin-key"


def test_roles_and_identity(client, monkeypatch):
    monkeypatch.setenv("APP_API_KEYS", KEYS)
    h = lambda k: {"X-API-Key": k}
    assert client.get("/ask?q=credit score").status_code == 401
    assert client.get("/ask?q=credit score", headers=h("viewer-key")).status_code == 200
    assert client.post("/applications/sample/strong", headers=h("viewer-key")).status_code == 403
    assert client.post("/admin/rollback", headers=h("officer-key")).status_code == 403
    cid = client.post("/applications/sample/strong", headers=h("officer-key")).json()["case_id"]
    done = client.post(f"/cases/{cid}/decision", headers=h("officer-key"),
                       json={"officer": "someone else", "decision": "APPROVE"})
    assert done.json()["decision"]["officer"] == "asha"  # identity comes from the key


def test_production_refuses_weak_config(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError):
        security.check_config()
    monkeypatch.setenv("APP_API_KEYS", "a:admin:short")
    with pytest.raises(RuntimeError):
        security.check_config()
    monkeypatch.setenv("APP_API_KEYS", "a:admin:" + "x" * 32)
    security.check_config()


def test_rate_limit(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")
    security.limiter.hits.clear()
    codes = [client.get("/ask?q=credit score").status_code for _ in range(3)]
    security.limiter.hits.clear()
    assert codes == [200, 200, 429]


def test_batch_metrics_ready(client):
    applicant = {k: GOOD[k] for k in GOOD}
    r = client.post("/score/batch", json={"applicants": [applicant, {**applicant, "credit_score": 560}]})
    assert r.status_code == 200 and r.json()["pd"][1] > r.json()["pd"][0]
    assert client.post("/score/batch", json={"applicants": []}).status_code == 422
    assert client.get("/ready").json()["status"] == "ready"
    assert "http_requests_total" in client.get("/metrics").text


def test_ocr_on_image(tmp_path):
    import shutil
    if not shutil.which("tesseract"):
        pytest.skip("tesseract not installed")
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((30, 40), "Full Name: Asha Verma\nAge: 34", fill="black",
                             font=ImageFont.load_default(size=36), spacing=20)
    img.save(tmp_path / "kyc.png")
    assert documents.parse_kyc(documents.read_text(tmp_path / "kyc.png")) == {"name": "Asha Verma", "age": 34}


def test_policy_rules_boundaries():
    clauses = lambda a, f=0.3: [x["clause"] for x in rules.bank_docs(
        {**GOOD, **a}, CHECKS, {"foir": f, "loan_to_income": 0.5})]
    assert clauses({}) == []
    assert clauses({"age": 61}) == ["LP-1.1"]
    assert clauses({"credit_score": 699}) == ["LP-2.2"]
    assert clauses({"credit_score": 700}) == []
    assert clauses({}, 0.66) == ["LP-2.1"]


def test_retrieval_and_unknown_question():
    assert rag.ask("What credit score is declined?")["citations"][0]["clause"] == "LP-2.2"
    assert rag.ask("pizza recipe with pineapple")["mode"] == "none"


def test_llm_grounding_guard():
    facts = "[LP-2.2] A credit score below 650 is declined."
    assert llm.is_grounded("Scores under 650 are declined [LP-2.2].", facts)
    assert not llm.is_grounded("Scores under 600 are declined [LP-2.2].", facts)
    assert not llm.is_grounded("Declined [LP-9.9].", facts)


def test_drift_and_audit_tamper(tmp_path):
    x = np.random.default_rng(0).normal(size=5000)
    assert governance.psi(x, x) < 0.01
    assert governance.psi(x, x + 1) > 0.25
    log = governance.AuditLog(tmp_path / "a.db")
    log.write("c", "e", {"v": 1})
    log.write("c", "e", {"v": 2})
    assert log.verify()
    log.db.execute("UPDATE audit SET payload='{}' WHERE id=1")
    assert not log.verify()

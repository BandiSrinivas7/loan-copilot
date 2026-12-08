import json

import numpy as np
import pandas as pd
import pytest

from app import agent, governance, model, policy, profiles, registry
from data.sample_loans import generate_kaggle_like
from pipeline import ingest, monitor, run, train

BOTH = ["bank_docs", "loan_default"]


@pytest.fixture(params=BOTH)
def profile(request, monkeypatch):
    monkeypatch.setenv("MODEL_PROFILE", request.param)
    return profiles.get(request.param)


def frame(profile, n=3000):
    return ingest.load(profile, None, n, demo=True)[0]


def test_validation_rejects_bad_data(profile):
    good = frame(profile)
    ingest.validate(profile, good)
    bads = [good.drop(columns="credit_score"), good.assign(credit_score=5000),
            good.assign(applicant_id="same"), good.assign(**{profile.target: 0}), good.head(10)]
    if profile.categories:
        bads.append(good.assign(employment_type="astronaut"))
    for bad in bads:
        with pytest.raises(ingest.DataError):
            ingest.validate(profile, bad)


def test_split_is_stable_and_disjoint(profile):
    df = frame(profile)
    parts = ingest.split(df)
    ids = [set(p.applicant_id) for p in parts]
    assert sum(map(len, ids)) == len(df) and not ids[0] & ids[2]
    assert set(ingest.split(df.sample(frac=1, random_state=1))[2].applicant_id) == ids[2]


def test_row_and_frame_feature_engineering_agree(profile):
    df = frame(profile, 2500).head(40)
    for _, r in df.iterrows():
        engineered = profile.engineer(r[profile.inputs].to_dict())
        for f in profile.features:
            assert engineered[f] == pytest.approx(float(r[f]), rel=1e-9, abs=1e-9)


def test_csv_input(profile, tmp_path):
    if profile.name == "bank_docs":
        from data.generate import generate
        generate(3000).drop(columns=["foir", "loan_to_income", "true_pd"]).to_csv(tmp_path / "d.csv", index=False)
    else:
        generate_kaggle_like(3000).to_csv(tmp_path / "d.csv", index=False)
    df, source = ingest.load(profile, str(tmp_path / "d.csv"))
    assert set(profile.features) <= set(df.columns) and source.endswith("d.csv")


def test_real_profile_never_invents_data(monkeypatch, tmp_path):
    p = profiles.get("loan_default")
    monkeypatch.setattr(profiles, "DATASETS", tmp_path)
    object.__setattr__(p, "default_csv", tmp_path / "missing.csv")
    try:
        with pytest.raises(ingest.DataError, match="No data set found"):
            ingest.load(p)
    finally:
        object.__setattr__(p, "default_csv", profiles.DATASETS / "Loan_default.csv")


@pytest.mark.parametrize("kind", ["logistic", "xgboost"])
def test_both_model_kinds_serve_and_explain(profile, tmp_path, kind):
    tr = frame(profile, 4000)
    x = profile.matrix(tr)
    if kind == "logistic":
        (tmp_path / "model.json").write_text(json.dumps(train.tune_logistic(tr, profile)["weights"]))
    else:
        train.tune_xgboost(tr, profile, trials=1)["booster"].save_model(tmp_path / "model.json")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"version": "t", "kind": kind, "profile": profile.name, "features": profile.features,
         "calibration": {"a": 0.9, "b": 0.1}}))
    m = model.Model(tmp_path)
    c, margin = m.contributions(x[:50]), 0.9 * m.margin(x[:50]) + 0.1
    base = margin - c.sum(1)
    assert np.allclose(base, base[0], atol=1e-3)  # contributions add up to the score
    i = profile.features.index("credit_score")
    low, high = x[:50].copy(), x[:50].copy()
    low[:, i], high[:, i] = 400, 800
    assert np.all(m.predict(low) >= m.predict(high) - 1e-7)


def test_gates_block_bad_models(profile):
    ok = {"auc": 0.9, "ece": 0.01}
    fair = {c: {"disparate_impact_ratio": 0.95} for c in profile.protected}
    fast = {"score_and_explain_p95_ms": 1}
    assert run.check_gates(profile, ok, fair, fast, None) == []
    assert run.check_gates(profile, {**ok, "auc": 0.5}, fair, fast, None)
    assert run.check_gates(profile, ok, {**fair, profile.protected[0]: {"disparate_impact_ratio": 0.5}}, fast, None)
    assert run.check_gates(profile, ok, fair, fast, 0.95)
    missing = run.check_gates(profile, ok, {}, fast, None)  # an unassessable attribute must fail, not pass
    assert len(missing) == len(profile.protected) and "could not be assessed" in missing[0]


def test_rejected_model_is_not_promoted_and_rollback_works(profile, monkeypatch):
    first = registry.current_version()
    monkeypatch.setitem(profile.gates, "min_auc", 0.99)
    assert not run.run(profile.name, rows=4000, demo=True, trials=1, allow_demo_replace=True)["promoted"]
    assert registry.current_version() == first
    for k, v in {"min_auc": 0.5, "max_auc_drop_vs_champion": 1.0, "max_ece": 1.0, "min_disparate_impact": 0.0}.items():
        monkeypatch.setitem(profile.gates, k, v)
    second = run.run(profile.name, rows=4000, demo=True, trials=1, allow_demo_replace=True)["version"]
    assert model.load().version == second
    assert registry.rollback() == first and model.load().version == first


def test_profiles_have_separate_registries():
    assert registry.current_version("bank_docs") != registry.current_version("loan_default")
    assert registry.root("bank_docs") != registry.root("loan_default")


def test_tampered_model_is_refused(profile):
    model._load.cache_clear()  # checksums are verified whenever a version is (re)loaded
    path = registry.version_dir() / "model.json"
    original = path.read_text()
    path.write_text(original + " ")
    try:
        with pytest.raises(RuntimeError):
            model.load()
    finally:
        path.write_text(original)


def test_report_contents(profile):
    report = json.loads((registry.version_dir() / "report.json").read_text())
    assert report["promoted"] and set(report["risk_bands"]) == {"low", "medium", "high"}
    assert set(report["recommendation_fairness"]) == set(profile.protected)
    assert report["champion_comparison"]
    mix = report["recommendation_outcomes"]
    assert mix["APPROVE"]["default_rate"] < mix["overall_default_rate"]  # approvals are safer than average
    fairness = json.loads((registry.version_dir() / "fairness.json").read_text())
    assert set(fairness) == set(profile.protected)


def test_live_drift_monitor(profile, monkeypatch, tmp_path):
    monkeypatch.setattr(monitor, "ARTIFACTS", tmp_path)
    log = agent.AuditLog(tmp_path / profile.name / "audit.db")
    assert monitor.report()["drift_status"].startswith("not enough")
    base = frame(profile, 3000)
    shifted = profile.scenarios(base, base)["stressed_economy" if profile.name == "bank_docs" else "stressed_portfolio"]
    for r in shifted.head(250)[profile.inputs].to_dict("records"):
        log.write("c", "recommendation", {"inputs": r})
    result = monitor.report()
    assert result["drift_status"].startswith("alert") and not result["healthy"]


def test_psi_detects_changes_in_flags_and_continuous_values():
    rng = np.random.default_rng(0)
    flag = (rng.random(5000) < 0.5).astype(float)
    assert governance.psi(flag, flag) < 0.01
    assert governance.psi(flag, (rng.random(5000) < 0.9).astype(float)) > 0.25
    x = rng.normal(size=5000)
    assert governance.psi(x, x + 1) > 0.25


def test_fairness_report_flags_a_biased_model():
    p = profiles.get("loan_default")
    df = pd.DataFrame({"age_band": ["a"] * 500 + ["b"] * 500, "marital_status": "x", "defaulted": 0})
    pds = np.r_[np.full(500, 0.05), np.full(500, 0.5)]
    report = governance.fairness_report(df, pds, p)
    assert report["age_band"]["disparate_impact_ratio"] == 0.0 and not report["age_band"]["passes_screen"]
    assert "marital_status" not in report  # a single group cannot be compared


def test_policy_outcome_bands(profile):
    low, high = profile.pd_low, profile.pd_high
    assert policy.band(profile, low - 0.01) == "low"
    assert policy.band(profile, low) == "medium" and policy.band(profile, high) == "high"


def test_synthetic_stand_in_cannot_replace_a_live_real_model(monkeypatch):
    monkeypatch.setenv("MODEL_PROFILE", "loan_default")
    live = registry.current_version()
    report = run.run("loan_default", rows=4000, demo=True, trials=1)
    assert not report["promoted"] and "synthetic" in " ".join(report["failed_gates"])
    assert registry.current_version() == live


def test_fairness_ratio_survives_all_zero_rates():
    p = profiles.get("loan_default")
    df = pd.DataFrame({"age_band": ["a"] * 200 + ["b"] * 200, "marital_status": "x", "defaulted": 0})
    report = governance.fairness_report(df, np.full(400, 0.9), p)  # nobody approved or low risk
    assert report["age_band"]["disparate_impact_ratio"] == 1.0


def test_recommendation_level_fairness_shows_policy_effects():
    p = profiles.get("loan_default")
    df = pd.DataFrame({"age_band": ["a"] * 150 + ["b"] * 150, "marital_status": "x", "defaulted": 0})
    recs = ["APPROVE"] * 150 + ["DECLINE"] * 100 + ["APPROVE"] * 50
    out = governance.recommendation_fairness(df, recs, p)
    assert out["age_band"]["approve_ratio"] == 0.3333


def test_profiles_keep_separate_case_stores():
    from app.config import ARTIFACTS
    assert agent.Copilot(ARTIFACTS / "bank_docs").audit.db is not agent.Copilot(ARTIFACTS / "loan_default").audit.db

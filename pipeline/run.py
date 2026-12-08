"""End-to-end training pipeline:
ingest -> validate -> split -> tune -> select -> calibrate -> test -> fairness/drift/outcomes -> gate -> promote

    python -m pipeline.run                          # profile loan_default, file datasets/Loan_default.csv
    python -m pipeline.run --csv path/to/file.csv
    python -m pipeline.run --demo                   # synthetic stand-in with the same columns (testing only)
    python -m pipeline.run --profile bank_docs      # the synthetic bank-documents profile
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

from app import governance, policy, profiles, registry
from app.model import Model

from . import evaluate, ingest, train

SIMPLER_WITHIN = 0.001  # prefer logistic regression unless XGBoost lowers CV log loss by more


def check_gates(profile, m, fairness, speed, champion_auc) -> list:
    g, failed = profile.gates, []
    if m["auc"] < g["min_auc"]:
        failed.append(f"AUC {m['auc']} < {g['min_auc']}")
    if m["ece"] > g["max_ece"]:
        failed.append(f"calibration error {m['ece']} > {g['max_ece']}")
    for col in profile.protected:
        if col not in fairness:
            failed.append(f"fairness could not be assessed for {col} (fewer than 2 groups of 100+ rows)")
    for col, r in fairness.items():
        if r["disparate_impact_ratio"] < g["min_disparate_impact"]:
            failed.append(f"disparate impact for {col} is {r['disparate_impact_ratio']}")
    if speed["score_and_explain_p95_ms"] > g["max_p95_ms"]:
        failed.append(f"p95 latency {speed['score_and_explain_p95_ms']} ms too slow")
    if champion_auc is not None and m["auc"] < champion_auc - g["max_auc_drop_vs_champion"]:
        failed.append(f"AUC {m['auc']} is worse than current model {champion_auc}")
    return failed


def run(profile_name=None, csv=None, rows=20000, trials=20, demo=False, tune_rows=40000,
        allow_demo_replace=False) -> dict:
    started = time.time()
    profile = profiles.get(profile_name) if profile_name else profiles.active()
    df, source = ingest.load(profile, csv, rows, demo)
    tr, cal, test = ingest.split(df)
    t = profile.target
    y_cal, y_test = cal[t].to_numpy(), test[t].to_numpy()

    logistic = train.tune_logistic(tr, profile)
    boosted = train.tune_xgboost(tr, profile, trials, tune_rows)
    # selection uses cross-validation on the training set only; the test set stays untouched
    kind = "xgboost" if boosted["logloss"] < logistic["logloss"] - SIMPLER_WITHIN else "logistic"

    version = f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}"
    folder = registry.root(profile.name) / version
    folder.mkdir(parents=True)
    if kind == "xgboost":
        boosted["booster"].save_model(folder / "model.json")
    else:
        (folder / "model.json").write_text(json.dumps(logistic["weights"]))
    spec = {"version": version, "kind": kind, "profile": profile.name, "features": profile.features,
            "calibration": {"a": 1.0, "b": 0.0}, "checksums": {}}
    (folder / "manifest.json").write_text(json.dumps(spec))
    spec["calibration"] = evaluate.calibrate(Model(folder).margin(profile.matrix(cal)), y_cal)
    (folder / "manifest.json").write_text(json.dumps(spec))
    model = Model(folder)

    x_test = profile.matrix(test)
    p = model.predict(x_test)
    m = evaluate.metrics(y_test, p, profile.pd_low, profile.pd_high)
    m["auc_95ci"] = evaluate.auc_interval(y_test, p)
    if "true_pd" in test:
        best = evaluate.metrics(y_test, test.true_pd.to_numpy(), profile.pd_low, profile.pd_high)
        m["best_possible_auc"] = best["auc"]
    speed = evaluate.speed(model, x_test)
    speed["model_size_kb"] = round((folder / "model.json").stat().st_size / 1024, 1)
    fairness = governance.fairness_report(test, p, profile)
    bands = evaluate.band_table(y_test, p, profile.pd_low, profile.pd_high)
    recs = policy.recommendations(profile, test, p)
    outcomes = policy.outcome_mix(profile, test, recs)
    rec_fairness = governance.recommendation_fairness(test, recs, profile)

    reference = tr[profile.features].sample(min(5000, len(tr)), random_state=0)
    reference.to_csv(folder / "reference.csv", index=False)
    drift = {name: governance.drift_report(reference, frame, profile.features)
             for name, frame in profile.scenarios(tr, test).items()}

    champion_auc, champion_note = None, "no live model"
    if registry.current_version(profile.name):  # re-score the live model on the same test rows
        try:
            champion = Model(registry.version_dir(None, profile.name))
            champion_auc = evaluate.metrics(y_test, champion.predict(x_test), profile.pd_low, profile.pd_high)["auc"]
            champion_note = "compared"
        except RuntimeError:
            champion_note = "skipped: live model uses different features, so AUC is not comparable"
    failed = check_gates(profile, m, fairness, speed, champion_auc)
    if source == "demo" and not profile.demo_by_default and registry.current_version(profile.name) \
            and not allow_demo_replace:
        failed.append("synthetic stand-in data must not replace a live model (use --allow-demo-replace)")

    candidates = {name: {"cv_auc": round(float(c["auc"]), 4), "cv_logloss": round(float(c["logloss"]), 4),
                         "params": c["params"], **({"trees": c["rounds"]} if "rounds" in c else {})}
                  for name, c in [("logistic", logistic), ("xgboost", boosted)]}
    report = {"version": version, "profile": profile.name, "selected": kind,
              "data": {"source": source, "rows": len(df), "default_rate": round(float(df[t].mean()), 4),
                       "train": len(tr), "calibration": len(cal), "test": len(test), "notes": profile.notes},
              "candidates": candidates, "calibration": spec["calibration"], "test_metrics": m,
              "risk_bands": bands, "recommendation_outcomes": outcomes,
              "recommendation_fairness": rec_fairness, "speed": speed,
              "champion_auc_on_same_test": champion_auc, "champion_comparison": champion_note, "gates": profile.gates,
              "failed_gates": failed, "promoted": not failed,
              "pipeline_seconds": round(time.time() - started, 1)}
    for name, obj in [("report", report), ("metrics", {**m, "model_version": version}),
                      ("fairness", fairness), ("drift", drift)]:
        (folder / f"{name}.json").write_text(json.dumps(obj, indent=2))
    spec["checksums"] = {n: registry.sha256(folder / n) for n in ("model.json", "reference.csv")}
    (folder / "manifest.json").write_text(json.dumps(spec, indent=2))
    if not failed:
        registry.promote(version, profile.name)

    if os.getenv("USE_MLFLOW") == "1":
        import mlflow
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment(f"loan-copilot-{profile.name}")
        with mlflow.start_run(run_name=version):
            mlflow.log_params({"kind": kind, "promoted": not failed, "source": source})
            mlflow.log_metrics({k: v for k, v in {**m, **speed}.items() if isinstance(v, (int, float))})
            mlflow.log_artifacts(str(folder))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", help="bank_docs or loan_default (default: MODEL_PROFILE or loan_default)")
    ap.add_argument("--csv")
    ap.add_argument("--demo", action="store_true", help="synthetic stand-in data (testing only)")
    ap.add_argument("--rows", type=int, default=20000, help="rows for synthetic data")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--tune-rows", type=int, default=40000)
    ap.add_argument("--allow-demo-replace", action="store_true",
                    help="let synthetic stand-in data replace an existing live model")
    ap.add_argument("--rollback", action="store_true", help="restore the previous model")
    ap.add_argument("--if-missing", action="store_true", help="train only when no model is promoted")
    args = ap.parse_args()
    profile = profiles.get(args.profile) if args.profile else profiles.active()
    if args.rollback:
        print("Rolled back to", registry.rollback(profile.name))
        return
    if args.if_missing and registry.current_version(profile.name):
        print("Model already present:", registry.current_version(profile.name))
        return
    try:
        report = run(profile.name, args.csv, args.rows, args.trials, args.demo, args.tune_rows,
                     args.allow_demo_replace)
    except ingest.DataError as exc:
        sys.exit(f"Data validation failed: {exc}")
    print(json.dumps(report, indent=2, default=float))
    if report["failed_gates"]:
        sys.exit(1)


if __name__ == "__main__":
    np.seterr(over="ignore")
    main()

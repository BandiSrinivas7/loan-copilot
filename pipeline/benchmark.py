"""Efficiency and ablation report for the promoted model.  python -m pipeline.benchmark

1. Compares it with a typical untuned XGBoost (depth 6, 300 trees) on the same rows.
2. Ablation: the AUC cost of columns the profile deliberately leaves out (for example age).
   Those models are NOT deployed; this only quantifies the trade-off."""
import json
import time

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from app import model, profiles, registry
from app.model import transform_linear

from . import ingest


def timed(fn, n=500):
    fn()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    return round(float(np.percentile(t, 50)), 3), round(float(np.percentile(t, 95)), 3)


def main(profile_name=None):
    profile = profiles.get(profile_name) if profile_name else profiles.active()
    folder = registry.version_dir(None, profile.name)
    src = json.loads((folder / "report.json").read_text())["data"]["source"]
    df, _ = ingest.load(profile, None if src == "demo" else src, demo=src == "demo")
    tr, _, test = ingest.split(df)
    t = profile.target
    xtr, ytr, xte, yte = profile.matrix(tr), tr[t].to_numpy(), profile.matrix(test), test[t].to_numpy()

    baseline = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=2, tree_method="hist")
    baseline.fit(xtr, ytr)
    booster = baseline.get_booster()
    row = xte[:1]
    sample = test.iloc[0][profile.inputs].to_dict()

    def old_style():
        d = xgb.DMatrix(row)
        booster.predict(d, pred_contribs=True)
        booster.predict(d)

    result = {"baseline_untuned_xgboost": {
        "test_auc": round(float(roc_auc_score(yte, baseline.predict_proba(xte)[:, 1])), 4),
        "score_p50_ms": timed(old_style)[0], "score_p95_ms": timed(old_style)[1],
        "model_kb": round(len(booster.save_raw("json")) / 1024, 1)}}
    p50, p95 = timed(lambda: model.score(sample))
    result[model.model_version()] = {
        "test_auc": round(float(roc_auc_score(yte, model.load().predict(xte))), 4),
        "score_p50_ms": p50, "score_p95_ms": p95,
        "model_kb": round((folder / "model.json").stat().st_size / 1024, 1)}

    if profile.ablation:
        def logistic_auc(extra):
            def build(d):
                z = transform_linear(profile.matrix(d), profile.log_idx)
                return np.column_stack([z] + [d[c].to_numpy(float) for c in extra]) if extra else z
            scaler = StandardScaler().fit(build(tr))
            lr = LogisticRegression(C=1.0, max_iter=3000).fit(scaler.transform(build(tr)), ytr)
            return round(float(roc_auc_score(yte, lr.predict_proba(scaler.transform(build(test)))[:, 1])), 4)

        result["ablation_logistic_test_auc"] = {
            "deployed_features": logistic_auc([]),
            **{f"plus_{c}": logistic_auc([c]) for c in profile.ablation},
            "plus_all_excluded": logistic_auc(profile.ablation)}
    (folder / "benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Calibration, test metrics, outcome tables and speed measurements."""
import time

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold


def fit_platt(margin, y):
    def loss(w):
        m = w[0] * margin + w[1]
        p = 1 / (1 + np.exp(-m))
        return np.sum(np.logaddexp(0, m) - y * m), np.array([np.sum((p - y) * margin), np.sum(p - y)])
    return minimize(loss, [1.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(1e-3, None), (None, None)]).x


def calibrate(margin, y) -> dict:
    """Adopt Platt scaling only if it lowers cross-validated log loss on the calibration set."""
    sig = lambda m: 1 / (1 + np.exp(-m))
    oof = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=3).split(margin):
        a, b = fit_platt(margin[tr], y[tr])
        oof[te] = sig(a * margin[te] + b)
    raw, scaled = log_loss(y, sig(margin)), log_loss(y, oof)
    if scaled < raw - 1e-4:
        a, b = fit_platt(margin, y)
        return {"applied": True, "a": float(a), "b": float(b), "logloss_before": raw, "logloss_after": scaled}
    return {"applied": False, "a": 1.0, "b": 0.0, "logloss_before": raw, "logloss_after": scaled}


def ece(y, p, bins=10) -> float:
    """Expected calibration error over equal-sized bins."""
    order = np.argsort(p)
    return float(sum(abs(y[i].mean() - p[i].mean()) * len(i) for i in np.array_split(order, bins)) / len(y))


def metrics(y, p, low, high) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    out = {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "ks": np.max(tpr - fpr),
           "brier": brier_score_loss(y, p), "logloss": log_loss(y, p), "ece": ece(y, p),
           "recall_at_high_risk": recall_score(y, p >= high),
           "precision_at_high_risk": precision_score(y, p >= high, zero_division=0),
           "recall_refer_or_decline": recall_score(y, p >= low),
           "share_low_risk": np.mean(p < low)}
    return {k: round(float(v), 4) for k, v in out.items()}


def band_table(y, p, low, high) -> dict:
    out = {}
    for name, mask in [("low", p < low), ("medium", (p >= low) & (p < high)), ("high", p >= high)]:
        out[name] = {"share": round(float(mask.mean()), 4),
                     "observed_default_rate": round(float(y[mask].mean()), 4) if mask.any() else None,
                     "mean_predicted_pd": round(float(p[mask].mean()), 4) if mask.any() else None}
    return out


def auc_interval(y, p, n=300, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    while len(vals) < n:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.quantile(vals, q)), 4) for q in (0.025, 0.975)]


def speed(model, x, repeats=1000) -> dict:
    one = x[:1]
    model.predict(one)
    model.contributions(one)
    times = []
    for i in range(repeats):
        row = x[i % len(x): i % len(x) + 1]
        start = time.perf_counter()
        model.predict(row)
        model.contributions(row)
        times.append((time.perf_counter() - start) * 1000)
    big = np.tile(x, (max(1, 100_000 // len(x)), 1))
    start = time.perf_counter()
    model.predict(big)
    seconds = time.perf_counter() - start
    return {"score_and_explain_p50_ms": round(float(np.percentile(times, 50)), 3),
            "score_and_explain_p95_ms": round(float(np.percentile(times, 95)), 3),
            "batch_rows_per_second": int(len(big) / seconds)}

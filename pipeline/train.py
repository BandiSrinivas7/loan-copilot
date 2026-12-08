"""Model candidates: monotonic logistic regression and tuned monotonic XGBoost."""
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from app.model import transform_linear

FOLDS = 5


def fit_logistic(x, y, c: float, profile):
    """L2 logistic regression with sign bounds, so monotonic directions are guaranteed."""
    z = transform_linear(x, profile.log_idx)
    mean, scale = z.mean(0), z.std(0) + 1e-12
    z = (z - mean) / scale
    bounds = [(0, None) if profile.monotone.get(f) == 1 else (None, 0) if profile.monotone.get(f) == -1
              else (None, None) for f in profile.features] + [(None, None)]

    def loss(w):
        m = z @ w[:-1] + w[-1]
        p = 1 / (1 + np.exp(-m))
        value = np.sum(np.logaddexp(0, m) - y * m) + w[:-1] @ w[:-1] / (2 * c)
        grad = np.append(z.T @ (p - y) + w[:-1] / c, np.sum(p - y))
        return value, grad

    res = minimize(loss, np.zeros(len(profile.features) + 1), jac=True, bounds=bounds, method="L-BFGS-B",
                   options={"maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"Logistic fit failed: {res.message}")
    return {"coef": res.x[:-1].tolist(), "intercept": float(res.x[-1]),
            "mean": mean.tolist(), "scale": scale.tolist()}


def logistic_predict(w, x, profile):
    z = (transform_linear(x, profile.log_idx) - w["mean"]) / np.array(w["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(w["coef"]) + w["intercept"])))


def tune_logistic(df, profile, seed=1):
    x, y = profile.matrix(df), df[profile.target].to_numpy()
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, y))
    best = None
    for c in (0.01, 0.1, 1.0, 10.0):
        oof = np.zeros(len(y))
        for tr, te in folds:
            oof[te] = logistic_predict(fit_logistic(x[tr], y[tr], c, profile), x[te], profile)
        res = {"auc": roc_auc_score(y, oof), "logloss": log_loss(y, oof), "params": {"C": c}}
        if not best or res["logloss"] < best["logloss"]:
            best = res
    best["weights"] = fit_logistic(x, y, best["params"]["C"], profile)
    return best


def tune_xgboost(df, profile, trials: int = 20, tune_rows: int = 40000, seed=1):
    """Random search on a sample for speed, then 5-fold CV of the winner on all rows.
    The final CV is what is compared with the logistic model, so both use the same rows."""
    x, y = profile.matrix(df), df[profile.target].to_numpy()
    data = xgb.DMatrix(x, label=y)
    if len(y) > tune_rows:
        idx, _ = train_test_split(np.arange(len(y)), train_size=tune_rows, stratify=y, random_state=seed)
        search = xgb.DMatrix(x[idx], label=y[idx])
    else:
        search = data
    rng = np.random.default_rng(seed)
    base = {"objective": "binary:logistic", "eval_metric": ["auc", "logloss"], "seed": seed,
            "monotone_constraints": "(" + ",".join(str(profile.monotone.get(f, 0)) for f in profile.features) + ")"}

    def cv(params, d, rounds):
        hist = xgb.cv({**base, **params}, d, num_boost_round=rounds, nfold=FOLDS, stratified=True,
                      seed=seed, early_stopping_rounds=40)
        return {"auc": float(hist["test-auc-mean"].iloc[-1]), "logloss": float(hist["test-logloss-mean"].iloc[-1]),
                "rounds": len(hist)}

    best = None
    for _ in range(trials):
        params = {"max_depth": int(rng.integers(1, 5)),
                  "eta": float(10 ** rng.uniform(-1.8, -0.8)),
                  "min_child_weight": float(rng.choice([1, 5, 10, 30, 60])),
                  "subsample": float(rng.uniform(0.6, 1.0)),
                  "colsample_bytree": float(rng.uniform(0.6, 1.0)),
                  "lambda": float(10 ** rng.uniform(-1, 1.3))}
        res = {**cv(params, search, 1500), "params": params}
        if not best or res["logloss"] < best["logloss"]:
            best = res
    if search is not data:
        best = {**cv(best["params"], data, 3000), "params": best["params"]}
    best["booster"] = xgb.train({**base, **best["params"]}, data, best["rounds"])
    return best

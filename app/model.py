"""Inference only. Models are stored as JSON (never pickle), so loading them runs no code."""
import json
from functools import lru_cache

import numpy as np
import xgboost as xgb

from . import profiles, registry


def transform_linear(x: np.ndarray, log_idx: list) -> np.ndarray:
    z = np.array(x, dtype=float)
    z[:, log_idx] = np.log1p(z[:, log_idx])
    return z


class Model:
    def __init__(self, folder):
        spec = json.loads((folder / "manifest.json").read_text())
        self.version, self.kind = spec["version"], spec["kind"]
        self.profile = profiles.get(spec["profile"])
        self.a, self.b = spec["calibration"]["a"], spec["calibration"]["b"]
        if spec["features"] != self.profile.features:
            raise RuntimeError("Model features do not match the code")
        if self.kind == "xgboost":
            self.booster = xgb.Booster()
            self.booster.load_model(folder / "model.json")
            self.booster.set_param({"nthread": 1})  # fastest for small requests
        else:
            w = json.loads((folder / "model.json").read_text())
            self.coef, self.intercept = np.array(w["coef"]), w["intercept"]
            self.mean, self.scale = np.array(w["mean"]), np.array(w["scale"])

    def margin(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "xgboost":
            return self.booster.inplace_predict(x, predict_type="margin")
        return (transform_linear(x, self.profile.log_idx) - self.mean) / self.scale @ self.coef + self.intercept

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * self.margin(x) + self.b)))

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-feature effect in calibrated log-odds, relative to the training average."""
        if self.kind == "xgboost":
            raw = self.booster.predict(xgb.DMatrix(x), pred_contribs=True)[:, :-1]
        else:  # exact SHAP values for a linear model with independent features
            raw = (transform_linear(x, self.profile.log_idx) - self.mean) / self.scale * self.coef
        return raw * self.a


@lru_cache(maxsize=8)
def _load(folder: str, name: str, version: str) -> Model:
    registry.verify(version, name)
    return Model(registry.version_dir(version, name))


def load() -> Model:
    """Follows the registry pointer, so promote/rollback apply without a restart."""
    name = profiles.active().name
    version = registry.current_version(name)
    return _load(str(registry.root(name)), name, version)


def matrix(rows, features) -> np.ndarray:
    return np.array([[r[f] for f in features] for r in rows], dtype=float)


def score(applicant: dict) -> dict:
    m = load()
    p = m.profile
    row = p.engineer(applicant)
    x = matrix([row], p.features)
    if not np.isfinite(x).all():
        raise ValueError("Inputs produce non-finite features")
    factors = sorted(
        ({"feature": f, "label": p.labels.get(f, f), "value": round(float(row[f]), 3), "impact": round(float(c), 3),
          "direction": "raises risk" if c > 0 else "lowers risk"}
         for f, c in zip(p.features, m.contributions(x)[0])),
        key=lambda d: -abs(d["impact"]))
    return {"pd": round(float(m.predict(x)[0]), 4), "factors": factors[:5], "model_version": m.version,
            "ratios": p.headline(row)}


def score_batch(applicants: list) -> np.ndarray:
    m = load()
    x = matrix([m.profile.engineer(a) for a in applicants], m.profile.features)
    if not np.isfinite(x).all():
        raise ValueError("Inputs produce non-finite features")
    return m.predict(x)


def model_version() -> str:
    return registry.current_version() or "unknown"

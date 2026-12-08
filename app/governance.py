"""Fairness testing, drift monitoring and a tamper-evident audit log."""
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import ARTIFACTS

MIN_GROUP = 100


def fairness_report(df: pd.DataFrame, pds: np.ndarray, profile) -> dict:
    """Screens model outcomes by group. Protected columns are never model inputs.

    approval = predicted PD below the high-risk cut-off; low risk = below the low cut-off.
    """
    t = profile.target
    d = df.assign(pd_=pds, approved=pds < profile.pd_high, low=pds < profile.pd_low)
    report = {}
    for col in profile.protected:
        groups = {}
        for name, g in d.groupby(col):
            if len(g) < MIN_GROUP:
                continue
            good = g[g[t] == 0]
            groups[str(name)] = {"n": len(g),
                                 "approval_rate": round(float(g.approved.mean()), 4),
                                 "low_risk_rate": round(float(g.low.mean()), 4),
                                 "good_applicant_approval_rate": round(float(good.approved.mean()), 4),
                                 "mean_predicted_pd": round(float(g.pd_.mean()), 4),
                                 "observed_default_rate": round(float(g[t].mean()), 4)}
        if len(groups) < 2:
            continue
        vals = list(groups.values())
        ratio = lambda k: min(v[k] for v in vals) / max(v[k] for v in vals) if max(v[k] for v in vals) > 0 else 1.0
        tpr = [v["good_applicant_approval_rate"] for v in vals]
        di = min(ratio("approval_rate"), ratio("low_risk_rate"))
        report[col] = {"groups": groups, "approval_ratio": round(ratio("approval_rate"), 4),
                       "low_risk_ratio": round(ratio("low_risk_rate"), 4),
                       "disparate_impact_ratio": round(di, 4),
                       "equal_opportunity_gap": round(max(tpr) - min(tpr), 4),
                       "calibration_gap": round(max(abs(v["mean_predicted_pd"] - v["observed_default_rate"])
                                                    for v in vals), 4),
                       # 0.8 is the common "four-fifths" screening heuristic, not a legal limit
                       "passes_screen": bool(di >= 0.8)}
    return report


def recommendation_fairness(df: pd.DataFrame, recs: list, profile) -> dict:
    """Same screen on the FINAL recommendations (model plus policy rules). Reported, not gated,
    because policy rules may legitimately use age; the report makes their effect visible."""
    d = df.assign(rec=recs)
    out = {}
    for col in profile.protected:
        groups = {}
        for name, g in d.groupby(col):
            if len(g) >= MIN_GROUP:
                groups[str(name)] = {"n": len(g), "approve_rate": round(float((g.rec == "APPROVE").mean()), 4),
                                     "refer_rate": round(float((g.rec == "REFER").mean()), 4),
                                     "decline_rate": round(float((g.rec == "DECLINE").mean()), 4)}
        if len(groups) >= 2:
            rates = [v["approve_rate"] for v in groups.values()]
            out[col] = {"groups": groups, "approve_ratio": round(min(rates) / max(rates), 4) if max(rates) else 1.0}
    return out


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Few distinct values (flags, tenures) are binned by value."""
    values = np.unique(expected)
    if len(values) <= bins:
        inner = (values[:-1] + values[1:]) / 2
    else:
        inner = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))[1:-1]
    frac = lambda x: np.bincount(np.searchsorted(inner, x, side="right"),
                                 minlength=len(inner) + 1) / len(x)
    e, a = np.clip(frac(expected), 1e-6, None), np.clip(frac(actual), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features: list) -> dict:
    out = {}
    for f in features:
        v = psi(reference[f].to_numpy(), current[f].to_numpy())
        status = "stable" if v < 0.1 else "watch" if v < 0.25 else "alert"
        out[f] = {"psi": round(v, 4), "status": status}
    return out


class AuditLog:
    """Append-only log. Each entry hashes the previous one, so edits are detectable."""

    def __init__(self, path=None):
        path = path or ARTIFACTS / "audit.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, ts TEXT,"
                        " case_id TEXT, event TEXT, payload TEXT, prev TEXT, hash TEXT)")

    @staticmethod
    def _hash(prev, ts, case_id, event, payload):
        return hashlib.sha256(json.dumps([prev, ts, case_id, event, payload]).encode()).hexdigest()

    def write(self, case_id: str, event: str, data: dict) -> None:
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")  # blocks other processes, so the chain cannot fork
            try:
                row = self.db.execute("SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
                prev = row[0] if row else ""
                ts = datetime.now(timezone.utc).isoformat()
                payload = json.dumps(data, sort_keys=True, default=str)
                self.db.execute("INSERT INTO audit (ts,case_id,event,payload,prev,hash) VALUES (?,?,?,?,?,?)",
                                (ts, case_id, event, payload, prev,
                                 self._hash(prev, ts, case_id, event, payload)))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def recent(self, event: str, limit: int) -> list:
        with self.lock:
            rows = self.db.execute("SELECT payload FROM audit WHERE event=? ORDER BY id DESC LIMIT ?",
                                   (event, limit)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def read(self, case_id: str) -> list:
        with self.lock:
            rows = self.db.execute("SELECT ts,event,payload FROM audit WHERE case_id=? ORDER BY id",
                                   (case_id,)).fetchall()
        return [{"ts": t, "event": e, "data": json.loads(p)} for t, e, p in rows]

    def verify(self) -> bool:
        """Detects edits and mid-chain deletions (not truncation of the newest rows)."""
        prev = ""
        with self.lock:
            rows = self.db.execute("SELECT ts,case_id,event,payload,prev,hash FROM audit ORDER BY id").fetchall()
        for ts, cid, ev, payload, p, h in rows:
            if p != prev or h != self._hash(p, ts, cid, ev, payload):
                return False
            prev = h
        return True

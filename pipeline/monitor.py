"""Check live traffic against the training reference.  python -m pipeline.monitor
Exit code: 0 healthy or not enough data, 2 drift alert or broken audit chain."""
import json
import sys

import pandas as pd

from app import governance, profiles, registry
from app.config import ARTIFACTS

MIN_CASES = 200


def report(window: int = 1000) -> dict:
    profile = profiles.active()
    log = governance.AuditLog(ARTIFACTS / profile.name / "audit.db")
    recs = log.recent("recommendation", window)
    decisions = log.recent("decision", window)
    out = {"profile": profile.name, "model_version": registry.current_version(), "cases_in_window": len(recs),
           "audit_chain_intact": log.verify(),
           "override_rate": round(sum(d["override"] for d in decisions) / len(decisions), 3) if decisions else None}
    if len(recs) < MIN_CASES:
        out["drift_status"] = f"not enough data ({len(recs)}/{MIN_CASES})"
    else:
        current = pd.DataFrame([profile.engineer(r["inputs"]) for r in recs])
        reference = pd.read_csv(registry.version_dir() / "reference.csv")
        drift = governance.drift_report(reference, current, profile.features)
        out["drift"] = drift
        alerts = [f for f, r in drift.items() if r["status"] == "alert"]
        out["drift_status"] = f"alert: {alerts}" if alerts else "ok"
    out["healthy"] = out["audit_chain_intact"] and not out["drift_status"].startswith("alert")
    return out


if __name__ == "__main__":
    result = report()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["healthy"] else 2)

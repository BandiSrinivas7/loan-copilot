"""Combines policy rules and the model's risk band into one recommendation."""


def band(profile, pd_value: float) -> str:
    return "high" if pd_value >= profile.pd_high else "medium" if pd_value >= profile.pd_low else "low"


def recommend(profile, applicant: dict, checks: dict, pd_value: float, ratios: dict | None = None):
    """Return (findings, band, recommendation). Used by the agent and by the pipeline's outcome report."""
    ratios = ratios or profile.headline(profile.engineer(applicant))
    findings = profile.rules(applicant, checks, ratios)
    b = band(profile, pd_value)
    if b != "low":
        findings.append({"clause": profile.clauses["band"], "severity": "decline" if b == "high" else "refer",
                         "message": f"Model risk band is {b} (PD {pd_value:.1%})"})
    sev = {f["severity"] for f in findings}
    rec = "DECLINE" if "decline" in sev else "REFER" if "refer" in sev else "APPROVE"
    return findings, b, rec


def recommendations(profile, df, pds) -> list:
    return [recommend(profile, row, profile.neutral_checks, float(p))[2]
            for row, p in zip(df[profile.inputs].to_dict("records"), pds)]


def outcome_mix(profile, df, recs: list) -> dict:
    """Recommendation mix and observed default rate by recommendation on held-out rows."""
    d = df[[profile.target]].assign(rec=recs)
    out = {"overall_default_rate": round(float(d[profile.target].mean()), 4)}
    for rec, g in d.groupby("rec"):
        out[rec] = {"share": round(len(g) / len(d), 4), "default_rate": round(float(g[profile.target].mean()), 4)}
    return out

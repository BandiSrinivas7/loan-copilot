"""LangGraph workflow: verify -> score -> policy -> memo -> HUMAN REVIEW -> finalise."""
import sqlite3
import threading
import uuid
from functools import lru_cache
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import llm, model, policy, profiles, rag
from .config import ARTIFACTS
from .governance import AuditLog

DECISIONS = {"APPROVE", "DECLINE"}


class Case(TypedDict, total=False):
    case_id: str
    applicant_name: str
    applicant: dict
    checks: dict
    risk: dict
    findings: list
    recommendation: str
    memo: str
    memo_mode: str
    decision: dict


def score_node(s: Case):
    return {"risk": model.score(s["applicant"])}


def policy_node(s: Case):
    profile, r = profiles.active(), s["risk"]
    findings, band, rec = policy.recommend(profile, s["applicant"], s["checks"], r["pd"], r["ratios"])
    for f in findings:
        f["policy_text"] = rag.index().get(f["clause"])["text"]
    return {"findings": findings, "recommendation": rec, "risk": {**r, "band": band}}


def _template_memo(s: Case) -> str:
    profile, a, r = profiles.active(), s["applicant"], s["risk"]
    lines = [
        f"CREDIT MEMO - case {s['case_id']}",
        f"System recommendation: {s['recommendation']} "
        f"(final decision rests with a credit officer, {profile.clauses['human']})",
        *profile.memo_lines(a, r["ratios"]),
        f"Probability of default: {r['pd']:.1%} ({r['band']} risk)",
        "", "Main model factors:",
        *[f"- {x['label']} = {x['value']:g}: {x['direction']}" for x in r["factors"]],
        "", "Policy findings:",
        *([f"- [{f['clause']}] {f['message']}" for f in s["findings"]] or ["- No policy exceptions found"]),
    ]
    return "\n".join(lines)


def memo_node(s: Case):
    facts = _template_memo(s)  # contains no applicant name, so no name is sent to the LLM
    text = llm.grounded(
        "Rewrite these facts as a concise credit memo. Add no new facts or numbers. "
        "Keep the recommendation and clause ids unchanged.", facts, allowed=facts)
    if text and s["recommendation"] not in text:
        text = None
    return {"memo": text or facts, "memo_mode": "llm" if text else "template"}


def review_node(s: Case):
    answer = interrupt({"case_id": s["case_id"], "recommendation": s["recommendation"]})
    return {"decision": answer}


def build_graph(checkpointer):
    g = StateGraph(Case)
    for name, fn in [("score", score_node), ("policy", policy_node),
                     ("draft_memo", memo_node), ("human_review", review_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "score")
    g.add_edge("score", "policy")
    g.add_edge("policy", "draft_memo")
    g.add_edge("draft_memo", "human_review")
    g.add_edge("human_review", END)
    return g.compile(checkpointer=checkpointer)


class Copilot:
    def __init__(self, folder=None):
        folder = folder or ARTIFACTS / profiles.active().name  # separate case and audit stores per profile
        folder.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(folder / "cases.db", check_same_thread=False)
        self.graph = build_graph(SqliteSaver(conn))
        self.audit = AuditLog(folder / "audit.db")
        self.lock = threading.Lock()

    @staticmethod
    def _cfg(case_id):
        return {"configurable": {"thread_id": case_id}}

    def open_case(self, applicant: dict, checks: dict, name: str) -> dict:
        case_id = uuid.uuid4().hex[:12]
        with self.lock:
            self.graph.invoke({"case_id": case_id, "applicant": applicant, "checks": checks,
                               "applicant_name": name}, self._cfg(case_id))
        c = self.get(case_id)
        self.audit.write(case_id, "recommendation", {
            "model_version": c["risk"]["model_version"], "inputs": applicant, "checks": checks,
            "pd": c["risk"]["pd"], "recommendation": c["recommendation"],
            "clauses": [f["clause"] for f in c["findings"]], "memo_mode": c["memo_mode"]})
        return c

    def get(self, case_id: str) -> dict:
        values = self.graph.get_state(self._cfg(case_id)).values
        if not values:
            raise KeyError(case_id)
        return {**values, "status": "decided" if values.get("decision") else "awaiting_review"}

    def decide(self, case_id: str, officer: str, decision: str, reason: str = "") -> dict:
        decision, officer, reason = decision.upper(), officer.strip(), reason.strip()
        if decision not in DECISIONS:
            raise ValueError("Decision must be APPROVE or DECLINE")
        if not officer:
            raise ValueError(f"Officer name is required ({profiles.active().clauses['human']})")
        with self.lock:
            case = self.get(case_id)
            if case["status"] == "decided":
                raise RuntimeError("Case already decided")
            # a referral asks the officer to decide, so either decision is not an override
            override = case["recommendation"] != "REFER" and decision != case["recommendation"]
            if override and len(reason) < 10:
                raise ValueError("A written reason (10+ characters) is required "
                                 f"({profiles.active().clauses['override']})")
            record = {"officer": officer, "decision": decision, "reason": reason, "override": override}
            self.graph.invoke(Command(resume=record), self._cfg(case_id))
            self.audit.write(case_id, "decision", record)
        return self.get(case_id)


@lru_cache(maxsize=4)
def _copilot(name: str) -> Copilot:
    return Copilot(ARTIFACTS / name)


def copilot() -> Copilot:
    return _copilot(profiles.active().name)

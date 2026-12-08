"""FastAPI service.  uvicorn app.api:app --reload"""
import json
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, ValidationError

from pipeline import monitor

from . import agent, documents, model, observability, profiles, rag, registry, security
from .config import SAMPLES

MAX_BYTES = 5 * 1024 * 1024
ALLOWED = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}


@asynccontextmanager
async def lifespan(_):
    security.check_config()  # fail fast on unsafe production settings
    yield


app = FastAPI(title="Loan Underwriting Copilot", version="3.0", lifespan=lifespan)
viewer, officer, admin = (security.require(r) for r in ("viewer", "officer", "admin"))


@app.middleware("http")
async def limit_body(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            if request.headers.get("transfer-encoding"):
                return JSONResponse({"detail": "Content-Length required"}, 411)
        elif int(length) > 3 * MAX_BYTES + 100_000:
            return JSONResponse({"detail": "Request too large"}, 413)
    return await call_next(request)


app.middleware("http")(observability.middleware)  # outermost, so rejected requests are logged too


class LoanRequest(BaseModel):
    loan_amount: float = Field(ge=10000, le=10_000_000)
    tenure_months: int = Field(ge=6, le=84)
    credit_score: int = Field(ge=300, le=900)


class Batch(BaseModel):
    applicants: list[dict] = Field(min_length=1, max_length=1000)


def _validate(cls, data: dict, where: str = "") -> dict:
    try:
        return cls.model_validate(data).model_dump()
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
        raise HTTPException(422, f"{where}{detail}")


def _needs(documents_flow: bool):
    """Each profile has one intake route; the other returns 409 rather than a confusing error."""
    profile = profiles.active()
    if documents_flow != (profile.name == "bank_docs"):
        route = "/applications (documents)" if profile.name == "bank_docs" else "/applications/form"
        raise HTTPException(409, f"Profile '{profile.name}' takes applications through {route}")
    return profile


class Decision(BaseModel):
    officer: str = Field(default="", max_length=80)  # ignored when API keys are configured
    decision: str
    reason: str = Field(default="", max_length=1000)


def _process_form(body: dict) -> dict:
    profile = _needs(False)
    applicant = _validate(profile.input_model, body)
    reference = applicant.pop("reference", "Applicant")
    try:
        case = agent.copilot().open_case(applicant, profile.neutral_checks, reference)
    except ValueError as exc:  # non-finite features from extreme but in-range inputs
        raise HTTPException(422, str(exc))
    observability.count(f"recommendation_{case['recommendation'].lower()}")
    return case


def _process(paths: dict, req: LoanRequest) -> dict:
    try:
        info = documents.intake(paths["salary_slip"], paths["bank_statement"], paths["kyc"])
    except documents.DocumentError as exc:
        raise HTTPException(422, str(exc))
    applicant = _validate(profiles.active().input_model, {**info["fields"], **req.model_dump()},
                          "Values read from the documents are implausible: ")
    case = agent.copilot().open_case(applicant, info["checks"], info["applicant_name"])
    observability.count(f"recommendation_{case['recommendation'].lower()}")
    return case


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/profile")
def profile_info():
    profile = profiles.active()
    base = SAMPLES / profile.name
    if profile.name == "bank_docs":
        names = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []
    else:
        names = sorted(p.stem for p in base.glob("*.json")) if base.exists() else []
    return {"name": profile.name, "title": profile.title, "samples": names, "fields": profile.form_fields,
            "documents": profile.name == "bank_docs", "notes": profile.notes}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        version = model.load().version
        agent.copilot().audit.recent("recommendation", 1)
    except Exception as exc:
        observability.log.error(json.dumps({"event": "not_ready", "error": type(exc).__name__}))
        return JSONResponse({"status": "not ready"}, 503)
    return {"status": "ready", "model_version": version}


@app.get("/metrics", dependencies=[Depends(viewer)], response_class=PlainTextResponse)
def metrics():
    return observability.render()


@app.post("/score/batch", dependencies=[Depends(officer)])
def score_batch(body: Batch):
    """Model probability only; policy rules and human review are not applied."""
    profile = profiles.active()
    rows = []
    for i, a in enumerate(body.applicants):
        row = _validate(profile.input_model, a, f"applicants[{i}]: ")
        row.pop("reference", None)
        rows.append(row)
    pds = model.score_batch(rows)
    return {"model_version": model.model_version(), "pd": [round(float(p), 4) for p in pds]}


@app.post("/applications", dependencies=[Depends(officer)])
def apply(loan_amount: float = Form(), tenure_months: int = Form(), credit_score: int = Form(),
          salary_slip: UploadFile = File(), bank_statement: UploadFile = File(), kyc: UploadFile = File()):
    _needs(True)
    try:
        req = LoanRequest(loan_amount=loan_amount, tenure_months=tenure_months, credit_score=credit_score)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    with tempfile.TemporaryDirectory() as tmp:  # uploads are deleted after processing
        paths = {}
        for key, up in [("salary_slip", salary_slip), ("bank_statement", bank_statement), ("kyc", kyc)]:
            ext = Path(up.filename or "").suffix.lower()
            if ext not in ALLOWED:
                raise HTTPException(415, f"{key}: unsupported file type")
            data = up.file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise HTTPException(413, f"{key}: file larger than 5 MB")
            paths[key] = Path(tmp) / f"{key}{ext}"
            paths[key].write_bytes(data)
        return _process(paths, req)


@app.post("/applications/form", dependencies=[Depends(officer)])
def apply_form(body: dict = Body(...)):
    return _process_form(body)


@app.post("/applications/sample/{name}", dependencies=[Depends(officer)])
def apply_sample(name: str):
    profile = profiles.active()
    base = SAMPLES / profile.name
    if profile.name == "bank_docs":
        folders = {p.name: p for p in base.iterdir() if p.is_dir()} if base.exists() else {}
        if name not in folders:
            raise HTTPException(404, "Unknown sample. Run: python -m data.samples")
        d = folders[name]
        req = LoanRequest(**json.loads((d / "application.json").read_text()))
        return _process({k: d / f"{k}.pdf" for k in ("salary_slip", "bank_statement", "kyc")}, req)
    files = {p.stem: p for p in base.glob("*.json")} if base.exists() else {}
    if name not in files:
        raise HTTPException(404, "Unknown sample. Run: python -m data.samples")
    return _process_form(json.loads(files[name].read_text()))


@app.get("/cases/{case_id}", dependencies=[Depends(viewer)])
def get_case(case_id: str):
    try:
        return agent.copilot().get(case_id)
    except KeyError:
        raise HTTPException(404, "Case not found")


@app.post("/cases/{case_id}/decision")
def decide(case_id: str, body: Decision, user: security.User = Depends(officer)):
    name = user.name if user.authenticated else body.officer
    try:
        case = agent.copilot().decide(case_id, name, body.decision, body.reason)
    except KeyError:
        raise HTTPException(404, "Case not found")
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    observability.count("override" if case["decision"]["override"] else "decision_agreed")
    return case


@app.get("/cases/{case_id}/audit", dependencies=[Depends(viewer)])
def case_audit(case_id: str):
    return agent.copilot().audit.read(case_id)


@app.get("/ask", dependencies=[Depends(viewer)])
def ask(q: str):
    if not 3 <= len(q) <= 500:
        raise HTTPException(422, "Question must be 3-500 characters")
    return rag.ask(q)


@app.get("/governance", dependencies=[Depends(viewer)])
def governance_report():
    folder = registry.version_dir()
    out = {n: json.loads((folder / f"{n}.json").read_text()) for n in ("report", "fairness", "drift")}
    out["audit_chain_intact"] = agent.copilot().audit.verify()
    return out


@app.get("/monitoring", dependencies=[Depends(viewer)])
def monitoring():
    return monitor.report()


@app.post("/admin/rollback")
def rollback(user: security.User = Depends(admin)):
    try:
        version = registry.rollback()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    agent.copilot().audit.write("registry", "rollback", {"by": user.name, "to": version})
    return {"model_version": version}

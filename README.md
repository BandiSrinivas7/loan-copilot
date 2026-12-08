<div align="center">

# 🏦 Loan Underwriting Copilot

**An end-to-end credit-risk system: train, test, gate, serve, explain, and keep a human in charge.**

![Python](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![LangGraph](https://img.shields.io/badge/workflow-LangGraph-8A2BE2)
![Tests](https://img.shields.io/badge/tests-67%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-Kaggle%20Loan%20Default-20BEFF)
![Status](https://img.shields.io/badge/status-portfolio%20project-orange)

![screenshot](docs/screenshot.png)

</div>

> **Read this first.** This is a portfolio project. The Kaggle data looks artificially generated
> (see `docs/DATA_CARD.md`) and the lending policy is invented. Nothing here is fit for real lending
> decisions or claims regulatory compliance.

---

## 📌 Contents
[What it does](#-what-it-does) · [Architecture](#-architecture) · [How a decision is made](#-how-a-decision-is-made) ·
[Quick start](#-quick-start) · [Results](#-results) · [Model efficiency](#-model-efficiency) ·
[Quality gates](#-quality-gates) · [Load test](#-load-test) · [API](#-api) · [Docker](#-docker) ·
[Layout](#-layout) · [Limits](#-limits-and-what-is-still-needed)

---

## 💡 What it does

A bank loan officer fills in an application. The system then:

| Step | What happens | Why a bank cares |
|---|---|---|
| 1. **Score** | A calibrated model estimates the probability of default (PD) | A PD of 20% should mean about 20% really default |
| 2. **Explain** | The top factors behind the score are listed in plain words | Officers and regulators need reasons |
| 3. **Check policy** | Written rules are applied and the matching clauses are cited | Decisions can be traced to a rule |
| 4. **Draft a memo** | A credit memo is written for the officer | Saves time |
| 5. **Wait for a human** | The case pauses until an officer approves, refers or declines | The model advises; a person decides |
| 6. **Record** | Every step goes into a tamper-evident audit log | Audit and dispute handling |

Around that sits the engineering a real team needs: gated releases, rollback, drift monitoring,
fairness screens, role-based access and tests.

---

## 🧭 Architecture

```mermaid
flowchart LR
    CSV[("Loan_default.csv<br/>255,347 loans")] --> T["Training pipeline<br/>python -m pipeline.run"]
    T --> G{"Quality<br/>gates"}
    G -- pass --> R[("Model registry<br/>versioned, checksummed")]
    G -- fail --> X["Exit code 1<br/>live model stays"]
    R --> S["FastAPI service<br/>+ web form"]
    S --> W["LangGraph workflow<br/>score, policy, memo"]
    W --> H(["Human credit officer<br/>decides"])
    H --> A[("Hash-chained<br/>audit log")]
    S --> M["Monitoring<br/>drift, overrides, audit check"]
    A --> M
```

Three parts, each with its own command:

| Part | Command | Job |
|---|---|---|
| **Training** | `python -m pipeline.run` | Builds, tests and (if good enough) releases a model. About 5 minutes on 2 CPU cores. |
| **Serving** | `uvicorn app.api:app` | API and web form; runs the review workflow. |
| **Monitoring** | `python -m pipeline.monitor` | Compares live inputs with training data (PSI), counts officer overrides, checks the audit log. |

Two **profiles** share this machinery: `loan_default` (the Kaggle file, default) and `bank_docs`
(synthetic salary-slip, bank-statement and KYC applicants with PDF and OCR intake). Each has its own
features, policy, model registry and tests. Choose one per deployment with `MODEL_PROFILE`.

### The training pipeline in detail

```mermaid
flowchart TD
    A["Kaggle CSV"] --> B["Convert and validate<br/>types, ranges, duplicates"]
    B --> C["Split 60 / 20 / 20<br/>by hash of LoanID"]
    C --> D["Train 60%<br/>tune logistic and XGBoost<br/>5-fold CV"]
    D --> E{"Pick by CV log loss<br/>simpler wins a near-tie"}
    E --> F["Calibrate 20%<br/>Platt only if it helps"]
    F --> H["Test 20%<br/>AUC, ECE, risk bands,<br/>fairness, drift"]
    H --> I{"Gates pass?"}
    I -- yes --> J["Promote to registry"]
    I -- no --> K["Stop, keep live model"]
```

Design choices worth knowing:
- **Split by a hash of the loan ID**, so the same loan can never land in two sets and reruns give the same split.
- **Monotonic models**: more debt can never lower the risk score, so the model behaves sensibly and is easier to defend.
- **Simpler model wins ties**: logistic regression is chosen unless XGBoost beats it by more than 0.001 log loss.
- **No pickle files**: models are stored as JSON with a sha256 checksum, verified on every load.

### What happens when an officer submits a case

```mermaid
sequenceDiagram
    actor Officer as Credit officer
    participant API as FastAPI
    participant Graph as LangGraph
    participant Model as Model (JSON, checksummed)
    participant Policy as Policy rules + retrieval
    participant Audit as Audit log
    Officer->>API: submit application (X-API-Key)
    API->>Graph: start case
    Graph->>Model: score
    Model-->>Graph: PD + top factors
    Graph->>Policy: check rules, cite clauses
    Policy-->>Graph: APPROVE / REFER / DECLINE
    Graph->>Graph: draft credit memo
    Graph-->>Officer: pause for review
    Officer->>API: decision
    API->>Audit: append record
    Audit-->>Officer: case closed
```

---

## ⚖️ How a decision is made

The model gives a probability; the policy turns it into a recommendation.

```mermaid
flowchart TD
    S(["Applicant scored: PD"]) --> R1{"Age under 18?"}
    R1 -- yes --> DEC["DECLINE"]
    R1 -- no --> R2{"PD at or above 25%?"}
    R2 -- yes --> DEC
    R2 -- no --> R3{"Any policy rule triggered?<br/>loan ends after age 70, income under 20,000,<br/>DTI over 0.85, credit score under 350,<br/>loan over 3x income, unemployed without cosigner"}
    R3 -- yes --> REF["REFER to officer"]
    R3 -- no --> R4{"PD at or above 15%?"}
    R4 -- yes --> REF
    R4 -- no --> APP["APPROVE"]
```

The recommendation is advice. If an officer decides differently from an APPROVE or DECLINE
recommendation, it is logged as an **override** and counted by the monitor. Referrals are not overrides.

The policy lives in `policies/loan_default_policy.md` (clauses LD-1.1 to LD-5.4, all fictional).

---

## 🚀 Quick start

Python 3.13.

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
# put the Kaggle file at datasets/Loan_default.csv  (see datasets/README.md)
python -m data.samples            # fictional sample applicants
python -m pipeline.run            # train, test, gate, promote
python -m pipeline.benchmark      # efficiency and ablation report
python -m app.evaluate            # policy retrieval and latency checks
pytest -q
uvicorn app.api:app --reload      # http://localhost:8000  (API docs: /docs)
```

No data file yet? `python -m pipeline.run --demo` trains on a synthetic stand-in with the same
columns. Use it only to try the app; a demo model can never replace a live one. Faster tuning: `--trials 8`.

---

## 📊 Results

Measured on **50,847 held-out loans** the model never saw in training.

| Measure | Value | Plain meaning |
|---|---|---|
| ROC AUC (95% interval) | **0.674** (0.667–0.680) | Modest ranking power; the data has weak signal |
| Cross-validated AUC: logistic / tuned XGBoost | 0.6705 / 0.6697 | Tie, so the simpler model was selected |
| Calibration error (ECE) | **0.0032** | Predicted risk matches observed risk closely |
| Disparate-impact ratio, model risk bands: age / marital status | 0.994 / 0.991 | Model treats groups alike (screen: ≥ 0.80) |
| Same screen on final recommendations: age / marital status | **0.814** / 0.997 | Policy rules shift the age result (see below) |

### Do the risk bands work?

Observed default rate by the model's risk band (predicted rates are within 0.5 points):

| Band | Share of applicants | Observed default rate |
|---|---|---|
| 🟢 Low (PD < 15%) | 80% | 8.8% |
| 🟡 Medium (15–25%) | 15% | 18.3% |
| 🔴 High (≥ 25%) | 5% | 35.8% |

Higher band means more defaults, in the right proportions.

### What do the final recommendations achieve?

Model plus policy rules, portfolio default rate 11.5%:

| Recommendation | Share of applicants | Observed default rate |
|---|---|---|
| ✅ Approve | 53.1% | **8.2%** |
| 🟡 Refer to an officer | 42.0% | 12.9% |
| ⛔ Decline | 4.9% | **35.8%** |

> **Caveat:** policy thresholds (risk bands, rule limits, and the minimum age of 18) were set after
> looking at this same held-out split, so these rows are slightly optimistic. The AUC, calibration and
> risk-band results do not depend on that choice.

### A fairness finding

The model never sees age or marital status. Its age ratio is 0.994. But rule **LD-1.2** (a loan may
not end after age 70) refers more applicants aged 60+ (50.5% against about 40% for the others), which
drops the age ratio of the *final recommendations* to **0.814**, only just above the 0.80 screen.
The model is not the cause; the policy rule is, and it deserves legal and business review before any real use.

---

## ⚡ Model efficiency

| | Typical untuned XGBoost (depth 6, 300 trees) | Selected: monotonic logistic regression |
|---|---|---|
| Test AUC | 0.655 | **0.674** |
| Full scoring call with explanation, p50 / p95 | 1.3 / 1.4 ms | **0.07 / 0.10 ms** |
| Model file | 2,024 KB | **1.1 KB** |

The speed (about 18×) and size (about 1,800×) gains are measured against this untuned baseline, which
overfits. The tuned XGBoost (depth 1, 1,629 trees) matched the logistic model's accuracy in cross-validation
but was not timed or sized, because it was not selected. The honest claim is: same accuracy as a tuned
boosted model, far simpler, and faster than a typical untuned one.
The 20 ms release gate measures the model alone (0.012 / 0.018 ms); the table above includes feature engineering.

### What the fairness and leakage choices cost

Logistic AUC on the same split. These variants are **not deployed**.

| Features | AUC |
|---|---|
| Deployed (no age, no interest rate) | 0.674 |
| + interest rate | 0.711 |
| + age | 0.730 |
| + both (these two columns only; other excluded columns were not tested) | 0.757 |

- **Interest rate is excluded** because lenders usually set it after judging risk, so using it would leak the answer.
- **Age is excluded** from the model to avoid age-based pricing of risk (age appears only in policy rules LD-1.1 and LD-1.2).
- **The price:** lower accuracy, and a calibration gap. 18–29 year olds default at 19.8% but are predicted at 11.5%;
  over-60s default at 5.0% but are predicted at 11.4%. Details in `docs/MODEL_CARD.md`.

---

## 🚦 Quality gates

A model is released only if **all** of these hold:

| Gate | Threshold |
|---|---|
| Ranking power | AUC ≥ 0.65 (0.74 for `bank_docs`; this data has weaker signal) |
| Calibration | ECE ≤ 0.025 |
| Fairness | disparate impact ≥ 0.80 (fails if it cannot be assessed) |
| Speed | p95 scoring time ≤ 20 ms |
| No regression | AUC no more than 0.005 below the live model |

Otherwise the pipeline exits with code 1 and the live model stays. A model trained with `--demo` can never replace a live one.

---

## 🏋️ Load test

2-core container, load generator on the same machine, 20 concurrent clients, 500 requests each.
Raw output is in `docs/loadtest_result.txt`; measure again on your own host.

| Request | Throughput | p50 / p95 | Errors |
|---|---|---|---|
| Batch score, 100 applicants | 237 req/s | 85 / 113 ms | 0 |
| Full case: form to memo, no LLM | 98 req/s | 195 / 246 ms | 0 |

---

## 🔌 API

| Method | Path | Role |
|---|---|---|
| GET | `/health`, `/ready`, `/profile` | none |
| POST | `/applications/form` (loan_default), `/applications` (bank_docs documents) | officer |
| POST | `/applications/sample/{name}`, `/score/batch` | officer |
| POST | `/cases/{id}/decision` | officer (name taken from the key) |
| GET | `/cases/{id}`, `/cases/{id}/audit`, `/ask`, `/governance`, `/monitoring`, `/metrics` | viewer |
| POST | `/admin/rollback` | admin |

Roles are ordered **viewer < officer < admin**. Send the key in `X-API-Key`. Without `APP_API_KEYS`
(local development only) no key is needed. Interactive docs are at `/docs`.

---

## 🧩 Optional extras

- **LLM wording** for memos and policy answers: `export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1`
  (Ollama or any OpenAI-compatible API). Off by default. Only its guard function is unit-tested;
  it has not been run against a live model.
- **MLflow:** `USE_MLFLOW=1 python -m pipeline.run`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## 🐳 Docker

```bash
cp .env.example .env          # put long random keys in APP_API_KEYS
docker compose up --build     # mount datasets/Loan_default.csv; first start trains (about 5 minutes)
```

The image and compose file have **not been build-tested** here. The CI workflow builds the image and
smoke-tests it with synthetic stand-in data; run it on GitHub first. Put the service behind HTTPS
before exposing it. See `docs/RUNBOOK.md`.

---

## 🗂️ Layout

| Folder | Contents |
|---|---|
| `pipeline/` | ingest, train, evaluate, run, benchmark, monitor |
| `app/` | API, agent, profiles, rules, inference, registry, security, observability, governance |
| `data/`, `policies/`, `datasets/` | samples and stand-in data, fictional policies, where the Kaggle file goes |
| `tests/`, `scripts/`, `.github/` | 67 tests, load test, CI |
| `docs/` | model card, data card, runbook, interview guide, load-test output, screenshot |

## 📚 Further reading
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/DATA_CARD.md`](docs/DATA_CARD.md) ·
[`docs/RUNBOOK.md`](docs/RUNBOOK.md) · [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md)

---

## 🚧 Limits and what is still needed

Before any real lending:
- Real, legally obtained data and independent model validation
- Legal and compliance review, including data protection and RBI requirements
- Single sign-on instead of static keys; HTTPS; secrets manager
- PostgreSQL instead of SQLite to run more than one server; backups
- Encryption and retention rules for stored cases
- Per-case access control (any viewer key can read any case id it knows)
- Credit bureau integration; outcome feedback to measure live accuracy
- Gateway-level rate limiting (the built-in one is per process and per address)
- Alerting wired to `/metrics` and the monitor job; security testing

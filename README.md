# Loan Underwriting Copilot

An end-to-end credit-risk system built on the Kaggle **Loan Default Prediction** data set
(255,347 loans). It trains and tests a default model, gates its release, explains each score,
checks it against a written policy with clause citations, drafts a credit memo, and **waits for a
human credit officer to decide**.

> Portfolio project. The Kaggle data looks artificially generated (see `docs/DATA_CARD.md`) and the
> lending policy is invented. Nothing here is fit for real lending decisions or claims regulatory compliance.

![screenshot](docs/screenshot.png)

## Architecture
```
TRAINING   python -m pipeline.run   (about 5 minutes on 2 CPU cores)
  Loan_default.csv -> convert + validate -> split 60/20/20 by hash of LoanID
  -> tune logistic regression and XGBoost (5-fold CV) -> select -> calibrate -> test
  -> fairness, drift, risk-band and outcome reports -> QUALITY GATES -> registry (promote / rollback)

SERVING    FastAPI + web form
  form -> LangGraph: score -> policy rules + citations -> memo -> PAUSE for officer -> decision
  roles, rate limit, JSON logs, /metrics, /ready, hash-chained audit log

MONITORING python -m pipeline.monitor
  live inputs vs training reference (PSI), override rate, audit-log integrity
```
Two **profiles** share this machinery: `loan_default` (the Kaggle file, default) and `bank_docs`
(synthetic salary-slip / bank-statement / KYC applicants with PDF and OCR intake). Each has its own
features, policy, model registry and tests. Choose one per deployment with `MODEL_PROFILE`.

## Quick start (Python 3.13)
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
columns. Use it only to try the app. Faster tuning: `--trials 8`.

## Results on the real file (50,847 held-out loans)
| Measure | Value |
|---|---|
| ROC AUC (95% interval) | 0.674 (0.667-0.680) |
| Cross-validated AUC: logistic / tuned XGBoost | 0.6705 / 0.6697, so the simpler model was selected |
| Calibration error (ECE) | 0.0032 |
| Observed default rate by model risk band: low / medium / high | 8.8% / 18.3% / 35.8% (80% / 15% / 5% of applicants) |
| Disparate-impact ratio of the model's risk bands: age band / marital status | 0.994 / 0.991 |
| Same screen on the final recommendations (model plus policy rules): age band / marital status | 0.814 / 0.997 |

The age ratio drops from 0.994 to 0.814 once policy rules are applied: rule LD-1.2 (a loan may not end
after age 70) refers more applicants aged 60+ (50.5% referred against about 40% for the other age
bands). The model itself cannot see age; this effect comes entirely from the policy, and 0.814 only just
clears the 0.80 screen.

**What the recommendations achieve** (model plus policy rules, on held-out loans; portfolio default rate 11.5%):

| Recommendation | Share of applicants | Observed default rate |
|---|---|---|
| Approve | 53.1% | 8.2% |
| Refer to an officer | 42.0% | 12.9% |
| Decline | 4.9% | 35.8% |

Caveat: policy thresholds (risk bands, rule limits, and the minimum age of 18) were set after looking at
this same held-out split, so these rows are slightly optimistic. The AUC, calibration and risk-band
results do not depend on that choice.

## Model efficiency
| | Typical untuned XGBoost (depth 6, 300 trees) | Selected: monotonic logistic regression |
|---|---|---|
| Test AUC | 0.655 | 0.674 |
| Full scoring call with explanation, p50 / p95 | 1.3 / 1.4 ms | 0.07 / 0.10 ms |
| Model file | 2,024 KB | 1.1 KB |

The speed (about 18x) and size (about 1,800x) gains are measured against this untuned baseline, which
overfits. The tuned XGBoost (depth 1, 1,629 trees) matched the logistic model's accuracy in cross-validation
but was not timed or sized, because it was not selected. So the honest claim is: same accuracy as a tuned
boosted model, far simpler, and faster than a typical untuned one.
The 20 ms release gate measures the model alone (0.012 / 0.018 ms); the table above includes feature engineering.

**Cost of the fairness and leakage choices** (logistic AUC, same split; these models are not deployed):

| Features | AUC |
|---|---|
| Deployed (no age, no interest rate) | 0.674 |
| + interest rate | 0.711 |
| + age | 0.730 |
| + both (these two columns only; other excluded columns were not tested) | 0.757 |

Age and marital status are not model inputs (age appears only in policy rules LD-1.1 and LD-1.2). The interest rate is
excluded because lenders usually set it after judging risk, so using it would leak the answer.
The price is the accuracy gap above, and a calibration gap: 18-29 year olds default at 19.8% but are
predicted at 11.5%, while those over 60 default at 5.0% and are predicted at 11.4%. Details in `docs/MODEL_CARD.md`.

## Quality gates
A model is promoted only if: AUC >= 0.65, calibration error <= 0.025, disparate impact >= 0.80,
p95 scoring time <= 20 ms, and AUC no more than 0.005 below the live model. The AUC gate is lower
than for `bank_docs` (0.74) because this data set has weaker signal. Otherwise the pipeline exits
with code 1 and the live model stays.

## Load test (2-core container, load generator on the same machine, 20 concurrent, 500 requests each)
Raw output is saved in `docs/loadtest_result.txt`; measure again on your own host.

| Request | Throughput | p50 / p95 | Errors |
|---|---|---|---|
| Batch score, 100 applicants | 237 req/s | 85 / 113 ms | 0 |
| Full case: form to memo, no LLM | 98 req/s | 195 / 246 ms | 0 |

## Optional extras
- **LLM wording** for memos and policy answers: `export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1`
  (Ollama or any OpenAI-compatible API). Off by default. Only its guard function is unit-tested;
  it has not been run against a live model.
- **MLflow:** `USE_MLFLOW=1 python -m pipeline.run`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Docker
```bash
cp .env.example .env          # put long random keys in APP_API_KEYS
docker compose up --build     # mount datasets/Loan_default.csv; first start trains (about 5 minutes)
```
The image and compose file have **not been build-tested** here. The CI workflow builds the image and
smoke-tests it with synthetic stand-in data; run it on GitHub first. Put the service behind HTTPS
before exposing it. See `docs/RUNBOOK.md`.

## API
| Method | Path | Role |
|---|---|---|
| GET | `/health`, `/ready`, `/profile` | none |
| POST | `/applications/form` (loan_default), `/applications` (bank_docs documents) | officer |
| POST | `/applications/sample/{name}`, `/score/batch` | officer |
| POST | `/cases/{id}/decision` | officer (name taken from the key) |
| GET | `/cases/{id}`, `/cases/{id}/audit`, `/ask`, `/governance`, `/monitoring`, `/metrics` | viewer |
| POST | `/admin/rollback` | admin |

Send the key in `X-API-Key`. Without `APP_API_KEYS` (local development only) no key is needed.

## Layout
| Folder | Contents |
|---|---|
| `pipeline/` | ingest, train, evaluate, run, benchmark, monitor |
| `app/` | API, agent, profiles, rules, inference, registry, security, observability, governance |
| `data/`, `policies/`, `datasets/` | samples and stand-in data, fictional policies, where the Kaggle file goes |
| `tests/`, `scripts/`, `.github/` | 67 tests, load test, CI |

## What is still needed before real lending
- Real, legally obtained data and independent model validation
- Legal and compliance review, including data protection and RBI requirements
- Single sign-on instead of static keys; HTTPS; secrets manager
- PostgreSQL instead of SQLite to run more than one server; backups
- Encryption and retention rules for stored cases
- Per-case access control (any viewer key can read any case id it knows)
- Credit bureau integration; outcome feedback to measure live accuracy
- Gateway-level rate limiting (the built-in one is per process and per address)
- Alerting wired to `/metrics` and the monitor job; security testing

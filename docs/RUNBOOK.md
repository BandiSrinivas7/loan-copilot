# Runbook

| Task | Command |
|---|---|
| Train and promote | `python -m pipeline.run [--csv file] [--profile name]` (exit 1 if a gate fails) |
| Efficiency report | `python -m pipeline.benchmark` |
| Roll back | `python -m pipeline.run --rollback` or `POST /admin/rollback` |
| Check drift and audit chain | `python -m pipeline.monitor` (exit 2 means act) |
| Readiness | `GET /ready` |
| Metrics | `GET /metrics` (Prometheus text, viewer key) |

In Docker, prefix commands with `docker compose exec api`. The data file is mounted at `/srv/datasets/Loan_default.csv`.

## Scheduling (example crontab)
```
0 2 * * *  cd /srv/loan-copilot && docker compose exec -T api python -m pipeline.monitor || echo "ALERT"
```
Replace `echo` with your alerting tool.

## Incidents
| Symptom | Action |
|---|---|
| `/ready` returns 503 | Check logs; confirm a model is promoted; a checksum error means files changed, so retrain or restore |
| Drift alert | Confirm the data source is correct, investigate, then retrain on recent labelled data |
| Audit chain broken | Treat as a security incident: preserve `artifacts/audit.db`, compare with backups |
| Bad model released | Roll back, then record the reason |

## Notes
- The model registry, cases and audit log live in the `artifacts` volume. Back it up.
- Rebuilding the image does not replace the model in an existing volume. Run the pipeline to retrain.
- Run one server process; SQLite is not meant for scaling out.
- One profile per deployment (`MODEL_PROFILE`); each profile has its own registry under `artifacts/registry/`.
- Retraining on the full file takes about 5 minutes on 2 cores; use `--trials 8` to shorten it.
- Rotate API keys by editing `.env` and restarting.

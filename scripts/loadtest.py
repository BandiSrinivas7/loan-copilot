"""Simple load test against a running server.
    python scripts/loadtest.py --url http://localhost:8000 --requests 500 --concurrency 20
Set API_KEY if the server needs one, and raise RATE_LIMIT_PER_MIN on the server for the test."""
import argparse
import asyncio
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def run(url, n, concurrency):
    async with httpx.AsyncClient(base_url=url, timeout=30) as probe:
        name = (await probe.get("/profile")).json()["name"]
    if name == "bank_docs":
        applicant = {"age": 29, "monthly_income": 48000, "employment_years": 2, "existing_emi": 11000,
                     "bounced_payments": 1, "avg_bank_balance": 30000, "loan_amount": 500000,
                     "tenure_months": 48, "credit_score": 688}
    else:
        from data.samples import LOAN_CASES
        applicant = {k: v for k, v in LOAN_CASES["borderline"].items() if k != "reference"}
    targets = {"batch score (100 applicants)": ("/score/batch", {"applicants": [applicant] * 100}),
               "full case (documents to memo)": ("/applications/sample/borderline", None)}
    headers = {"X-API-Key": os.getenv("API_KEY", "")}
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=60) as client:
        for name, (path, body) in targets.items():
            gate, times, errors = asyncio.Semaphore(concurrency), [], 0

            async def one():
                nonlocal errors
                async with gate:
                    start = time.perf_counter()
                    try:
                        ok = (await client.post(path, json=body)).status_code == 200
                    except httpx.HTTPError:
                        ok = False
                    times.append((time.perf_counter() - start) * 1000)
                    errors += not ok

            start = time.perf_counter()
            await asyncio.gather(*(one() for _ in range(n)))
            q = statistics.quantiles(times, n=100)
            print(f"{name}: {n / (time.perf_counter() - start):.0f} req/s, "
                  f"p50 {q[49]:.0f} ms, p95 {q[94]:.0f} ms, errors {errors}/{n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=20)
    a = ap.parse_args()
    asyncio.run(run(a.url, a.requests, a.concurrency))

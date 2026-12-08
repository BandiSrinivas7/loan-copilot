# Interview Guide

## 3-minute demo script
1. (20s) Problem: loan assessment is slow, and AI in lending must be explainable and supervised.
2. (40s) Click **strong**: low risk, APPROVE. Point out that age is not a model input.
3. (50s) Click **borderline**: show the model factors, open the policy finding, read the memo.
4. (30s) Click **age limit**: the model sees low risk, but policy LD-1.2 (loan ends after 70) forces a referral.
5. (40s) Click **risky**, try to approve: blocked without a reason; add one, then show the audit trail.

## The story to tell
"I worked with 255,000 loans (153,000 for training), compared a simple and a complex model by cross-validation, and the simple one
won, so I shipped a 1 KB model that scores in 0.1 ms. I left out age and interest rate on purpose and measured
what that cost: AUC 0.674 instead of 0.757 with both added back. I also found that excluding age under-predicts risk for young
borrowers (11.5% predicted, 19.8% observed), and I documented it."

## Questions to prepare
| Question | Core of the answer |
|---|---|
| Why did logistic regression match XGBoost? | Weak, nearly independent features; cross-validated AUC 0.6705 vs 0.6697. Simpler wins on speed, size and explanation. |
| Why drop age? Isn't it predictive? | Yes (+0.056 AUC). Using age to price risk is a fairness and legal issue; I measured the cost and reported the calibration gap. |
| Why drop interest rate? | It is usually set after risk is judged, so it leaks the answer (+0.037 AUC). |
| Is 0.674 AUC good? | Modest. Adding back age and interest rate gave 0.757. The data looks synthetic, so I do not over-read it. |
| What do the recommendations achieve? | Approvals (53% of applicants) default at 8.2% against 11.5% overall; declines (4.9%) at 35.8%. Slightly optimistic because I set thresholds after looking at the test split. |
| Is the system fair by age? | The model cannot see age (ratio 0.994), but a policy rule on loan end age makes final approvals 0.814 for the 60+ group, so I flagged that rule for review. |
| Why monotonic constraints? | A better credit score or longer employment should never raise predicted risk; easier to defend. |
| How do you limit LLM hallucination? | Numbers and clause ids must exist in the context, else a template is used. It cannot catch wrong wording. The LLM path is untested against a live model. |
| What stops a bad model going live? | Quality gates, comparison with the live model, checksums and rollback. |
| What would you change for production? | Real data, login and roles, managed database, live monitoring with repayment outcomes, independent validation. |

## Resume lines (use only after you have run and understood the code)
- Built an end-to-end loan-default system on a 255k-loan data set: pipeline with quality gates, model registry and rollback,
  FastAPI service with role-based keys, LangGraph human approval, citation-backed policy checks and drift monitoring.
- Selected a monotonic logistic model by cross-validation (AUC 0.674, calibration error 0.003): 18x faster and
  about 1,800x smaller than an untuned XGBoost baseline (matching a tuned one in cross-validation); quantified the accuracy cost of excluding age and interest rate.

Say that the data appears synthetic.

## 8-week learning plan
| Weeks | Study | Improve |
|---|---|---|
| 1-2 | `data/`, `pipeline/`, `profiles.py` | Try Home Credit as a third profile |
| 3-4 | `rag.py`, `policy.py` | Embeddings plus a vector database; more test questions |
| 5-6 | `agent.py`, `llm.py` | Connect a local LLM and measure rejected outputs |
| 7-8 | `governance.py`, `api.py` | Add login, deploy, record the demo |

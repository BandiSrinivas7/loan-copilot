# Model Card: Personal Loan Default Model (loan_default profile)

## Purpose
Estimates probability of default to **support** a credit officer. Not for automated decisions.

## Data
Kaggle Loan Default Prediction file, 255,347 loans, default rate 11.6%. See `docs/DATA_CARD.md`.
Train 153,346 / calibration 51,154 / test 50,847 rows, split by hash of LoanID.

## Model
L2 logistic regression (C = 0.1) with sign constraints (credit score and years employed may only
lower risk; debt-to-income and loan-to-income may only raise it), log transform of income and loan
amount. Chosen over tuned monotonic XGBoost by 5-fold cross-validated log loss on training data
(0.3372 vs 0.3374, AUC 0.6705 vs 0.6697). Platt scaling was tested and not applied: it did not
lower log loss. Fitted weights are stored as a 1.1 KB JSON file.

Inputs (18): annual income, loan amount, loan-to-income, credit score, years employed, tenure,
debt-to-income, open credit lines, mortgage, dependents, co-signer, employment type (3 flags),
loan purpose (4 flags). Not inputs: age, marital status, education, gender, interest rate.

## Performance (held-out test set)
| Measure | Value |
|---|---|
| AUC (95% bootstrap interval) | 0.674 (0.667-0.680) |
| PR AUC / KS / Brier / log loss | 0.240 / 0.248 / 0.0963 / 0.3346 |
| Calibration error (ECE) | 0.0032 |
| High-risk band (PD >= 25%): share, recall, precision | 4.9%, 15.1%, 35.8% |
| Refer-or-decline (PD >= 15%): recall | 39.1% |

Risk bands are well calibrated: low 8.75% observed vs 8.80% predicted; medium 18.3% vs 18.5%;
high 35.8% vs 35.3%. Discrimination is modest: about 61% of defaulters sit in the low-risk band.
For reference, adding age and interest rate to the same logistic model raises AUC to 0.757 (other excluded columns were not tested).

## Fairness testing
Approval means PD below 25%; low risk means PD below 15%. The disparate-impact ratio is the lower of the
two group ratios (lowest group rate divided by highest). Groups under 100 rows are skipped; if fewer than two
groups remain, the release gate fails rather than passing silently. This table screens the model's probabilities only.
| Attribute | Group results | Ratio | Gate |
|---|---|---|---|
| Age band | approval 94.9-95.5%; low-risk 79.9-80.3% | 0.994 | pass (>= 0.80) |
| Marital status | approval 95.0-95.2%; low-risk 79.6-80.4% | 0.991 | pass |

**These near-perfect ratios are mostly a consequence of removing age.** The model cannot tell age
groups apart, so it treats them alike, but their real default rates differ widely:

| Age band | Predicted default | Observed default |
|---|---|---|
| 18-29 | 11.5% | 19.8% |
| 30-44 | 11.6% | 12.7% |
| 45-59 | 11.6% | 8.1% |
| 60+ | 11.4% | 5.0% |

So young applicants are under-predicted and older ones over-predicted (calibration gap 8.2 points).
This is the trade-off of excluding age: equal treatment by age, at the cost of accuracy and of cross-subsidy
from older to younger borrowers. Whether that is acceptable is a policy and legal question, not a modelling one.
Marital status shows a small gap (1.3 points). Gender, region and intersections were not tested.

**Final recommendations (model plus policy rules)** are screened separately and reported, not gated
(`recommendation_fairness` in `report.json`), because policy rules may legitimately use age:
| Attribute | Approve rate by group | Ratio |
|---|---|---|
| Age band | 18-29: 55.0%, 30-44: 54.9%, 45-59: 55.2%, 60+: 45.0% | 0.814 |
| Marital status | 53.0-53.2% | 0.997 |

The 60+ group is referred more often (50.5% against about 40%) because rule LD-1.2 refers loans that end after
age 70. Since the ratio only just clears 0.80, that rule deserves legal and business review before use.
An earlier draft of the policy declined every applicant under 21 (5.7% of the data); a review showed this
drove the age ratio to 0.75, so the minimum age was set to the legal age of 18. That change was made after
seeing test-split results.

## Explainability
Per-feature contributions in log-odds relative to the average applicant (exact for the linear model
with independent features). "Raises risk" for a feature value means higher than the average applicant,
not high in absolute terms. Loan amount, income and loan-to-income are correlated, so credit shared between
them should be read with care. Explanations describe the model, not cause and effect.

## Monitoring
PSI per feature: below 0.1 stable, 0.1-0.25 watch, 0.25 and above alert. Binary features are binned
by value. A simulated downturn (income -25%, credit score -50, debt-to-income +0.15) raised alerts on
annual income, credit score and debt-to-income; the same-population check was clean. `pipeline.monitor` checks
the latest 1,000 live cases once there are at least 200. It does not measure accuracy, which needs repayment outcomes.

## Limitations and failure cases
- The data appears synthetic, so real-world performance is unknown.
- Policy thresholds (risk bands, rule limits, minimum age) were set after inspecting the test split, so the
  recommendation-mix figures are slightly optimistic; AUC, calibration and band results are unaffected.
- Inputs are limited to plausible ranges (income 1,000-100,000,000; loan 100-100,000,000), far wider than the
  training range, so scores for values outside income 15,000-150,000 or loan 5,000-250,000 are extrapolations.
- Thin files, irregular income and forged inputs are not handled; credit score is entered by hand.
- Inputs outside the training range (income 15,000-150,000, loan 5,000-250,000) give unreliable scores.
- No repayment outcomes are fed back, so live accuracy is unmeasured.

## Governance controls
Mandatory human decision, written reason for overrides, model version stored with every recommendation,
checksummed model files with rollback, hash-chained audit log (detects edits and mid-chain deletion, not
removal of the newest entries; anyone able to rewrite the whole database could rebuild the chain).

## Regulatory context
RBI published a FREE-AI committee report (Aug 2025) and draft guidance on model risk management (June 2026).
The controls above are inspired by those themes. No compliance assessment has been done; check the current
status of both before quoting them.

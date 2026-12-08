# Data Card: Loan Default Prediction Dataset (Kaggle, nikhil1e9)

| Item | Value |
|---|---|
| File | `Loan_default.csv`, 255,347 rows, 18 columns |
| Default rate | 11.6% (target column `Default`) |
| Missing values / duplicate IDs | none found |
| Licence | not stated on the pages I could read; check Kaggle before redistributing (the file is not in this repo) |
| Origin | I could not confirm; public notebooks describe it as a Coursera challenge data set |

## Why I treat it as synthetic
The numeric columns are almost evenly spread and nearly uncorrelated with each other (largest absolute
correlation between numeric features: 0.005). Real loan books do not look like that. Treat results as
a demonstration of method, not evidence about real borrowers.

## Columns and how they are used
| Original column | Used as | Role |
|---|---|---|
| LoanID | applicant_id | split key |
| Income | annual_income (kept in the file's units; currency not stated) | model input |
| LoanAmount, LoanTerm | loan_amount, tenure_months | model input |
| CreditScore, DTIRatio, NumCreditLines | same | model input |
| MonthsEmployed | employment_years (divided by 12) | model input |
| HasMortgage, HasDependents, HasCoSigner | 0/1 flags | model input |
| EmploymentType, LoanPurpose | one-hot (bases: full-time, auto) | model input |
| (derived) | loan_to_income | model input |
| Age | age | policy rules only (LD-1.1, LD-1.2); fairness bands |
| MaritalStatus | marital_status | fairness testing only |
| Education | education | kept, not used |
| InterestRate | interest_rate | ablation report only |
| Default | defaulted | target |

## Decisions
- **Age excluded from the model** to avoid age-based pricing of risk. Cost: AUC 0.674 instead of 0.730 with it.
- **Interest rate excluded** as likely leakage (lenders set it after assessing risk). Cost: AUC 0.711 with it.
- **Marital status and education excluded** as protected or proxy attributes.
- **Split** 60/20/20 by hash of LoanID, so a row never moves between sets: 153,346 train, 51,154 calibration, 50,847 test.

## Known issues
- Signal is weak: adding age and interest rate to the deployed features gives a logistic AUC of 0.757 (other excluded columns were not tested).
- Age strongly predicts default in this data (18-29: 19.8%, 60+: 5.0%), which the deployed model deliberately ignores.
- Policy thresholds were designed after inspecting the test split (see README caveat).
- No time dimension, so drift can only be simulated, and there are no real repayment outcomes.

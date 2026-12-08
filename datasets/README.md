# Data set

Put the Kaggle file here as `Loan_default.csv`:

1. Download "Loan Default Prediction Dataset" (user nikhil1e9) from Kaggle and unzip it.
2. Save `Loan_default.csv` in this folder (255,347 rows, 18 columns).
3. Run `python -m pipeline.run` from the project folder.

The file is not part of this repository: its licence is not stated on the pages I could read, so check
the Kaggle page before redistributing it. `.gitignore` keeps CSV files here out of Git.

Expected columns: LoanID, Age, Income, LoanAmount, CreditScore, MonthsEmployed, NumCreditLines,
InterestRate, LoanTerm, DTIRatio, Education, EmploymentType, MaritalStatus, HasMortgage,
HasDependents, LoanPurpose, HasCoSigner, Default.

No file yet? `python -m pipeline.run --demo` trains on a synthetic stand-in with the same columns.
Use it only to try the app; its numbers mean nothing.

# Demo Lending Policy for the Loan Default Data Set (ILLUSTRATIVE, FICTIONAL)
This policy is invented for a portfolio project. It is not a regulation or any real lender's policy.
Amounts are in the data set's own currency units; the currency is not stated.

## LD-1.1 Minimum age
The applicant must be at least 18 years old, the legal age to sign a loan. Applications from younger applicants are declined.

## LD-1.2 Age at loan end
The applicant's age at the final instalment must not be above 70 years. Loans that end after the age of 70 are referred for manual review.

## LD-1.3 Minimum income
Annual income below 20,000 is referred for manual review.

## LD-2.1 Debt-to-income ratio
The debt-to-income ratio is existing debt payments divided by income. A ratio above 0.85 is referred for manual review.

## LD-2.2 Credit score
A credit score below 350 is referred for manual review.

## LD-2.3 Loan size
A loan amount of more than 3 times annual income is referred for manual review.

## LD-3.1 Employment
An unemployed applicant without a co-signer is referred for manual review.

## LD-4.1 Model risk bands
A predicted probability of default below 15 percent is low risk. From 15 percent to below 25 percent is medium risk and is referred. At 25 percent or above is high risk and the system recommends decline.

## LD-5.1 Human approval
No loan is approved or declined by the system alone. A named credit officer must record the final decision.

## LD-5.2 Overrides
A credit officer who decides differently from the system recommendation must record a written reason.

## LD-5.3 Attributes not used by the model
Age, gender, marital status and education must not be inputs to the credit model. Age is used only by the policy rules LD-1.1 and LD-1.2. These attributes may be used to test the model for unfair outcomes.

## LD-5.4 Interest rate
The interest rate is set after risk is assessed, so it must not be an input to the credit model.

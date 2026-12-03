# Credit Risk: Probability of Default, Expected Loss and FICO Rating Bands

**Business questions:** How likely is a borrower to default, how much could the bank lose, and how can FICO scores be grouped into a simple rating scale?

Completed as part of the **JPMorgan Chase & Co. Quantitative Research virtual experience on Forage** (a job simulation).

## Key results
- **Default rate:** 18.5% of 10,000 borrowers defaulted.
- **Strongest risk signals:** credit lines outstanding (correlation with default 0.86) and total debt outstanding (0.76); higher FICO scores and longer employment lower the risk.
- **Models (test set, 2,000 borrowers):**

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic regression | 98.60% | 0.9985 |
| Decision tree | 99.60% | 0.9930 |
| Random forest | 99.55% | 0.9997 |
| Gradient boosting | 99.60% | 0.9998 |

- **Expected loss:** about **$1.42M** across the test set, assuming a 10% recovery rate.
- **FICO rating bands** (optimal cut points found with dynamic programming):

| Rating | FICO range | Borrowers | Default rate |
|---|---|---|---|
| 1 (highest risk) | 408 – 520 | 301 | 66.1% |
| 2 | 521 – 580 | 1,407 | 38.1% |
| 3 | 581 – 640 | 3,438 | 20.4% |
| 4 | 641 – 696 | 3,197 | 10.5% |
| 5 (lowest risk) | 697 – 850 | 1,657 | 4.6% |

## Approach
1. **Explore:** check for missing values and outliers (IQR method), and measure each feature's correlation with default (point-biserial).
2. **Model:** train logistic regression, decision tree, random forest and gradient boosting on an 80/20 split, and compare them on accuracy and AUC-ROC.
3. **Expected loss:** for any loan, expected loss = probability of default × loan amount × (1 − recovery rate). Wrapped in a reusable function.
4. **FICO bucketing:** sort borrowers by FICO score and use dynamic programming to choose the 4 cut points that maximise the log-likelihood of defaults within each band, giving a 5-level rating scale.

## Files
| File | What it does |
|---|---|
| `credit_risk.ipynb` | Exploration, the four default models, model comparison and the expected-loss function |
| `fico_buckets.py` | FICO bucketing with dynamic programming, with step-by-step comments |
| `Task 3 and 4_Loan_Data.csv` | Loan book data: 10,000 borrowers, 8 columns |

## How to run
1. `pip install pandas numpy scipy scikit-learn matplotlib`
2. Run `credit_risk.ipynb` in Jupyter with the CSV in the same folder.
3. `fico_buckets.py` reads `Task_3_and_4_Loan_Data.csv` (with underscores), so rename the CSV or change the file name in the script, then run `python fico_buckets.py`.

## Limitations
- The near-perfect scores reflect a simulated dataset in which a few features separate defaulters very cleanly. Real loan books are much noisier, and the models would need out-of-time validation before use.

## Tools
Python (pandas, NumPy, SciPy, scikit-learn, Matplotlib), Jupyter

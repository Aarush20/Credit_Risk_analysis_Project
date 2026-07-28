# ============================================================
# FICO SCORE BUCKETING — Full code with plain English explanation
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# STEP 1 — LOAD THE DATA
# ============================================================
# We only care about two columns:
#   fico_score : the credit score (a number 300–850)
#   default    : did they fail to repay? (1 = yes, 0 = no)

df = pd.read_csv("Task_3_and_4_Loan_Data.csv")

fico    = df["fico_score"].values   # array of 10,000 FICO scores
default = df["default"].values      # array of 10,000 zeros and ones

print("Total borrowers:", len(fico))
print("FICO range:", fico.min(), "to", fico.max())
print("Overall default rate:", round(default.mean() * 100, 1), "%")
# Output: Overall default rate: 18.5%
# So roughly 1 in 5 borrowers defaulted


# ============================================================
# STEP 2 — SORT EVERYTHING BY FICO SCORE
# ============================================================
# Dynamic Programming requires data to be in order
# (low FICO first, high FICO last)

order   = np.argsort(fico)     # get the indices that would sort fico
fico_s  = fico[order]          # sorted FICO scores
default_s = default[order]     # default labels, same order

# Get the unique FICO values — these are the "positions" we can cut between
# (No point treating 637 and 637 as separate cut points)
unique_fico = np.unique(fico_s)
n = len(unique_fico)           # 374 unique values in this dataset

print("\nUnique FICO values:", n)   # 374


# ============================================================
# STEP 3 — DECIDE HOW MANY BUCKETS
# ============================================================
# Charlie said she needs categorical input for her model.
# We choose 5 buckets (you can change this to any number).

N_BUCKETS = 5


# ============================================================
# STEP 4 — BUILD CUMULATIVE ARRAYS (the speed trick)
# ============================================================
# The DP will ask "what is the default rate between FICO position i and j?"
# millions of times. We don't want to re-scan the data each time.
#
# Solution: build a running total (cumulative sum) upfront.
# Then any segment [i, j] is just: total_at_j - total_at_i
# That's ONE subtraction instead of scanning thousands of rows.

cum_cnt = np.zeros(n + 1)   # cumulative count of borrowers
cum_def = np.zeros(n + 1)   # cumulative count of defaults

for i, score in enumerate(unique_fico):
    # find all rows in sorted array with this exact FICO score
    idx_start = np.searchsorted(fico_s, score, side="left")
    idx_end   = np.searchsorted(fico_s, score, side="right")

    count    = idx_end - idx_start                    # how many people have this score
    defaults = default_s[idx_start:idx_end].sum()     # how many defaulted

    cum_cnt[i + 1] = cum_cnt[i] + count
    cum_def[i + 1] = cum_def[i] + defaults

# Now: to get stats for unique_fico[i:j], just do:
#   total borrowers = cum_cnt[j] - cum_cnt[i]
#   total defaults  = cum_def[j] - cum_def[i]


# ============================================================
# STEP 5 — THE COST FUNCTION (log-likelihood)
# ============================================================
# For any proposed bucket covering unique_fico[i] to unique_fico[j-1]:
# What is the log-likelihood score?
#
# Formula:
#   p  = default rate in this bucket
#   LL = n * [p*log(p) + (1-p)*log(1-p)]
#
# Plain English:
#   We assume every borrower in this bucket has the SAME default probability p.
#   Log-likelihood measures how well that assumption fits the actual data.
#   Higher LL = better fit = this bucket cleanly separates defaulters from non-defaulters.
#
# We want to MAXIMIZE total log-likelihood across all buckets.

def segment_log_likelihood(i, j):
    """
    Calculate log-likelihood for the bucket covering unique_fico[i:j].
    i and j are positions in the unique_fico array (not actual FICO values).
    """
    count    = int(cum_cnt[j] - cum_cnt[i])   # borrowers in this bucket
    defaults = int(cum_def[j] - cum_def[i])   # defaults in this bucket

    if count == 0:
        return 0.0

    p = defaults / count               # default rate in this bucket
    p = np.clip(p, 1e-10, 1 - 1e-10)  # avoid log(0) which is undefined

    return count * (p * np.log(p) + (1 - p) * np.log(1 - p))


# ============================================================
# STEP 6 — DYNAMIC PROGRAMMING
# ============================================================
# Goal: find the 4 cut points that maximize total log-likelihood.
#
# Key idea:
#   dp[k][j] = best log-likelihood score using k buckets
#              for the first j unique FICO values
#
# To fill dp[k][j], try every possible starting point i for the last bucket:
#   dp[k][j] = max over i of: dp[k-1][i] + cost(i, j)
#
# We also store WHERE each optimal split was, so we can trace back
# the actual boundary positions at the end.

NEG_INF = float("-inf")

# Create 2D tables filled with "not computed yet"
dp    = [[NEG_INF] * (n + 1) for _ in range(N_BUCKETS + 1)]
split = [[0]       * (n + 1) for _ in range(N_BUCKETS + 1)]

# Base case: 0 buckets, 0 values = cost of 0
dp[0][0] = 0.0

# Fill the table
for k in range(1, N_BUCKETS + 1):          # for each number of buckets
    for j in range(k, n + 1):              # for each ending position
        for i in range(k - 1, j):         # try every possible start of last bucket
            if dp[k - 1][i] == NEG_INF:
                continue                   # skip impossible states

            score = dp[k - 1][i] + segment_log_likelihood(i, j)

            if score > dp[k][j]:           # if this is better than what we had
                dp[k][j]    = score        # save the score
                split[k][j] = i            # save WHERE we split

print("\nDP complete. Best total log-likelihood:", round(dp[N_BUCKETS][n], 2))


# ============================================================
# STEP 7 — TRACE BACK THE BOUNDARIES
# ============================================================
# The split table tells us: "to achieve dp[k][j], the last bucket started at split[k][j]"
# We trace backwards from dp[5][374] to recover all 4 cut points.

def find_boundaries(k, j):
    """Recursively trace back through split table to find boundary positions."""
    if k == 1:
        return []                              # no more splits needed
    i = split[k][j]                           # where did bucket k start?
    return find_boundaries(k - 1, i) + [i]   # recurse for k-1 buckets

boundary_positions = find_boundaries(N_BUCKETS, n)

# Convert positions in unique_fico array → actual FICO score values
boundary_scores = [int(unique_fico[pos]) for pos in boundary_positions]

print("\nOptimal cut points (FICO scores):", boundary_scores)
# These are the 4 lines we draw on the number line


# ============================================================
# STEP 8 — BUILD THE RATING MAP
# ============================================================
# A simple function: give it a FICO score, it returns a rating 1–5.
# Rating 1 = worst (lowest FICO, highest default risk)
# Rating 5 = best  (highest FICO, lowest default risk)

def make_rating_map(bounds):
    """
    bounds: list of boundary FICO scores e.g. [521, 581, 641, 697]

    Returns a function that converts any FICO score to a rating.
    """
    bounds_sorted = sorted(bounds)

    def get_rating(score):
        for idx, boundary in enumerate(bounds_sorted):
            if score < boundary:
                return idx + 1          # found the bucket, return its rating
        return len(bounds_sorted) + 1  # above all boundaries = best rating

    return get_rating


rate = make_rating_map(boundary_scores)

# Apply it to the whole dataset
df["fico_rating"] = df["fico_score"].apply(rate)


# ============================================================
# STEP 9 — PRINT RESULTS
# ============================================================

print("\n" + "="*55)
print("  FINAL RATING MAP")
print("="*55)
print(f"  {'Rating':<8} {'FICO Range':<20} {'Count':<8} {'Default Rate'}")
print("-"*55)

all_bounds = [fico.min() - 1] + boundary_scores + [fico.max() + 1]

for i in range(N_BUCKETS):
    lo = all_bounds[i]
    hi = all_bounds[i + 1]

    if i == 0:
        mask = fico < hi
    elif i == N_BUCKETS - 1:
        mask = fico >= lo
    else:
        mask = (fico >= lo) & (fico < hi)

    count       = mask.sum()
    default_rate = default[mask].mean() * 100

    print(f"  {i+1:<8} {int(lo)+1:>3} – {int(hi):>3}           {count:<8} {default_rate:.1f}%")

print("="*55)

print("\nSample output (first 10 rows):")
print(df[["customer_id", "fico_score", "fico_rating", "default"]].head(10).to_string(index=False))

print("\nHow many people in each rating:")
print(df["fico_rating"].value_counts().sort_index())

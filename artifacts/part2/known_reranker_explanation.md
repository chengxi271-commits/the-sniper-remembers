# Known-deployer reranker: bounded explanation

The final addition is a 25% LightGBM specialist applied only when the deployer has target-wallet history. The base selector remains the other 75%, and unseen-deployer scores are unchanged.

## What the specialist uses

Its five largest split-gain shares are creator target-buy rate, target selection share, seconds since target close, seconds since creator target buy, seconds since target buy. This is model-structure attribution for the specialist only: gain does not give effect direction or a causal rule. The existing SHAP chart still explains the base classifier branch, not the entire final reranked score.

## What changed

May PR-AUC moves from 0.386000 to 0.389259; the one-shot June score moves from 0.236003 to 0.238753. The June unseen score remains 0.045418.

At the fixed May threshold, June adds 124 rows and drops 182; the selected set changes from 4,589 to 4,531 rows and gains +8 target buys. At top 5,077, 164 names replace the same number and target-buy overlap gains +19.

Across known rows, the median score shift is -0.0065 in May and -0.0255 in June. Every unseen-row score shift is zero within the saved numeric contract (maximum absolute shift 0.0e+00).

## Files

- `known_reranker_gain_top10.csv` / `.png`: specialist split-gain attribution.
- `known_reranker_score_shift.csv`: score-delta quantiles by month and segment.
- `known_reranker_cohort_change.csv`: exact additions, drops and target-buy deltas.
- `known_reranker_shift_and_cohort.png`: compact descriptive view.

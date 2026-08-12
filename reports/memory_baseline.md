# Target/deployer memory baseline

All history joins are strict `< t_decision`. Candidate selection uses May only; June is a frozen final evaluation.

## Complete May candidate comparison

| candidate | features | PR-AUC | best F1 | precision | recall | top-K F1 |
|---|---|---:|---:|---:|---:|---:|
| memory_hgb_stable | selection_memory | 0.344295 | 0.449362 | 0.357801 | 0.603900 | 0.409888 |
| memory_hgb_capacity | selection_memory | 0.345479 | 0.466297 | 0.370293 | 0.629506 | 0.430372 |
| outcome_hgb_stable | selection_plus_past_closed_outcomes | 0.353502 | 0.467720 | 0.382925 | 0.600748 | 0.429781 |

May-selected candidate: **outcome_hgb_stable**.

## Frozen June result

- PR-AUC: **0.205624**
- Top-5077: precision **0.303526**, recall **0.367342**, F1 **0.332399**, true positives **1541**.
- June was loaded after the candidate and operating policy were frozen.
- Top-4195 ranking diagnostic: **1340** TP, F1 **0.319428**.
- Fixed public-reference top-7330: **1948** TP, precision **0.265757**, recall **0.464362**, F1 **0.338048**.
- Buy-size provenance: matched first-buy transaction only; later add-on buys are excluded.

# Behavior-memory model explanation (May only)

The March-April fitted, May-selected `outcome_hgb_stable` model has weighted stratified-sample May PR-AUC **0.359488**. The sample represents all 890,846 May deployments and retains every positive.

## Top permutation effects

| rank | feature | PR-AUC drop | permuted PR-AUC |
|---:|---|---:|---:|
| 1 | `target_selection_share` | 0.256447 | 0.103040 |
| 2 | `seconds_since_deployer_launch` | 0.136281 | 0.223206 |
| 3 | `target_buys_1h` | 0.070858 | 0.288630 |
| 4 | `target_buys_24h` | 0.037111 | 0.322376 |
| 5 | `deployer_launches_1h` | 0.026515 | 0.332973 |
| 6 | `seconds_since_target_buy` | 0.018117 | 0.341370 |
| 7 | `target_prior_roi_mean` | 0.012788 | 0.346699 |
| 8 | `target_profitable_evidence` | 0.008630 | 0.350858 |
| 9 | `market_launches_1h` | 0.008366 | 0.351122 |
| 10 | `deployer_launches_24h` | 0.005963 | 0.353524 |

## Plain-language, checkable associations

The following statements summarize weighted May buy-rate bins; they do not assert causality.

- `target_previously_selected_deployer`: highest-rate bin `value=1` = 3.461%; lowest-rate bin `value=0` = 0.116% (ratio 29.8x).
- `target_prior_buys`: highest-rate bin `(1.0, inf]` = 4.308%; lowest-rate bin `(-inf, 1.0]` = 0.157% (ratio 27.4x).
- `seconds_since_target_buy`: highest-rate bin `(-inf, 8454.6]` = 25.413%; lowest-rate bin `missing` = 0.116% (ratio 218.6x).
- `target_selection_share`: highest-rate bin `(0.000154, inf]` = 3.544%; lowest-rate bin `(-inf, 0.000154]` = 0.116% (ratio 30.6x).
- `target_prior_win_rate`: highest-rate bin `(0.727, inf]` = 13.874%; lowest-rate bin `missing` = 0.116% (ratio 119.4x).
- `target_prior_roi_mean`: highest-rate bin `(0.193, inf]` = 13.217%; lowest-rate bin `missing` = 0.116% (ratio 113.7x).
- `deployer_prior_launches`: highest-rate bin `(1.0, 23.0]` = 0.788%; lowest-rate bin `(-inf, 1.0]` = 0.238% (ratio 3.3x).

Correlated memory counts can share or mask permutation importance; a small or negative drop is not evidence that a feature is intrinsically useless. June was not read to choose directions.

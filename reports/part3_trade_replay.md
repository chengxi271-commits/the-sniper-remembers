# Literal-slot Part 3 trade replay

## Frozen protocol

- Selection is unchanged: top **5,077** is the deployable May-count budget; top **4,195** is the target-volume-matched diagnostic.
- The same-slot reachable position is frozen from **9,073** pre-June same-slot target entries: median transaction-index delta **115** (IQR **49-232**).
- Delay 0 admits only a buy in the deployment slot at or after `deploy_tx_index + 115`. Delays +1/+2 admit only the first observed buy in exactly `deploy_slot + 1/+2`. Missing the requested slot is unfilled; the headline never carries entry to a later slot.
- Exit is the first observed sell at least **6 seconds** after entry. Buy/sell cost rates remain frozen pre-June.
- The post-deployment trade table is evaluation-only and never enters Part 2.

## Price and identity audit

The extract contains **7,233,446** events for **5,066** of 5,077 selected tokens. All event keys are unique and all provider `price_usd` marks are positive/finite. Exact hash + slot + transaction-index matching recovers **1,541 / 1,541** target first buys inside the selected set.

`price_usd` is a transaction-level state mark, not our realized VWAP. The median `amount_usd / (price_usd * base_amount)` is 0.9988, but its tails diverge (p1 0.107, p99 1.048). We therefore do not claim that the replay injects our stake into the bonding curve. Entry is anchored to an observed buy and exit to an observed sell; size impact, priority, slippage, fill probability and competition remain unmodeled.

## Strict requested-slot headline

| Selector | Delay | Entry fill | Evaluable | Exit seconds med/p95 | Mean net ROI | Median net ROI | Hit rate | Capital-matched P&L | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Top 4,195 | +0 slot | 2,933/4,195 (69.92%) | 2,919 (69.58%) | 6/11 | +31.57% | -5.48% | 43.20% | $238,897 | $5,243 |
| Top 4,195 | +1 slot | 2,794/4,195 (66.60%) | 2,786 (66.41%) | 6/10 | +33.26% | -12.19% | 34.13% | $240,224 | $24,181 |
| Top 4,195 | +2 slot | 2,070/4,195 (49.34%) | 2,065 (49.23%) | 6/9 | +20.50% | -10.71% | 35.06% | $109,760 | $14,366 |
| Top 5,077 | +0 slot | 3,488/5,077 (68.70%) | 3,472 (68.39%) | 6/12 | +31.44% | -5.60% | 42.86% | $233,809 | $3,242 |
| Top 5,077 | +1 slot | 3,336/5,077 (65.71%) | 3,326 (65.51%) | 6/11 | +29.56% | -11.70% | 34.58% | $210,625 | $21,610 |
| Top 5,077 | +2 slot | 2,452/5,077 (48.30%) | 2,446 (48.18%) | 6/9 | +26.77% | -10.38% | 35.53% | $140,259 | $13,567 |

Raw means and capital-matched P&L retain the full long right tail; median ROI, p1/p99 and hit rate are available in `replay_metrics.csv`. Unfilled and unresolved selections are disclosed, not assigned zero return. Exit waits can also exceed six seconds when the next observed sell is later; the per-token realized hold is retained rather than relabeled as an exact-six-second fill.

## Common-liquidity delay diagnostic

The strict fill set changes by slot. The paired table holds the token cohort fixed to entries/exits evaluable at all three delays; it is diagnostic because post-deployment liquidity determines membership.

| Selector | Common n | Delay | Mean net ROI | Median net ROI | Hit rate |
|---|---:|---:|---:|---:|---:|
| Top 4,195 | 1,084 | +0 | +34.52% | +2.51% | 53.41% |
| Top 4,195 | 1,084 | +1 | +10.96% | -9.50% | 36.62% |
| Top 4,195 | 1,084 | +2 | +14.70% | -9.97% | 36.44% |
| Top 5,077 | 1,274 | +0 | +36.32% | +2.33% | 53.30% |
| Top 5,077 | 1,274 | +1 | +12.24% | -9.42% | 36.50% |
| Top 5,077 | 1,274 | +2 | +21.71% | -9.67% | 36.03% |

## Next-liquidity diagnostic

This branch starts at the same boundary but carries forward to the next observed buy. It is not the headline fill rule; realized slot lag exposes how often a nominal delay is not available in its requested slot.

| Selector | Delay | Entry fill | In requested slot | Median lag | P95 lag | Max lag |
|---|---:|---:|---:|---:|---:|---:|
| Top 4,195 | +0 | 4,154 (99.02%) | 2,933 (69.92%) | 0 | 2 | 43,310 |
| Top 4,195 | +1 | 4,137 (98.62%) | 2,794 (66.60%) | 0 | 7 | 43,309 |
| Top 4,195 | +2 | 4,112 (98.02%) | 2,070 (49.34%) | 0 | 9 | 202,813 |
| Top 5,077 | +0 | 5,018 (98.84%) | 3,488 (68.70%) | 0 | 3 | 4,104,323 |
| Top 5,077 | +1 | 4,997 (98.42%) | 3,336 (65.71%) | 0 | 7 | 4,104,322 |
| Top 5,077 | +2 | 4,966 (97.81%) | 2,452 (48.30%) | 1 | 9 | 4,104,321 |

## Target comparator

The extract contains target first-buy identity only for the target positives inside the frozen top 5,077. `target_overlap_comparator.csv` compares those shared tokens under the same provider mark and fixed-six-second exit. It is an overlap-only execution diagnostic, not the full target portfolio.

| Selector | Delay | Paired overlap | Replica-entry mean ROI | Actual-target-entry mean ROI | Median entry price ratio |
|---|---:|---:|---:|---:|---:|
| Top 4,195 | +0 | 995 | +20.09% | +14.96% | 1.000x |
| Top 4,195 | +1 | 917 | +36.92% | +28.76% | 1.129x |
| Top 4,195 | +2 | 684 | +3.62% | +34.84% | 1.145x |
| Top 5,077 | +0 | 1,137 | +20.87% | +19.84% | 1.000x |
| Top 5,077 | +1 | 1,050 | +33.92% | +28.62% | 1.125x |
| Top 5,077 | +2 | 784 | +2.47% | +31.56% | 1.141x |

The full observed-wallet June comparator remains separate: **4,195** selected, **$188,084.24** provider-USD net P&L, **17.30%** aggregate net ROI, **57.73%** hit rate, and **$1,130.79** realized-P&L max drawdown. Those are actual wallet cash flows and must not be conflated with transaction-price proxy P&L.

## Artifacts

- `replay_per_token.parquet`: strict and next-liquidity token-delay rows.
- `replay_metrics.csv`: full coverage, ROI, P&L and drawdown summary.
- `paired_delay_sensitivity.csv`: common-liquidity diagnostic.
- `target_overlap_comparator.csv`: actual-target-entry proxy on shared tokens.
- `literal_slot_replay.png` and `paired_literal_slot_sensitivity.png`.

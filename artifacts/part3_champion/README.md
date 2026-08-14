# Part 3: selection travels; execution does not

The replica gets surprisingly close to the wallet's token selection. The hard part is arriving at the same price. A one-second delay erases the candle-open edge; literal-slot replay shows the same liquidity constraint from transaction events.

## Frozen selection

| Strategy | Selected | Target buys | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Online May threshold | 4,531 | 1,542 | 34.03% | 36.76% | 0.353427 |
| Top 4,195 diagnostic | 4,195 | 1,448 | 34.52% | 34.52% | 0.345173 |
| Top 5,077 diagnostic | 5,077 | 1,664 | 32.78% | 39.67% | 0.358930 |

The first row is the deployable strategy: one threshold fitted in May and applied independently to each June decision. The two top-K rows rank the full month and are budget-matched diagnostics.

## Six seconds, three entry clocks

| Replay | Delay | Filled/evaluable | Mean net ROI | Median net ROI | Hit rate |
|---|---:|---:|---:|---:|---:|
| 1-second candles | 0s | 4,523/4,531 | +91.81% | +64.85% | 89.92% |
| 1-second candles | 1s | 4,524/4,531 | -4.07% | -10.60% | 33.66% |
| 1-second candles | 2s | 4,524/4,531 | -8.83% | -13.15% | 27.76% |
| Provider events | +0 slot | 3,172 filled; 3,154/4,531 evaluable | +28.71% | -5.66% | 42.49% |
| Provider events | +1 slot | 3,075 filled; 3,063/4,531 evaluable | +24.17% | -12.89% | 33.10% |
| Provider events | +2 slot | 2,259 filled; 2,256/4,531 evaluable | +19.90% | -11.17% | 34.04% |

Provider-event coverage is **5,074/5,077** union-selected tokens. Every table keeps the full selected count as its denominator; missing entry liquidity or exit marks are shown as unresolved.

## Fixed-capital stress: a right-tail result

With the post-freeze **7 SOL / three-seat / fixed 2 SOL stake** book at +1 slot, the online selector attempts 4,531 entries: 127 fill, 1,456 lack requested-slot liquidity, and 2,948 are rejected by capacity. Aggregate P&L is **+289.5840 SOL**, but the median resolved fill is **-4.47%** and the filled-set hit rate is only **44.09%**.

The largest five fills contribute **+293.8542 SOL**, more than the total; the remaining fills contribute **-4.2702 SOL**. The positive headline is therefore driven by a few extreme right-tail outcomes, not a positive typical fill. This normalized-stake diagnostic does not model injected-size price impact.

## The wallet's realized baseline

Across 4,195 June selections, the observed wallet closed 4,194, earned **$188,084.24** after provider-reported fees, returned **17.30%**, and won on **57.73%** of closed tokens.

The zero-second candle open is an optimistic price boundary. The literal-slot result uses the first observed buy in the requested slot and the first observed sell at least six seconds later; it is a transaction-price replay rather than a claim of queue priority or injected-size fills.

See `head_to_head.csv`, `candle_replay_metrics.csv`, `slot_replay_metrics.csv`, `capital_seat_stress.csv`, and the per-token parquet files for the full result.

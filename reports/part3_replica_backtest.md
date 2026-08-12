# Part 3: frozen replica vs target bot, complete June head-to-head

## Evaluation boundary

The selection set is read from
`artifacts/models/memory_baseline/june_frozen_predictions.parquet` before the
candle table is joined. No June candle, realized trade, P&L, or exit result is
used to rank tokens or choose the policy.

Two replica operating points are retained:

1. **Top 4,195:** a like-for-like budget diagnostic, where K matches the target
   bot's June selection count. K is an evaluation budget, not a fitted June
   probability threshold.
2. **Top 5,077:** the primary deployable point, where K is the observed May
   positive count and membership was frozen by the Part 2 pipeline.

The target bot's 4,195-token set is included as an evaluation-only reference.
All three sets are replayed with the same six-second hold, fixed from pre-June
wallet history, and the same pre-June provider-USD buy/sell cost rates. Every
replica false positive remains in the replay.

## Selection recovery

| Selection | Selected | Target overlap | False positives | Missed target tokens | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Replica top 4,195 | 4,195 | 1,340 | 2,855 | 2,855 | 31.94% | 31.94% | 0.319 |
| Replica top 5,077 | 5,077 | 1,541 | 3,536 | 2,654 | 30.35% | 36.73% | 0.332 |

The May-budget point trades 1.59 percentage points of precision for 4.79
points of recall and has the stronger F1. This choice was made by the
predeclared May budget rather than by inspecting June economics.

![Frozen selection precision and recall](../artifacts/part3_replica/selection_precision_recall.png)

## Outcome coverage

| Selection | Selected | Any candle | Deployment-second candle | Zero-delay evaluable | Unresolved |
|---|---:|---:|---:|---:|---:|
| Target reference | 4,195 | 4,195 | 4,191 | 4,191 | 4 |
| Replica top 4,195 | 4,195 | 4,183 | 4,182 | 4,182 | 13 |
| Replica top 5,077 | 5,077 | 5,063 | 5,060 | 5,060 | 17 |

Fourteen tokens in the May-budget replica selection have no candle at all;
three additional tokens have candles but no usable zero-second or
earlier entry mark. These selections are left unresolved, not assigned zero
return. The candle deployment timestamp matches `t_decision` for every covered
selected token.

## Same-policy candle replay

The table below uses a common capital normalization: the target bot's observed
June net invested USD is split equally across each selector's chosen tokens.
This makes P&L comparable across selection counts, but it is an evaluation
normalization, not a model of concurrent capital or live position sizing.

| Selection | Entry stress | Evaluable | Mean net ROI | Median net ROI | Hit rate | Capital-matched net P&L | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target set | 0s | 4,191 | +75.96% | +45.59% | 84.04% | +$825,266 | $543 |
| Replica top 4,195 | 0s | 4,182 | +97.57% | +64.03% | 89.62% | +$1,057,824 | $216 |
| Replica top 5,077 | 0s | 5,060 | +95.52% | +62.34% | 88.81% | +$1,035,298 | $179 |
| Target set | +1s | 4,195 | -5.79% | -13.16% | 31.06% | -$62,927 | $63,444 |
| Replica top 4,195 | +1s | 4,182 | -3.25% | -10.33% | 34.24% | -$35,192 | $38,676 |
| Replica top 5,077 | +1s | 5,060 | -2.84% | -9.84% | 34.39% | -$30,807 | $36,119 |
| Target set | +2s | 4,195 | -9.27% | -14.12% | 25.79% | -$100,823 | $101,302 |
| Replica top 4,195 | +2s | 4,182 | -8.64% | -13.12% | 27.86% | -$93,622 | $94,001 |
| Replica top 5,077 | +2s | 5,060 | -8.30% | -12.88% | 27.77% | -$89,998 | $90,020 |

![Delay stress](../artifacts/part3_replica/head_to_head_delay.png)

The discontinuity, rather than the zero-delay headline, is the main result. Entering at
the deployment-second candle open makes almost every launch appear profitable:
even the top-4,195 false positives have an 88.63% zero-delay hit rate and
contribute $753,782 of the optimistic capital-matched P&L. Moving the entry by
one whole second makes every set negative after frozen costs. The candle open
therefore measures an unattainably early price boundary far more than it
measures classifier quality. It must not be presented as a live-achievable
97% return.

Even the **true target set** becomes -5.79% at +1 second under the identical
fixed-six-second replay. This isolates the mechanism: reproducing the target's
token ranking is insufficient without its same-slot execution. Conversely,
the replicas' slightly better +1s proxy ROI does not mean they reverse-engineer
selection more faithfully; the overlap metrics show the opposite. Generic
non-target launches can have different post-first-second dynamics, so economic
proxy return and behavioral imitation must be reported as separate axes.

The +1s and +2s cases are deliberately conservative whole-second stress tests,
not literal one- or two-slot fills. With 1-second OHLC, neither exact same-slot
ordering nor sub-second execution can be recovered.

As a semantic regression check, the target-reference replay exactly reproduces
the existing Part 3 fixed-6s evaluable counts and net mean/median/hit-rate at
all three delays.

![Optimistic zero-delay equity](../artifacts/part3_replica/capital_matched_equity_zero_delay.png)

## Observed execution baseline

The target bot's actual June wallet cash flows remain a separate, more credible
execution baseline:

- 4,194 of 4,195 positions closed;
- provider-USD net invested: **$1,087,494.66**;
- provider-USD net P&L: **+$188,084.24**;
- aggregate net ROI: **+17.30%**;
- per-token hit rate: **57.73%**;
- realized-P&L max drawdown: **$1,130.79**.

Observed wallet P&L and candle proxy P&L answer different questions. The
target-set candle replay is the apples-to-apples comparator for selection; the
wallet cash-flow row is the realized execution benchmark. Neither validates
the candle-open price as fillable.

## Reproducible outputs

- Script: `scripts/part3_replica_backtest.py`
- Per-selection classification: `artifacts/part3_replica/selection_metrics.csv`
- Per-selector/delay economics: `artifacts/part3_replica/replay_metrics.csv`
- Observed/proxy comparison: `artifacts/part3_replica/head_to_head.csv`
- Every selected token and unresolved outcome:
  `artifacts/part3_replica/replay_per_token.parquet`
- Machine-readable contract and limitations:
  `artifacts/part3_replica/summary.json`

The natural-dollar scaling also uses a pre-June-frozen median gross buy
notional of $187.18 ($198.01 including the frozen entry cost). It is retained
in the per-token/metric files as a second reproducible scaling and is not used
to select tokens or policies.

# Fixed-capital and seat stress

Frozen diagnostic: 7 SOL initial book, fixed 2 SOL stake, at most three open positions (6 SOL exposure), strict +1-slot entries, and the unchanged fixed-six-second exit rule. This scenario did not participate in model or policy selection.

| Selector | Attempted | Filled | Liquidity unfilled | Capacity rejected | Closed | Median fill ROI | Hit rate | Net P&L | Top 1 / Top 5 P&L | Remainder after top 5 | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Online May threshold | 4,531 | 127 | 1,456 | 2,948 | 124 | -4.47% | 44.09% | +289.5840 SOL | +102.9866 / +293.8542 SOL | -4.2702 SOL | 6.0000 SOL |
| Top 4,195 diagnostic | 4,195 | 263 | 1,334 | 2,598 | 260 | -5.87% | 41.44% | +640.0999 SOL | +192.1905 / +549.8573 SOL | +90.2426 SOL | 16.0805 SOL |
| Top 5,077 diagnostic | 5,077 | 140 | 1,655 | 3,282 | 137 | -7.78% | 41.43% | +283.7928 SOL | +102.9866 / +293.8542 SOL | -10.0614 SOL | 6.0000 SOL |

Requested-slot liquidity is classified before book capacity. Fillable rows are scheduled at their actual entry event; prior exits are released before the three-seat/cash check, with deployment-time probability used only for exact event ties. Resolved inventory is carried at fixed cost until exit; unresolved terminal inventory is conservatively marked to zero.

The aggregate P&L is heavy-tailed: the top-one/top-five columns isolate the few largest winners, while the median fill and remainder show that a typical fill is negative and the headline gain is not broadly distributed.

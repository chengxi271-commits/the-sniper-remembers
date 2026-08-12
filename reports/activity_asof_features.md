# Strict as-of deployer activity features

## Why this pipeline exists

The [public m00nxx implementation](https://github.com/m00nxx/solana-sniper-bot-reverse-engineering)
contains two useful but limited activity views:

- `build_activity_features.py` freezes every wallet at its first deployment.
  It is causal, but later deployments reuse a stale snapshot and therefore
  discard legitimate intervening history.
- `build_daily_activity_features.py` evolves the snapshot only at complete UTC
  day boundaries. It is also causal, but discards up to almost 24 hours of
  history. Its published June PR-AUC was `0.18985`, below the public target-
  memory baseline (`~0.20`), so activity should be treated as a complementary
  signal rather than a replacement for target memory.

`scripts/build_activity_asof_features.py` supplies an event-time alternative.
It computes a fresh state at every activity second and joins the last state
whose timestamp is **strictly less than** each deployment's `t_decision`.
Same-second activity is excluded conservatively because the activity export
does not provide a reliable within-block event order for all rows.

## Canonical source rule

The positive and negative activity parquets overlap in wallet coverage and are
not concatenated blindly. For every wallet present in the negative export, the
negative export is canonical; the positive file is used only for wallets not
present there. Only wallets occurring in the in-scope deployment index are
materialized. This mirrors the public data notes, prevents duplicated history,
and avoids building unused states for pre-period-only wallets.

## Feature groups

The output adds a bounded set of mechanism-motivated columns:

- cumulative event/buy/sell/launch/burn/claim/liquidity/tip counts;
- 1h, 6h, 24h, and 7d counts for events, buys, sells, launches, and burns;
- recency since any activity, buy, sell, and launch;
- activity span, active seconds/days, launch cadence and exact evolving unique
  token count;
- cumulative and windowed USD buy/sell amounts, gas, priority-fee and tip
  totals, plus lifetime maxima and normalized means;
- sell/buy and tipped-event ratios.

`cost_usd` is used for buy/sell notional because it is cross-asset USD. Raw
`quote_amount` mixes SOL/WSOL and stablecoin units and is deliberately omitted
from aggregates. For the public compact prototype, which omits `cost_usd`, the
script reconstructs it as `price_usd * token_amount`; missing fee columns remain
null rather than being imputed from an unrelated field.

No post-deployment trades, candles, token outcomes, or target labels enter the
activity calculation. Target-memory features remain a separate model input.

## Run

From the repository root, with DuckDB available on `PYTHONPATH`:

```powershell
python scripts/validate_activity_asof_features.py
python scripts/build_activity_asof_features.py --stage prepare
python scripts/build_activity_asof_features.py --stage states
python scripts/build_activity_asof_features.py --stage join
```

The three stages allow the large canonical wallet/second and cumulative-state
tables to be reused.
Default outputs are:

- `artifacts/features/activity_wallet_second.parquet`
- `artifacts/features/activity_new_tokens_by_second.parquet`
- `artifacts/features/activity_cumulative_states.parquet`
- `artifacts/features/index_activity_asof_features.parquet`

The final audit fails on any `activity_state_timestamp >= t_decision`, any
underlying `act_last_timestamp >= t_decision`, or loss/duplication of deployment
rows. These checks directly enforce the competition's Part 2/3 timing rule.

## Prototype evidence (public compact subset)

The public `filtered_deployers_activity.parquet` was useful for an execution
test but not for model conclusions. It has 256,336 events, 233 wallets and
44,281 tokens; only 152 wallets overlap the full deployment index, and only 119
have activity plus an in-period deployment. In the competition evaluation
period the broader overlapping set covers only 6,793 deployments and 583
positives.

After filtering to in-scope deployment wallets, the pipeline produced 167,161
wallet-second rows. Joining to all 3,028,417 in-period deployment rows took 9.1
seconds on the local machine and
reported:

- 3,028,417 output rows and 3,028,417 distinct tokens;
- 15,927 positives preserved;
- zero decision-time or underlying-event leakage;
- 3,023,484 deployments with no covered history, confirming that the compact
  subset must not be used as the final activity source.

A direct SQL recomputation on 200 covered deployments found zero mismatches for
lifetime event count, 1h event count, 7d buy count and lifetime unique-token
count. Full-resource timing remains to be measured once the official 177M-row
negative activity parquet is available.

As a larger scaling check, the 4,912,125-row positive activity file became
3,997,658 wallet-second states. Preparation (including exact token-first
aggregation) took 3.5 seconds and cumulative-state construction took 10.4
seconds. This is a resource estimate only, not model evidence.

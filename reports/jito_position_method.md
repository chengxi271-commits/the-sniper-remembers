# Jito pair and full-block position

## June result

The completed `jito_bundle_transactions.parquet` matches the official row count:
50,323,651 transaction-to-bundle rows. For each of the target's 4,195 June
entries, `scripts/analyze_jito_position.py` joins the exact deployment hash and
the exact first-buy hash.

| Exact mapping state | Entries | Share |
|---|---:|---:|
| Both hashes mapped, no shared bundle ID | 482 | 11.49% |
| Deployment hash only | 1,760 | 41.95% |
| Buy hash only | 163 | 3.89% |
| Neither hash mapped | 1,790 | 42.67% |
| Both hashes share a bundle ID | **0** | **0.00%** |

The independent full-block transaction-index classification is:

| Buy position relative to deployment | Entries |
|---|---:|
| Same transaction | 1 |
| Immediately next transaction | 0 |
| Later in the same slot | 3,609 |
| Later slot | 585 |

The observable mapped pairs therefore do not support a blanket same-Jito-bundle
explanation. This remains a bounded statement: an absent hash means absent from
the supplied normalized Jito mapping, not proven absent from every private relay
or bundling mechanism.

## Method

The script scans only the four necessary columns and semi-joins them to the
roughly 8,000 relevant hashes. Some deployment transactions occur under more
than one overlapping bundle ID (64 entries). Those IDs are retained as sets: a
pair is `same_bundle` if and only if the deployment and buy sets intersect.
There are no mapping-slot mismatches for either side.

Outputs:

- `artifacts/part1/jito_position_per_entry.parquet`
- `artifacts/part1/jito_position_summary.json`
- `artifacts/part1/07_jito_position.png`

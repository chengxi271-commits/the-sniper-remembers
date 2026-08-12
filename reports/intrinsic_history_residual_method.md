# Intrinsic history and cold-start residual method

## Feature build

`scripts/build_intrinsic_history_features.py` combines the local positive
deployment transactions with the full negative intrinsic Parquet produced by
the streaming archive parser.  It inner-joins the existing decision-time
target-memory universe by `token_address`, so the modeling table retains the
same March 12--June 30 boundary and official labels.

Seven raw identities are normalized without using labels:

- true creator;
- create user;
- fee payer;
- exact URI host;
- registered URI provider;
- case-normalized name;
- case-normalized symbol.

For each identity, the builder emits prior deployment count, deployment
recency, prior observable target-buy count, and target-buy recency.  Events are
first aggregated by identity and Unix second.  Every ASOF predicate is strict
`candidate block_time > event_time`; an entire same-second group is invisible.
Deployment reuse is materialized in one token-keyed table with seven strict
`RANGE ... 1 PRECEDING` windows rather than seven multi-million-row join-state
tables; the small positive target-buy states retain strict ASOF joins.
Target history becomes observable at the target wallet's `buy_time`, not at the
positive token's deployment time.  The output also retains all transaction-local
fee/CU/account/instruction/log/lookup, signer/balance/dev-buy, metadata, and URI
structure fields from `extract_intrinsic_from_archive.py`.

The implementation was written for this repository.  Its cumulative-state plus
strict-ASOF pattern follows the repository-local
`scripts/build_target_memory_features.py`; it is not copied from the public
Aleaiest or Ivan notebooks.  Ivan's notebook informed the earlier search for
transaction-local signals, while the CreateEvent four-pubkey parser and all
history SQL were independently reconstructed here.

## Residual selection

`scripts/train_intrinsic_residual.py` treats the current target-memory model as
the reference.  On rows with prior target/deployer memory, its score is left
unchanged.  Only rows with `target_previously_selected_deployer == 0` receive a
blend toward an intrinsic model.  This directly targets the June weakness of
the otherwise strong memory baseline instead of perturbing its known-deployer
ranking.

The bounded candidate family is fixed in source:

1. identity-history HGB;
2. stable identity + transaction-intrinsic HGB;
3. a modest-capacity version of the same feature set;
4. unseen-only blend weights 0.25, 0.50, 0.75, and 1.00.

The three intrinsic models are themselves fitted only on training rows with no
prior target/deployer selection.  This prevents the easy known-memory positives
from consuming tree capacity for a branch that is only ever used on cold-start
rows.

March 12--April trains on every positive and the same deterministic 5% negative
sample used by the memory baseline.  Complete May chooses the candidate.  An
intrinsic branch is admissible only when complete-May overall and unseen PR-AUC
each improve by at least 0.0005, while unseen PR-AUC is no worse in either the
May 1--15 or May 16--31 half.  June is not loaded by default:
`--run-frozen-june` requires and reads the existing `frozen_candidate.json`,
uses its exact saved model configuration and alpha, and refuses a second June
materialization.

There is no global-frequency or ordinary target encoding for creator, URI host,
name, or symbol.  These high-cardinality values enter HGB only through strict
past counts, recencies, and causal past-target evidence rates.  The only direct
categorical inputs are deterministic indicators for small fixed domains such as
transaction version, Pump buy/create variant, and URI scheme.

## Smoke evidence

The feature builder completed on all 15,927 positive raw deployment records:

- 15,927 unique tokens and 15,927 joined memory rows;
- zero label mismatches and zero decision-time mismatches;
- zero missing true creators and zero metadata decode misses;
- zero history timestamps greater than or equal to candidate time.

The model script then completed its full May-only selection path on a 47,781-row
synthetic execution fixture (one real positive-shaped row plus two cloned
negative-shaped rows per token).  This fixture validates schema loading,
engineering of 164 model columns, a locally trained reference plus three
intrinsic HGB fits, 12 residual blends, admission, prediction output, model
serialization, and the no-June default.  Its metric
values are deliberately not evidence about competition lift.

## Full-data commands

After `data/features/negative_intrinsic.parquet` is present:

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/analytics)
& PYTHON scripts/build_intrinsic_history_features.py
```

Run May selection without reading June:

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/analytics)
& PYTHON scripts/train_intrinsic_residual.py
```

After reviewing and freezing `artifacts/models/intrinsic_residual/frozen_candidate.json`,
run the one final June evaluation:

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/analytics)
& PYTHON scripts/train_intrinsic_residual.py --run-frozen-june
```

The last command repeats May fitting before touching June; it does not select
or tune from the June result.

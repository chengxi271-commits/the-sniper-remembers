# Championship strategy frontier

Captured 2026-08-12.  This is a modeling decision record, not a submission
claim.  Metrics from other teams are treated as public baselines until locally
reproduced.

## What the judges actually reward

The deliverable is one judged Writeup.  The work therefore optimizes six
explicit rubric blocks rather than a hidden CSV leaderboard: Part 1 behavior
(20), feature interpretation (20), chronological classification quality (15),
replica/backtest (20), head-to-head comparison (15), and reproducibility (10).
Any input observed after deployment invalidates Parts 2 and 3.

## Strongest public frontier found

The public `m00nxx/solana-sniper-deployer-memory-and-replica` entry is the
baseline to beat.  Its published full-population June holdout has 852,083 rows
and 4,195 positives.  The promoted model reports:

- PR-AUC 0.20094 (prevalence 0.00492);
- precision 0.26248, recall 0.45864, F1 0.33388 at 7,330 selections;
- a budget-matched top-4,195 list overlaps 1,309 target buys (31.20%);
- same-slot, six-second AMM-aware replay: 24.85% ROI, 63.74% hit rate,
  3,485.05 SOL P&L, and -419.13 SOL realized max drawdown;
- one/two-slot delay ROI: -23.06%/-25.39%.

Its decisive signal is strictly prior target-wallet selection of the same
deployer.  Generic deployment/activity features alone were weak.  May PR-AUC
was 0.35426, showing substantial drift into June.  This baseline has already
been submitted, so merely reproducing a clean deployer-memory model will not be
competitive.

The second public notebook, `zero-block-dna`, is useful mainly as a cautionary
sampled baseline.  It uses nine deterministic raw-block batches instead of the
complete negative population, reports a prior-corrected operating precision of
21.38%, and backtests at most 32 replica plus 32 competitor seed tokens.  It
does not establish full-population Part 3 results.

## Our differentiating thesis

Treat the target as a **stateful, drifting recommender over a deployer graph**,
not a static token classifier.

The first-stage gate estimates whether a deployment belongs to the target's
current deployer/cluster memory.  A second-stage model ranks launches within
that surface using only pre-decision state.  The hypothesis is sharper than a
single target-prior-buy count because identity can rotate while funding,
counterparty, and behavior remain related.

Priority feature families:

1. **Target-memory state:** prior target buys, recency, same-slot success rate,
   target entry-size tier, and decayed/evolving affinity per deployer.
2. **Deployer trajectory:** launches and cadence in trailing windows, unique
   tokens, wallet age, last activity, buy/sell/burn mix, and realized outcomes
   that completed strictly before `t_decision`.
3. **Graph identity:** funding-source and transaction-counterparty clusters;
   cluster-level prior target affinity and cold-deployer transfer of memory.
4. **Deployment transaction:** dev-buy/spend, balance delta, instruction family,
   fee/priority fee/tip, compute budget, account structure, and metadata host.
5. **Metadata novelty/reuse:** causal name/ticker/URI/provider recurrence and
   exact/normalized reuse, computed only from earlier deployments.
6. **Regime state:** target's recent global selection rate and deployer-memory
   half-life.  Calendar fields alone are controls, not the thesis.

## Validation and admission

- Population begins at the bot's first observable activity on 2026-03-12; the
  January-to-early-March all-negative period is excluded from scored modeling.
- Train March 12-April 30, select features/hyperparameters on May, refit through
  May, and evaluate June once.
- Full negative population is used for May and June scoring.  Label-blind
  negative downsampling is allowed only during training, with calibration or
  prior correction.
- Report PR-AUC plus precision/recall/F1 at three predeclared policies: May-rate
  budget, target-volume-matched budget, and a high-precision deployment budget.
- Always stratify June by week, seen vs unseen deployer, prior-target-memory vs
  no memory, and cluster-known vs cluster-cold.
- Promote a model only if it improves the mature public frontier on June
  PR-AUC or makes a meaningful precision/recall tradeoff while preserving
  stability.  A visually novel feature with no held-out contribution closes.

## Data/compute boundary

Download the full negative index and deployer activity from the 41.5 GB core
archive.  The 13.9 GB negative raw deployment JSONL is useful for transaction
and metadata features but can be streamed/discarded rather than retained.
The 2.65 GB June candle table is already local for honest outcomes/backtesting.
Do not download 429 GB raw blocks.  Add Jito mappings or the 16.7 GB trade table
only after the full-population classifier is established and the missing rubric
point is specific.


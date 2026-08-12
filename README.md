# The Sniper Remembers

Reproducible entry for the Kaggle competition
[`solana-sniper-bot-reverse-engineering`](https://www.kaggle.com/competitions/solana-sniper-bot-reverse-engineering).

- Public notebook: [The Sniper Remembers: End-to-End](https://www.kaggle.com/code/chengxixixi/the-sniper-remembers-end-to-end) - complete Kaggle demo run verified
- Compact reproduction artifacts: [Kaggle Dataset](https://www.kaggle.com/datasets/chengxixixi/the-sniper-remembers-reproduction-artifacts)

The central result is that the target behaves like a stateful, drifting
recommender over deployers. A May-admitted intrinsic residual acts only on the
target-memory-unseen segment and lifts frozen June PR-AUC from 0.205624 to
0.214413 (unseen-segment PR-AUC 0.036084). The May-derived 5,077-entry set is
unchanged and recovers 1,541 of 4,195 target buys. A full false-positive candle
replay then reveals the execution boundary: all selectors turn negative after
a one-whole-second entry stress.

This is a judged Writeup, not a prediction-CSV competition. Any entry feature
observed after token deployment invalidates Parts 2 and 3.

## Reproduce

Create an environment and install the tested versions:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\\Scripts\\pip` in the second command. Open
`notebooks/solana_sniper_end_to_end.ipynb` and choose:

- `demo` (default) to render the compact published metrics and figures;
- `full` to rebuild behavior, features, model, explanation and replay.

For `full`, set `SOLANA_RUN_MODE=full`. Set `SOLANA_SNIPER_ROOT` if the notebook
working directory is not this repository root. On Kaggle, attach these sources:

```text
competition: solana-sniper-bot-reverse-engineering
dataset:     raghavparasher/solana-sniper-bot-processed
dataset:     chengxixixi/the-sniper-remembers-reproduction-artifacts
```

The last source supplies the compact demo/code bundle. The competition mount
supplies the positive deployment transaction and index; the processed dataset
supplies `combined_index.parquet` for the full 5.08M-row labeled population.
`scripts/prepare_kaggle_full_data.py` discovers both mount layouts, makes a
writable code copy under `/kaggle/working` when necessary, compresses the
competition JSONL to the expected local path, and downloads only missing
organizer-hosted wallet/candle files. It uses copies rather than symlinks.

### Expected data mounts

Competition data is not redistributed. Preserve this layout under `data/`:

```text
data/core/bought_deploy_txs.jsonl.gz
data/core/bought_deploy_txs_index.parquet
data/public_processed/combined_index.parquet          # offline alternative
data/wallet/5brv79e_activity.parquet
data/wallet/5brv79e_activity_txs.jsonl.gz
data/wallet/5brv79e_activity_txs_index.parquet
data/supplements/mcap_candles.parquet
data/supplements/jito_bundle_transactions.parquet   # optional Part 1 deep dive
data/supplements/selected_june_trades.parquet       # frozen-selector extract
```

The attached processed `combined_index.parquet` is read in place on Kaggle, so
the 856 MB file is not duplicated in writable storage. A local copy at the path
above is the offline alternative. The positive index remains required for exact
deployment-to-buy matching. The deployer-activity archives are optional
diagnostics, not inputs to the headline model.

The June trade extract is not a feature and is not prepared early. After the
5,077-token entry set is frozen, `extract_selected_trades.py` streams the
official 16.71 GiB trade parquet and retains only matching rows for the literal
slot replay. Competition data remains outside the repository.

The notebook calls the following deterministic stages in order:

```text
profile_wallet_activity.py
build_full_index_features.py
build_target_memory_features.py
train_memory_baseline.py
explain_memory_model.py
extract_intrinsic_from_archive.py
build_intrinsic_history_features.py
train_intrinsic_residual.py                 # May admission
train_intrinsic_residual.py --run-frozen-june
part3_candle_backtest.py
part3_replica_backtest.py
extract_selected_trades.py
part3_slot_trade_replay.py
```

`build_target_memory_features.py` materializes the causal audit;
`build_intrinsic_history_features.py` adds strict creator/create-user/fee-payer
and metadata-reuse histories, while the residual changes only unseen-memory
scores;
`part3_replica_backtest.py` fixes selection before joining post-deployment
candles and retains every false positive and unresolved token. If the selected
trade extract is absent, full mode streams it only after the 5,077-token set is
frozen; this may take roughly half an hour and requires Internet access or a
local `pumpfun_trades.parquet` mount.

### Full-mode resources

Plan for a Kaggle CPU session with Internet, at least 16 GB RAM, roughly 15 GB
of writable disk headroom, and 3-5 hours. In the measured runs, parsing the
5.06M negative deployment transactions took about 74 minutes and extracting
the frozen-token trade subset took about 33 minutes. The largest retained
intermediates are approximately 1.65 GB (negative intrinsic features), 1.25 GB
(joined intrinsic/history features), 0.88 GB (selected trades), and 2.84 GB
(candles). The raw 13.9 GiB negative JSONL is decompressed directly from the
organizer tar into Parquet and is never stored on disk.

## Repository layout

- `competition/`: frozen Kaggle API metadata and page copy.
- `scripts/`: acquisition, feature, model and evaluation code.
- `data/`: local competition data, ignored by Git.
- `artifacts/`: generated metrics and figures.
- `notebooks/`: parameterized end-to-end reproduction notebook.
- `submission/`: private human handoff package; not published automatically.

## Decision-time contract

- Decision timestamp: deployment time (`t_decision`).
- Permitted features: candidate deployment fields plus history strictly before
  `t_decision`; same-second history is conservatively excluded.
- Prior target outcomes become visible only after their observed close time.
- Post-deployment trades and candles are outcome/backtest inputs only.
- Candidate and operating budget are selected on May; June labels set neither.

No Kaggle credential is persisted in the repository. Data access commands read
`KAGGLE_API_TOKEN` from the current process environment only.

Code is released under the MIT License. Competition data remains subject to the
competition's own terms and is not covered by this repository license.


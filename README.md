# The Sniper Remembers

An end-to-end solution for the [Solana Sniper Bot Reverse-Engineering competition](https://www.kaggle.com/competitions/solana-sniper-bot-reverse-engineering).

The target wallet behaves less like a token screener than a fast recommender. It returns to deployers and linked identities it has selected before, discounts launch factories that become too active, and favors a recognizable transaction shape. The final frozen selector reaches **0.238753 PR-AUC** over all **852,083** June launches.

## Forward result

March–April fits the models. Complete May selects the recipe and operating threshold. June is opened once as the forward month.

| June result | Score |
|---|---:|
| Candidate launches / target buys | 852,083 / 4,195 |
| PR-AUC | **0.238753** |
| Known-deployer PR-AUC | **0.319484** |
| Unseen-deployer PR-AUC | **0.045418** |
| Fixed May threshold | **4,531 selected · 1,542 TP** |
| Precision / recall / F1 | **34.03% / 36.76% / 0.3534** |
| Top 5,077, full-month diagnostic | 1,664 TP · 0.3589 F1 |

The threshold row is the deployable result: one score threshold learned in May is applied to each June launch independently. Monthly top-K rows are diagnostics, not the live policy.

The known-deployer specialist adds **0.002750** June PR-AUC over the frozen base selector. It improves all five ISO-week slices and 20 of 30 daily slices; the median daily gain is **0.002805**. At fixed daily budgets of 10, 50, and 100 selections, it recovers 136, 589, and 1,087 target buys, respectively. Those daily budgets are post-freeze descriptions, not tuning rounds.

![Reranker score and cohort changes](artifacts/part2/known_reranker_shift_and_cohort.png)

## Model

The score uses 180 fields available when a token launches:

- prior target selections for the deployer, creator, create user, fee payer, and metadata-linked identities;
- launch frequency, recency, and outcomes of positions that had already closed;
- instruction, log, compute, account, balance-change, and dev-buy structure;
- current launch regime and cyclic time features.

Three LightGBM classifiers provide a probability signal. A LambdaRank model trained on six-hour groups contributes 25% of the base ordering. May empirical CDFs put both branches on a common scale. A final 25% hard-negative specialist then reranks **known-deployer rows only** through transforms fitted on May; unseen-deployer scores remain byte-for-byte unchanged.

The two explanation layers stay separate. SHAP values describe the base three-classifier logit average. Specialist split gain describes only the known-deployer reranker and gives magnitude—not direction or causality.

![Base-classifier SHAP importance](artifacts/part2/selection_model_shap_top10.png)

![Known-deployer specialist split gain](artifacts/part2/known_reranker_gain_top10.png)

The resulting reconstruction is compact:

> Remember deployers and linked creators, wait for a useful pause between launches, prefer the familiar transaction shape, and buy at the launch boundary.

## What the wallet does

- **Fast entry:** 79.63% of matched buys occur in the deployment slot and 90.69% in the same second.
- **One commitment, several exits:** only 26 tokens have multiple buys, while 96.60% of sold positions use multiple sells.
- **Six-second median hold:** 90% of closed positions finish within 17 seconds.
- **Profitable observed history:** 16,160 closed positions produce $937,993 provider-USD net P&L with a 59.29% hit rate.
- **Usually later in the block:** the median same-slot index gap is 118 transactions. Among 482 June pairs mapped on both sides, none shares a supplied Jito bundle ID.

## Selection is not execution

At the optimistic deployment-second candle open, the online replica's mean ROI is +91.81%. One second later it is **−4.07%**, and at +2 seconds it is **−8.83%**. The target's own selected set is also negative at +1 second.

![Whole-second execution stress](artifacts/part3_champion/candle_whole_second_stress.png)

The provider-event replay covers 4,528 of the 4,531 online selections. Under strict requested-slot entry, 3,172 / 3,075 / 2,259 orders fill at 0 / +1 / +2 slots, and 3,154 / 3,063 / 2,256 are evaluable. Mean ROI stays positive because of a long right tail, but median ROI is **−5.66% / −12.89% / −11.17%**.

![Literal-slot execution replay](artifacts/part3_champion/literal_slot_replay.png)

A separate fixed-capital stress starts with 7 SOL, stakes a fixed 2 SOL, permits three simultaneous positions, and uses strict +1-slot entries. Capacity rejects 2,948 of the online selector's 4,531 attempts; only 127 fill. The seat-limited book turns positive only through a handful of extreme winners: median resolved fill is −4.47%, and the top five winners contribute more than total P&L. This is a normalized stress with no injected-size price impact, not a live return model.

## Reproduce

The notebook opens in `demo` mode using compact saved results. `full` mode rebuilds the wallet profile and strictly time-ordered features from source inputs, then loads the serialized fitted selector plus its May calibration and reranker-admission artifacts to rescore June and regenerate the explanations and execution studies. March–April fitting and the May model/reranker gate remain the frozen one-shot experiment.

A fresh LightGBM refit is available only as an optional, non-authoritative audit. Small cross-runtime differences in split tie-breaking can change later trees, so its output stays separate and never replaces the frozen result.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
SOLANA_RUN_MODE=demo jupyter lab notebooks/solana_sniper_end_to_end.ipynb
```

For a non-interactive full rebuild after placing the competition and organizer inputs under `data/`:

```bash
SOLANA_RUN_MODE=full jupyter nbconvert \
  --to notebook --execute notebooks/solana_sniper_end_to_end.ipynb \
  --ExecutePreprocessor.timeout=-1 \
  --output solana_sniper_full_output.ipynb
```

In PowerShell, use `$env:SOLANA_RUN_MODE = "demo"` or `"full"`. The notebook prints its resolved inputs at startup. Raw competition data is not committed. Code is MIT licensed; data remains under its original terms.

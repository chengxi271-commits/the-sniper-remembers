# Intrinsic cold-start residual

All identity and metadata histories are strict `< t_decision`; all same-second events are excluded. Model and residual alpha selection use complete May only.

| candidate | alpha | May PR-AUC | unseen PR-AUC | top-K F1 | admitted |
|---|---:|---:|---:|---:|---|
| memory_reference | 0.00 | 0.353502 | 0.009205 | 0.429781 | yes |
| identity_history_unseen_stable__unseen_alpha_0.25 | 0.25 | 0.353969 | 0.011024 | 0.429781 | no |
| identity_history_unseen_stable__unseen_alpha_0.50 | 0.50 | 0.354054 | 0.012414 | 0.429781 | yes |
| identity_history_unseen_stable__unseen_alpha_0.75 | 0.75 | 0.353708 | 0.013314 | 0.429781 | no |
| identity_history_unseen_stable__unseen_alpha_1.00 | 1.00 | 0.352402 | 0.013004 | 0.429781 | no |
| intrinsic_history_unseen_stable__unseen_alpha_0.25 | 0.25 | 0.356794 | 0.023464 | 0.429781 | yes |
| intrinsic_history_unseen_stable__unseen_alpha_0.50 | 0.50 | 0.358310 | 0.028120 | 0.429781 | yes |
| intrinsic_history_unseen_stable__unseen_alpha_0.75 | 0.75 | 0.359278 | 0.029490 | 0.429781 | yes |
| intrinsic_history_unseen_stable__unseen_alpha_1.00 | 1.00 | 0.358220 | 0.028106 | 0.429781 | yes |
| intrinsic_history_unseen_capacity__unseen_alpha_0.25 | 0.25 | 0.356933 | 0.024700 | 0.429781 | yes |
| intrinsic_history_unseen_capacity__unseen_alpha_0.50 | 0.50 | 0.358517 | 0.029769 | 0.429781 | yes |
| intrinsic_history_unseen_capacity__unseen_alpha_0.75 | 0.75 | 0.359612 | 0.031810 | 0.429781 | yes |
| intrinsic_history_unseen_capacity__unseen_alpha_1.00 | 1.00 | 0.358954 | 0.029570 | 0.429781 | yes |

Frozen May-selected candidate: **intrinsic_history_unseen_capacity__unseen_alpha_0.75**.

Raw creator, create-user, fee-payer, name, symbol, and URI host categories are not label encoded. Their model inputs are causal prior counts, target-buy counts, recencies, and evidence rates.

## Frozen June (loaded from the existing May contract)

- PR-AUC: **0.214413** (memory reference 0.205624).
- Top-5077: 1541 TP, precision 0.303526, recall 0.367342, F1 0.332399.
- Unseen segment PR-AUC: **0.036084**.

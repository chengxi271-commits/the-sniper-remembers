# Frozen June daily-budget diagnostic

This is a **post-freeze descriptive diagnostic**, not a gate or tuning result. The fixed 10/50/100 budgets were evaluated in full. Ranking uses already-frozen deployment-time scores only; no post-decision feature enters either model.

- Base artifact: `selection_model_base`
- Candidate artifact: `selection_model`
- Tie break: score descending, token address ascending within each UTC day

| Daily budget | Base TP / selected | Base precision | Candidate TP / selected | Candidate precision | TP delta | Days with hit (base/candidate) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 135/300 | 45.00% | 136/300 | 45.33% | +1 | 30/30 of 30 |
| 50 | 584/1500 | 38.93% | 589/1500 | 39.27% | +5 | 30/30 of 30 |
| 100 | 1077/3000 | 35.90% | 1087/3000 | 36.23% | +10 | 30/30 of 30 |

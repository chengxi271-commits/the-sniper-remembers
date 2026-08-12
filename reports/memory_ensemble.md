# Time-stable memory ensemble

Candidate weights and gates were declared before evaluation. Models train on March--April; complete May selects. June is loaded only if May admits a material ensemble.
Early May is May 1 00:00--May 16 12:00 UTC; late May is May 16 12:00--June 1 00:00 UTC (equal-duration halves).

## May selection

| candidate | complete AP | early AP | late AP | top-5077 TP/F1 | early ratio | late ratio | AP delta | admissible |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| memory_hgb_stable | 0.344295 | 0.369947 | 0.317409 | 2081/0.409888 | 0.9677 | 0.9863 | -0.009206 | no |
| memory_hgb_capacity | 0.345479 | 0.375506 | 0.313252 | 2185/0.430372 | 0.9822 | 0.9734 | -0.008023 | no |
| outcome_hgb_stable | 0.353502 | 0.382308 | 0.321811 | 2182/0.429781 | 1.0000 | 1.0000 | +0.000000 | no |
| score_outcome_25 | 0.353262 | 0.378253 | 0.325980 | 2172/0.427812 | 0.9894 | 1.0130 | -0.000239 | no |
| rank_outcome_25 | 0.351203 | 0.377366 | 0.322839 | 2159/0.425251 | 0.9871 | 1.0032 | -0.002298 | no |
| score_outcome_50 | 0.354271 | 0.380177 | 0.325600 | 2168/0.427024 | 0.9944 | 1.0118 | +0.000769 | no |
| rank_outcome_50 | 0.352173 | 0.379384 | 0.323091 | 2162/0.425842 | 0.9924 | 1.0040 | -0.001329 | no |
| score_outcome_75 | 0.354301 | 0.381659 | 0.324095 | 2183/0.429978 | 0.9983 | 1.0071 | +0.000799 | no |
| rank_outcome_75 | 0.352931 | 0.380775 | 0.322760 | 2178/0.428994 | 0.9960 | 1.0029 | -0.000570 | no |

The stability gate requires early- and late-May AP to be at least 99.5% of the outcome-model headline. Materiality requires +0.001 AP, or +10 top-budget TP with no early/late TP loss.

**Decision: no ensemble passed the May stability-and-materiality gate.** June was not loaded; retain the existing outcome-memory headline.

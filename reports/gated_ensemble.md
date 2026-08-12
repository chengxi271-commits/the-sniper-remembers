# May-frozen known/unseen gate

Activity features are modeled directly; public precomputed test scores are not inputs.

## Late-May selection

- Calibrated-memory baseline PR-AUC: 0.336774
- Selected unseen mode: **memory_activity**
- Selected overall PR-AUC: 0.342441
- Memory unseen PR-AUC: 0.008855
- Selected unseen PR-AUC: 0.028642
- Admission passed: **True**
- Selected unseen budget reserve: **1.0%**
- Late-May reserve unseen TP: **6**; relative F1 change: **-0.485%**

## Frozen June diagnostic

- Overall PR-AUC: 0.203090
- Unseen PR-AUC: 0.032701
- F1 at May positive budget: 0.321829
- Tiered-budget F1: 0.320932; unseen TP: 6
- Headline memory comparison: PR-AUC 0.205624, F1 0.332399
- Disposition: **coverage diagnostic only; retain the memory model as the headline classifier.**

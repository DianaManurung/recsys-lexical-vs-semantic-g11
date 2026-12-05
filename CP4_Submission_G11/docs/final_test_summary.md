# CP4 FinalTest summary - Group 11, Track E

Run: `final_test_20261204T231048Z` (completed; do not rerun).

- Training interactions: 427,957; training users: 54,483.
- Warm candidates: 22,753.
- Warm-test rows: 19,760. Official evaluable users: 7,950.
- Relevant pairs after the official warm-start protocol: 15,552.
- Test labels were not used for tuning; validation was not loaded during the final script.
- 79,500 recommendations per model; all integrity counters (wrong list length, duplicates, train-seen items, non-candidate items) were zero.

## Overall metrics

| model      | Precision@10 | MAP@10 | Recall@10 | NDCG@10 | HitRate@10 | Unique items | Coverage |
|:-----------|-------------:|-------:|----------:|--------:|-----------:|-------------:|---------:|
| Popularity | 0.003421 | 0.006288 | 0.015947 | 0.010256 | 0.032201 | 19 | 0.0835% |
| TF-IDF | 0.001535 | 0.003379 | 0.008542 | 0.005182 | 0.015346 | 15,561 | 68.3910% |
| MF | 0.001258 | 0.002494 | 0.006627 | 0.003994 | 0.012453 | 418 | 1.8371% |
| MiniLM | 0.001094 | 0.002097 | 0.006226 | 0.003445 | 0.010818 | 12,822 | 56.3530% |

## RQ1

TF-IDF outperformed MiniLM on Recall@10 and NDCG@10. The paired user bootstrap (1,000 resamples, seed 42) estimates MiniLM minus TF-IDF as -0.002316 for Recall@10 (95% CI [-0.004296, -0.000526]) and -0.001737 for NDCG@10 (95% CI [-0.002891, -0.000614]). Both intervals are below zero.

## RQ2

The point-estimate gaps between MiniLM and TF-IDF are smallest for the low-activity group: Recall difference -0.000661 and NDCG difference -0.000904. For the high-activity group they are -0.004550 and -0.002448. The group-specific bootstrap intervals include zero for low and medium activity, while the high-activity intervals are below zero. No formal difference-of-differences test across groups was performed; therefore, the claim that the group gaps differ significantly is not established. The evidence does not support the hypothesis that the gap is larger for short-history users.

## Catalog exposure

Popularity recommended 19 unique items across 79,500 slots. Its ten most frequent items occupied 77,666 slots (97.69%). Catalog coverage was 0.0835%, compared with 1.8370% for MF, 68.3909% for TF-IDF, and 56.3545% for MiniLM. This is a concentration/coverage trade-off, not an integrity violation.

## Failure analysis

The saved missed-item file contains 61,627 pooled missed-relevant rows. Per-model counts are: Popularity 15,280 (7,877 affected users), TF-IDF 15,430 (7,908), MF 15,452 (7,921), and MiniLM 15,465 (7,916). These counts overlap across models. The review sheet contains 24 rows but only six unique held-out user-item pairs repeated for each of the four models. Five illustrative cases are documented in `docs/failure_analysis.md`. The interpretations are hypotheses based on item and Top-10 titles, not causal findings or estimates of category prevalence.

Precision@10 and MAP@10 were derived from saved Top-10 prediction relevance flags and saved per-user relevant-item counts. No test file was reread and no model evaluation was rerun.

## Reproducibility note

FinalTest manifest records Python 3.11.9, NumPy 1.24.3, pandas 1.5.3, SciPy 1.10.1, scikit-learn 1.3.0, PyTorch 2.15.0+cpu, Sentence Transformers 6.2.0, Transformers 5.26.0, seed 42, and 1,000 bootstrap resamples. Git commit recorded: `dcb9b8232f6a8e2e7375a50e9458353e04e97871`; working tree was dirty. Preserve the original manifest to disclose this.

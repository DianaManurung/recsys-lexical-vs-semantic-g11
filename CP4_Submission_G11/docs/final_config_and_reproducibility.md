# Final configuration and reproducibility notes

## Frozen model configurations

- **Seed:** 42
- **Top-K:** 10
- **Positive relevance:** rating >= 4
- **Candidate universe:** 22,753 warm items
- **Official FinalTest evaluable users:** 7,950

### Popularity
`min_rating=4`; count positive training interactions over all warm candidate items; no time window.

### Matrix Factorization
`n_factors=32`, `n_epochs=20`, `learning_rate=0.01`, `regularization=0.02`, `min_rating=4`, `item_bias_weight=0.0`, `random_state=42`. Fit uses all explicit training ratings.

### TF-IDF CBF
`text_field=content_text_basic`, `stop_words=english`, `min_df=5`, `max_df=0.8`, `sublinear_tf=true`, `max_features=null`, `ngram_range=[1,2]`, `min_rating=4`.

### MiniLM CBF
`sentence-transformers/all-MiniLM-L6-v2`, `max_seq_length=256`, `batch_size=8`, `device=cpu`, normalized 384-d embeddings, `min_rating=4`. Cache item IDs match the candidate set exactly; every embedding vector is finite and unit-normalized. 8,276 item texts (36.4%) exceeded 256 tokens; 1,772,380 tokens were truncated.

## Evaluation protocol

Training interactions only are used to fit models and profiles. The official evaluable-user list, warm candidate list, and warm test interactions are used as defined in the FinalTest manifest. All train-interacted items are excluded from user recommendations, regardless of rating. Test labels were not used for tuning. FinalTest was run once and completed as `final_test_20261204T231048Z`; do not rerun.

## Software environment

Python 3.11.9; NumPy 1.24.3; pandas 1.5.3; SciPy 1.10.1; scikit-learn 1.3.0; PyTorch 2.15.0+cpu; Sentence Transformers 6.2.0; Transformers 5.26.0. `pip check` reported no broken requirements.

## Provenance caveat

The FinalTest manifest records Git commit `dcb9b8232f6a8e2e7375a50e9458353e04e97871` with `dirty=true`. Preserve the original manifest and the exact `src/final_test.py`, `src/semantic_embedding.py`, configuration, and helper files used in the run. Do not claim the worktree was clean.

## Original local result files

The console output shows the following original local run folder: `outputs/final_test/final_test_20261204T231048Z/`. It contains the raw metrics, per-user metrics, 79,500 predictions per model, 61,627 pooled missed-relevant rows, bootstrap intervals, and final manifest. The prediction and missed-item CSVs are not duplicated in this generated bundle because they remain in the user's local repository; copy them directly without modification.

## Model checkpoint requirement

The one-shot evaluation script fitted the models in memory and did not save serialized model weights. The included `scripts/export_frozen_checkpoints.py` can re-fit only from the original training data with the frozen configuration and save fitted model objects. It does not read validation or test labels and does not rerun evaluation. Run only if a serialized checkpoint is required by the course submission.

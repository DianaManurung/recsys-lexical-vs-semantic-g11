# CP4 Submission Package - Group 11 / Track E

This package contains the revised Manuscript V2, FinalTest outputs and summaries, high-resolution figures, frozen configuration documentation, and supporting scripts. The main evaluation was completed once; no model tuning or FinalTest rerun was performed for these additions.

## Contents

- `manuscript_v2.pdf` and `manuscript_v2.tex`: revised ACM-style manuscript with all five ranking metrics and five text-based failure examples.
- `references.bib`: references used in the manuscript.
- `evaluation_results/`: original run outputs (copy the local original run files into `original_run/`), extended metric tables, missed-pair counts, and the case-review sheet.
- `figures/`: high-resolution PNG and vector PDF figures, including revised non-overlapping Popularity exposure figure.
- `config/final_model_config.json`: frozen model parameters, seed, environment, and run ID.
- `docs/`: final summary, reproducibility notes, failure-analysis interpretation, figure captions, and checklist.
- `scripts/`: helper scripts for deriving metrics, aggregating failure counts, and optionally serializing training-only checkpoints.
- `source_snapshot/`: copies of core source files used to document the completed FinalTest run.

## Status of additional analysis

- Precision@10 and MAP@10 have been derived from the saved Top-10 prediction relevance flags and per-user relevant-item counts. No interaction test file was re-read and no evaluation was rerun.
- Per-model and per-group missed-relevant counts have been produced from the saved `missed_relevant_items.csv`.
- The case-review sheet contains 24 model-wise rows but only six unique held-out user-item pairs repeated across four models. Five illustrative unique cases are described in `docs/failure_analysis.md`; proposed root causes are explicitly presented as hypotheses, not causal findings.

## Important before submission

1. Copy the original files from `outputs/final_test/final_test_20261204T231048Z/` into `evaluation_results/original_run/` without modifying them. Preserve `predictions_top10.csv`, `metrics_per_user.csv`, `missed_relevant_items.csv`, `final_test_manifest.json`, and the original metric/bootstrap files.
2. Confirm author names, email addresses, affiliation, and contribution roles with all four members.
3. If the course requires serialized checkpoints, run `scripts/export_frozen_checkpoints.py` from the repository root. It refits using the frozen configuration and training data only; it does not evaluate or tune on test.
4. The original FinalTest manifest records a dirty Git worktree. Preserve and disclose this rather than claiming a clean source state.
5. Verify all required files are included in the final ZIP before uploading to the course submission system.

## Methodological cautions

- The one-shot FinalTest must not be rerun or used for tuning.
- The 61,627 missed-relevant rows are pooled across four models; the same user-item pair may appear for multiple models.
- The six unique reviewed cases are a small, deliberately stratified sample, not a random sample; do not estimate failure-category prevalence from them.
- Unobserved test recommendations are not confirmed dislikes.
- Popularity's 19 unique recommended items indicate exposure concentration, not an integrity error.
- The paired bootstrap used 1,000 resamples. RQ2 group patterns are descriptive; no difference-of-differences test was run.

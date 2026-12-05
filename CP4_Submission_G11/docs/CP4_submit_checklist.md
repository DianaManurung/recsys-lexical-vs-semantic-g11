# CP4 submit checklist - Group 11 / Track E

Based on Sections 8 and 9 of the W13 CP4 module.

| Module requirement | Current status | Remaining action |
|---|---|---|
| Frozen model configuration, seed, hyperparameters | Prepared | Team confirm values and ensure JSON is included |
| FinalTest evaluation (not validation) | Completed once | Do not rerun |
| Core metrics and integrity checks | Completed | Preserve original outputs and manifest |
| Precision@10 and MAP@10 | Derived from saved predictions | Include the two extended CSVs in the submission |
| Main result tables | Updated with P@10, R@10, NDCG@10, MAP@10, HitRate@10 | Team review numeric values and captions |
| Main figures, high-resolution PNG/PDF | Prepared | Use revised Figure 5 and verify all caption text |
| RQ1 and RQ2 answers | Drafted with FinalTest evidence | No untested significance claim for group-gap differences |
| Failure analysis counts | Per-model and per-group counts produced | Preserve counts CSVs |
| Three to five representative failure cases | Five unique cases described | Team manually check interpretations against item details; causes remain hypotheses |
| Limitations | Drafted | Team review |
| Manuscript V2 | Revised; 7 pages after adding case table and references | Confirm course page limit and author/contribution details |
| Original prediction and evaluation files | User copied seven original files into `evaluation_results/original_run/` locally | Ensure these files remain in final submission ZIP |
| Figure files and captions | PNG/PDF plus caption document | Confirm files are all included in ZIP |
| Config documentation | Prepared | Preserve original manifest, seed, hyperparameters, environment |
| Model checkpoints | Not in original one-shot run | If instructor requires weights, run `scripts/export_frozen_checkpoints.py` (training-only refit; no test evaluation) |
| Final team checks | Pending | Confirm authors, contributions, PDF render, ZIP contents, and LMS submission |

## Important interpretation rules

- FinalTest was run once. Do not tune or rerun based on its metrics.
- The 61,627 missed-relevant rows are pooled across four models; a pair may be missed by multiple models.
- The review sheet has 24 model-wise rows but only six unique user-item pairs. The five selected examples are illustrative and not a random sample.
- Test recommendations not marked relevant are not confirmed dislikes.
- Popularity coverage of 19 unique items is an exposure-concentration finding, not an integrity failure.
- The FinalTest manifest recorded `dirty=true` for the Git worktree. Preserve the manifest and disclose this source-state caveat.

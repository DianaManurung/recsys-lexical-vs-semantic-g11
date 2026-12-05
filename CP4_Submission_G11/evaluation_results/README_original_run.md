# Original FinalTest outputs

The generated CP4 package contains summary tables, but the original prediction/per-user/missed-item files remain in the local project repository. Copy those original files without editing them into this folder before submission.

From the repository root in PowerShell, after extracting this package into the repository root as `CP4_Submission_G11`, run:

```powershell
$run = ".\outputs\final_test\final_test_20261204T231048Z"
$dest = ".\CP4_Submission_G11\evaluation_results\original_run"
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item "$run\metrics_overall.csv" $dest
Copy-Item "$run\metrics_by_group.csv" $dest
Copy-Item "$run\metrics_per_user.csv" $dest
Copy-Item "$run\predictions_top10.csv" $dest
Copy-Item "$run\missed_relevant_items.csv" $dest
Copy-Item "$run\bootstrap_tfidf_vs_minilm.csv" $dest
Copy-Item "$run\final_test_manifest.json" $dest
```

Do not run `python -m src.final_test` again. The test was already evaluated once. The copied CSV/JSON files are the original record of that run.

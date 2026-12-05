"""Derive Precision@10 and MAP@10 from saved FinalTest predictions.

This script does NOT load train, validation, or test interaction files, and it
DOES NOT rerun recommendation or model evaluation. It uses only the saved
predictions_top10.csv and metrics_per_user.csv from the completed one-shot run.

Run from repository root:
    python CP4_Submission_G11/scripts/derive_extended_metrics.py

If the CP4 package is extracted elsewhere, update RUN below to the exact
outputs/final_test/final_test_20261204T231048Z directory.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()
RUN = ROOT / "outputs" / "final_test" / "final_test_20261204T231048Z"
K = 10

pred_path = RUN / "predictions_top10.csv"
per_user_path = RUN / "metrics_per_user.csv"
if not pred_path.exists() or not per_user_path.exists():
    raise FileNotFoundError(
        "Expected original FinalTest predictions_top10.csv and metrics_per_user.csv "
        f"under {RUN}. Do not rerun FinalTest; copy the original files first."
    )

pred = pd.read_csv(pred_path, dtype={"user_id": str, "item_id": str})
per_user = pd.read_csv(per_user_path, dtype={"user_id": str})
required_pred = {"model", "user_id", "item_id", "rank", "is_relevant"}
required_user = {"model", "user_id", "group", "n_relevant", "Recall@10", "NDCG@10", "HitRate@10"}
if not required_pred.issubset(pred.columns):
    raise ValueError(f"Predictions missing columns: {sorted(required_pred - set(pred.columns))}")
if not required_user.issubset(per_user.columns):
    raise ValueError(f"Per-user metrics missing columns: {sorted(required_user - set(per_user.columns))}")

pred["rank"] = pd.to_numeric(pred["rank"], errors="raise").astype(int)
pred["is_relevant"] = pred["is_relevant"].astype(bool)
rows = []
for (model, user), part in pred.groupby(["model", "user_id"], sort=False):
    part = part.sort_values("rank")
    if len(part) != K or part["rank"].tolist() != list(range(1, K + 1)):
        raise ValueError(f"Expected exactly ranks 1..{K} for model={model}, user={user}")
    hits = part["is_relevant"].to_numpy(dtype=bool)
    n_rel_rows = per_user[(per_user.model == model) & (per_user.user_id == user)]
    if len(n_rel_rows) != 1:
        raise ValueError(f"Missing/duplicate per-user record for model={model}, user={user}")
    n_relevant = int(n_rel_rows.iloc[0]["n_relevant"])
    precision = float(hits.sum() / K)
    denom = min(n_relevant, K)
    if denom <= 0:
        raise ValueError(f"Non-positive relevant denominator for model={model}, user={user}")
    precisions_at_hits = np.cumsum(hits) / np.arange(1, K + 1)
    map_k = float((precisions_at_hits * hits).sum() / denom)
    rows.append({
        "model": model,
        "user_id": user,
        "group": n_rel_rows.iloc[0]["group"],
        "n_relevant": n_relevant,
        "Precision@10": precision,
        "MAP@10": map_k,
        "Recall@10": float(n_rel_rows.iloc[0]["Recall@10"]),
        "NDCG@10": float(n_rel_rows.iloc[0]["NDCG@10"]),
        "HitRate@10": float(n_rel_rows.iloc[0]["HitRate@10"]),
    })

extended = pd.DataFrame(rows)
# Check that the relevance flags stored in the prediction file reproduce Recall@10.
check_hits = pred.groupby(["model", "user_id"])["is_relevant"].sum().rename("hits").reset_index()
check = extended.merge(check_hits, on=["model", "user_id"], validate="one_to_one")
if not np.allclose(check["hits"] / check["n_relevant"], check["Recall@10"], atol=1e-12):
    raise ValueError("Prediction relevance flags do not reproduce stored Recall@10")
# The per-user file remains authoritative for NDCG/HitRate; only add P@10/MAP@10.

metrics = ["Precision@10", "MAP@10", "Recall@10", "NDCG@10", "HitRate@10"]
overall = extended.groupby("model", as_index=False)[metrics].mean()
overall["n_users"] = extended.groupby("model")["user_id"].nunique().reindex(overall.model).to_numpy()
by_group = extended.groupby(["model", "group"], as_index=False)[metrics].mean()
by_group["n_users"] = extended.groupby(["model", "group"])["user_id"].nunique().reindex(
    pd.MultiIndex.from_frame(by_group[["model", "group"]])
).to_numpy()

overall.to_csv(RUN / "metrics_extended_overall.csv", index=False)
by_group.to_csv(RUN / "metrics_extended_by_group.csv", index=False)
print("Derived from saved Top-10 predictions; no test file reread and no model evaluation rerun.")
print("Precision@10 = relevant items in Top-10 / 10.")
print("MAP@10 = sum of precision at each relevant rank / min(number of relevant items, 10).")
print("\nOverall:")
print(overall.to_string(index=False))
print("\nBy group:")
print(by_group.to_string(index=False))
print("Saved metrics_extended_overall.csv and metrics_extended_by_group.csv in", RUN)

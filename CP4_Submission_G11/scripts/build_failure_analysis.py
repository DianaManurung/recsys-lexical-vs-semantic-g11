from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
RUN = ROOT / "outputs" / "final_test" / "final_test_20261204T231048Z"
PRED = pd.read_csv(RUN / "predictions_top10.csv", dtype={"user_id": str, "item_id": str})
MISSED = pd.read_csv(RUN / "missed_relevant_items.csv", dtype={"user_id": str, "item_id": str})
ITEMS = pd.read_csv(ROOT / "data" / "items.csv", dtype={"item_id": str})

# Per-model and per-activity false-negative counts (a missed relevant item is a
# test-relevant user-item pair absent from that model's Top-10 list).
counts = (MISSED.groupby(["model", "group"], as_index=False)
          .agg(missed_relevant_pairs=("item_id", "size"),
               affected_users=("user_id", "nunique")))
counts.to_csv(RUN / "failure_counts_by_model_group.csv", index=False)

model_counts = (MISSED.groupby("model", as_index=False)
                .agg(missed_relevant_pairs=("item_id", "size"),
                     affected_users=("user_id", "nunique")))
model_counts.to_csv(RUN / "failure_counts_by_model.csv", index=False)

# Join product metadata to missed relevant items.
metadata_cols = [c for c in ["item_id", "title", "store", "main_category", "content_text_basic"] if c in ITEMS.columns]
miss_meta = MISSED.merge(ITEMS[metadata_cols], on="item_id", how="left")
miss_meta.to_csv(RUN / "missed_relevant_items_with_metadata.csv", index=False)

# Select grounded, readable failure examples. For each model, select up to 2
# misses from low, medium, and high groups, then join the user's Top-10 titles.
rec = PRED.merge(ITEMS[metadata_cols], on="item_id", how="left", suffixes=("", "_item"))
rec_title_col = "title" if "title" in rec.columns else "item_id"
miss_title_col = "title" if "title" in miss_meta.columns else "item_id"
examples = []
for model in sorted(MISSED["model"].unique()):
    for group in ["rendah", "sedang", "tinggi"]:
        part = miss_meta[(miss_meta.model == model) & (miss_meta.group == group)]
        if part.empty:
            continue
        # Deterministic sample: sort by title then user ID to avoid random selection.
        part = part.sort_values([miss_title_col, "user_id", "item_id"]).head(2)
        for _, row in part.iterrows():
            top = rec[(rec.model == model) & (rec.user_id == row.user_id)].sort_values("rank")
            recommended = " | ".join(
                f"{int(r.rank)}. {str(getattr(r, rec_title_col, r.item_id))[:90]}"
                for r in top.itertuples(index=False)
            )
            examples.append({
                "model": model, "group": group, "user_id": row.user_id,
                "train_interactions": row.train_interactions,
                "missed_relevant_item_id": row.item_id,
                "missed_relevant_title": row.get(miss_title_col, ""),
                "store": row.get("store", ""),
                "main_category": row.get("main_category", ""),
                "top10_recommendation_titles": recommended,
                "manual_root_cause_review": "REVIEW REQUIRED - do not infer cause from this row alone"
            })
ex = pd.DataFrame(examples)
ex.to_csv(RUN / "failure_case_review_sheet.csv", index=False)

# Popularity exposure concentration from predictions, derived from stored outputs.
pop = (PRED[PRED.model == "Popularity"].groupby("item_id", as_index=False)
       .agg(recommendation_count=("user_id", "size")))
pop = pop.merge(ITEMS[metadata_cols], on="item_id", how="left")
pop = pop.sort_values("recommendation_count", ascending=False)
pop.to_csv(RUN / "popularity_exposure_recomputed.csv", index=False)

print("Saved failure counts and review sheet under:", RUN)
print("Pooled missed rows:", len(MISSED))
print("\nBy model:")
print(model_counts.to_string(index=False))
print("\nBy model and group:")
print(counts.to_string(index=False))
print("\nReview examples:", len(ex))

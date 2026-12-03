
"""
Normalize item IDs and duplicate interactions before modelling.

Output:
    data/normalized/

Original files in data/ remain unchanged.

Normalization rules:
1. User IDs are preserved exactly as provided by the source.
   Numeric suffixes are NOT removed because their identity relationship
   has not been verified.
2. Warm candidate items with identical normalized title and store
   are mapped to one canonical item.
3. Duplicate user-item pairs are merged separately in train and
   validation:
       - rating: mean
       - timestamp: latest timestamp
       - n_merged: number of original rows represented
4. Evaluable users are recomputed using the official protocol.

Usage:
    python -m src.normalize_data
"""

import json
import sys
from pathlib import Path

import pandas as pd


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC = ROOT / "data"
OUT = SRC / "normalized"


# =========================================================
# 2. DATA VALIDATION AND LOADING
# =========================================================

def validate_columns(df, required, file_name):
    """Check whether required columns exist."""

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{file_name} is missing columns: {sorted(missing)}"
        )


def read_data():
    """Load original train, validation, candidates, and item metadata."""

    required_files = [
        "interactions_train.csv",
        "interactions_validation.csv",
        "candidate_items_warm.csv",
        "items.csv",
    ]

    for file_name in required_files:
        path = SRC / file_name

        if not path.exists():
            raise FileNotFoundError(
                f"Required data file not found: {path}"
            )

    train = pd.read_csv(
        SRC / "interactions_train.csv",
        dtype={"user_id": str, "item_id": str},
    )

    val = pd.read_csv(
        SRC / "interactions_validation.csv",
        dtype={"user_id": str, "item_id": str},
    )

    candidates = pd.read_csv(
        SRC / "candidate_items_warm.csv",
        dtype={"item_id": str},
    )["item_id"].dropna()

    items = pd.read_csv(
        SRC / "items.csv",
        dtype={"item_id": str},
        usecols=["item_id", "title", "store"],
    )

    validate_columns(
        train,
        ["user_id", "item_id", "rating", "timestamp"],
        "interactions_train.csv",
    )

    validate_columns(
        val,
        ["user_id", "item_id", "rating", "timestamp"],
        "interactions_validation.csv",
    )

    validate_columns(
        items,
        ["item_id", "title", "store"],
        "items.csv",
    )

    required_interaction_columns = [
        "user_id", "item_id", "rating", "timestamp"
    ]

    if train[required_interaction_columns].isna().any().any():
        raise ValueError("Training data contains missing values.")

    if val[required_interaction_columns].isna().any().any():
        raise ValueError("Validation data contains missing values.")

    if candidates.empty:
        raise ValueError("Warm candidate list is empty.")

    return train, val, set(candidates.astype(str)), items


# =========================================================
# 3. USER ID MAPPING
# =========================================================

def user_map(*frames):
    """
    Preserve original user IDs.

    Numeric suffixes are not removed because we have not verified
    that suffixed IDs belong to the same original reviewer.

    Example:
        user123_1 and user123_2 remain separate users.
    """

    return {}


# =========================================================
# 4. ITEM TEXT NORMALIZATION
# =========================================================

def normalize_text(series):
    """Normalize title/store text for duplicate-item comparison."""

    return (
        series.fillna("")
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


# =========================================================
# 5. ITEM ID MAPPING
# =========================================================

def item_map(items, candidates, train):
    """
    Find duplicate warm items using normalized title and store.

    Canonical item selection:
        1. Highest number of training interactions.
        2. Smaller item_id when interaction counts are equal.
    """

    item_data = items[
        items["item_id"].isin(candidates)
    ].copy()

    item_data["normalized_title"] = normalize_text(
        item_data["title"]
    )

    item_data["normalized_store"] = normalize_text(
        item_data["store"]
    )

    # Ignore records without a usable title.
    item_data = item_data[
        item_data["normalized_title"] != ""
    ]

    train_counts = train["item_id"].value_counts()

    item_data["train_count"] = (
        item_data["item_id"]
        .map(train_counts)
        .fillna(0)
    )

    mapping = {}

    groups = item_data.groupby(
        ["normalized_title", "normalized_store"]
    )

    for _, group in groups:

        if len(group) < 2:
            continue

        group = group.sort_values(
            ["train_count", "item_id"],
            ascending=[False, True],
        )

        canonical_id = group["item_id"].iloc[0]

        duplicate_ids = group["item_id"].iloc[1:]

        for duplicate_id in duplicate_ids:
            mapping[duplicate_id] = canonical_id

    return mapping


# =========================================================
# 6. MERGE DUPLICATE INTERACTIONS
# =========================================================

def merge_pairs(df, user_mapping, item_mapping):
    """
    Merge duplicate user-item pairs separately per split.

    User IDs remain unchanged because user_mapping is empty.

    Rating:
        Mean of original ratings.

    Timestamp:
        Latest timestamp.

    n_merged:
        Number of original rows represented by the merged row.
    """

    output = df.copy()

    # Preserve user IDs unless a verified mapping is provided.
    output["user_id"] = output["user_id"].replace(
        user_mapping
    )

    # Map duplicate items to canonical item IDs.
    output["item_id"] = output["item_id"].replace(
        item_mapping
    )

    output["rating"] = pd.to_numeric(
        output["rating"],
        errors="raise",
    ).astype(float)

    output["timestamp"] = pd.to_numeric(
        output["timestamp"],
        errors="raise",
    ).astype("int64")

    merged = (
        output.groupby(
            ["user_id", "item_id"],
            as_index=False,
            sort=False,
        )
        .agg(
            rating=("rating", "mean"),
            timestamp=("timestamp", "max"),
            n_merged=("rating", "size"),
        )
    )

    # Ensure all original rows remain represented.
    original_count = int(merged["n_merged"].sum())

    if original_count != len(output):
        raise RuntimeError(
            "Some original interaction rows were not preserved."
        )

    merged = merged.sort_values(
        ["timestamp", "user_id", "item_id"]
    ).reset_index(drop=True)

    return merged


# =========================================================
# 7. DATASET STATISTICS
# =========================================================

def dataset_stats(df):
    """Calculate interaction count, users, items, and density."""

    users = df["user_id"].nunique()
    items = df["item_id"].nunique()

    density = (
        100 * len(df) / (users * items)
        if users > 0 and items > 0
        else 0
    )

    return {
        "rows": int(len(df)),
        "users": int(users),
        "items": int(items),
        "density_pct": round(float(density), 8),
    }


# =========================================================
# 8. MAIN NORMALIZATION PROCESS
# =========================================================

def run():

    print("=" * 60)
    print("START DATA NORMALIZATION")
    print("=" * 60)

    # -----------------------------------------------------
    # Step 1. Load original datasets
    # -----------------------------------------------------

    train, val, candidates, items = read_data()

    print("\nOriginal data loaded.")
    print("Train interactions:", len(train))
    print("Validation interactions:", len(val))
    print("Warm candidates:", len(candidates))

    # -----------------------------------------------------
    # Step 2. Calculate official evaluation before
    # normalization
    # -----------------------------------------------------

    from src.protocol import build_protocol

    *_, relevant_before = build_protocol(
        str(SRC) + "/"
    )

    print(
        "\nEvaluable users before normalization:",
        len(relevant_before),
    )

    relevant_pairs_before = sum(
        len(v) for v in relevant_before.values()
    )

    print(
        "Relevant pairs before normalization:",
        relevant_pairs_before,
    )

    # -----------------------------------------------------
    # Step 3. Preserve original user IDs
    # -----------------------------------------------------

    user_mapping = user_map(train, val)

    print("\nUser IDs remapped:", len(user_mapping))
    print("User ID policy: preserve original IDs.")

    # -----------------------------------------------------
    # Step 4. Identify duplicate warm items
    # -----------------------------------------------------

    item_mapping = item_map(
        items,
        candidates,
        train,
    )

    print("Duplicate item IDs:", len(item_mapping))

    # -----------------------------------------------------
    # Step 5. Normalize interactions separately
    # -----------------------------------------------------

    train_normalized = merge_pairs(
        train,
        user_mapping,
        item_mapping,
    )

    val_normalized = merge_pairs(
        val,
        user_mapping,
        item_mapping,
    )

    # -----------------------------------------------------
    # Step 6. Normalize warm candidate IDs
    # -----------------------------------------------------

    normalized_candidates = sorted({
        item_mapping.get(item_id, item_id)
        for item_id in candidates
    })

    candidates_normalized = pd.DataFrame({
        "item_id": normalized_candidates
    })

    # -----------------------------------------------------
    # Step 7. Create output directory
    # -----------------------------------------------------

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # Step 8. Save normalized datasets
    # -----------------------------------------------------

    train_normalized.to_csv(
        OUT / "interactions_train.csv",
        index=False,
    )

    val_normalized.to_csv(
        OUT / "interactions_validation.csv",
        index=False,
    )

    candidates_normalized.to_csv(
        OUT / "candidate_items_warm.csv",
        index=False,
    )

    # Save user mapping (empty because IDs are preserved).
    pd.DataFrame(
        sorted(user_mapping.items()),
        columns=[
            "user_id",
            "normalized_user_id",
        ],
    ).to_csv(
        OUT / "user_id_map.csv",
        index=False,
    )

    # Save item mapping.
    pd.DataFrame(
        sorted(item_mapping.items()),
        columns=[
            "item_id",
            "canonical_item_id",
        ],
    ).to_csv(
        OUT / "item_id_map.csv",
        index=False,
    )

    # -----------------------------------------------------
    # Step 9. Recompute official evaluation after
    # normalization
    # -----------------------------------------------------

    *_, relevant_after = build_protocol(
        str(OUT) + "/"
    )

    evaluable_users = pd.DataFrame({
        "user_id": sorted(relevant_after)
    })

    evaluable_users.to_csv(
        OUT / "evaluable_users_validation_warm.csv",
        index=False,
    )

    relevant_pairs_after = sum(
        len(v) for v in relevant_after.values()
    )

    # -----------------------------------------------------
    # Step 10. Check row preservation
    # -----------------------------------------------------

    train_rows_preserved = int(
        train_normalized["n_merged"].sum()
    )

    val_rows_preserved = int(
        val_normalized["n_merged"].sum()
    )

    if train_rows_preserved != len(train):
        raise RuntimeError(
            "Training rows were not fully preserved."
        )

    if val_rows_preserved != len(val):
        raise RuntimeError(
            "Validation rows were not fully preserved."
        )

    # -----------------------------------------------------
    # Step 11. Generate normalization report
    # -----------------------------------------------------

    report = {
        "rules": {
            "user": (
                "Original user IDs preserved exactly. "
                "Numeric suffixes are not removed because "
                "identity equivalence has not been verified."
            ),
            "item": (
                "Same normalized title and store among warm candidates. "
                "Canonical item selected by highest train interactions, "
                "then smaller item_id."
            ),
            "duplicate_pairs": (
                "Merged separately per split using mean rating, "
                "latest timestamp, and n_merged count."
            ),
            "temporal_split": (
                "Training and validation normalized separately. "
                "No test data used."
            ),
        },

        "user_ids_remapped": int(len(user_mapping)),

        "user_ids_preserved": True,

        "items_merged_into_canonical": int(
            len(item_mapping)
        ),

        "canonical_groups": int(
            len(set(item_mapping.values()))
        ),

        "train_before": dataset_stats(train),

        "train_after": dataset_stats(train_normalized),

        "train_rows_merged": int(
            len(train) - len(train_normalized)
        ),

        "train_original_rows_preserved": train_rows_preserved,

        "validation_before": dataset_stats(val),

        "validation_after": dataset_stats(val_normalized),

        "validation_rows_merged": int(
            len(val) - len(val_normalized)
        ),

        "validation_original_rows_preserved": val_rows_preserved,

        "candidates_before": int(len(candidates)),

        "candidates_after": int(
            len(candidates_normalized)
        ),

        "evaluable_users_before": int(
            len(relevant_before)
        ),

        "evaluable_users_after": int(
            len(relevant_after)
        ),

        "relevant_pairs_before": int(
            relevant_pairs_before
        ),

        "relevant_pairs_after": int(
            relevant_pairs_after
        ),

        "relevant_pairs_change": int(
            relevant_pairs_after - relevant_pairs_before
        ),
    }

    # -----------------------------------------------------
    # Step 12. Save normalization report
    # -----------------------------------------------------

    report_path = OUT / "normalization_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("NORMALIZATION COMPLETED")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("\nReport saved to:", report_path)

    return report


# =========================================================
# 9. EXECUTION
# =========================================================

if __name__ == "__main__":
    run()

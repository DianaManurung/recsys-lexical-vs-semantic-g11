"""One-shot warm-start FinalTest evaluation for Group 11 (Track E).

Run from the repository root:
    python -m src.final_test

The script fits all models on the original training split, validates the model
interfaces on a few users WITHOUT reading test interactions, then reads the
warm test labels once and writes all final outputs under outputs/final_test/.
It does not load validation data or tune any parameter.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

K = 10
SEED = 42
BOOTSTRAP_RESAMPLES = 1000

TRAIN_PATH = ROOT / "data" / "interactions_train.csv"
ITEMS_PATH = ROOT / "data" / "items.csv"
FINAL_DIR = ROOT / "data" / "final_test"
CANDIDATES_PATH = FINAL_DIR / "candidate_items_warm.csv"
USERS_PATH = FINAL_DIR / "evaluable_users_test_warm.csv"
TEST_PATH = FINAL_DIR / "interactions_test_warm.csv"
CACHE_DIR = ROOT / "outputs" / "embeddings" / "grid" / "all-MiniLM-L6-v2_len256"
EMBEDDINGS_PATH = CACHE_DIR / "item_embeddings.npy"
EMBEDDING_IDS_PATH = CACHE_DIR / "item_ids.npy"
EMBEDDING_MANIFEST_PATH = CACHE_DIR / "embedding_manifest.json"
GROUP_CONFIG_PATH = ROOT / "configs" / "user_groups.json"
OUTPUT_ROOT = ROOT / "outputs" / "final_test"

# Frozen configurations selected on validation in W11.
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "Popularity": {
        "min_rating": 4,
        "window_months": None,
    },
    "MF": {
        "n_factors": 32,
        "n_epochs": 20,
        "learning_rate": 0.01,
        "regularization": 0.02,
        "min_rating": 4,
        "random_state": SEED,
        "item_bias_weight": 0.0,
    },
    "TF-IDF": {
        "text_field": "content_text_basic",
        "stop_words": "english",
        "min_df": 5,
        "max_df": 0.8,
        "sublinear_tf": True,
        "max_features": None,
        "ngram_range": [1, 2],
        "min_rating": 4,
    },
    "MiniLM": {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "text_field": "content_text_basic",
        "max_seq_length": 256,
        "batch_size": 8,
        "device": "cpu",
        "normalize": True,
        "min_rating": 4,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_info() -> dict[str, Any]:
    packages = [
        "numpy", "pandas", "scipy", "scikit-learn", "sentence-transformers",
        "torch", "transformers", "tokenizers", "huggingface-hub",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions}


def git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"commit": commit, "dirty": bool(status), "status_short": status}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "status_short": None}


def load_train_and_candidates() -> tuple[pd.DataFrame, set[str], list[str], dict[str, set[str]]]:
    required = [TRAIN_PATH, CANDIDATES_PATH, USERS_PATH, ITEMS_PATH,
                EMBEDDINGS_PATH, EMBEDDING_IDS_PATH, EMBEDDING_MANIFEST_PATH,
                GROUP_CONFIG_PATH]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + ", ".join(missing))

    train = pd.read_csv(TRAIN_PATH, dtype={"user_id": str, "item_id": str})
    candidates_df = pd.read_csv(CANDIDATES_PATH, dtype={"item_id": str})
    users_df = pd.read_csv(USERS_PATH, dtype={"user_id": str})

    for col in ("user_id", "item_id", "rating"):
        if col not in train.columns:
            raise ValueError(f"Train file missing column: {col}")
    if "item_id" not in candidates_df.columns:
        raise ValueError("candidate_items_warm.csv missing item_id")
    if "user_id" not in users_df.columns:
        raise ValueError("evaluable_users_test_warm.csv missing user_id")

    train = train.dropna(subset=["user_id", "item_id", "rating"]).copy()
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)
    train["rating"] = pd.to_numeric(train["rating"], errors="raise")

    cand_set = set(candidates_df["item_id"].dropna().astype(str))
    eval_users = users_df["user_id"].dropna().astype(str).tolist()
    if not cand_set:
        raise ValueError("FinalTest candidate set is empty")
    if len(eval_users) != len(set(eval_users)):
        raise ValueError("Official evaluable-user file contains duplicate user IDs")

    train_users = set(train["user_id"])
    missing_users = set(eval_users) - train_users
    if missing_users:
        raise ValueError(f"{len(missing_users)} FinalTest users are absent from train")

    positive_train_users = set(train.loc[train["rating"] >= 4, "user_id"])
    no_positive_history = set(eval_users) - positive_train_users
    if no_positive_history:
        raise ValueError(
            f"{len(no_positive_history)} official evaluable users lack a positive train item"
        )

    seen = train.groupby("user_id")["item_id"].apply(set).to_dict()
    return train, cand_set, eval_users, seen


def validate_embedding_cache(cand_set: set[str]) -> dict[str, Any]:
    ids = np.load(EMBEDDING_IDS_PATH, allow_pickle=False).astype(str)
    matrix = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    expected = np.asarray(sorted(cand_set), dtype=str)
    if matrix.shape != (len(expected), 384):
        raise ValueError(f"Unexpected MiniLM embedding shape: {matrix.shape}")
    if not np.array_equal(ids, expected):
        raise ValueError("MiniLM item IDs do not exactly match FinalTest candidate IDs")
    if not np.isfinite(matrix).all():
        raise ValueError("MiniLM cache contains non-finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("MiniLM cache contains vectors that are not L2-normalized")
    manifest = json.loads(EMBEDDING_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_manifest = {
        "model_name": MODEL_CONFIGS["MiniLM"]["model_name"],
        "text_field": "content_text_basic",
        "max_seq_length": 256,
        "batch_size": 8,
        "n_items": len(cand_set),
        "embedding_dimension": 384,
    }
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"MiniLM manifest mismatch for {key}: {manifest.get(key)!r} != {value!r}"
            )
    return {
        **manifest,
        "shape": list(matrix.shape),
        "min_vector_norm": float(norms.min()),
        "max_vector_norm": float(norms.max()),
    }


def build_models(
    train: pd.DataFrame,
    cand_set: set[str],
    embedding_info: dict[str, Any],
) -> dict[str, Any]:
    from src.content_based import TfidfContentRecommender, load_item_text
    from src.matrix_factorization import MatrixFactorizationRecommender
    from src.popularity import PopularityRecommender
    from src.semantic_based import SemanticEmbeddingRecommender

    models: dict[str, Any] = {}
    build_times: dict[str, float] = {}

    print("\n[1/4] Fitting Popularity...")
    t0 = time.perf_counter()
    models["Popularity"] = PopularityRecommender(min_rating=4).fit(train, cand_set)
    build_times["Popularity"] = time.perf_counter() - t0

    print("[2/4] Fitting Matrix Factorization...")
    t0 = time.perf_counter()
    mf = MODEL_CONFIGS["MF"]
    models["MF"] = MatrixFactorizationRecommender(**mf).fit(train, cand_set)
    build_times["MF"] = time.perf_counter() - t0

    print("[3/4] Fitting TF-IDF...")
    t0 = time.perf_counter()
    tfidf = MODEL_CONFIGS["TF-IDF"]
    item_text = load_item_text(
        ITEMS_PATH, cand_set, text_col=tfidf["text_field"]
    )
    missing_text = cand_set - set(item_text)
    if missing_text:
        raise ValueError(f"{len(missing_text)} candidate items are missing text metadata")
    models["TF-IDF"] = TfidfContentRecommender(
        stop_words=tfidf["stop_words"],
        min_df=tfidf["min_df"],
        max_df=tfidf["max_df"],
        sublinear_tf=tfidf["sublinear_tf"],
        min_rating=tfidf["min_rating"],
        max_features=tfidf["max_features"],
        ngram_range=tuple(tfidf["ngram_range"]),
    ).fit(train, cand_set, item_text)
    build_times["TF-IDF"] = time.perf_counter() - t0

    print("[4/4] Loading MiniLM cache and fitting user profiles...")
    t0 = time.perf_counter()
    models["MiniLM"] = SemanticEmbeddingRecommender(min_rating=4).fit(
        train,
        cand_set,
        embeddings_path=EMBEDDINGS_PATH,
        item_ids_path=EMBEDDING_IDS_PATH,
    )
    build_times["MiniLM"] = time.perf_counter() - t0

    print("\nModel fitting completed:")
    for name, seconds in build_times.items():
        print(f"  {name}: {seconds:.1f} seconds")
    return models


def preflight_recommendations(
    models: dict[str, Any],
    eval_users: list[str],
    seen: dict[str, set[str]],
    cand_set: set[str],
) -> dict[str, Any]:
    """Check model outputs before test interaction labels are loaded."""
    sample_users = eval_users[: min(5, len(eval_users))]
    results: dict[str, Any] = {}
    for name, model in models.items():
        for user in sample_users:
            recs = list(model.recommend(user, seen, K))
            if len(recs) != K:
                raise RuntimeError(
                    f"Preflight failed: {name} returned {len(recs)} items for a sample user"
                )
            if len(set(recs)) != K:
                raise RuntimeError(f"Preflight failed: {name} returned duplicate items")
            if set(recs) & seen.get(user, set()):
                raise RuntimeError(f"Preflight failed: {name} recommended a train-seen item")
            if not set(recs) <= cand_set:
                raise RuntimeError(f"Preflight failed: {name} recommended a non-candidate item")
        results[name] = {"sample_users_checked": len(sample_users), "top_k": K,
                         "checks": "10 unique candidate items; no train-seen items"}
    print("\nPreflight passed for all models. Test labels have not been read yet.")
    return results


def load_test_ground_truth(
    eval_users: list[str],
    cand_set: set[str],
    seen: dict[str, set[str]],
) -> tuple[pd.DataFrame, dict[str, set[str]], dict[str, Any]]:
    test = pd.read_csv(TEST_PATH, dtype={"user_id": str, "item_id": str})
    required_cols = {"user_id", "item_id", "rating"}
    if not required_cols.issubset(test.columns):
        raise ValueError(f"FinalTest warm file must contain {sorted(required_cols)}")
    test = test.dropna(subset=["user_id", "item_id", "rating"]).copy()
    test["user_id"] = test["user_id"].astype(str)
    test["item_id"] = test["item_id"].astype(str)
    test["rating"] = pd.to_numeric(test["rating"], errors="raise")

    eval_set = set(eval_users)
    positive = test[
        (test["rating"] >= 4)
        & test["item_id"].isin(cand_set)
        & test["user_id"].isin(eval_set)
    ].copy()
    positive_pairs = set(zip(positive["user_id"], positive["item_id"]))
    already_seen = {
        (user, item) for user, item in positive_pairs
        if item in seen.get(user, set())
    }
    if already_seen:
        raise ValueError(
            f"Found {len(already_seen)} positive test pairs already present in train; "
            "inspect the split protocol before reporting metrics"
        )

    relevant = positive.groupby("user_id")["item_id"].apply(set).to_dict()
    missing_eval = eval_set - set(relevant)
    extra_eval = set(relevant) - eval_set
    if missing_eval or extra_eval:
        raise ValueError(
            f"Evaluable-user mismatch: {len(missing_eval)} users lack relevant test items; "
            f"{len(extra_eval)} unexpected users"
        )

    info = {
        "test_warm_rows": int(len(test)),
        "test_warm_users_in_file": int(test["user_id"].nunique()),
        "positive_pairs_for_official_users": int(len(positive_pairs)),
        "positive_pairs_seen_in_train": int(len(already_seen)),
        "relevant_pairs_after_protocol": int(sum(len(v) for v in relevant.values())),
        "evaluable_users": int(len(relevant)),
        "relevance_rule": "rating >= 4; item in official warm candidates; official evaluable users; exclude train-seen items",
    }
    return test, relevant, info


def load_user_groups(train: pd.DataFrame, eval_users: list[str]) -> tuple[dict[str, str], dict[str, int]]:
    config = json.loads(GROUP_CONFIG_PATH.read_text(encoding="utf-8"))
    activity = train.groupby("user_id").size().to_dict()
    labels: dict[str, str] = {}
    for user in eval_users:
        if user not in activity:
            raise ValueError(f"No train activity count found for FinalTest user {user}")
        count = int(activity[user])
        found = []
        for group in config["groups"]:
            low = -np.inf if group["min"] is None else group["min"]
            high = np.inf if group["max"] is None else group["max"]
            if low <= count <= high:
                found.append(group["label"])
        if len(found) != 1:
            raise ValueError(f"User {user} with {count} train interactions maps to {found}")
        labels[user] = found[0]
    return labels, activity


def recommendation_scores(
    name: str,
    model: Any,
    user: str,
    recs: list[str],
    popularity_counts: dict[str, int],
) -> list[tuple[float, str]]:
    """Return the score and scoring source actually used for each recommendation.

    Content-based recommenders append popularity-ranked items when fewer than
    K candidates have a positive profile similarity. Those fallback items must
    be labelled and scored with popularity, not with their (zero/negative)
    content similarity.
    """
    fallback = lambda item: (
        float(popularity_counts.get(item, 0)),
        "positive_train_interaction_count_fallback",
    )

    if name == "Popularity":
        return [
            (float(popularity_counts.get(item, 0)), "positive_train_interaction_count")
            for item in recs
        ]

    if name == "MF":
        if user not in model.user_index:
            return [fallback(item) for item in recs]
        user_idx = model.user_index[user]
        result: list[tuple[float, str]] = []
        for item in recs:
            item_idx = model.item_index.get(item)
            if item_idx is None:
                result.append(fallback(item))
            else:
                value = (
                    model.item_bias_weight * model.item_bias[item_idx]
                    + float(np.dot(model.item_factors[item_idx], model.user_factors[user_idx]))
                )
                result.append((float(value), "mf_item_bias_plus_latent_dot_product"))
        return result

    profile = model.user_profile(user)
    if profile is None:
        return [fallback(item) for item in recs]

    positions = [model.cand_pos[item] for item in recs]
    values = np.asarray(model.cand_matrix[positions] @ profile).reshape(-1)
    if len(values) != len(recs):
        raise RuntimeError(f"Could not derive recommendation scores for {name}")

    result = []
    for item, value in zip(recs, values):
        similarity = float(value)
        if similarity > 0:
            score_type = (
                "tfidf_dot_product_to_mean_profile"
                if name == "TF-IDF"
                else "minilm_cosine_similarity"
            )
            result.append((similarity, score_type))
        else:
            result.append(fallback(item))
    return result


def assign_metrics_and_predictions(
    models: dict[str, Any],
    eval_users: list[str],
    relevant: dict[str, set[str]],
    seen: dict[str, set[str]],
    cand_set: set[str],
    groups: dict[str, str],
    train_activity: dict[str, int],
    train: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    from src.evaluate import hitrate_at_k, ndcg_at_k, recall_at_k

    pop_counts = (
        train.loc[train["rating"] >= 4, "item_id"].value_counts().to_dict()
    )
    per_user_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    missed_rows: list[dict[str, Any]] = []
    integrity: dict[str, Any] = {}

    for name, model in models.items():
        print(f"\nEvaluating {name} on {len(eval_users):,} users...")
        model_recs: list[str] = []
        checks = {
            "users_with_not_10_recommendations": 0,
            "duplicate_recommendations": 0,
            "train_seen_recommendations": 0,
            "non_candidate_recommendations": 0,
        }
        for index, user in enumerate(eval_users, start=1):
            recs = list(model.recommend(user, seen, K))
            if len(recs) != K:
                checks["users_with_not_10_recommendations"] += 1
            if len(set(recs)) != len(recs):
                checks["duplicate_recommendations"] += 1
            if set(recs) & seen.get(user, set()):
                checks["train_seen_recommendations"] += 1
            if not set(recs) <= cand_set:
                checks["non_candidate_recommendations"] += 1

            rel = relevant[user]
            per_user_rows.append({
                "model": name,
                "user_id": user,
                "group": groups[user],
                "train_interactions": int(train_activity[user]),
                "n_relevant": int(len(rel)),
                "Recall@10": float(recall_at_k(recs, rel, K)),
                "NDCG@10": float(ndcg_at_k(recs, rel, K)),
                "HitRate@10": float(hitrate_at_k(recs, rel, K)),
            })

            score_details = recommendation_scores(name, model, user, recs, pop_counts)
            rec_set = set(recs)
            for rank, (item, (score, score_type)) in enumerate(zip(recs, score_details), start=1):
                prediction_rows.append({
                    "model": name,
                    "user_id": user,
                    "item_id": item,
                    "score": score,
                    "score_type": score_type,
                    "rank": rank,
                    "is_relevant": item in rel,
                })
            for item in sorted(rel - rec_set):
                missed_rows.append({
                    "model": name,
                    "user_id": user,
                    "item_id": item,
                    "group": groups[user],
                    "train_interactions": int(train_activity[user]),
                })
            model_recs.extend(recs)

            if index % 500 == 0 or index == len(eval_users):
                print(f"  processed {index:,}/{len(eval_users):,} users")

        integrity[name] = {
            **checks,
            "n_recommendations": int(len(model_recs)),
            "unique_recommended_items": int(len(set(model_recs))),
        }

    per_user = pd.DataFrame(per_user_rows)
    predictions = pd.DataFrame(prediction_rows)
    missed = pd.DataFrame(missed_rows)
    return per_user, predictions, missed, integrity


def aggregate_metrics(per_user: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_cols = ["Recall@10", "NDCG@10", "HitRate@10"]
    overall = (
        per_user.groupby("model", as_index=False)
        .agg(**{metric: (metric, "mean") for metric in metric_cols},
             n_users=("user_id", "nunique"),
             relevant_pairs_per_user_total=("n_relevant", "sum"))
    )
    by_group = (
        per_user.groupby(["model", "group"], as_index=False, observed=True)
        .agg(**{metric: (metric, "mean") for metric in metric_cols},
             n_users=("user_id", "nunique"),
             relevant_pairs_total=("n_relevant", "sum"))
    )
    return overall, by_group


def bootstrap_tfidf_vs_minilm(
    per_user: pd.DataFrame,
    groups: dict[str, str],
    group_labels: list[str],
) -> pd.DataFrame:
    """Paired user bootstrap for MiniLM - TF-IDF; no tuning is performed."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(SEED)
    for group_label in ["all", *group_labels]:
        subset = per_user if group_label == "all" else per_user[per_user["group"] == group_label]
        tfidf = subset[subset["model"] == "TF-IDF"].set_index("user_id")
        minilm = subset[subset["model"] == "MiniLM"].set_index("user_id")
        common = tfidf.index.intersection(minilm.index)
        if len(common) == 0:
            continue
        for metric in ("Recall@10", "NDCG@10"):
            diffs = (
                minilm.loc[common, metric].to_numpy(dtype=float)
                - tfidf.loc[common, metric].to_numpy(dtype=float)
            )
            sampled = rng.choice(
                diffs,
                size=(BOOTSTRAP_RESAMPLES, len(diffs)),
                replace=True,
            ).mean(axis=1)
            rows.append({
                "group": group_label,
                "comparison": "MiniLM - TF-IDF",
                "metric": metric,
                "mean_difference": float(diffs.mean()),
                "ci95_low": float(np.quantile(sampled, 0.025)),
                "ci95_high": float(np.quantile(sampled, 0.975)),
                "n_users": int(len(diffs)),
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "seed": SEED,
            })
    return pd.DataFrame(rows)


def main() -> None:
    print("=== GROUP 11 FINALTEST: WARM-START ===")
    print("Repository:", ROOT)
    print("No validation file will be loaded. Hyperparameters are frozen from W11.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    guard_path = OUTPUT_ROOT / "FINAL_TEST_STARTED.json"
    if guard_path.exists():
        raise RuntimeError(
            f"FinalTest start marker already exists at {guard_path}. "
            "Inspect prior outputs before considering any further test run."
        )

    train, cand_set, eval_users, seen = load_train_and_candidates()
    print(f"Train interactions: {len(train):,}")
    print(f"Train users: {train['user_id'].nunique():,}")
    print(f"Warm candidates: {len(cand_set):,}")
    print(f"Official evaluable users: {len(eval_users):,}")

    embedding_info = validate_embedding_cache(cand_set)
    print("MiniLM cache validated:", embedding_info["shape"])

    models = build_models(train, cand_set, embedding_info)
    preflight_info = preflight_recommendations(models, eval_users, seen, cand_set)

    # The one-shot guard is written only after model fitting and preflight pass,
    # immediately before test labels are read.
    started_at = datetime.now(timezone.utc)
    guard_path.write_text(json.dumps({
        "started_at_utc": started_at.isoformat(),
        "note": "One-shot FinalTest evaluation started after model preflight passed.",
        "git": git_state(),
    }, indent=2), encoding="utf-8")

    print("\nLoading warm test ground truth for the final evaluation...")
    _, relevant, test_info = load_test_ground_truth(eval_users, cand_set, seen)
    groups, train_activity = load_user_groups(train, eval_users)
    group_labels = [g["label"] for g in json.loads(GROUP_CONFIG_PATH.read_text(encoding="utf-8"))["groups"]]

    per_user, predictions, missed, integrity = assign_metrics_and_predictions(
        models, eval_users, relevant, seen, cand_set, groups, train_activity, train
    )
    overall, by_group = aggregate_metrics(per_user)
    bootstrap = bootstrap_tfidf_vs_minilm(per_user, groups, group_labels)

    run_id = "final_test_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    overall.to_csv(run_dir / "metrics_overall.csv", index=False)
    by_group.to_csv(run_dir / "metrics_by_group.csv", index=False)
    per_user.to_csv(run_dir / "metrics_per_user.csv", index=False)
    predictions.to_csv(run_dir / "predictions_top10.csv", index=False)
    missed.to_csv(run_dir / "missed_relevant_items.csv", index=False)
    bootstrap.to_csv(run_dir / "bootstrap_tfidf_vs_minilm.csv", index=False)

    group_counts = pd.Series(groups).value_counts().to_dict()
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": "one-shot official warm-start FinalTest",
        "data_policy": {
            "training_file": "data/interactions_train.csv",
            "ground_truth_file": "data/final_test/interactions_test_warm.csv",
            "evaluable_users_file": "data/final_test/evaluable_users_test_warm.csv",
            "candidate_file": "data/final_test/candidate_items_warm.csv",
            "seen_items": "all item IDs in the training interactions, independent of rating",
            "relevance": "test rating >= 4; warm candidate; official evaluable user; exclude train-seen item",
            "validation_loaded": False,
            "test_used_for_tuning": False,
        },
        "dataset_counts": {
            "train_interactions": int(len(train)),
            "train_users": int(train["user_id"].nunique()),
            "candidate_items": int(len(cand_set)),
            **test_info,
        },
        "groups": {
            "activity_measure": "number of all train interactions per user",
            "bounds": json.loads(GROUP_CONFIG_PATH.read_text(encoding="utf-8"))["groups"],
            "evaluable_users_per_group": {str(k): int(v) for k, v in group_counts.items()},
            "grouping_used_to_filter_main_evaluation": False,
        },
        "models": MODEL_CONFIGS,
        "embedding_cache": embedding_info,
        "preflight": preflight_info,
        "recommendation_integrity": integrity,
        "bootstrap": {
            "comparison": "MiniLM - TF-IDF",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": SEED,
            "interpretation": "negative differences favor TF-IDF; positive differences favor MiniLM",
        },
        "git": git_state(),
        "environment": environment_info(),
        "input_sha256": {
            str(p.relative_to(ROOT)): sha256_file(p)
            for p in (TRAIN_PATH, ITEMS_PATH, CANDIDATES_PATH, USERS_PATH,
                      TEST_PATH, EMBEDDINGS_PATH, EMBEDDING_IDS_PATH)
        },
        "output_files": [
            "metrics_overall.csv",
            "metrics_by_group.csv",
            "metrics_per_user.csv",
            "predictions_top10.csv",
            "missed_relevant_items.csv",
            "bootstrap_tfidf_vs_minilm.csv",
        ],
    }
    (run_dir / "final_test_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    guard_path.write_text(json.dumps({
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "output_directory": str(run_dir.relative_to(ROOT)),
        "status": "completed",
    }, indent=2), encoding="utf-8")

    print("\n=== FINALTEST OVERALL METRICS ===")
    print(overall.to_string(index=False))
    print("\n=== FINALTEST METRICS BY USER GROUP ===")
    print(by_group.to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP: MINILM - TF-IDF ===")
    print(bootstrap.to_string(index=False))
    print("\nMissed relevant item rows saved:", len(missed))
    print("\n=== RECOMMENDATION INTEGRITY ===")
    print(json.dumps(integrity, indent=2))
    print("\nOutputs saved to:", run_dir)
    print("FinalTest evaluation completed. Do not rerun this script.")


if __name__ == "__main__":
    main()

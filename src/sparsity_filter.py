"""k-core filtering of the train split to reduce interaction sparsity.

Two hyperparameters (configs/sparsity_search.json):

- ``min_user_interactions`` (ku): keep users with at least ku train interactions.
- ``min_item_interactions`` (ki): keep items with at least ki train interactions.

Both counts use all train interactions (every rating), the same count as
``data/user_activity_train.csv`` and ``data/item_activity_train.csv``. Removing
items lowers user counts and vice versa, so the two filters are applied in
turn until nothing changes (iterative k-core). ``ku = ki = 1`` returns the
train split unchanged.

Only train is filtered. Validation and test are never read here.
"""

import pandas as pd


def kcore_filter(train, min_user_interactions=1, min_item_interactions=1, max_iter=100):
    """Return ``(filtered_train, n_iterations)``."""
    if min_user_interactions < 1 or min_item_interactions < 1:
        raise ValueError("thresholds must be >= 1")
    df = train
    for it in range(1, max_iter + 1):
        n = len(df)
        if min_item_interactions > 1:
            df = df[df["item_id"].map(df["item_id"].value_counts()) >= min_item_interactions]
        if min_user_interactions > 1:
            df = df[df["user_id"].map(df["user_id"].value_counts()) >= min_user_interactions]
        if len(df) == n:
            return df.reset_index(drop=True), it
    raise RuntimeError(f"k-core did not converge in {max_iter} iterations")


def sparsity_stats(train):
    """Interactions, users, items, density and sparsity of a train frame."""
    n, u, i = len(train), train["user_id"].nunique(), train["item_id"].nunique()
    density = n / (u * i) if u and i else 0.0
    return {
        "interactions": int(n),
        "users": int(u),
        "items": int(i),
        "density_pct": 100 * density,
        "sparsity_pct": 100 * (1 - density),
        "median_user_interactions": float(train.groupby("user_id").size().median()) if n else 0.0,
        "median_item_interactions": float(train.groupby("item_id").size().median()) if n else 0.0,
    }


def filtered_protocol(train_f, cand_set, relevant, min_rating=4):
    """Evaluation set restricted to the filtered train (setting B).

    - candidates: warm candidates that remain in the filtered train;
    - users: users of the filtered train with at least one train rating
      >= ``min_rating`` (official rule applied to the filtered train);
    - relevant items: the user's relevant validation items that are still
      candidates. Users left without relevant items are dropped.
    """
    cand_f = set(cand_set) & set(train_f["item_id"])
    pos_users = set(train_f.loc[train_f["rating"] >= min_rating, "user_id"])
    relevant_f = {}
    for user, items in relevant.items():
        if user in pos_users:
            kept = items & cand_f
            if kept:
                relevant_f[user] = kept
    return cand_f, relevant_f


class RestrictedRecommender:
    """Restrict a fitted model's ranking to an allowed item set.

    The model's own top-N is requested and filtered; N grows until ``k``
    allowed items are found or the model runs out of items. The order of the
    allowed items is the model's order, so this is the model's ranking over
    the filtered catalog.
    """

    def __init__(self, model, allowed, n_candidates):
        self.model = model
        self.allowed = set(allowed)
        ratio = n_candidates / max(1, len(self.allowed))
        self.factor = max(1, int(ratio * 3))

    def recommend(self, user_id, seen, k=10):
        n = k * self.factor
        while True:
            recs = self.model.recommend(user_id, seen, n)
            out = [i for i in recs if i in self.allowed]
            if len(out) >= k or len(recs) < n:
                return out[:k]
            n *= 4


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    tr = pd.read_csv(root / "data" / "interactions_train.csv", dtype={"item_id": str})
    ku = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    ki = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    f, it = kcore_filter(tr, ku, ki)
    print("before:", sparsity_stats(tr))
    print(f"after ku={ku} ki={ki} ({it} iterations):", sparsity_stats(f))

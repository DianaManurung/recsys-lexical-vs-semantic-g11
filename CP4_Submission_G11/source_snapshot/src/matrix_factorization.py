"""Biased matrix factorization for explicit user-item ratings."""

import numpy as np


class MatrixFactorizationRecommender:
    """Learn user/item factors with regularized stochastic gradient descent.

    Ratings are modeled as ``global_mean + user_bias + item_bias + p dot q``.
    The class uses NumPy only and recommends from a supplied warm-item set.
    """

    def __init__(
        self,
        n_factors=32,
        n_epochs=10,
        learning_rate=0.01,
        regularization=0.02,
        min_rating=4,
        random_state=42,
        item_bias_weight=0.0,
    ):
        if n_factors < 1 or n_epochs < 1:
            raise ValueError("n_factors and n_epochs must be positive")
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.min_rating = min_rating
        self.random_state = random_state
        if item_bias_weight < 0:
            raise ValueError("item_bias_weight must be non-negative")
        self.item_bias_weight = item_bias_weight
        self.user_index = {}
        self.item_index = {}
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = 0.0
        self.ranked_items = []

    def fit(self, train, cand_set):
        """Fit on ``user_id``, ``item_id``, ``rating`` columns."""
        if train.empty:
            raise ValueError("train must contain at least one interaction")

        users = train["user_id"].drop_duplicates().tolist()
        items = train["item_id"].drop_duplicates().tolist()
        self.user_index = {user: idx for idx, user in enumerate(users)}
        self.item_index = {item: idx for idx, item in enumerate(items)}

        user_ids = train["user_id"].map(self.user_index).to_numpy(dtype=np.int32)
        item_ids = train["item_id"].map(self.item_index).to_numpy(dtype=np.int32)
        ratings = train["rating"].to_numpy(dtype=np.float64)
        self.global_mean = float(ratings.mean())

        rng = np.random.default_rng(self.random_state)
        scale = 0.1 / np.sqrt(self.n_factors)
        self.user_factors = rng.normal(
            0.0, scale, (len(users), self.n_factors)
        )
        self.item_factors = rng.normal(
            0.0, scale, (len(items), self.n_factors)
        )
        self.user_bias = np.zeros(len(users), dtype=np.float64)
        self.item_bias = np.zeros(len(items), dtype=np.float64)

        for _ in range(self.n_epochs):
            for row in rng.permutation(len(ratings)):
                u, i, actual = user_ids[row], item_ids[row], ratings[row]
                pu = self.user_factors[u].copy()
                qi = self.item_factors[i].copy()
                error = actual - (
                    self.global_mean + self.user_bias[u] + self.item_bias[i]
                    + np.dot(pu, qi)
                )
                self.user_bias[u] += self.learning_rate * (
                    error - self.regularization * self.user_bias[u]
                )
                self.item_bias[i] += self.learning_rate * (
                    error - self.regularization * self.item_bias[i]
                )
                self.user_factors[u] += self.learning_rate * (
                    error * qi - self.regularization * pu
                )
                self.item_factors[i] += self.learning_rate * (
                    error * pu - self.regularization * qi
                )

        # Keep a deterministic fallback ordering for users/items without factors.
        positive_counts = train.loc[
            train["rating"] >= self.min_rating, "item_id"
        ].value_counts()
        self.ranked_items = [
            item for item in positive_counts.index if item in cand_set
        ]
        self.candidate_items = sorted(
            item for item in cand_set if item in self.item_index
        )
        # Vectorized lookup for recommend(): factor row and position of each
        # candidate (same order as candidate_items).
        self._cand_rows = np.fromiter(
            (self.item_index[item] for item in self.candidate_items),
            dtype=np.int64, count=len(self.candidate_items),
        )
        self._cand_pos = {item: p for p, item in enumerate(self.candidate_items)}
        return self

    def recommend(self, user_id, seen, k=10):
        """Return up to ``k`` highest predicted unseen warm-item scores."""
        if k <= 0:
            return []
        seen_items = seen.get(user_id, set())
        if user_id not in self.user_index:
            return [item for item in self.ranked_items if item not in seen_items][:k]

        u = self.user_index[user_id]
        rows = self._cand_rows
        # Item bias captures how often/popularly an item is rated and can
        # overwhelm the much smaller user-item interaction term on sparse data.
        # Keep it configurable; validation on this dataset found that removing
        # it improves both Recall@10 and catalog coverage substantially.
        scores = (
            self.item_bias_weight * self.item_bias[rows]
            + self.item_factors[rows] @ self.user_factors[u]
        )
        # Seen items go last; a stable sort keeps the relative order of the
        # unseen candidates, so the result equals ranking only the unseen ones.
        n_seen = 0
        for item in seen_items:
            p = self._cand_pos.get(item)
            if p is not None:
                scores[p] = -np.inf
                n_seen += 1
        k = min(k, len(rows) - n_seen)
        if k <= 0:
            return []
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.candidate_items[idx] for idx in order]

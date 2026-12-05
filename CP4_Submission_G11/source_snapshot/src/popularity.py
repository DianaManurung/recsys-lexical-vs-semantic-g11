import pandas as pd


def recent_window(train, window_months=None):
    """Train rows inside the last ``window_months`` months of train
    (measured from the latest train timestamp). ``None`` keeps all rows."""
    if window_months is None:
        return train
    ts = pd.to_datetime(train["timestamp"], unit="ms")
    return train[ts >= ts.max() - pd.DateOffset(months=window_months)]


class PopularityRecommender:
    """Rank items by positive (rating >= min_rating) train interactions.

    ``window_months`` (W12): count only interactions from the last N months
    of train. ``None`` (default) counts the whole train split, as before.
    """

    def __init__(self, min_rating=4, window_months=None):
        self.min_rating = min_rating
        self.window_months = window_months
        self.ranked_items = []

    def fit(self, train, cand_set):
        recent = recent_window(train, self.window_months)
        pos = recent[recent["rating"] >= self.min_rating]
        pop = pos["item_id"].value_counts()
        pop = pop[pop.index.isin(cand_set)]
        ranked = pop.index.tolist()
        if self.window_months is not None:
            # Items without positive interactions in the window follow in
            # whole-train popularity order, so every user still gets k items.
            full = train.loc[train["rating"] >= self.min_rating, "item_id"].value_counts()
            chosen = set(ranked)
            ranked += [i for i in full.index if i in cand_set and i not in chosen]
        self.ranked_items = ranked
        return self

    def recommend(self, user_id, seen, k=10):
        sudah = seen.get(user_id, set())
        out = []
        for item in self.ranked_items:
            if item not in sudah:
                out.append(item)
                if len(out) == k:
                    break
        return out

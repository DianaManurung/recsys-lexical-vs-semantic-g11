"""Normalize user and item IDs before modelling (no rows are dropped).

Writes a normalized copy of the project data to ``data/normalized/``; the
original files in ``data/`` are not changed.

1. Users: Amazon split some reviewers into suffixed IDs (``<id>_2``,
   ``<id>_2_2_2_1``). The trailing ``_<n>`` groups are removed so every
   suffixed ID maps to its base reviewer ID.
2. Items: warm candidates with the same normalized title AND store
   (lowercase, collapsed whitespace) are the same product listed under
   several ASINs. Each group maps to one canonical item: the one with the
   most train interactions, ties broken by the smaller item_id.
3. Interactions: after mapping, a (user, item) pair that occurs more than
   once in the same split is merged into ONE row (mean rating, latest
   timestamp, ``n_merged`` = number of original rows). Nothing is dropped;
   train and validation are merged separately so the temporal split is kept.
4. Candidates are mapped to canonical items; evaluable users are recomputed
   with the official rule (src.protocol.build_protocol) on the normalized
   files.

Usage (from the repository root):
    python -m src.normalize_data
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC = ROOT / "data"
OUT = ROOT / "data" / "normalized"
USER_SUFFIX = r"(_\d+)+$"


def _norm_text(s):
    return s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def user_map(*frames):
    ids = pd.Series(pd.concat([f["user_id"] for f in frames]).unique())
    base = ids.str.replace(USER_SUFFIX, "", regex=True)
    return dict(zip(ids[base != ids], base[base != ids]))


def item_map(items, cands, train):
    """``{duplicate_item_id: canonical_item_id}`` for same title + store."""
    it = items[items["item_id"].isin(cands)].copy()
    it["t"], it["s"] = _norm_text(it["title"]), _norm_text(it["store"])
    it = it[it["t"] != ""]
    counts = train["item_id"].value_counts()
    it["n"] = it["item_id"].map(counts).fillna(0)
    mapping = {}
    for _, g in it.groupby(["t", "s"]):
        if len(g) < 2:
            continue
        g = g.sort_values(["n", "item_id"], ascending=[False, True])
        canon = g["item_id"].iloc[0]
        mapping.update({i: canon for i in g["item_id"].iloc[1:]})
    return mapping


def merge_pairs(df, umap, imap):
    out = df.copy()
    out["user_id"] = out["user_id"].replace(umap)
    out["item_id"] = out["item_id"].replace(imap)
    out["rating"] = out["rating"].astype(float)
    out["timestamp"] = out["timestamp"].astype("int64")
    merged = (out.groupby(["user_id", "item_id"], as_index=False, sort=False)
                 .agg(rating=("rating", "mean"), timestamp=("timestamp", "max"),
                      n_merged=("rating", "size")))
    return merged.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)


def stats(df):
    u, i = df["user_id"].nunique(), df["item_id"].nunique()
    return {"rows": int(len(df)), "users": int(u), "items": int(i),
            "density_pct": 100 * len(df) / (u * i)}


def run():
    rd = lambda name: pd.read_csv(SRC / name, dtype={"user_id": str, "item_id": str})
    train, val = rd("interactions_train.csv"), rd("interactions_validation.csv")
    cands = pd.read_csv(SRC / "candidate_items_warm.csv", dtype=str)["item_id"]
    items = pd.read_csv(SRC / "items.csv", dtype={"item_id": str},
                        usecols=["item_id", "title", "store"])

    umap = user_map(train, val)
    imap = item_map(items, set(cands), train)
    train_n, val_n = merge_pairs(train, umap, imap), merge_pairs(val, umap, imap)
    cands_n = pd.Series(sorted(set(cands.replace(imap))), name="item_id")

    OUT.mkdir(parents=True, exist_ok=True)
    train_n.to_csv(OUT / "interactions_train.csv", index=False)
    val_n.to_csv(OUT / "interactions_validation.csv", index=False)
    cands_n.to_frame().to_csv(OUT / "candidate_items_warm.csv", index=False)
    pd.DataFrame(sorted(umap.items()), columns=["user_id", "normalized_user_id"]).to_csv(
        OUT / "user_id_map.csv", index=False)
    pd.DataFrame(sorted(imap.items()), columns=["item_id", "canonical_item_id"]).to_csv(
        OUT / "item_id_map.csv", index=False)

    from src.protocol import build_protocol
    *_, relevant = build_protocol(str(OUT) + "/")
    pd.Series(sorted(relevant), name="user_id").to_frame().to_csv(
        OUT / "evaluable_users_validation_warm.csv", index=False)

    report = {
        "rules": {"user": f"strip trailing suffix regex {USER_SUFFIX!r}",
                  "item": "same normalized title and store among warm candidates; canonical = "
                          "most train interactions, then smaller item_id",
                  "duplicate_pairs": "merged per split: mean rating, latest timestamp"},
        "user_ids_remapped": len(umap),
        "items_merged_into_canonical": len(imap),
        "canonical_groups": len(set(imap.values())),
        "train_before": stats(train), "train_after": stats(train_n),
        "train_rows_merged": int(len(train) - len(train_n)),
        "validation_before": stats(val), "validation_after": stats(val_n),
        "validation_rows_merged": int(len(val) - len(val_n)),
        "candidates_before": int(len(cands)), "candidates_after": int(len(cands_n)),
        "evaluable_users_before": int(len(pd.read_csv(SRC / "evaluable_users_validation_warm.csv"))),
        "evaluable_users_after": len(relevant),
        "relevant_pairs_after": int(sum(len(v) for v in relevant.values())),
    }
    (OUT / "normalization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()

"""Sparsity hyperparameter search: k-core filtering of train (validation only).

For each (min_user_interactions, min_item_interactions) in
configs/sparsity_search.json the train split is k-core filtered
(src/sparsity_filter.py) and the W11 best configuration of E1-E6 (selected
from outputs/logs/experiment_log.csv exactly as in src/w11_results.py) is
refit on the filtered train. Each fitted model is evaluated twice:

- A (full):     official 11,659 users, all warm candidates. Comparable with W11.
- B (filtered): users and candidates that survive the filter.

Items seen in the original train are always excluded. The test split is never
read. Rows are appended to outputs/metrics/sparsity_search.csv one
(combination, model) at a time, and finished rows are skipped on a rerun, so
an interrupted run can be resumed.

Usage (from the repository root):
    python -m src.sparsity_search --list
    python -m src.sparsity_search                       # full grid, all models
    python -m src.sparsity_search --only 0 4 --models E1 E3
    python -m src.sparsity_search --report              # tables, tests, figure
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate_per_user_at_ks, summarize_at_ks  # noqa: E402
from src.popularity import PopularityRecommender  # noqa: E402
from src.run_grid import (BUILDERS, best_run, data_fingerprints, environment,  # noqa: E402
                          expand_grid, git_state)
from src.shared_eval import build_protocol, check_top_k, evaluable_users_rule  # noqa: E402
from src.sparsity_filter import (RestrictedRecommender, filtered_protocol,  # noqa: E402
                                 kcore_filter, sparsity_stats)
from src.w11_results import EXPERIMENTS, paired_bootstrap  # noqa: E402

CONFIG = ROOT / "configs" / "sparsity_search.json"
METRICS_DIR = ROOT / "outputs" / "metrics"
OUT_CSV = METRICS_DIR / "sparsity_search.csv"
PER_USER_DIR = METRICS_DIR / "sparsity_per_user"
LOG_PATH = ROOT / "outputs" / "logs" / "sparsity_search_run.json"
K = 10
METRIC_COLS = ["Recall@10", "Precision@10", "NDCG@10", "HitRate@10", "n_users"]


def combos():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    return cfg, expand_grid(cfg["grid"])


def build(exp_id, train, cand_set, rule):
    """Fit one W11 best configuration on ``train``. Returns (model, run_row)."""
    label, exp, search = next(e for e in EXPERIMENTS if e[1] == exp_id)
    if search is None:
        return PopularityRecommender(min_rating=4).fit(train, cand_set), None
    row = best_run(search, rule)
    if row is None:
        raise RuntimeError(f"No logged runs for {search}; run src/run_grid.py first")
    return BUILDERS[row["model"]](json.loads(row["full_params"]), train, cand_set), row


def evaluate(model, relevant, seen, cand_set):
    pu = evaluate_per_user_at_ks(model, relevant, seen, (K,))
    s = summarize_at_ks(pu, (K,))
    # Leakage check on the top-10 actually scored.
    recs = {u: model.recommend(u, seen, K) for u in list(relevant)[:500]}
    bad = check_top_k(recs, cand_set, seen, k=K)
    return s, pu, bad


def done_keys():
    if not OUT_CSV.exists():
        return set()
    df = pd.read_csv(OUT_CSV)
    return set(zip(df.combo_index, df.experiment, df.setting))


def append(rows):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)


def run(only=None, models=None):
    cfg, grid = combos()
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    rule = evaluable_users_rule()
    train, _, cand_set, seen, relevant = build_protocol(str(ROOT / "data") + "/")
    commit, dirty = git_state()
    fingerprints = json.dumps(data_fingerprints(), sort_keys=True)
    exps = models or [e[1] for e in EXPERIMENTS]
    finished = done_keys()
    PER_USER_DIR.mkdir(parents=True, exist_ok=True)

    for idx in (range(len(grid)) if only is None else only):
        params = grid[idx]
        ku, ki = params["min_user_interactions"], params["min_item_interactions"]
        todo = [e for e in exps if (idx, e, "A_full") not in finished
                or (idx, e, "B_filtered") not in finished]
        if not todo:
            print(f"[{idx}] ku={ku} ki={ki}: already done")
            continue
        train_f, n_iter = kcore_filter(train, ku, ki)
        stats = sparsity_stats(train_f)
        cand_f, relevant_f = filtered_protocol(train_f, cand_set, relevant)
        print(f"[{idx}] ku={ku} ki={ki}: {stats['interactions']} interactions, "
              f"{stats['users']} users, {stats['items']} items, density "
              f"{stats['density_pct']:.4f}%; setting B: {len(relevant_f)} users, "
              f"{len(cand_f)} candidates", flush=True)

        for exp in todo:
            label = next(e[0] for e in EXPERIMENTS if e[1] == exp)
            t0 = time.perf_counter()
            model, row = build(exp, train_f, cand_set, rule)
            fit_s = time.perf_counter() - t0
            rows = []
            for setting, rel, mdl, cands in (
                ("A_full", relevant, model, cand_set),
                ("B_filtered", relevant_f, RestrictedRecommender(model, cand_f, len(cand_set)),
                 cand_f),
            ):
                t1 = time.perf_counter()
                s, pu, bad = evaluate(mdl, rel, seen, cands)
                pu[["user_id", "recall@10", "ndcg@10", "hit@10"]].to_csv(
                    PER_USER_DIR / f"c{idx}_{exp}_{setting}.csv", index=False)
                rows.append({
                    "combo_index": idx, "min_user_interactions": ku,
                    "min_item_interactions": ki, "experiment": exp, "model": label,
                    "setting": setting, **{c: s[c] for c in METRIC_COLS},
                    "train_interactions": stats["interactions"], "train_users": stats["users"],
                    "train_items": stats["items"], "density_pct": stats["density_pct"],
                    "kcore_iterations": n_iter, "n_candidates": len(cands),
                    "leakage_violations": int(sum(bad.values())),
                    "fit_seconds": round(fit_s, 1),
                    "eval_seconds": round(time.perf_counter() - t1, 1),
                    "w11_run_id": row["run_id"] if row else None,
                    "commit": commit, "dirty": dirty, "seed": seed,
                    "evaluable_users_rule": rule,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "data_sha256": fingerprints,
                })
                print(f"    {exp} {label:24s} {setting:10s} NDCG@10={s['NDCG@10']:.6f} "
                      f"Recall@10={s['Recall@10']:.6f} n={s['n_users']} "
                      f"({rows[-1]['fit_seconds']}s fit, {rows[-1]['eval_seconds']}s eval)",
                      flush=True)
            append(rows)


def report():
    """Best filter per model (setting A), bootstrap vs. no filter, figure."""
    df = pd.read_csv(OUT_CSV).sort_values("timestamp").drop_duplicates(
        ["combo_index", "experiment", "setting"], keep="last")
    df = df.sort_values(["experiment", "setting", "combo_index"])
    df.to_csv(OUT_CSV, index=False)
    a = df[df.setting == "A_full"]
    base_idx = int(a[(a.min_user_interactions == 1) & (a.min_item_interactions == 1)]
                   .combo_index.iloc[0])

    rng = np.random.default_rng(42)
    best_rows, sig = [], []
    for exp, g in a.groupby("experiment"):
        g = g.sort_values(["NDCG@10", "Recall@10", "combo_index"],
                          ascending=[False, False, True])
        best, base = g.iloc[0], g[g.combo_index == base_idx].iloc[0]
        b_row = df[(df.setting == "B_filtered") & (df.experiment == exp)
                   & (df.combo_index == best.combo_index)].iloc[0]
        pa = pd.read_csv(PER_USER_DIR / f"c{base_idx}_{exp}_A_full.csv")
        pb = pd.read_csv(PER_USER_DIR / f"c{int(best.combo_index)}_{exp}_A_full.csv")
        test = {m: paired_bootstrap(pa[m], pb[m], rng) for m in ("ndcg@10", "recall@10")}
        sig.append({"experiment": exp, "model": best.model,
                    "baseline": "ku=1, ki=1 (no filter)",
                    "best": f"ku={best.min_user_interactions}, ki={best.min_item_interactions}",
                    **test})
        best_rows.append({
            "experiment": exp, "model": best.model,
            "best_min_user_interactions": int(best.min_user_interactions),
            "best_min_item_interactions": int(best.min_item_interactions),
            "density_pct": best.density_pct,
            "A_NDCG@10_no_filter": base["NDCG@10"], "A_NDCG@10_best": best["NDCG@10"],
            "A_NDCG@10_rel_change_pct": 100 * (best["NDCG@10"] / base["NDCG@10"] - 1),
            "A_Recall@10_no_filter": base["Recall@10"], "A_Recall@10_best": best["Recall@10"],
            "A_significant_ndcg": test["ndcg@10"]["significant"],
            "B_NDCG@10_best": b_row["NDCG@10"], "B_Recall@10_best": b_row["Recall@10"],
            "B_n_users": int(b_row["n_users"]), "B_n_candidates": int(b_row["n_candidates"]),
        })
    best_df = pd.DataFrame(best_rows)

    # Setting A split: users still in the filtered train (the model is used)
    # vs. users removed by the filter (every model falls back to popularity).
    # A gain that comes only from the removed users is the popularity
    # fallback, not a better model.
    train = pd.read_csv(ROOT / "data" / "interactions_train.csv", dtype={"item_id": str})
    _, grid = combos()
    pop0 = pd.read_csv(PER_USER_DIR / f"c{base_idx}_E1_A_full.csv").set_index("user_id")["ndcg@10"]
    split_rows = []
    for idx in sorted(a.combo_index.unique()):
        g = grid[idx]
        tf, _ = kcore_filter(train, g["min_user_interactions"], g["min_item_interactions"])
        kept_users = set(tf.loc[tf["rating"] >= 4, "user_id"])
        for exp in sorted(a.experiment.unique()):
            base = pd.read_csv(PER_USER_DIR / f"c{base_idx}_{exp}_A_full.csv").set_index("user_id")["ndcg@10"]
            new = pd.read_csv(PER_USER_DIR / f"c{idx}_{exp}_A_full.csv").set_index("user_id")["ndcg@10"]
            kept = base.index.isin(kept_users)
            split_rows.append({
                "combo_index": idx, **g, "experiment": exp,
                "n_kept": int(kept.sum()), "n_removed": int((~kept).sum()),
                "kept_NDCG@10_no_filter": base[kept].mean(), "kept_NDCG@10_filter": new[kept].mean(),
                "removed_NDCG@10_no_filter": base[~kept].mean() if (~kept).any() else None,
                "removed_NDCG@10_filter": new[~kept].mean() if (~kept).any() else None,
                "removed_NDCG@10_popularity": pop0[~kept].mean() if (~kept).any() else None,
            })
    split = pd.DataFrame(split_rows)
    split["kept_rel_change_pct"] = 100 * (split["kept_NDCG@10_filter"]
                                          / split["kept_NDCG@10_no_filter"] - 1)
    split.to_csv(METRICS_DIR / "sparsity_kept_vs_removed.csv", index=False)
    best_df = best_df.merge(
        split[["combo_index", "experiment", "n_kept", "kept_NDCG@10_no_filter",
               "kept_NDCG@10_filter", "kept_rel_change_pct"]].rename(
            columns={"combo_index": "_ci"}),
        left_on=["experiment", best_df.apply(
            lambda r: int(a[(a.experiment == r.experiment)
                            & (a.min_user_interactions == r.best_min_user_interactions)
                            & (a.min_item_interactions == r.best_min_item_interactions)]
                          .combo_index.iloc[0]), axis=1)],
        right_on=["experiment", "_ci"], how="left").drop(columns=["_ci", "key_1"],
                                                          errors="ignore")
    best_df.to_csv(METRICS_DIR / "sparsity_best.csv", index=False)
    print("\nSetting A, users kept by the filter (model used), NDCG@10 % change vs no filter:")
    print(split.pivot(index=["min_user_interactions", "min_item_interactions"],
                      columns="experiment", values="kept_rel_change_pct").round(1).to_string())
    LOG_PATH.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": "src/sparsity_search.py --report",
        "config": "configs/sparsity_search.json",
        "selection_rule": "per model: highest setting-A NDCG@10, then Recall@10, then lower combo index",
        "significance": {"method": "paired bootstrap over the 11,659 users, 1000 resamples, "
                                   "seed 42; diff = best filter - no filter", "tests": sig},
        "best": best_rows,
        "environment": environment(),
        "test_split_used": False,
    }, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(best_df[["experiment", "model", "best_min_user_interactions",
                   "best_min_item_interactions", "A_NDCG@10_no_filter", "A_NDCG@10_best",
                   "A_NDCG@10_rel_change_pct", "A_significant_ndcg", "B_NDCG@10_best",
                   "B_n_users"]].to_string(index=False))
    from src.sparsity_figures import make_figures
    make_figures(df)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list", action="store_true", help="print combinations and exit")
    p.add_argument("--only", type=int, nargs="+", help="combination indices to run")
    p.add_argument("--models", nargs="+", help="experiment ids, e.g. E1 E3")
    p.add_argument("--report", action="store_true", help="build tables/figure from the CSV")
    p.add_argument("--tag", help="write to sparsity_search_<tag>.csv and sparsity_per_user_<tag>/ "
                                 "(e.g. a reproducibility rerun); not used by --report")
    args = p.parse_args(argv)
    if args.tag:
        if args.report:
            p.error("--report reads the main results; do not combine it with --tag")
        global OUT_CSV, PER_USER_DIR
        OUT_CSV = METRICS_DIR / f"sparsity_search_{args.tag}.csv"
        PER_USER_DIR = METRICS_DIR / f"sparsity_per_user_{args.tag}"
    if args.list:
        _, grid = combos()
        for i, c in enumerate(grid):
            print(i, json.dumps(c))
        return
    if args.report:
        report()
        return
    run(args.only, args.models)


if __name__ == "__main__":
    main()

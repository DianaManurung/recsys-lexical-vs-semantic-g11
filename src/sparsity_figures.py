"""Figures for src/sparsity_search.py: NDCG@10 over the k-core grid.

One 3x3 heatmap (min_user_interactions x min_item_interactions) per model,
small multiples, one file per evaluation setting. Each panel has its own
color scale because the models differ in magnitude; the values are printed in
the cells and the no-filter cell (1, 1) is outlined.
"""

from pathlib import Path

import numpy as np

from src.w11_results import EXPERIMENTS, FIG_DIR, INK, INK2, SEQ_RAMP, SURFACE, _save

TITLES = {
    "A_full": "Setting A: full evaluation set (11,659 users, all 22,753 candidates)",
    "B_filtered": "Setting B: users and candidates left after filtering",
}


def make_figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    kus = sorted(df.min_user_interactions.unique())
    kis = sorted(df.min_item_interactions.unique())
    for setting, title in TITLES.items():
        sub = df[df.setting == setting]
        if sub.empty:
            continue
        labels = [(lab, exp) for lab, exp, _ in EXPERIMENTS if exp in set(sub.experiment)]
        ncol = 3
        nrow = int(np.ceil(len(labels) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.5 * nrow),
                                 facecolor=SURFACE, squeeze=False)
        for ax, (lab, exp) in zip(axes.flat, labels):
            t = sub[sub.experiment == exp].pivot(index="min_user_interactions",
                                                 columns="min_item_interactions",
                                                 values="NDCG@10").reindex(index=kus, columns=kis)
            im = ax.imshow(t.values, cmap=cmap, aspect="auto")
            vmid = np.nanmean(t.values)
            for i in range(len(kus)):
                for j in range(len(kis)):
                    v = t.values[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.5f}", ha="center", va="center", fontsize=8,
                                color="#ffffff" if v > vmid else INK)
            if 1 in kus and 1 in kis:
                ax.add_patch(Rectangle((kis.index(1) - 0.5, kus.index(1) - 0.5), 1, 1,
                                       fill=False, edgecolor=INK, linewidth=1.5))
            ax.set_xticks(range(len(kis)), kis, fontsize=9, color=INK2)
            ax.set_yticks(range(len(kus)), kus, fontsize=9, color=INK2)
            ax.set_xlabel("min item interactions", color=INK2, fontsize=9)
            ax.set_ylabel("min user interactions", color=INK2, fontsize=9)
            ax.set_title(f"{exp} {lab}", loc="left", fontsize=10, color=INK)
            for s in ax.spines.values():
                s.set_visible(False)
            cb = fig.colorbar(im, ax=ax, fraction=0.046)
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=7, colors=INK2)
        for ax in list(axes.flat)[len(labels):]:
            ax.axis("off")
        fig.suptitle(f"NDCG@10 vs k-core filter on train (outlined cell = no filter)\n{title}",
                     x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout()
        name = "sparsity_ndcg_heatmap_" + ("A" if setting == "A_full" else "B")
        _save(fig, name)
        plt.close(fig)
        print("figure:", Path(FIG_DIR / f"{name}.png").relative_to(FIG_DIR.parents[1]))

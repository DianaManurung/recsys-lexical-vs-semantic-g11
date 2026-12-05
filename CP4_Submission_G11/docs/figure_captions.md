# Figure captions (CP4, Track E)

**Figure 1.** Evaluation pipeline for the lexical-versus-semantic Track E study. Item metadata and training interactions feed a shared warm-start protocol. TF-IDF and MiniLM form content representations and user profiles; Popularity and MF provide reference baselines. All models rank the same warm candidates after excluding items already seen in training.

**Figure 2a.** Recall@10 for the four models on the one-shot official warm-start FinalTest (7,950 evaluable users; 22,753 candidates).

**Figure 2b.** NDCG@10 for the four models on the one-shot official warm-start FinalTest (7,950 evaluable users; 22,753 candidates).

**Figure 3a.** Recall@10 for TF-IDF and MiniLM across user activity groups defined by the number of all training interactions: low (1-5), medium (6-8), and high (9 or more). Groups are post-evaluation analysis strata and do not filter the main evaluation.

**Figure 3b.** NDCG@10 for TF-IDF and MiniLM across the same user activity groups.

**Figure 4.** Catalog coverage, calculated as the number of unique items appearing in all Top-10 recommendation lists divided by the 22,753-item candidate universe.

**Figure 5.** Number of users who received each of the ten most frequently recommended Popularity items in their Top-10 list. The ten items occupy 77,666 of 79,500 recommendation slots (97.69%).

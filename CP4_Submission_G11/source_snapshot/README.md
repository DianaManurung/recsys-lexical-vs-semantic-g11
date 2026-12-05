# Source snapshot used for CP4

This folder archives the core source files needed to understand the completed one-shot FinalTest run. `final_test.py` is the exact script uploaded from the local project. `semantic_embedding.py` includes the small context-manager correction required to run under Python 3.13/3.11 without changing the embedding method or its hyperparameters. The FinalTest manifest remains authoritative for the exact Git commit and dirty-worktree state.

This is a source snapshot, not a standalone runnable repository: original train/test data, embedding cache, package environment, and other repository files remain in the project repository and must be preserved separately.

"""Re-fit only on training data and serialize the frozen CP4 recommenders.
This does not read validation or test labels and does not run evaluation.
Run from repository root after FinalTest: python scripts/export_frozen_checkpoints.py
"""
from pathlib import Path
import json, hashlib
import joblib
import pandas as pd
from src.final_test import MODEL_CONFIGS, build_models, validate_embedding_cache, CACHE_DIR, TRAIN_PATH, CANDIDATES_PATH

root = Path.cwd()
train = pd.read_csv(TRAIN_PATH, dtype={"user_id": str, "item_id": str})
candidates = pd.read_csv(CANDIDATES_PATH, dtype={"item_id": str})
cand_set = set(candidates.item_id.dropna().astype(str))
embedding_info = validate_embedding_cache(cand_set)
models = build_models(train, cand_set, embedding_info)
out = root / "outputs" / "final_checkpoints"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(models, out / "frozen_recommenders.joblib", compress=3)
manifest = {
  "source": "training-only refit from frozen FinalTest model configurations",
  "run_id_reference": "final_test_20261204T231048Z",
  "training_interactions": int(len(train)),
  "candidate_items": int(len(cand_set)),
  "model_configs": MODEL_CONFIGS,
  "validation_loaded": False,
  "test_labels_loaded": False,
  "random_seed": 42,
  "checkpoint_file": "frozen_recommenders.joblib",
  "note": "This serializes fitted model objects using the same fixed training data and parameters; it does not rerun FinalTest or tune models. Preserve the original FinalTest output and manifest."
}
(out / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Saved training-only frozen checkpoints to", out)

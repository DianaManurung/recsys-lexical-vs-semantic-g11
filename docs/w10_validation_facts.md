# W10 Evaluasi Validation: laporan fakta

- Dibuat: 2026-11-14, dari `main` setelah `git pull` (HEAD `a998182`, "Already up to date").
- Sumber: kode, config, notebook, dan file di `outputs/`. Tidak ada file repo yang diubah dan tidak ada model yang dilatih ulang untuk disimpan.
- "dihitung ulang" = dihitung dengan kode yang sudah ada (`src.user_groups.build_models` dan `run(save=False)`) lewat script di scratchpad, tanpa menulis ke repo. Environment: conda `g11-cp3` (Python 3.11.4, numpy 1.24.3, pandas 1.5.3, scikit-learn 1.3.0), HEAD `a998182`, durasi 544 detik.
- File ini tidak di-commit.

---

## 1. Protokol

| Item | Nilai | Sumber |
|---|---|---|
| Aturan evaluable users saat ini | file resmi: ≥1 rating train ≥4 dan ≥1 item relevan di validation | `configs/evaluation.json` (`"evaluable_users": "official"`), `src/protocol.py` |
| Jumlah evaluable users | 11.659 | `outputs/logs/protocol_counts.json`, `validation_eval_run.json` |
| Cocok dengan `data/evaluable_users_validation_warm.csv` | ya | `mf_val.json` (`official_evaluable_user_list_match: true`); notebook `validation_eval.ipynb` memakai `compare_with_official` dan `assert n_users == 11659` |
| Jumlah pasangan relevan (user, item) | 24.202 | `protocol_counts.json` (`relevant_pairs`) |
| Aturan item relevan | rating validation ≥4, item ada di candidate warm, belum pernah dilihat user di train | `mf_val.json`, `configs/evaluation.json` |
| Ukuran candidate set | 22.753 item (semua juga ada di train; `candidates_not_seen_in_train = 0`) | `protocol_counts.json` |
| Interaksi train / validation | 427.957 / 41.284 | `protocol_counts.json` |
| User train | 54.483 | `protocol_counts.json` |
| K | 10 | `src/protocol.py` (`TOP_K = 10`) |
| Aturan lama (sebelum W10) | aturan kelompok 11.850 user (`src.data_loader.relevant_items_val` saja). 191 user tambahannya tidak punya rating train ≥4 | `configs/evaluation.json` (`group_rule`) |

**Fungsi yang dipakai:**
- protokol: `src.protocol.build_protocol(data_dir, min_rating=4)`, yang mengembalikan `(train, val, cand_set, seen, relevant)`;
- metrik: `src.evaluate.evaluate_model(model, relevant, seen, k=10)` dan `evaluate_per_user` untuk analisis per kelompok;
- wrapper Tiffani: `src.shared_eval.build_protocol` meneruskan ke `src.protocol.build_protocol` bila rule = `official`.

**Apakah semua model memakai daftar user dan fungsi evaluasi yang sama?**

| Model | Daftar user | Fungsi evaluasi | Bukti |
|---|---|---|---|
| Popularity, MF, TF-IDF, Embedding (MiniLM) | `src.protocol.build_protocol`, 11.659 | `evaluate_model` | `notebooks/validation_eval.ipynb` (satu `relevant`/`seen` untuk 4 model); `tfidf_cbf_val.json` dan `semantic_cbf_val.json` (`protocol_builder ... -> src.protocol.build_protocol`, `evaluator: src.evaluate.evaluate_model`); `user_groups_val.json` (`evaluable_users_rule: official`) |
| MPNet | `evaluable_users = 11659` di CSV | **TIDAK DAPAT DIPASTIKAN.** `outputs/metrics/mpnet_pilot_validation.csv` tidak mencatat fungsi protokol atau evaluator, script yang menulis CSV ini tidak ada di repo, dan tidak ada baris MPNet di `experiment_log.csv`. Jumlah user (11.659) sama | — |

Kelima model di atas juga memakai candidate set yang sama: `check_same_candidates = true`, dengan ukuran universe 22.753 untuk Popularity, MF, TF-IDF dan Embedding (`outputs/logs/leakage_check_val.json`). Untuk MPNet hal ini tidak dicek.

---

## 2. Metrik validation (K = 10)

| Model | Recall@10 | NDCG@10 | HitRate@10 | n user | File sumber | Commit / tanggal run |
|---|---|---|---|---|---|---|
| Popularity | 0.0135 | 0.0092 | 0.0310 | 11.659 | `outputs/metrics/validation_results.csv`, `popularity_val.json` | `102ceb1` (Diana), run 2026-11-13T22:28:11 (`validation_eval_run.json`) |
| MF | 0.0043 | 0.0028 | 0.0093 | 11.659 | `validation_results.csv`, `mf_val.json` | `102ceb1`, run 2026-11-13T22:28:11; `mf_val.json` (`143f6a2`, Chris) mencatat run 2026-11-13T19:56:14 dengan nilai identik |
| TF-IDF CBF | 0.0126 | 0.0074 (tfidf_cbf_val.json) / 0.0073 (validation_results.csv) | 0.0211 | 11.659 | `tfidf_cbf_val.json`; `validation_results.csv` | `25be4c8` (Tiffani), run 2026-11-13T22:57:02 / `102ceb1`, 2026-11-13T22:28:11 |
| Embedding CBF (MiniLM) | 0.0087 | 0.0052 | 0.0149 | 11.659 | `semantic_cbf_val.json`, `validation_results.csv` | `25be4c8`, 2026-11-13T22:57:43 / `102ceb1`, 2026-11-13T22:28:11 |
| Embedding CBF (MPNet) | 0.0069 | 0.0041 | 0.0123 | 11.659 | `outputs/metrics/mpnet_pilot_validation.csv` | `21c5778` (Lenni), run_id `embedding_cbf_20261114-190747_01` (zona waktu tidak tercatat) |

**Nilai lengkap:**

| Model | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---|---|
| Popularity | 0.01349850373292779 | 0.009222040875545047 | 0.03104897504074106 |
| MF | 0.004289199178397043 | 0.0027616599968545248 | 0.009263230122652028 |
| TF-IDF (tfidf_cbf_val.json, user_groups_val.json, experiment_log combo 8) | 0.012611542080558034 | 0.00735290269657864 | 0.02109957972381851 |
| TF-IDF (validation_results.csv) | 0.012611542080558034 | 0.007342166446425187 | 0.02109957972381851 |
| Embedding MiniLM | 0.00868596511371848 | 0.0052280588183426764 | 0.014924092975383824 |
| MPNet | 0.006908595556471724 | 0.004075055868890564 | 0.012265202847585557 |

**Dihitung ulang:** Popularity, MF, TF-IDF dan Embedding di environment `g11-cp3` memberi nilai yang sama persis dengan baris tfidf_cbf_val.json dan semantic_cbf_val.json di atas, termasuk TF-IDF NDCG 0.00735290269657864. MPNet tidak dihitung ulang karena cache embedding MPNet (`outputs/embeddings/grid/all-mpnet-base-v2_len256/`) tidak ada di laptop ini, dan membuatnya berarti menulis file baru.

**Nilai sebelum W10 (11.850 user)** yang tersimpan di `before_w10`:

| Model | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---|---|
| TF-IDF | 0.012722345528611938 | 0.007451681070760173 | 0.021772151898734177 |
| Embedding | 0.008860041574486844 | 0.005361085730983537 | 0.01569620253164557 |

---

## 3. Config, parameter, dan seed

| Model | Parameter yang dipakai di W10 | Seed | Tersimpan di file config? |
|---|---|---|---|
| Popularity | `min_rating=4`; skor = jumlah rating train ≥4 per item | 42 di config; model deterministik | Ya: `configs/popularity.json` |
| MF | `n_factors=32, n_epochs=10, learning_rate=0.01, regularization=0.02, min_rating=4, item_bias_weight=0.0, random_state=42` (biased SGD) | `random_state=42` | Ya: `configs/mf_search.json` (bagian `baseline`), `outputs/metrics/mf_val.json` (`parameters`), `validation_eval_run.json` (`params.MF`) |
| TF-IDF CBF | `stop_words="english", min_df=2, max_df=0.8, sublinear_tf=True, max_features=None, ngram_range=(1,1), min_rating=4`; kolom teks `content_text_basic`; profil = rata-rata vektor item positif; skor cosine; fallback Popularity | 42 dicatat; model deterministik (`seed_note` di `outputs/configs/tfidf_cbf.json`) | Ya: `outputs/configs/tfidf_cbf.json`, `configs/tfidf_search.json` (combo 8 = baseline), `tfidf_cbf_val.json` (`params`) |
| Embedding MiniLM | `sentence-transformers/all-MiniLM-L6-v2`, dimensi 384, `max_seq_length=256`, `batch_size=32`, CPU, `min_rating=4`; profil = rata-rata embedding item positif lalu dinormalisasi L2; skor cosine; fallback Popularity | 42 di config pencarian; encoding di CPU | Ya: `outputs/configs/semantic_cbf.json` (blok `evaluation` masih mencatat 11.850, lihat bagian 10); `semantic_cbf_val.json` (`params`) |
| Embedding MPNet | `sentence-transformers/all-mpnet-base-v2`, `max_seq_length=256`, `batch_size=8`, `device=cpu` (dari CSV); `min_rating=4`, `normalize=true`, `text_field=content_text_basic` (dari `fixed` di config) | `seed=42` di `configs/embedding_search.json` | Sebagian: grid ada di `configs/embedding_search.json` (combo 1). Tidak ada file config run tersendiri dan tidak ada baris di `experiment_log.csv`, sehingga parameter lengkap untuk run ini **TIDAK DAPAT DIPASTIKAN** di luar kolom CSV |

`configs/reproducibility.json` (Chris) menetapkan:
- format run_id `<model>_<UTC YYYYMMDD-HHMMSS>_<index>_s<seed>`;
- aturan pemilihan: NDCG@10 tertinggi, lalu Recall@10 lebih tinggi, lalu index lebih kecil.

---

## 4. Analisis per kelompok aktivitas (train, semua rating)

Batas kelompok di `configs/user_groups.json`: rendah ≤5, sedang 6–8, tinggi ≥9. Sumber metrik: `outputs/metrics/user_groups_val.json` (dibuat 2026-11-14T09:32:13, commit `1d1d096`, rule `official`). Notebook: `notebooks/validation_user_groups.ipynb`.

| Kelompok | Evaluable users | % dari 11.659 | User train di kelompok | Tanpa item train positif |
|---|---|---|---|---|
| rendah | 6.105 | 52,36% | 22.117 | 0 |
| sedang | 2.364 | 20,28% | 18.197 | 0 |
| tinggi | 3.190 | 27,36% | 14.169 | 0 |
| total | 11.659 | 100% | 54.483 | 0 |

| Model | Kelompok | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---|---|---|
| Popularity | rendah | 0.0155 (0.01554726318095302) | 0.0107 (0.010707169272296126) | 0.0360 (0.036036036036036036) |
| Popularity | sedang | 0.0133 (0.013287104181774227) | 0.0084 (0.00836620386430967) | 0.0258 (0.025803722504230117) |
| Popularity | tinggi | 0.0097 (0.009734263014662287) | 0.0070 (0.007014043957800578) | 0.0254 (0.025391849529780564) |
| MF | rendah | 0.0049 (0.004865325774416682) | 0.0030 (0.0029911511122882794) | 0.0103 (0.010319410319410319) |
| MF | sedang | 0.0048 (0.004805884564767813) | 0.0031 (0.003122425678469431) | 0.0076 (0.007614213197969543) |
| MF | tinggi | 0.0028 (0.0028037141871492637) | 0.0021 (0.0020551103632931687) | 0.0085 (0.008463949843260187) |
| TF-IDF | rendah | 0.0131 (0.013121379591967826) | 0.0077 (0.007740643461406892) | 0.0215 (0.021457821457821456) |
| TF-IDF | sedang | 0.0151 (0.015128380737517794) | 0.0092 (0.009248517437817395) | 0.0228 (0.02284263959390863) |
| TF-IDF | tinggi | 0.0098 (0.00977067543723211) | 0.0052 (0.005206071781981515) | 0.0191 (0.019122257053291535) |
| Embedding | rendah | 0.0107 (0.010743371331606629) | 0.0066 (0.006641095157214805) | 0.0175 (0.017526617526617525) |
| Embedding | sedang | 0.0076 (0.007585005237289501) | 0.0039 (0.0039017698050741114) | 0.0123 (0.012267343485617596) |
| Embedding | tinggi | 0.0056 (0.005564399028348871) | 0.0035 (0.0035066670874814034) | 0.0119 (0.011912225705329153) |

- Baris `all` per model di `user_groups_val.json` sama persis dengan bagian 2. Untuk TF-IDF, nilainya NDCG 0.00735290269657864.
- MPNet tidak ada di analisis per kelompok.

---

## 5. Pilot grid TF-IDF (`outputs/logs/experiment_log.csv`)

Grid di `configs/tfidf_search.json` berisi 12 kombinasi (`max_features × min_df × ngram_range`); nilai tetapnya `stop_words=english, max_df=0.8, sublinear_tf=True, min_rating=4, text_field=content_text_basic`.

**Run W10:** 11.659 user, rule `official`, seed 42, commit `3394eac`, dirty False.

| run_id | combo | max_features | min_df | ngram_range | Recall@10 | NDCG@10 | HitRate@10 | detik |
|---|---|---|---|---|---|---|---|---|
| tfidf_cbf_20261113-160227_8_s42 | 8 (baseline) | null | 2 | [1,1] | 0.0126 (0.012611542080558034) | 0.0074 (0.00735290269657864) | 0.0211 (0.02109957972381851) | 29.7 |
| tfidf_cbf_20261113-160253_0_s42 | 0 | 10000 | 2 | [1,1] | 0.0128 (0.012830626395619703) | 0.0075 (0.007502583266269194) | 0.0215 (0.021528432970237585) | 26.9 |
| tfidf_cbf_20261113-160321_9_s42 | 9 | null | 5 | [1,1] | 0.0130 (0.013001494983212559) | 0.0074 (0.007436696960154146) | 0.0222 (0.022214598164508104) | 27.6 |
| tfidf_cbf_20261113-160452_10_s42 | 10 | null | 2 | [1,2] | 0.0117 (0.011732243536743812) | 0.0072 (0.007160540888233625) | 0.0211 (0.02109957972381851) | 90.8 |

- Kombinasi terbaik menurut aturan `reproducibility.json` adalah combo 0 (`max_features=10000`), dengan NDCG 0.007502583266269194.
- Combo 9 memiliki Recall dan HitRate tertinggi, tetapi NDCG-nya lebih rendah dari combo 0.

**Baris CP3** (tetap ada di log; 11.850 user, commit `4972b9d`; kolom seed, evaluable_users, full_params, data_sha256 dan environment kosong):

| run_id | combo | Recall@10 | NDCG@10 | HitRate@10 |
|---|---|---|---|---|
| tfidf_cbf_20261107-103228_08 | 8 | 0.012722345528611938 | 0.007451681070760173 | 0.021772151898734177 |
| tfidf_cbf_20261107-103327_00 | 0 | 0.012937898611253629 | 0.007598949067555292 | 0.02219409282700422 |

Delapan kombinasi lain (1–7 dan 11) belum dijalankan.

---

## 6. Leakage check

Sumber: `outputs/logs/leakage_check_val.json` (2026-11-14T09:39:03, commit `cf1d554`, script `src/leakage_val.py`, fungsi dari `src/leakage_check.py`, 11.659 user).

| Pengecekan | Fungsi | Hasil |
|---|---|---|
| Split temporal (train sebelum validation) | `check_temporal_split` (lewat `run_static_checks`) | true |
| Tidak ada pasangan user-item yang sama di train dan validation | `check_no_pair_overlap` | true |
| Item relevan ada di candidate set | `check_relevant_in_candidates` | true |
| File test tidak dirujuk di `src/` dan `notebooks/` | `check_test_unused` | true |
| Kolom fitur tanpa `average_rating` / `rating_number` | `check_features` (kolom: user_id, item_id, rating, timestamp, item_id, content_text_basic) | true |
| Candidate universe sama untuk semua model | `check_same_candidates` | true (22.753 untuk masing-masing) |
| Rekomendasi tidak berisi item seen dan semua dari kandidat | `check_recommendations` per model | true untuk 4 model |
| Tepat 10, tanpa duplikat, tanpa item seen, semua kandidat (hitung per user) | `src.shared_eval.check_top_k` | 0 / 0 / 0 / 0 untuk 4 model |

| Model | User dicek | Pelanggaran |
|---|---|---|
| Popularity | 11.659 | 0 |
| MF | 11.659 | 0 |
| TF-IDF | 11.659 | 0 |
| Embedding (MiniLM) | 11.659 | 0 |
| **Total** | | **0** |

- Notebook Diana `validation_eval.ipynb` juga menjalankan leakage check pada 4 model yang sama dengan hasil 0 pelanggaran (`validation_eval_run.json`: `leakage_violations: 0`). Di notebook itu, kolom "Item seen/non-kandidat" bernilai 0/1 per model, bukan jumlah user.
- MPNet: tidak ada hasil leakage check yang tersimpan, jadi **TIDAK DAPAT DIPASTIKAN**.

---

## 7. Indikator untuk analisis anomali (dihitung ulang)

Dasar perhitungan:
- 11.659 user × 10 slot = 116.590 slot rekomendasi per model.
- Catalog coverage = item unik ÷ 22.753.
- "10% item terpopuler" = 2.275 item teratas (floor 10% × 22.753) menurut urutan `PopularityRecommender.ranked_items`, yaitu jumlah rating train ≥4.
  - Item di batas memiliki 30 rating positif.
  - Ada 104 item kandidat dengan jumlah 30, dan hanya 12 di antaranya yang masuk 2.275 teratas.
  - Jadi isi himpunan di batas bergantung pada urutan tie dari `value_counts`.

| Model | Item unik di top-10 | Catalog coverage | % slot di 10% item terpopuler | User fallback penuh ke Popularity | User dengan slot yang diisi Popularity | Slot diisi Popularity | User dengan daftar identik Popularity (urutan sama) | Identik sebagai himpunan |
|---|---|---|---|---|---|---|---|---|
| Popularity | 18 | 0,079% | 100,00% | — (model itu sendiri) | — | — | 11.659 | 11.659 |
| MF | 3.620 | 15,91% | 91,28% | 0 | 0 (MF tidak punya isian parsial) | 0 | 0 | 0 |
| TF-IDF | 16.093 | 70,73% | 19,52% | 0 | 0 | 0 | 0 | 0 |
| Embedding (MiniLM) | 14.154 | 62,21% | 18,14% | 0 | 0 | 0 | 0 | 0 |
| MPNet | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN | TIDAK DAPAT DIPASTIKAN |

Nilai lengkap:
- coverage: MF 15.909989891442887%, TF-IDF 70.7291346196106%, Embedding 62.20718147057531%;
- % slot di top 10%: MF 91.28312891328588%, TF-IDF 19.51711124453212%, Embedding 18.137919204048373%.

Definisi fallback, sesuai kode `recommend`:
- **Fallback penuh:**
  - TF-IDF dan Embedding: `user_profile(u) is None`, yaitu user tidak punya item train dengan rating ≥4;
  - MF: user tidak ada di `user_index`, dan `user_index` dibuat dari semua user train.
- **Isian parsial (TF-IDF dan Embedding saja):** skor > 0 kurang dari 10 setelah item seen di-mask, lalu sisa slot diisi dari urutan Popularity.
- **MF** selalu mengurutkan semua kandidat yang belum dilihat, sehingga tidak ada isian parsial.

Nilai 0 untuk fallback konsisten dengan aturan resmi: semua 11.659 user punya ≥1 item train positif (`n_eval_users_with_profile = 11659` di `tfidf_cbf_val.json` dan `semantic_cbf_val.json`).

Item unik 18 / 3.620 / 16.093 / 14.154 sama dengan `validation_results.csv` (`Item_unik_top10`) dan `user_groups_val.json` (`unique_items_in_top10`). Coverage MF 15,91% sama dengan `mf_val.json` (`catalog_coverage_pct`). Persentase item populer dan jumlah fallback/identik tidak tersimpan di file mana pun sebelum laporan ini.

MPNet tidak bisa dihitung karena cache embeddingnya tidak ada di laptop ini (lihat bagian 2).

---

## 8. Investigasi MF dari Chris

Sumber:
- `docs/mf_validation_findings.md`;
- `src/mf_bias_sensitivity.py`;
- `outputs/metrics/mf_bias_sensitivity_pilot.csv`;
- `outputs/logs/mf_bias_sensitivity_pilot.json`.

Commit `143f6a2` (ChrismansyahSiahaan, 2026-11-13), PR #16.

**Pengaturan pilot:**
- sampel 1.000 evaluable users (ID diurutkan, lalu `random.Random(42).sample`);
- run 2026-11-13T12:01:29Z, git_head `d3ab6f8`;
- environment Python 3.11.4, NumPy 1.26.4 (menurut dokumen).

**Yang dicoba:**
1. `item_bias_weight` saat inferensi ∈ {0, 0.25, 0.5, 1.0} pada model fit 10 epoch yang sama.
2. `n_epochs` ∈ {5, 20} (fit ulang, weight 0).

| Setting | Recall@10 | NDCG@10 | HitRate@10 | Item unik | Coverage % |
|---|---|---|---|---|---|
| Popularity (sampel) | 0.016172 | 0.010305 | 0.033 | 14 | 0.0615 |
| MF 10 epoch, weight 0 | 0.007750 | 0.003675 | 0.013 | 1.274 | 5.5993 |
| MF weight 0.25 | 0.000833 | 0.000683 | 0.002 | 25 | 0.1099 |
| MF weight 0.5 | 0.000976 | 0.000762 | 0.003 | 18 | 0.0791 |
| MF weight 1 | 0.000976 | 0.000766 | 0.003 | 16 | 0.0703 |
| MF 5 epoch, weight 0 | 0.001400 | 0.000649 | 0.003 | 5.078 | 22.3179 |
| MF 20 epoch, weight 0 | 0.007083 | 0.003869 | 0.013 | 284 | 1.2482 |

Waktu fit: 10 epoch 122,8 detik, 5 epoch 55,5 detik, 20 epoch 233,9 detik.

**Temuan yang ditulis Chris di dokumennya:**
- weight positif membuat rekomendasi terkonsentrasi pada 16–25 item dan menurunkan metrik, sehingga mendukung `item_bias_weight=0`;
- 5 epoch lebih buruk;
- 20 epoch menaikkan NDCG pilot sekitar 5,3% tetapi menurunkan Recall sekitar 8,6% dan item unik (1.274 → 284), sehingga belum menjadi dasar untuk mengganti baseline.

**Grid MF di `configs/mf_search.json`** (16 kombinasi: `n_factors` {32, 64} × `regularization` {0.02, 0.05} × `learning_rate` {0.005, 0.01} × `n_epochs` {10, 20}) belum dijalankan. Tidak ada barisnya di `experiment_log.csv`, dan `run_grid.py` tidak punya builder untuk `matrix_factorization` (hanya `tfidf_cbf` dan `embedding_cbf`).

---

## 9. Lokasi kode, script, notebook, PR dan commit

**Metrik** (`src/evaluate.py`, Diana):
- `hits_and_positions` (baris 4);
- `recall_at_k` (9): hits ÷ |relevan|;
- `ndcg_at_k` (15): biner, IDCG atas min(|relevan|, k);
- `hitrate_at_k` (24);
- `evaluate_model` (28): jumlah berurutan dibagi n;
- `evaluate_per_user` (52);
- `sanity_check_metrics` (85).

**Protokol:**
- `src/protocol.py`: `build_protocol` (11), `protocol_counts` (25), `compare_with_official` (42), `save_log` (63);
- `src/data_loader.py`: `load_data` (3), `relevant_items_val` (12).

**Leakage:** `src/leakage_check.py`, fungsi `check_temporal_split`, `check_no_pair_overlap`, `check_features`, `check_relevant_in_candidates`, `check_recommendations`, `check_same_candidates`, `check_test_unused` dan `run_static_checks`.

**Script dan notebook evaluasi:**

| File | Isi | Penulis |
|---|---|---|
| `notebooks/validation_eval.ipynb` | evaluasi bersama 4 model, menulis `validation_results.csv`, `popularity_val.json`, `validation_eval_run.json` | Diana |
| `src/shared_eval.py`, `configs/evaluation.json` | pemilih daftar evaluable users, `summarize`, `check_top_k` | Tiffani |
| `src/validation_cbf.py` | menulis `tfidf_cbf_val.json` dan `semantic_cbf_val.json` | Tiffani |
| `src/run_grid.py` | grid runner yang menulis `experiment_log.csv`; `build_embedding` diubah Lenni di `21c5778` | Tiffani, Lenni |
| `src/user_groups.py`, `notebooks/validation_user_groups.ipynb` | analisis per kelompok, menulis `user_groups_val.json` | Tiffani |
| `src/leakage_val.py` | menulis `leakage_check_val.json` | Tiffani |
| `notebooks/lexical_vs_semantic_examples.ipynb` | contoh TF-IDF vs Embedding (dijalankan ulang dengan 11.659 user) | Tiffani |
| `src/mf_bias_sensitivity.py`, `docs/mf_validation_findings.md` | pilot MF | Chris |
| `src/semantic_embedding.py` (`max_seq_length` dan `batch_size` dapat diatur) | encoder | Lenni |
| Script yang menulis `mpnet_pilot_validation.csv` | **TIDAK DAPAT DIPASTIKAN**: tidak ditemukan di repo | — |

**PR dan commit W10** (nomor PR dari pesan merge commit; `gh` tidak terpasang sehingga judul PR tidak bisa diambil):

| PR | Branch | Commit | Penulis commit | Tanggal | Di-merge oleh |
|---|---|---|---|---|---|
| #14 | diana/w10-evaluable-users | `56d902c` Lock final evaluable users to the official warm-start rule | DianaManurung | 2026-11-13 | Chrismansyah T Siahaan |
| #15 | diana/w10-validation-eval | `b1aaf65` Add shared validation evaluation notebook and results | DianaManurung | 2026-11-13 | Chrismansyah T Siahaan |
| #16 | chris/collaborative-matrix-factorization | `143f6a2` Add MF validation analysis and bias sensitivity | ChrismansyahSiahaan | 2026-11-13 | Tiffani |
| #17 | diana/w10-embedding-results | `102ceb1` W10: tambah hasil Embedding (4 model, 11659 user, leakage 0) | DianaManurung | 2026-11-13 | Tiffani |
| #18 | tiffani/validation-w10 | `25be4c8` Re-evaluate TF-IDF and Embedding CBF with the shared protocol; `3394eac` Align grid runner with configs/reproducibility.json; `0f08268` Log TF-IDF pilot grid on 11,659 users (4 combinations); `1d1d096` Add four-model user activity group analysis on validation; `cf1d554` Run leakage checks on the four models' validation top-10; `1fb30fd` Re-run CP3 lexical vs semantic notebook on the official users | tiffanibutarbutar | 2026-11-13/14 | Chrismansyah T Siahaan |
| #19 | lenni/w10-mpnet-pilot | `21c5778` W10: add configurable MPNet embedding pilot | lennifebriyani | 2026-11-14 | Tiffani |

---

## 10. Belum selesai atau tidak konsisten

1. **NDCG TF-IDF berbeda antar file.**
   - `validation_results.csv` dan `docs/mf_validation_findings.md`: 0.007342166446425187.
   - `tfidf_cbf_val.json`, `user_groups_val.json`, `experiment_log.csv` combo 8, dan hasil hitung ulang: 0.00735290269657864.
   - Selisih 1.0736e-5. Pada 4 desimal hasilnya 0.0073 vs 0.0074.
   - Recall dan HitRate identik.
   - Penyebab yang sudah dibuktikan di W10: satu user (AEN56HWRCVG6ZTCUJM54MXPYQSDQ) punya dua item dengan skor persis sama di peringkat 1–2, dan `recommend` TF-IDF tidak punya tie-break eksplisit. Environment Diana (Python 3.13.5, numpy 2.4.3, scikit-learn 1.6.1) mengurutkan tie itu berbeda dari `g11-cp3`.
   - Belum ada kesepakatan kelompok tentang angka mana yang dipakai di laporan.
2. **Jumlah user 11.850 masih tercatat** di:
   - `outputs/metrics/lexical_vs_semantic_comparison.csv` (nilai TF-IDF dan Semantic lama);
   - `outputs/configs/semantic_cbf.json` (`evaluation.n_eval_users`);
   - `README.md` baris 163 dan 176;
   - `docs/experiment_matrix.md` baris 28, 63 (juga 24.707 pasangan relevan, sedangkan aturan resmi memberi 24.202), 148–154, 177–184 dan 296;
   - output lama notebook `collaborative_mf_demo.ipynb`, `content_based_tfidf_demo.ipynb` dan `evaluate_sanity_check.ipynb`;
   - 2 baris CP3 di `experiment_log.csv`.
3. **MPNet belum lengkap jejaknya.**
   - Hanya ada `mpnet_pilot_validation.csv`; tidak ada baris di `experiment_log.csv`, file config run, commit/dirty, hash data, atau versi library.
   - Format run_id (`..._01`, tanpa `_s42`) tidak sesuai `configs/reproducibility.json`.
   - Script yang menulis CSV tidak ada di repo.
   - Tidak ada analisis per kelompok, leakage check, atau indikator anomali untuk MPNet.
   - Cache embedding MPNet tidak ada di laptop ini (gitignored), sehingga hasilnya tidak bisa diverifikasi tanpa encoding ulang.
4. **`configs/embedding_search.json` `fixed.batch_size` diubah dari 32 ke 8** di `21c5778`, sedangkan baseline MiniLM (`outputs/configs/semantic_cbf.json`) di-encode dengan `batch_size=32`. Apakah combo MiniLM di grid akan menghasilkan embedding yang identik dengan cache baseline: **TIDAK DAPAT DIPASTIKAN**, karena belum dijalankan.
5. **Grid belum lengkap.**
   - TF-IDF: 4 dari 12 kombinasi dijalankan pada 11.659 user.
   - MF: 0 dari 16 kombinasi, dan belum ada builder MF di `run_grid.py`.
   - Embedding: hanya MPNet (di luar log) dan baseline MiniLM (di luar grid runner).
6. **Pilot MF memakai 1.000 user dan environment lain** (Python 3.11.4, NumPy 1.26.4). Angka absolutnya tidak dapat dibandingkan langsung dengan metrik penuh 11.659 user, seperti yang juga ditulis Chris.
7. **Environment run berbeda antar file:**
   - Diana `validation_eval_run.json`: Python 3.13.5, numpy 2.4.3, pandas 3.0.1, scikit-learn 1.6.1;
   - Tiffani `g11-cp3`: Python 3.11.4, numpy 1.24.3, pandas 1.5.3, scikit-learn 1.3.0;
   - `outputs/configs/tfidf_cbf.json`: numpy 1.26.4, pandas 2.2.3.

   Hanya TF-IDF NDCG (poin 1) yang terbukti terpengaruh.
8. **`popularity_val.json` tidak menyimpan tanggal run, commit, atau parameter.** Provenansinya hanya bisa diambil dari git (`b1aaf65`) dan `validation_eval_run.json`.
9. **`mf_val.json` mencatat run_time 2026-11-13T19:56:14**, sedangkan `validation_eval_run.json` (run terakhir 4 model) mencatat 2026-11-13T22:28:11. Nilai metriknya identik.
10. **Himpunan "10% item terpopuler" punya tie di batas** (104 item dengan 30 rating positif, 12 di antaranya masuk). Persentase di bagian 7 bergantung pada urutan tie tersebut. Definisi ini dipilih untuk laporan ini dan belum ditetapkan di config kelompok.

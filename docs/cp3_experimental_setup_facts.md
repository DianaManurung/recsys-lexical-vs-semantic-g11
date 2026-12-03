# Fakta CP3 untuk Experimental Setup (G11, Track E)

Diambil dari kode, config, dan output yang ada per 2026-11-07 setelah `git fetch --all`. Tidak ada model yang dijalankan ulang. Angka data di bagian 1 dihitung dengan membaca `interactions_train.csv` dan `interactions_validation.csv` saja.

Status branch saat laporan dibuat:

| Branch | Commit terakhir | Status terhadap main (`2debd67`) |
|---|---|---|
| `origin/main` | `2debd67` merge PR #9 (protocol + evaluate Diana) | — |
| `origin/feature/cp3-protocol-evaluate` | `b845f38` Diana | sudah di-merge ke main |
| `origin/feature/cp3-leakage-check` | `c5d6cde` Diana | 1 commit belum di main (`src/leakage_check.py`) |
| `origin/tiffani/cp3-embedding-search` | `930595a` Tiffani | 8 commit belum di main; tertinggal 2 commit dari main |
| `origin/chris/collaborative-matrix-factorization` | `3d84cf5` Chris | sudah di-merge seluruhnya ke main |

Singkatan status: **MAIN** = ada di main; **BRANCH x** = hanya ada di branch x; **BELUM ADA** = tidak ada di branch mana pun.

---

## 1. Data split

| Poin | Nilai | Sumber | Status |
|---|---|---|---|
| File yang dibaca | `data/interactions_train.csv`, `data/interactions_validation.csv`, `data/candidate_items_warm.csv` | `src/data_loader.py` `load_data()` | MAIN |
| Interaksi train | 427.957 baris; 54.483 user; 22.753 item | `load_data()`; juga `outputs/logs/protocol_counts.json` | MAIN |
| Interaksi validation | 41.284 baris; 15.748 user; 11.381 item | idem | MAIN |
| Rentang timestamp train | 1053991604000 – 1628643090562 (ms) = 2003-05-26 s.d. 2021-08-11 | dihitung dari CSV (kolom `timestamp`) | — |
| Rentang timestamp validation | 1628643861248 – 1658002599736 (ms) = 2021-08-11 s.d. 2022-07-16 | idem | — |
| Train lebih lama dari validation | Ya (`max(train) <= min(val)`) | dihitung dari CSV; dicek di kode oleh `check_temporal_split()` | Pengecekan di kode: BRANCH `feature/cp3-leakage-check` |
| Pasangan user-item yang muncul di train dan validation | 0 | dihitung dari CSV; dicek di kode oleh `check_no_pair_overlap()` | Pengecekan di kode: BRANCH `feature/cp3-leakage-check` |
| Data test tidak dibaca | Tidak ada file test di `data/` lokal. `git grep` untuk `interactions_test`, `test_interactions`, `_test.csv` di `src/`, `notebooks/`, `configs/` semua branch remote: 0 hasil (selain daftar marker di `leakage_check.py`). Ada pemindai otomatis `check_test_unused()`. | `src/leakage_check.py` `check_test_unused()` | Pemindai: BRANCH `feature/cp3-leakage-check` |
| Cara split dibuat | TIDAK DAPAT DIPASTIKAN: file split berasal dari paket data dosen; tidak ada kode pembuat split di repo. | — | — |

## 2. Candidate set

| Poin | Nilai | Sumber | Status |
|---|---|---|---|
| File | `data/candidate_items_warm.csv`, kolom `item_id` | `load_data()` mengembalikan `cand_set` | MAIN |
| Jumlah item kandidat | 22.753 (sama dengan jumlah item di train; `candidates_not_seen_in_train` = 0) | `outputs/logs/protocol_counts.json` | MAIN |
| Definisi "sudah dilihat" | Semua item user di train, untuk **semua** rating (termasuk rating 1–3) | `load_data()`: `seen = train.groupby("user_id")["item_id"].apply(set)` | MAIN |
| Pembuangan item train: Popularity | Dilewati saat mengisi daftar | `src/popularity.py` `recommend()` | MAIN |
| Pembuangan item train: MF | Kandidat difilter `item not in seen_items` sebelum skoring | `src/matrix_factorization.py` `recommend()` | MAIN |
| Pembuangan item train: TF-IDF | Skor item yang sudah dilihat diset `-inf`; isian Popularity juga melewati item ini | `src/content_based.py` `recommend()` | MAIN |
| Pembuangan item train: Embedding | Sama dengan TF-IDF (`-inf`) | `src/semantic_based.py` `recommend()` | MAIN |
| Teks item untuk CBF | `content_text_basic` dari `data/items.csv`, hanya item kandidat (22.753 item, tidak ada teks kosong) | `content_based.load_item_text()`, `semantic_embedding.load_item_text()` | MAIN |

## 3. Evaluable users

| Poin | Nilai | Sumber | Status |
|---|---|---|---|
| Aturan | User dievaluasi jika punya ≥1 interaksi validation dengan `rating >= 4`, `item_id` ada di `cand_set`, dan `user_id` ada di train (`seen`). Kode tidak membuang item train secara eksplisit dari item relevan, tetapi overlap-nya 0 (lihat bagian 1). | `src/data_loader.py` `relevant_items_val(val, cand_set, seen, min_rating=4)` | MAIN |
| Fungsi Diana | `build_protocol(data_dir="data/", min_rating=4)` → `(train, val, cand_set, seen, relevant)`; isinya `load_data` + `relevant_items_val` | `src/protocol.py` | MAIN (sejak PR #9) |
| Jumlah | 11.850 user; 24.707 pasangan relevan | `outputs/logs/protocol_counts.json`; `n_eval_users` di `outputs/metrics/*.json` | MAIN |
| File resmi dosen | `data/evaluable_users_validation_warm.csv` berisi 11.659 user. Selisih 191 = user tanpa satu pun rating ≥ 4 di train. Daftar pasangan validation warm sama persis (30.360 baris). | `notebooks/protocol_demo.ipynb` (cek pasangan); `notebooks/lexical_vs_semantic_examples.ipynb` bagian 1 (cek user) | Cek pasangan: MAIN; cek user: BRANCH `tiffani/cp3-embedding-search` |
| Hasil `compare_with_official()` | TIDAK DAPAT DIPASTIKAN dari output tersimpan: fungsinya ada, tetapi hasilnya tidak tercatat di `protocol_counts.json` maupun di output notebook. | `src/protocol.py` | MAIN |
| Semua model memakai filter yang sama | Ya. Notebook Popularity-eval, MF, TF-IDF, semantic, dan `src/shared_eval.py` semuanya memanggil `load_data` + `relevant_items_val`. | notebooks terkait | MAIN; `shared_eval.py`: BRANCH `tiffani/cp3-embedding-search` |

## 4. Metrik

| Poin | Nilai | Sumber | Status |
|---|---|---|---|
| Metrik | Recall@10, NDCG@10, HitRate@10. Tidak ada metrik lain (coverage, MRR, precision, dll.). | `src/evaluate.py` | MAIN |
| Recall@k | `|hit dalam top-k| / |relevant|` (pembagi jumlah item relevan, bukan `min(|rel|, k)`) | `recall_at_k()` | MAIN |
| NDCG@k | Relevansi biner. `DCG = Σ 1/log2(pos+1)` untuk posisi hit (mulai 1); `IDCG = Σ_{i=1}^{min(|rel|,k)} 1/log2(i+1)` | `ndcg_at_k()` | MAIN |
| HitRate@k | 1 jika ada ≥1 hit di top-k, selain itu 0 | `hitrate_at_k()` | MAIN |
| Agregasi | Rata-rata per user atas semua evaluable users. `evaluate_model()` memakai jumlah/n; notebook TF-IDF, MF, semantic dan `shared_eval.py` memakai `np.mean`. | `evaluate_model()`; `shared_eval.summarize()` | MAIN; `shared_eval`: BRANCH `tiffani/cp3-embedding-search` |
| Hasil per user (untuk RQ2/bootstrap) | `evaluate_per_user()` → DataFrame `user_id, n_relevant, recall, ndcg, hit` | `src/evaluate.py`; `src/shared_eval.py` | MAIN; BRANCH `tiffani/cp3-embedding-search` |
| Tie-breaking di evaluasi | Tidak ada; metrik memakai urutan daftar dari model. | `src/evaluate.py` | MAIN |
| Tie-breaking: TF-IDF & Embedding | Tidak ada aturan eksplisit. Hanya skor > 0 yang dipilih, lewat `np.argpartition(-scores, top-1)`, lalu diurutkan dengan `np.argsort(..., kind="stable")`. Item mana yang terpilih saat skor sama di batas top-k ditentukan oleh `argpartition`. Sisa slot diisi urutan Popularity. Log TF-IDF mencatat NDCG sempat berbeda di digit ke-6 antar versi scikit-learn, kemungkinan karena urutan skor yang sama. | `content_based.recommend()`, `semantic_based.recommend()`, `outputs/logs/tfidf_cbf_run.json` `notes` | MAIN |
| Tie-breaking: MF | `np.argsort(-scores, kind="stable")` atas kandidat yang diurutkan berdasarkan `item_id` → skor sama diurutkan `item_id` naik | `matrix_factorization.recommend()` | MAIN |
| Tie-breaking: Popularity | Urutan `pandas.value_counts()`; tidak ada aturan eksplisit untuk jumlah yang sama. TIDAK DAPAT DIPASTIKAN urutannya stabil antar versi pandas. | `popularity.fit()` | MAIN |
| Sanity check manual | 5 kasus di `MANUAL_CASES` (hit di posisi 2 dari 2 relevan; hit di posisi 1; tanpa hit; semua relevan di atas; hit hanya di posisi 10), dicocokkan dengan toleransi 1e-9. Output notebook: semua cocok. | `src/evaluate.py` `sanity_check_metrics()`; `notebooks/evaluate_sanity_check.ipynb` | MAIN |

## 5. Analisis kelompok aktivitas user (RQ2)

Status: BRANCH `tiffani/cp3-embedding-search` (`configs/user_groups.json`, `src/user_groups.py`, `outputs/metrics/user_groups_val.json`).

- Ukuran aktivitas: jumlah interaksi train per user, semua rating (`train.groupby("user_id").size()`). Hasilnya sama dengan `data/user_activity_train.csv` kolom `train_interactions`.
- Batas: rendah ≤ 5, sedang 6–8, tinggi ≥ 9.
- Kelompok tidak dipakai untuk menyaring evaluasi utama.

| Kelompok | User train | Evaluable users | Tanpa rating ≥4 di train | NDCG@10 TF-IDF | NDCG@10 Emb | Recall@10 TF-IDF | Recall@10 Emb | HitRate@10 TF-IDF | HitRate@10 Emb |
|---|---|---|---|---|---|---|---|---|---|
| rendah | 22.117 | 6.295 | 190 | 0.007916 | 0.006850 | 0.013317 | 0.011010 | 0.022716 | 0.018904 |
| sedang | 18.197 | 2.365 | 1 | 0.009245 | 0.003900 | 0.015122 | 0.007582 | 0.022833 | 0.012262 |
| tinggi | 14.169 | 3.190 | 0 | 0.005206 | 0.003507 | 0.009771 | 0.005564 | 0.019122 | 0.011912 |
| semua | 54.483 | 11.850 | 191 | 0.007452 | 0.005361 | 0.012722 | 0.008860 | 0.021772 | 0.015696 |

Popularity dan MF belum dianalisis per kelompok.

## 6. Leakage check

| Pengecekan | Lokasi | Status |
|---|---|---|
| `check_temporal_split`, `check_no_pair_overlap`, `check_features` (melarang `average_rating`, `rating_number`), `check_relevant_in_candidates`, `check_recommendations` (rekomendasi harus kandidat dan bukan item train), `check_same_candidates`, `check_test_unused`, `run_static_checks` | `src/leakage_check.py` | BRANCH `feature/cp3-leakage-check`. Belum dipanggil di notebook/pipeline mana pun dan belum ada output tersimpan. Tidak mengecek "tepat 10 item unik". |
| Assert protokol: user evaluable ada di train, ≥1 item relevan, item relevan ⊂ kandidat, item relevan ∩ item train = ∅ | `notebooks/protocol_demo.ipynb` sel 13 (output: semua 11.850 lolos) | MAIN |
| Hitung pelanggaran top-10 (panjang 10, unik, bukan item train, ⊂ kandidat) untuk Embedding, 11.850 user dan subset 200 user | `notebooks/semantic_cbf_demo.ipynb`; hasil 0 di `outputs/logs/semantic_cbf_run.json` | MAIN |
| Hitung pelanggaran top-10 untuk Popularity, MF, TF-IDF (subset 200 user) | `notebooks/content_based_tfidf_demo.ipynb` sel 15 `rule_violations` | MAIN, tetapi sel ini **tidak dieksekusi** di notebook yang tersimpan. Hasil subset 200 user ada di `results/sanity_check_log.txt` (0/200 untuk ketiga model). |
| `check_top_k()` untuk TF-IDF dan Embedding pada 11.850 user (hasil 0 pelanggaran) | `src/shared_eval.py`; `notebooks/lexical_vs_semantic_examples.ipynb` bagian 4 | BRANCH `tiffani/cp3-embedding-search` |
| Model hanya di-fit dari train | Tidak ada assert eksplisit. Secara kode, semua `fit()` hanya menerima `train` dan `cand_set`. | `src/*.py` | MAIN |

## 7. Model dan parameter yang sudah diimplementasikan

| Model | Parameter sekarang | Input | Profil user / pelatihan | Skor | Fallback | Status |
|---|---|---|---|---|---|---|
| Popularity | `min_rating=4` | train | — | Jumlah rating ≥ 4 per item di train, hanya item kandidat | — | MAIN (`src/popularity.py`) |
| MF (biased, SGD) | Dipakai di notebook: `n_factors=32, n_epochs=10, learning_rate=0.01, regularization=0.02, min_rating=4, random_state=42`; `item_bias_weight=0.0` (default) | Semua rating train (eksplisit, termasuk 1–3) | Faktor laten + bias user/item, SGD | `item_bias_weight * b_i + q_i · p_u` (global mean dan bias user tidak dipakai saat ranking) | Popularity untuk user yang tidak ada di train | MAIN (`src/matrix_factorization.py`, `notebooks/collaborative_mf_demo.ipynb`) |
| TF-IDF CBF | `stop_words="english", min_df=2, max_df=0.8, sublinear_tf=True, min_rating=4`; `max_features=None`, `ngram_range=(1,1)`, `norm="l2"`, `smooth_idf=True`; vocab 26.550 | `content_text_basic`, 22.753 item kandidat | Rata-rata vektor TF-IDF item rating ≥ 4 di train (tidak dinormalisasi); 54.036 user punya profil | Cosine (baris L2) | Popularity untuk user tanpa profil (191 evaluable users) dan slot dengan skor ≤ 0 | MAIN (`src/content_based.py`, `outputs/configs/tfidf_cbf.json`). Parameter `max_features`/`ngram_range` sebagai argumen kelas: BRANCH `tiffani/cp3-embedding-search` |
| Embedding CBF | `sentence-transformers/all-MiniLM-L6-v2`, dimensi 384, `max_seq_length=256` (default model, tidak bisa diatur), `batch_size=32`, `device="cpu"`, `normalize_embeddings=True`; 8.276 teks terpotong (1.772.380 token) | `content_text_basic`, 22.753 item kandidat; cache `outputs/embeddings/` (gitignored) | Rata-rata embedding item rating ≥ 4 di train, lalu dinormalisasi L2 | Cosine | Sama dengan TF-IDF | MAIN (`src/semantic_embedding.py`, `src/semantic_based.py`, `outputs/configs/semantic_cbf.json`) |
| Hybrid | — | — | — | — | — | BELUM ADA |

## 8. Search space

Semua file `*_search.json` hanya ada di BRANCH `tiffani/cp3-embedding-search`.

**`configs/tfidf_search.json`**: `model: "tfidf_cbf"`, `search: "grid"`, `selection_metric: "ndcg@10 (validation)"`, `seed: 42`.
- fixed: `text_field=content_text_basic`, `stop_words=english`, `sublinear_tf=true`, `max_df=0.8`, `min_rating=4`, `k=10`.
- grid: `max_features ∈ {10000, 20000, null}`, `ngram_range ∈ {[1,1], [1,2]}`, `min_df ∈ {2, 5}`.
- Jumlah kombinasi: 12.

**`configs/embedding_search.json`**: `model: "embedding_cbf"`, `search: "grid"`, `selection_metric: "ndcg@10 (validation)"`, `seed: 42`.
- fixed: `text_field=content_text_basic`, `normalize=true`, `batch_size=32`, `device=cpu`, `min_rating=4`, `k=10`.
- grid: `model_name ∈ {sentence-transformers/all-MiniLM-L6-v2, sentence-transformers/all-mpnet-base-v2}`, `max_seq_length ∈ {256}`.
- Jumlah kombinasi: 2.

| Poin | Nilai | Status |
|---|---|---|
| `configs/mf_search.json` | — | BELUM ADA |
| Config Hybrid | — | BELUM ADA |
| Cara search | Grid (`itertools.product`) lewat `src/run_grid.py` | BRANCH `tiffani/cp3-embedding-search` |
| Aturan model selection | Tertulis sebagai `selection_metric` = NDCG@10 validation. Runner hanya mencatat metrik per kombinasi; **belum ada kode yang memilih kombinasi terbaik**. | BRANCH `tiffani/cp3-embedding-search` |
| Run yang sudah dijalankan | 2 kombinasi TF-IDF (indeks 8 = baseline, indeks 0) | `outputs/logs/experiment_log.csv`, BRANCH `tiffani/cp3-embedding-search` |
| Kombinasi mpnet | Tidak dapat dijalankan dengan `max_seq_length=256` karena `semantic_embedding.py` selalu memakai default model (mpnet: 384); runner berhenti dengan error jika berbeda | BRANCH `tiffani/cp3-embedding-search` |

## 9. Reproducibility

| Poin | Nilai | Sumber | Status |
|---|---|---|---|
| Seed | 42 dipakai di: MF `random_state=42`; pemilihan 3 contoh user TF-IDF (`np.random.default_rng(42)`); subset 200 user (`random.seed(42)`); `seed` di file search; `run_grid.py` men-set `random.seed` dan `np.random.seed`. TF-IDF dan embedding (inference) bersifat deterministik. | file terkait | MAIN; search/runner: BRANCH `tiffani/cp3-embedding-search` |
| Aturan seed dari Chris | — | — | BELUM ADA |
| Penamaan config/output | Konvensi yang dipakai (bukan aturan tertulis): `outputs/configs/<model>.json`, `outputs/metrics/<model>_val.json`, `outputs/logs/<model>_run.json`, `outputs/samples/<model>_examples.md`, `outputs/recs/<model>_val_top10.csv` (gitignored); `run_id = <model>_YYYYMMDD-HHMMSS`. Aturan tertulis dari Chris: BELUM ADA. | `outputs/` | MAIN |
| Experiment log | `outputs/logs/experiment_log.csv`. Kolom: `run_id, timestamp, model, search_file, combo_index, params, commit, dirty, selection_metric, Recall@10, NDCG@10, HitRate@10, n_users, seconds`. Format usulan Tiffani, belum disepakati kelompok. | `src/run_grid.py` `LOG_COLUMNS` | BRANCH `tiffani/cp3-embedding-search` |
| `requirements.txt` | — (README hanya menyebut `pip install numpy pandas scipy scikit-learn jupyter`) | `README.md` | BELUM ADA |
| Versi yang tercatat: TF-IDF | Python 3.11.4, numpy 1.26.4, pandas 2.2.3, scipy 1.10.1, scikit-learn 1.3.0 | `outputs/configs/tfidf_cbf.json` `environment` | MAIN |
| Versi yang tercatat: Embedding (run Lenni) | Python 3.13.7, numpy 2.5.4, pandas 3.1.0, torch 2.15.0+cpu, sentence-transformers 6.2.0 | `outputs/logs/semantic_cbf_run.json` | MAIN |
| Versi yang tercatat: run CP3 Tiffani | Python 3.11.4, numpy 1.24.3, pandas 1.5.3, scipy 1.10.1, scikit-learn 1.3.0, torch 2.15.0+cpu, sentence-transformers 6.2.0, transformers 5.22.2 | `outputs/logs/embedding_cache_run.json`, notebook bagian awal | BRANCH `tiffani/cp3-embedding-search` |

## 10. Hasil validation yang sudah tersimpan

| Model | Recall@10 | NDCG@10 | HitRate@10 | User | File |
|---|---|---|---|---|---|
| TF-IDF CBF | 0.012722345528611938 | 0.007451681070760173 | 0.021772151898734177 | 11.850 (11.659 dengan profil) | `outputs/metrics/tfidf_cbf_val.json` (MAIN) |
| Embedding CBF (MiniLM) | 0.008860041574486844 | 0.005361085730983537 | 0.01569620253164557 | 11.850 (11.659 dengan profil) | `outputs/metrics/semantic_cbf_val.json` (MAIN) |
| TF-IDF vs Embedding (perubahan %) | −30,36% | −28,06% | −27,91% | 11.850 | `outputs/metrics/lexical_vs_semantic_comparison.csv` (MAIN) |
| Per kelompok aktivitas | lihat bagian 5 | | | 11.850 | `outputs/metrics/user_groups_val.json` (BRANCH `tiffani/cp3-embedding-search`) |
| TF-IDF grid indeks 0 (`max_features=10000`) | 0.012937898611253629 | 0.007598949067555292 | 0.02219409282700422 | 11.850 | `outputs/logs/experiment_log.csv` (BRANCH `tiffani/cp3-embedding-search`) |
| Popularity | 0.01359501100582536 | 0.009290692212411591 | 0.031561181434599156 | 11.850 | Tidak ada file di `outputs/metrics/`. Hanya ada di output `notebooks/evaluate_sanity_check.ipynb` (MAIN). |
| MF | 0.0008711182550844998 | 0.00044623202846490634 | tidak dihitung | 11.850 | Tidak ada file di `outputs/metrics/`. Hanya ada di output `notebooks/collaborative_mf_demo.ipynb` (MAIN). TIDAK DAPAT DIPASTIKAN apakah output ini berasal dari kode MF versi sekarang: kode (`item_bias_weight`) dan notebook diubah di commit yang sama (`3d84cf5`). |

Subset 200 user (`results/sanity_check_log.txt`, MAIN): Recall@10 kasar Popularity 0.0108, MF 0.0000, TF-IDF 0.0133. Ini hanya untuk sanity check, bukan evaluasi penuh.

## 11. Direncanakan tetapi BELUM ADA kodenya

- Model Hybrid dan config-nya.
- Bootstrap confidence interval. Hanya disebut di docstring `evaluate_per_user()` di `src/evaluate.py`; tidak ada implementasi.
- `configs/mf_search.json` dan grid MF.
- Menjalankan grid penuh (12 TF-IDF + 2 embedding) dan kode untuk memilih kombinasi terbaik.
- `max_seq_length` yang bisa diatur dan cache per model di `semantic_embedding.py`, yang diperlukan untuk kombinasi mpnet-256.
- `requirements.txt`.
- Aturan seed, penamaan config, dan format experiment log yang disepakati (Chris).
- File metrik tersimpan untuk Popularity dan MF di `outputs/metrics/`, dan HitRate@10 untuk MF.
- Analisis per kelompok untuk Popularity dan MF.
- Pemanggilan `leakage_check.py` di pipeline (fungsinya masih di branch, belum dipakai).
- Evaluasi pada test (sengaja belum ada di CP3).

## 12. Inkonsistensi yang ditemukan

1. **Jumlah evaluable users**: semua model memakai 11.850, sedangkan file resmi `evaluable_users_validation_warm.csv` berisi 11.659. Selisihnya 191 user tanpa rating ≥ 4 di train.
2. **Fungsi evaluasi ada di lima salinan**: `src/evaluate.py` (Diana), `evaluate_at_k` di notebook TF-IDF dan MF, `evaluate_semantic_at_k` di notebook semantic, dan `src/shared_eval.py`. Rumusnya sama. Agregasinya berbeda (jumlah/n vs `np.mean`), sehingga bisa ada selisih tingkat floating point. Besarnya untuk `src/evaluate.py` TIDAK DAPAT DIPASTIKAN karena fungsi itu belum dijalankan pada TF-IDF/Embedding. `shared_eval.py` sudah terbukti sama persis dengan angka tersimpan.
3. **Metrik MF tidak lengkap dan asal-usulnya tidak pasti**: notebook MF tidak menghitung HitRate@10, dan output-nya mungkin berasal dari versi kode sebelum `item_bias_weight` (lihat bagian 10).
4. **Popularity dan MF tidak punya file metrik** di `outputs/metrics/`, berbeda dengan TF-IDF dan Embedding.
5. **Normalisasi profil berbeda**: TF-IDF tidak menormalisasi profil, Embedding menormalisasi L2. Ranking cosine tetap sama.
6. **TF-IDF punya 1 item kandidat dengan vektor nol** (semua katanya terbuang oleh stop words/`min_df`/`max_df`). Item ini tidak pernah muncul di top-10 TF-IDF.
7. **Data latih MF berbeda dengan CBF/Popularity**: MF dilatih dengan semua rating (1–5), sedangkan profil CBF dan Popularity hanya memakai rating ≥ 4. Ini perbedaan desain, bukan bug.
8. **Loader teks berbeda tipis**: Embedding memakai `utf-8-sig`, `drop_duplicates`, dan `strip`. Tidak berpengaruh pada data ini (22.753 teks identik).
9. **`semantic_cbf.json`**: `truncated_texts`/`truncated_tokens` ditulis manual (hardcoded) di notebook, bukan diambil dari hasil run (nilainya ter-reproduksi: 8.276). `relevance_rule` menulis "excluding train-seen items", padahal kode tidak membuangnya secara eksplisit (overlap memang 0). Config ini tidak punya field `seed`.
10. **Lingkungan berbeda antar run tersimpan**: TF-IDF (numpy 1.26, pandas 2.2) vs Embedding (Python 3.13, numpy 2.5, pandas 3.1). Metrik keduanya ter-reproduksi sama di env CP3 Tiffani (selisih ≤ 1,7e-18).
11. **Sel perbandingan dan rule check di `content_based_tfidf_demo.ipynb` (sel 13, 15, 17) tidak dieksekusi** di versi tersimpan, sehingga tabel Popularity/MF/TF-IDF di notebook itu tidak punya output.
12. **Pembulatan NDCG@10 TF-IDF**: nilai tersimpan 0.0074517, dibulatkan menjadi 0.00745, bukan 0.00744.

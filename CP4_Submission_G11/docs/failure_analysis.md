# FinalTest Failure Analysis — Track E

## Scope and counting rules

The final run contains **61,627 pooled missed relevant model–user–item rows** across Popularity, MF, TF-IDF, and MiniLM. These are relevant test items absent from the corresponding model's Top-10 list. The same user–item pair can be missed by multiple models, so the pooled number is not a count of unique relevant pairs.

| Model | Missed relevant pairs | Users with at least one miss |
|---|---:|---:|
| Popularity | 15,280 | 7,877 |
| TF-IDF | 15,430 | 7,908 |
| MF | 15,452 | 7,921 |
| MiniLM | 15,465 | 7,916 |

The uploaded review sheet has **24 rows but only six unique held-out user–item pairs**. Each of those six items appears once for every one of the four models. The sheet includes two unique cases from each activity group. Therefore, the 24 rows are not 24 independent cases, and the sample is not suitable for estimating failure-category prevalence.

## Selected illustrative cases

| Missed relevant item | Activity | Observed recommendation pattern | Cautious interpretation |
|---|---|---|---|
| *Solea* handcrafted wooden guitar capo (B08F2R5KBW) | Low, 3 train interactions | TF-IDF/MiniLM lists emphasize guitar straps, cases, and guitars; MF/Popularity emphasize pedals, tuners, cables, and strings. | Broad guitar-accessory similarity does not ensure retrieval of a specific capo function. A short history may provide limited preference evidence, but this case alone cannot prove that cause. |
| DJ Pro lighting stand and truss T-bar adapter (B011MBAUQY) | Low, 2 train interactions | The four lists mainly contain guitar straps, pedals, cables, and general instrument accessories rather than lighting-support equipment. | Possible category/subdomain mismatch: it is tagged Musical Instruments but functions as stage/DJ lighting support. Sparse history is an additional possible limitation. |
| Electric-guitar wiring harness with pots and selector switch (B0CD6Y8GBV) | Medium, 6 train interactions | TF-IDF and MiniLM return electric-guitar pickups, loaded pickguards, and related guitar components. | The methods retrieve a broad electric-guitar component family but do not distinguish the wiring/control function from pickups and pickguards. |
| 1/4-inch TRS to XLR female adapter (B07MPC2KMR) | Medium, 7 train interactions | TF-IDF returns a TRS-to-XLR male interconnect cable; MiniLM returns XLR/TRS cables and an XLR-to-1/4-inch microphone cable. | Connector vocabulary overlaps, but exact connector gender, direction, and adapter-versus-cable distinction may not be represented precisely enough. |
| Rockville passive DJ/PA speaker (B00H27NJ48) | High, 18 train interactions | Top-10 lists are largely guitar accessories and instrument cables; MF includes an audio interface. The missed speaker is labeled All Electronics. | A sound-reinforcement product may sit across the boundary between the Musical Instruments candidate domain and broader electronics/audio equipment. |

The sixth case, a Neutrik XLR connector-end set (B07KCNPMHC), is omitted from the selected five because it overlaps with the connector-compatibility example.

## Defensible qualitative categories

1. **Broad product-family match without exact function** — capo and guitar wiring harness examples.
2. **Compatibility-attribute distinction** — TRS/XLR adapter example, where gender/direction and adapter-versus-cable details matter.
3. **Catalog taxonomy or subdomain boundary** — DJ lighting support and PA speaker examples.
4. **Popularity exposure concentration** — independently quantified: Popularity produced only 19 unique recommended items from 22,753 candidates; its ten leading items occupied 77,666 of 79,500 recommendation slots (97.69%).

These categories describe the selected examples and observed output patterns. They are not frequency estimates for all 61,627 misses.

## Important interpretation limits

- A missed relevant item means it did not appear in a user's Top-10 list; it may still have ranked lower.
- The review sheet provides titles, store/category labels, train-interaction counts, and Top-10 titles. It does not contain model explanations, score margins, or a verified label for user intent.
- Root-cause descriptions above are **hypotheses based on visible item/recommendation text**, not experimentally confirmed causal explanations.
- An item recommended but not observed as relevant in the test set is not necessarily disliked by the user; absence of a test interaction is not an explicit negative rating.

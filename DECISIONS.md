# Design decisions

## D01 — Dataset selection

**Date:** 2026-12-27 (documented)

**Decision:** Use original photographs from the [Fresh and Rotten Fruits dataset](https://data.mendeley.com/datasets/bdd69gyhv8/1) by Sultana et al. (2022), version 1.

**Alternatives:**

- [Fruits fresh and rotten for classification](https://zenodo.org/records/4788775) (2018) covers three fruit types. The documentation made it harder to distinguish original photos from transformed copies and assess split independence.
- [FruitVision V2](https://data.mendeley.com/datasets/xkbjx8959c/2) (2025) includes a formalin-mixed category outside the sorting task. Its CC BY-NC-ND 4.0 licence also factored into the choice.
- [FruitNet V3](https://data.mendeley.com/datasets/b6fftwbr2v/3) (2022) uses Good, Bad and Mixed labels. Mixed would require an additional labelling rule.

**Rationale:** The dataset covers eight fruit types with expert-assisted labels for the two conditions used by the sorter. The CC BY 4.0 licence permits reuse with attribution. The 3,200 originals fit the planned scale of local CPU experiments. Splitting the originals first allows augmentation to be restricted to training images.

**Evidence:** The [dataset inspection (EXP-003)](experiments.csv) verified [200 originals in each of 16 classes](results/eda/summary.json), consistent with [Table 1 of the dataset paper](https://doi.org/10.1016/j.dib.2022.108552). No models were trained to compare the candidate datasets.

## D02 — Classification scope

**Date:** 2026-12-27

**Decision:** Predict fruit type and visible condition jointly using all 16 classes.

**Alternatives:** Binary fresh/rotten classification or six classes covering apples, bananas and oranges in both conditions.

**Rationale:** Joint labels identify the fruit type and allow the sorter to route fruit by condition. Low confidence triggers manual review (`UNKNOWN`). A technical failure stops sorting (`FAULT`). Neither is a training class.

**Evidence:** The [class counts](results/eda/summary.json) confirm coverage of all 16 labels in the [dataset paper](https://doi.org/10.1016/j.dib.2022.108552). The [majority-class evaluation (EXP-023)](experiments.csv) provides a [baseline for this label set](results/baseline/EXP-023.json). The binary and six-class alternatives remain untested.

## D03 — Freeze a group-aware split

**Date:** 2026-12-28 (documented)

**Decision:** Freeze the [group-stratified split](data/split.csv) before training, with seed 42 and targets of 70% training, 15% validation and 15% test. Retain the lower-numbered file in each [identical pair](data/exclusions.csv). Keep each accepted group intact and use the same assignments for all models.

**Alternatives:**

- Stratification of individual images by class.
- Grouping limited to views confirmed by manual review.
- Stratified group k-fold cross-validation (`StratifiedGroupKFold`).

**Rationale:** Image-level stratification can place photographs of the same fruit in training and evaluation. Manual review alone covers only a subset of likely matches. Complete linkage limits chains of weak associations by requiring every pair between two groups to meet the [automatic merge criteria](results/eda/README.md#grouping-and-checks). Each pair needs at least 15 geometric SIFT inliers and mutual DINOv2 top-10 support. Both Jujube classes are excluded from automatic merging because [SIFT can match stains on the paper](results/eda/inliers.jpg).

Stratified group k-fold cross-validation could provide a more robust estimate of performance variability while preserving group integrity. A fixed group-aware split is currently preferred to limit CPU training costs and simplify comparisons between transfer learning strategies. Cross-validation remains an optional extension if computational resources permit.

**Evidence:** Of [322 proposed merges](results/eda/README.md#grouping-and-checks), 279 were eligible for the random check. Manual review confirmed all 28 sampled merges. The [final allocation (EXP-022)](experiments.csv) applied 190 automatic merges to 2,797 reviewed groups. The [2,607 resulting groups](results/eda/README.md#frozen-assignment) and all file digests are disjoint across partitions.

**Limitations:** Complete linkage can miss shared specimens in partially overlapping scenes. A [cross-partition audit](results/eda/README.md#frozen-assignment) prompted additional visual review. Without verified specimen IDs, [residual leakage](results/eda/README.md#residual-leakage-risk) remains possible.

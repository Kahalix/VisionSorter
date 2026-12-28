# Design decisions

## D01 — Dataset selection

**Date:** 2026-12-27 (documented)

**Decision:** Use original photographs from the [Fresh and Rotten Fruits dataset](https://data.mendeley.com/datasets/bdd69gyhv8/1) by Sultana et al. (2022), version 1.

**Alternatives:**

- [Fruits fresh and rotten for classification](https://zenodo.org/records/4788775) (2018) covers three fruit types. The documentation made it harder to distinguish original photos from transformed copies and assess split independence.
- [FruitVision V2](https://data.mendeley.com/datasets/xkbjx8959c/2) (2025) includes a formalin-mixed category outside the sorting task. Its CC BY-NC-ND 4.0 licence also factored into the choice.
- [FruitNet V3](https://data.mendeley.com/datasets/b6fftwbr2v/3) (2022) uses Good, Bad and Mixed labels. Mixed would require an additional labelling rule.

**Rationale:** Sultana et al. document image collection and expert-assisted labelling across eight fruit types. The fresh and rotten labels match the sorter, and the CC BY 4.0 licence suits the project. The authors report 3,200 originals, 200 per class. We expect this scale to be manageable on CPU. Using originals lets us split the data before augmenting training images.

**Reference:** [Dataset publication, Table 1](https://doi.org/10.1016/j.dib.2022.108552)

**Experiment:** No cross-dataset training comparison. The image audit is pending.

## D02 — Classification scope

**Date:** 2026-12-27

**Decision:** Use all 16 classes to predict fruit type and visible condition together.

**Alternatives:** Binary fresh/rotten classification or six classes covering apples, bananas and oranges in both conditions.

**Rationale:** The classifier can cover all eight fruit types even if conveyor trials use fewer. The sorting policy routes accepted predictions by condition. Low confidence yields `UNKNOWN` for manual review. A technical failure yields `FAULT` without a bin assignment. Neither is a training class.

**Reference:** [Dataset publication](https://doi.org/10.1016/j.dib.2022.108552)

**Experiment:** Pending.

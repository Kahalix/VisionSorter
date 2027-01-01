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

**Decision:** Use one classification head for all 16 fruit type and condition labels. `UNKNOWN` and `FAULT` are operational outcomes.

**Alternatives:** Binary Fresh/Rotten classification or six classes covering apples, bananas and oranges in both conditions.

**Rationale:** Binary labels suffice for sorting by condition under POL1 but omit species. Restricting classification to the three species planned for initial mechanical trials would leave 1,200 of 3,200 original photos before duplicate removal. A single head matches the full dataset’s joint labels, simplifying training and yielding both species and condition from one prediction.

**Evidence:** The [class counts](results/eda/summary.json) confirm the [published figure](https://doi.org/10.1016/j.dib.2022.108552) of 200 originals per class. The [evaluation](results/evaluation/EXP-049/metrics.csv) reports species and condition separately for the models and the [majority baseline](results/baseline/EXP-023.json) ([EXP-023](experiments.csv)). The binary and six-class alternatives were not tested.

## D03 — Freeze a group-aware split

**Date:** 2026-12-28 (documented)

**Decision:** Freeze the [group-stratified split](data/split.csv) before training, with seed 42 and targets of 70% training, 15% validation and 15% test. Retain the lower-numbered file in each [identical pair](data/exclusions.csv). Keep each accepted group intact and use the same assignments for all models.

**Alternatives:**

- Stratification of individual images by class.
- Grouping limited to views confirmed by manual inspection.
- Stratified group k-fold cross-validation (`StratifiedGroupKFold`).

**Rationale:** Image-level stratification can place photographs of the same fruit in training and evaluation. Manual inspection alone covers only a subset of likely matches. Complete linkage limits chains of weak associations by requiring every pair between two groups to meet the [automatic merge criteria](results/eda/README.md#grouping-and-checks). Each pair needs at least 15 geometric SIFT inliers and mutual DINOv2 top-10 support. Both Jujube classes are excluded from automatic merging because [SIFT can match stains on the paper](results/eda/inliers.jpg).

A fixed split simplifies comparisons and limits CPU training costs, though group cross-validation could better estimate variability. The 70/15/15 split keeps most images for training while reserving about 30 per class each for validation and testing.

**Evidence:** Of [322 proposed merges](results/eda/README.md#grouping-and-checks), 279 were eligible for the random check. Manual inspection confirmed all 28 sampled merges. The [final allocation (EXP-022)](experiments.csv) applied 190 automatic merges to 2,797 reviewed groups. The [2,607 resulting groups](results/eda/README.md#frozen-assignment) and all file digests are disjoint across partitions.

**Limitations:** Complete linkage can miss shared specimens in partially overlapping scenes. A [cross-partition audit](results/eda/README.md#frozen-assignment) prompted additional manual inspection. Without verified specimen IDs, [residual leakage](results/eda/README.md#residual-leakage-risk) remains possible.

## D04 — Use batches of 16 for the CPU comparison

**Date:** 2026-12-30

**Decision:** Use batches of 16 for the frozen-feature runs. The pilots held four PyTorch threads and `num_workers=0` fixed throughout the batch-size comparison.

**Alternatives:** The CPU pilots tested batch sizes of 8, 16 and 32.

**Rationale:** A batch of 16 improved throughput over 8 with a modest increase in memory use. Increasing the batch from 16 to 32 saved about 1.2% per image while halving the number of optimizer updates per epoch from 140 to 70.

**Evidence:** The [CPU pilots](results/training/) processed the same 128 training images after 32 warm-up images, in both ascending and descending batch-size order. Batches of 8, 16 and 32 averaged 71.00, 68.18 and 67.36 ms per image. Peak RSS reached 518.2, 533.3 and 554.6 MiB respectively. The [first run with 16](results/training/EXP-026.json) and its [repeat](results/training/EXP-029.json) measured about 93% of elapsed time in data loading and preprocessing.

**Limitations:** The pilots used uncached inputs and measured no validation quality. Full runs cache resized RGB images in RAM and apply any random transforms on each access.

## D05 — Select the training input strategy and checkpoint criterion

**Date:** 2026-12-30

**Decision:** Use deterministic preprocessing (A) as the reference for fine-tuning. Select checkpoints by validation macro-F1 across all 16 labels, breaking ties by lower validation loss and then earlier epoch.

**Alternatives:** With frozen features, compare A, random quarter turns (B1) and quarter turns plus brightness and contrast jitter (B2). Compare the best checkpoint with the final epoch.

**Rationale:** A achieved the highest initial validation macro-F1. Keeping its preprocessing fixed for C isolates the effect of fine-tuning. Macro-F1 weights all 16 classes equally. Selecting the best validation epoch guards against declining validation performance even as training loss falls.

**Evidence:** With seed 42, [A](results/training/EXP-032/history.csv) reached 0.9854, [quarter turns](results/training/EXP-033/history.csv) 0.9792 and [quarter turns plus brightness and contrast jitter](results/training/EXP-035/history.csv) 0.9728. Each peaked at epoch 5 and stopped at epoch 8 after three epochs without improvement. Keeping the last weights would have reduced A to 0.9770 despite a lower training loss.

**Limitations:** The differences amount to three and six additional validation errors relative to A on 479 photos. A single seed and one split cannot establish whether the ranking holds for new specimens or camera images.

## D06 — Compare transfer strategies across training seeds

**Date:** 2026-12-30

**Decision:** Select C with the [median validation checkpoint](models/EXP-037/metadata.json), seed 42, [epoch 7](results/training/EXP-037/curves.png), preprocessing A. The median limits selection of a favorable seed. Each run uses the epoch selection rule in D05. Rank strategies by mean validation macro-F1 across seeds 42, 123 and 2026, then lower sample SD and shorter mean runtime in case of ties. Within the selected strategy, use the median macro-F1 run, breaking ties by lower validation loss and then lower seed.

**Alternatives:** Keep the feature extractor frozen (A, B1, B2) or fine-tune its final three modules (C). A and C share the same preprocessing, isolating the effect of fine-tuning.

**Rationale:** C achieved the highest mean validation macro-F1. The last two 96-channel residual blocks and final projection can adapt high-level features while earlier blocks stay fixed. AdamW uses 0.0001 for these modules and 0.001 for the classifier. BatchNorm affine parameters in the tail are trainable while running statistics stay fixed. The architecture at inference is unchanged.

**Evidence:** The [three-seed results](results/evaluation/EXP-046/strategies.csv) put C ahead of A by 0.00207 mean macro-F1 with similar variability. C took about 11% longer per run. Its net gain of three correct classifications came from seed 2026 alone. [Paired results](results/evaluation/EXP-046/paired.csv) show lower scores with quarter turns and no consistent gain from photometric jitter on this split with frozen features.

**Limitations:** Three seeds give limited evidence for a small advantage and cannot establish generalization to camera images.

## D07 — Freeze the PyTorch FP32 rejection threshold

**Date:** 2026-12-30

**Decision:** For C, use the [approved threshold](models/EXP-037/metadata.json) of 0.8977590203285217. Reject only when `confidence < threshold`, accepting equality. Confidence is the maximum Softmax score. On validation alone, maximize accepted 16-class accuracy at ≥90% coverage, breaking ties by higher coverage and then lower threshold.

**Alternatives:** Accept all predictions or apply a threshold at any distinct validation score or at 1.

**Rationale:** The 90% coverage target limits manual review to 10% of known validation images while allowing uncertain predictions to be rejected. The selection criterion penalizes species errors even when the predicted Fresh/Rotten condition sends the fruit to the correct bin under POL1.

**Evidence:** In the [validation sweep](results/evaluation/README.md#confidence-threshold-selection), 16-class accuracy was 98.54% overall and 99.56% among accepted predictions (457/459), with 95.82% coverage and 20/479 UNKNOWN. Correct condition decisions totalled 457/459 at the approved threshold and 465/467 at [0.7583048343658447](results/evaluation/EXP-047/thresholds.csv). Both left two condition errors. The lower threshold saved eight reviews but accepted two additional species errors.

**Limitations:** The coverage target is an engineering choice requiring evaluation on the physical sorter. Both condition errors scored above 0.99. Maximum Softmax scores are uncalibrated and cannot guarantee rejection of unfamiliar objects.

## D08 — Retain model C after the generalization study

**Date:** 2027-01-01

**Decision:** Retain C with the D06 checkpoint, D07 threshold, full frames and all 16 classes.

**Alternatives:** The experiments compared C with scale and translation augmentation during training (D) and tested center cropping at inference with C. Excluding both Jujube classes was also considered, either during inference or by retraining the model on the remaining 14 classes. Neither approach was tested.

**Rationale:** Changing only the threshold for C reproduced the aggregate rejection rates observed for D. This provides insufficient evidence that augmentation improved generalization. Tight crops can truncate larger fruit. Removing Jujube would narrow the classification task without establishing whether the underlying generalization problem had been resolved.

**Evidence:** [Paired validation](results/evaluation/EXP-055/statistics.csv) slightly favored C. Both models classified the condition correctly in only 2/9 labelled phone images. At the [common diagnostic threshold](results/evaluation/README.md#scale-augmentation) of 0.9905145168304443, both had a false rejection rate of 7/12 and an unknown rejection rate of 22/32. [Center cropping](results/evaluation/README.md#center-cropping) improved apple species recognition without establishing reliable condition assessment.

**Limitations:** Equal aggregate rates do not imply equivalent models. Generalization requires independent evaluation on new specimens. Performance on the physical sorter remains unverified. Initial mechanical trials are planned for apples, bananas and oranges.

## D09 — Select MobileNetV3 Small for edge deployment

**Date:** 2027-01-01 (documented retrospectively)

**Decision:** Use MobileNetV3 Small with pretrained ImageNet weights from torchvision for transfer learning and replace the final linear layer with a 16-class output. Plan ONNX export and evaluate INT8 quantization for CPU inference on the Raspberry Pi 3 Model B+.

**Alternatives:** MobileNetV2 and MobileNetV3 Large were considered when documenting this decision. Neither was trained or benchmarked in this project.

**Rationale:** The Raspberry Pi’s CPU and memory constraints favor lower computation and fewer parameters over potential accuracy gains from larger models. For the original ImageNet models before classifier replacement, [torchvision](https://docs.pytorch.org/vision/stable/models.html) lists 2.5M parameters and 0.06 GFLOPs for MobileNetV3 Small, 3.5M and 0.30 for MobileNetV2, and 5.5M and 0.22 for MobileNetV3 Large.

**Evidence:** The [training history](results/training/EXP-037/history.csv) and [FP32 test results](results/evaluation/EXP-049/metrics.csv) demonstrate feasibility on the PC with the [adapted classifier](ml/train.py).

**Limitations:** No experimental comparison of architectures was performed. Inference latency and memory use on the Raspberry Pi and the impact of quantization remain unmeasured.

## D10 — Preserve the full image and aspect ratio

**Date:** 2026-12-29 (image geometry approved, documented retrospectively on 2027-01-01)

**Decision:** Apply EXIF orientation correction, convert to RGB and fit the full frame within 224 × 224 pixels using bilinear interpolation. Center the image with gray padding in RGB (128, 128, 128). Place any odd extra pixel on the right or bottom. Scale pixels to [0, 1] and apply ImageNet normalization.

**Alternatives:** Resize directly to a square or resize and center-crop.

**Rationale:** Preserving proportions avoids distorting elongated fruit such as bananas. The full frame retains edges and visible damage that cropping could remove. Fixed gray padding (RGB 128) fills margins deterministically without duplicating image content. Consistent inputs support future PyTorch and ONNX comparisons.

**Evidence:** The [preprocessing implementation](ml/data/dataset.py) matches the [reference model metadata](models/EXP-037/metadata.json). The later [crop diagnostic (EXP-051)](results/evaluation/README.md#center-cropping) showed that tight crops cut off parts of bananas and carrots.

**Limitations:** The full frame retains background and can leave small objects with few pixels. Cropping changes scale and background together, so its effects cannot be attributed to background alone. Camera position and a possible fixed region of interest require evaluation on the physical sorter.

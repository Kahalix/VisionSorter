# Model evaluation

**MobileNetV3 Small C remains the FP32 reference.** It classified 473 of 479 public test images correctly. On a separate phone sample it identified the fruit species in only 3 of 12 views and accepted 21 of 32 unfamiliar images. The public test alone therefore gives a poor estimate of performance under new imaging conditions.

## Evaluation protocol

The [grouped split](../eda/README.md#frozen-assignment) assigns 2,235 original images to training, 479 to validation and 479 to testing. All views in a group stay together. The [manifest](../../data/split.csv) fixes the assignments and file hashes. Training used ImageNet V1 initialization. Validation determined the training strategy, checkpoint and confidence threshold before the neural networks were evaluated on the public test.

Preprocessing A corrects EXIF orientation, converts to RGB, fits the whole frame inside 224 × 224 pixels using bilinear interpolation, centers it on gray padding (128 per channel) and applies ImageNet normalization. Validation, test and full-frame phone evaluation use A without augmentation.

Each of the 16 classes combines one of eight fruit species with Fresh or Rotten. Species and condition scores use the corresponding parts of the top-1 predicted class. Top-2 scores come from the full 16-class Softmax. Accuracy measures exact matches against the reference label. Macro-F1 averages class F1 scores with equal weight, using zero for undefined scores. The [majority baseline](../baseline/EXP-023.json) predicts FreshApple, the lowest class index among the 15 classes tied for the largest training count.

## Training strategy comparison

Each strategy used seeds 42, 123 and 2026 on the same split. AdamW trained the classifier at 0.001 with a batch size of 16. C also trained the last three feature modules at 0.0001 with fixed BatchNorm statistics. The best epoch maximized validation macro-F1, with ties resolved by lower validation loss and then earlier epoch. Training stopped after three epochs without improvement, up to 12 epochs.

| Strategy | Training inputs and trainable layers | Validation macro-F1, mean ± sample SD | Mean accuracy |
|---|---|---:|---:|
| A | Full frame, classifier only | 0.983329 ± 0.002103 | 98.33% |
| B1 | A with random quarter turns | 0.977111 ± 0.002040 | 97.70% |
| B2 | B1 with brightness and contrast factors of 0.95–1.05 | 0.974955 ± 0.002088 | 97.49% |
| C | A with fine-tuning of `features[10:]` | 0.985397 ± 0.002123 | 98.54% |

The [strategy comparison](EXP-046/strategies.csv) ranks mean validation macro-F1 first, then lower sample SD and shorter mean runtime. C exceeded A by 0.00207 and took about 11% longer. The [paired results](EXP-046/paired.csv) show identical accuracy for two seeds. All three additional correct predictions came from seed 2026. Neither augmentation improved the mean with frozen features on this split.

The median macro-F1 run represents the selected strategy, with lower validation loss and then lower seed breaking ties. For C this selects [seed 42, epoch 7](../../models/EXP-037/metadata.json). The [training curves](../training/EXP-037/curves.png), [individual runs](EXP-046/runs.csv) and [validation errors](EXP-046/errors.csv) show the variation behind the means.

![Validation macro-F1 across three training seeds](EXP-046/comparison.png)

## Confidence threshold selection

The approved threshold for C is **0.8977590203285217**. The [validation sweep](EXP-047/thresholds.csv) evaluated zero and all 376 distinct maximum Softmax scores, including 1. The accepted set changes only when the threshold crosses an observed score. A fixed step of 0.01 could skip some sets.

Of 377 thresholds, 49 met the project target of at least 90% coverage. Selection maximized 16-class accuracy among accepted predictions, then coverage, then preferred the lower threshold. Coverage is the number accepted divided by the number of valid predictions. Selective accuracy is the number correct among those accepted.

| Threshold | Accepted of 479 | Correct class / accepted | Correct condition / accepted | UNKNOWN | Rotten → Fresh | Fresh → Rotten |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 479 | 472/479 | 476/479 | 0 | 2 | 1 |
| 0.7583048343658447 | 467 | 463/467 | 465/467 | 12 | 1 | 1 |
| **0.8977590203285217** | **459** | **457/459** | **457/459** | **20** | **1** | **1** |
| 0.9872229099273682 | 432 | 430/432 | 430/432 | 47 | 1 | 1 |
| 0.9979963898658752 | 383 | 383/383 | 383/383 | 96 | 0 | 0 |

FreshApple (71) had the 21st lowest score in the [validation predictions](EXP-047/predictions.csv). Its exact score sets the boundary. Equality is accepted. Rounding to 0.898 would reject this image. The digits preserve the boundary decision and carry no claim of statistical precision.

Before rejection, accuracy was 472/479 (98.54%). The threshold rejected 15 correct and five incorrect predictions, giving 95.82% coverage and 99.56% selective accuracy. Correct automatic condition decisions accounted for 457/479 (95.41%). The lower threshold near 0.7583 would save eight manual reviews with the same two condition errors but two more species errors. Removing all observed errors would require at least 96 reviews.

![Validation score distributions, coverage and selective accuracy](EXP-047/confidence.png)

The two remaining condition errors, RottenGrape (180) and FreshApple (6), both scored above 0.99. Manual inspection found no clear spoilage cues in the grape image. Damage could be subtle or hidden in a single RGB view.

## Test results

The comparison was fixed before neural test inference. [A, epoch 5](../../models/EXP-032/metadata.json) matches C on seed 42 and preprocessing A. B1 and B2 were evaluated only on validation. The [validation check](EXP-048/metrics.csv) and [test evaluation](EXP-049/metrics.csv) use the same class order and metrics before any rejection.

| Model | Validation accuracy | Validation macro-F1 | Test correct | Test accuracy | Test macro-F1 | Test top-2 |
|---|---:|---:|---:|---:|---:|---:|
| Majority | 6.26% | 0.007367 | 30/479 | 6.26% | 0.007367 | — |
| A | 98.54% | 0.985414 | 473/479 | 98.75% | 0.987494 | 478/479 |
| C | 98.54% | 0.985445 | 473/479 | 98.75% | 0.987495 | 479/479 |

Both networks classified 469 images correctly and missed two in common. Each correctly classified four images missed by the other. Fine-tuning showed no advantage in test accuracy. For C the reference label ranked second in all six top-1 errors, giving 100% top-2 accuracy. Species accuracy was 475/479 (99.16%) and condition accuracy was 476/479 (99.37%).

The [per-class report](EXP-049/classes.csv) gives precision, recall, F1 and support for C. The [test predictions](EXP-049/predictions.csv) retain both classes and scores even for rejected images. The [run summary](EXP-049/summary.json) records the manifest and checkpoint hashes.

![Test confusion matrices for A and C before rejection](EXP-049/confusion.png)

## Sorting decisions

The [confidence-based sorting policy (POL1)](../../vision/policy.py) applies only to C in the public test. A maximum Softmax score strictly below the threshold sends the image to manual review (UNKNOWN, bin B). Accepted Fresh predictions go to A (OK) and Rotten predictions to C (BAD). A technical failure (FAULT) has no target bin.

![Reference condition versus top-1 condition and final routing decision](EXP-049/decisions.png)

Coverage was 465/479 (97.08%). The 14/479 images sent to manual review (2.92%) included nine correct predictions and five of the six errors. Two of three condition errors were rejected, including the sole Rotten → Fresh error. The only accepted error was FreshOrange (64), predicted as RottenGuava with a score of 96.82%.

Both 16-class and condition accuracy among accepted predictions were 464/465 (99.78%). Correct automatic condition decisions accounted for 464/479 (96.87%) of all images. There were no technical failures. These counts describe predicted routes. Physical sorting has yet to be measured.

## Error analysis

The [ten cases and observations](../error_analysis/EXP-049/cases.csv) include all six top-1 errors in descending score order, followed by the four least confident correct predictions. Ties use ascending relative paths. Manual inspection suggests possible visual ambiguities without establishing the model's reasoning or errors in the reference labels.

| Case | Reference image | Observation |
|---|---|---|
| 1 | FreshOrange (64) | Greenish-yellow wrinkled skin and deep shadow resemble a guava. |
| 2 | FreshJujube (196) | Local discoloration near an indentation and uneven light complicate condition assessment. |
| 3 | RottenBanana (22) | Dark spots coexist with yellow peel. Manual review prevented a Fresh routing decision. |
| 4 | RottenPomegranate (89) | Red skin, round shape and damage resemble a spoiled apple. Both leading classes indicate Rotten. |
| 5 | RottenGuava (187) | The round shape and reddish-yellow patches resemble an apple. |
| 6 | RottenApple (110) | Dark damage near the stem and red skin resemble a pomegranate. The two close scores both indicate Rotten. |
| 7 | RottenPomegranate (70) | The crown is visible despite damage and discoloration. The correct prediction went to manual review. |
| 8 | FreshGrape (130) | Few grapes, exposed parts of the bunch and shadows complicate inspection. |
| 9 | FreshPomegranate (19) | Uniform red coloring and few distinctive features increase similarity to an apple. |
| 10 | FreshApple (26) | Overlapping apples obscure their shapes. Red areas resemble pomegranates. |

[Images 1–5](../error_analysis/EXP-049/cases-1.png) · [Images 6–10](../error_analysis/EXP-049/cases-2.png). Photographs by Nusrat Sultana, Musfika Jahan and Mohammad Shorif Uddin (2022), [dataset v1](https://data.mendeley.com/datasets/bdd69gyhv8/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images were oriented, resized, arranged and annotated.

## Generalization to phone images

A separate home session captured 44 full-frame views of 18 specimens with a Samsung Galaxy S21 Ultra, directional lighting and pale baking paper. Reference labels were assigned manually before inference. The known set comprised nine views of three apples and three views of one banana. The banana had an ambiguous condition label. Its three views counted toward species accuracy, rejection rates and bin counts. Only the apples had complete reference labels.

C identified the species in 3/12 views, all of the banana. Among the nine apple views, the condition was correct in 2/9 and the full class in 0/9. One automatic condition decision was correct and four were wrong. Damage on `apple_03` was hidden in one view. Across the session, 40/44 top-1 predictions were Jujube, including all nine apple views. No Jujube was present.

## Out-of-distribution evaluation

The out-of-distribution (OOD) set comprised 32 images of 14 specimens. Mandarins counted as OOD despite their visual similarity to oranges. Eggs contributed nine images, so their rejection rate has a large influence on the overall result.

The false rejection rate (FRR) counts known images sent to B. The unknown rejection rate (URR) counts OOD images sent to B. Each denominator includes only valid predictions in that group. For OOD, either A or C is a false acceptance. The [session summary](EXP-050/summary.json) reuses the full public test as a separate control.

| Group | Groups or specimens | Bin A | Bin B | Bin C | Rejection | FAULT |
|---|---|---:|---:|---:|---:|---:|
| Public known | 416 groups | 231 | 14 | 234 | FRR 14/479 (2.92%) | 0 |
| Phone known | 4 specimens | 3 | 5 | 4 | FRR 5/12 (41.67%) | 0 |
| Phone OOD | 14 specimens | 9 | 11 | 12 | URR 11/32 (34.38%) | 0 |

The [individual predictions](EXP-050/ood.csv) include a lemon accepted as FreshJujube with a score of 0.999993. Maximum Softmax is uncalibrated. A high score guarantees neither a correct classification nor membership in a known class.

## Exploratory experiments

### Center cropping

The [crop comparison](EXP-051/metrics.csv) retained 100%, 80%, 60%, 50% or 40% of each image dimension before preprocessing. At 40%, Jujube predictions fell to 11/44 and apple species hits rose to 6/9. At 50%, all three accepted apple condition decisions were wrong. Tight crops cut off parts of bananas and carrots. The [per-image results](EXP-051/predictions.csv) reflect simultaneous changes in scale, background and composition. They cannot establish a causal effect of the background alone.

### Scale augmentation

[Variant D](../training/EXP-054/summary.json) used C's fine-tuning settings and the same three seeds. With probability 0.5, the training transform shrank the entire resized photo by a linear factor sampled uniformly from 0.65 to 1.00. Bilinear resizing and shifts of up to 10% per axis kept the full frame inside its original rectangle. Gray margins (RGB 128) filled the remaining space. This reduces the fruit's scale at the network input without adding natural background.

[Paired validation](EXP-055/statistics.csv) gave mean macro-F1 of 0.984716 for D versus 0.985397 for C. The [median D run](EXP-055/runs.csv) used seed 2026 and epoch 8. The same [validation procedure](EXP-055/summary.json) selected 0.9905145168304443 for D, accepting 446/479 images with 445/446 correct.

The following diagnostic applies the two previously selected thresholds to saved [C scores](EXP-050/ood.csv) and [D scores](EXP-056/ood.csv) on the same full frames. No threshold was fitted to these photos.

| Model | Threshold | Known FRR | OOD URR |
|---|---:|---:|---:|
| C, approved | 0.8977590203285217 | 5/12 (41.67%) | 11/32 (34.38%) |
| C, diagnostic only | 0.9905145168304443 | 7/12 (58.33%) | 22/32 (68.75%) |
| D, experimental | 0.9905145168304443 | 7/12 (58.33%) | 22/32 (68.75%) |

At the common threshold both aggregate rates matched, but rejection decisions differed on two OOD images and top-1 classes differed on nine of the 44 images. Equal rates do not establish model equivalence. The higher URR at D's own threshold came with higher FRR. Changing C's threshold alone reproduced these aggregate rates.

The [phone comparison](EXP-056/metrics.csv) showed unchanged species, condition and full-class accuracy. D made one correct and two wrong automatic apple condition decisions and predicted Jujube in 36/44 views. Each model accepted ten OOD images with scores ≥ 0.99. The evidence supports [retaining C](../../DECISIONS.md) with its approved threshold.

## Limitations

Validation served both model and threshold selection, so its estimates can be optimistic. Three seeds give limited evidence about training variability. The public test covers a single split with [residual similarity risk](../eda/README.md#residual-leakage-risk). Zero accepted Rotten → Fresh errors on that split cannot guarantee future performance.

Multiple views of one specimen are correlated. The phone set covers only two known species in one session. It motivated both exploratory studies, and the representative checkpoints used different seeds. Independent specimens under the intended camera, lighting and framing are needed to assess generalization.

## Reproducing the evaluation

On PC, use the [project environment and original images](../../README.md#inspect-the-originals-on-pc). The [experiment log](../../experiments.csv) links runs to results. Historical weights and private phone images are excluded from the published repository.

- **Training and selection.** Run `python -m ml.train --batch-size 16 --threads 4 --variant C --seed 42` for a new C run. Training writes `models/<ID>/best.pth` and `metadata.json` with the weight digest, class order and input settings. Retraining can produce different weights. The original comparison via `python -m ml.compare` requires all 12 completed A/B1/B2/C run IDs, checkpoints and histories.
- **Threshold.** Run `python -m ml.threshold --checkpoint ID` with a completed training ID. This analyzes validation only. After approval, record the exact `threshold`, validation run ID in `threshold_source`, `policy` and `reject_if` in the matching metadata following the [reference configuration](../../models/EXP-037/metadata.json). The script leaves approved metadata unchanged.
- **Frozen comparison.** With the matching A and C weights, `python -m ml.final_eval --split validation` checks the [validation results](EXP-048/summary.json). Reserve `--split test` for the fixed final comparison.
- **Archived results.** Run `python -m ml.ood report results/evaluation/EXP-050/ood.csv` without images or weights. The same command accepts `results/evaluation/EXP-056/ood.csv`. CPU pilots, center cropping and D are documented historical studies. Their complete execution scripts are outside the public code.
- **New session.** Use a separate directory outside the repository with JPEG or PNG files such as `known/FreshApple/apple_01_01.jpg`, `known/banana/banana_01_01.jpg` (species only) and `ood/fresh_lemon/fresh_lemon_01_01.jpg`. The two numbers identify specimen and view. Run `python -m ml.ood --data-dir DIR inspect`, check labels, then use the same prefix with `freeze --source "session description"` and finally `run --sha256 HASH` with the printed digest and approved weights. Keep the manifest and files together for device comparisons. The public control remains separate.

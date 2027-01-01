# Exploratory analysis of original fruit images

**Frozen split** · [2,235 training, 479 validation and 479 test images](../../data/split.csv) in 2,607 groups. [Seven redundant copies](../../data/exclusions.csv) were excluded. The split keeps related views together to reduce [leakage risk](#residual-leakage-risk).

## Source and evaluation protocol

Photos by Nusrat Sultana, Musfika Jahan and Mohammad Shorif Uddin (2022), [Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality, v1](https://data.mendeley.com/datasets/bdd69gyhv8/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Examples were resized, arranged, labeled and re-encoded. The original files were left unchanged.

Class labels are public. The release and [source paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9469664/) provide no reproducible train/validation/test assignment, designated test labels, official evaluation protocol or specimen IDs. The paper reports 2,560 training images without identifying them. Its 512 × 512 description differs from the stored dimensions. Recorded dates extend beyond March 16–31, 2022 and the model fields do not corroborate the stated Nikon D5600. Editing or unreliable metadata could affect both fields.

[Amin et al. (2023), Dataset 3, Figures 8–9 and Table 3](https://www.mdpi.com/2076-3417/13/14/8087) report **99.3% accuracy** with fine-tuned AlexNet across 16 classes. They describe 80/10/10 and random selection of 100 images per class, yet report 12,335 training and 1,600 test images. The training count equals the number of supplied augmentations. Their references to Dataset 3 differ between sections. Exact file identity, assignment of derived images and test membership remain unclear. Leakage cannot be established or excluded. Different sample counts and unknown test membership prevent direct comparison with results on the frozen split.

## Class balance and image quality

All 3,200 original JPEGs decoded successfully in RGB. The [inspection summary](summary.json) covers only original images and excludes the supplied augmentations.

| Fruit | Fresh | Rotten | Total |
|---|---:|---:|---:|
| Apple | 200 | 200 | 400 |
| Banana | 200 | 200 | 400 |
| Grape | 200 | 200 | 400 |
| Guava | 200 | 200 | 400 |
| Jujube | 200 | 200 | 400 |
| Orange | 200 | 200 | 400 |
| Pomegranate | 200 | 200 | 400 |
| Strawberry | 200 | 200 | 400 |
| **Total** | **1,600** | **1,600** | **3,200** |

Each class accounts for 6.25% of the originals. The number of independent specimens is unknown.

![First filename in each class in lexical order](classes.jpg)

The images have 2,693 distinct width and height combinations. Width ranges from 251 to 4,160 px and height from 301 to 4,160 px. Width divided by height ranges from 0.382 to 2.519 (median 1.066). File sizes range from 21,693 to 6,427,412 bytes (median 761,310). Stretching every image to a square could distort shape. Some frames show several fruits. The planned single-fruit OV3660 setup may differ in background, light, angle, scale and JPEG compression. Independent camera trials are needed to assess these differences.

![Stored dimensions and aspect ratios](dimensions.png)

## Leakage review

The initial screening covered all 5,118,400 unordered pairs. Each flagged pair appears under its first matching criterion.

| First match | Pairs | Across classes | Across Fresh/Rotten |
|---|---:|---:|---:|
| File SHA-256 | 7 | 0 | 0 |
| Same dimensions and decoded RGB SHA-256, different files | 0 | 0 | 0 |
| Perceptual distance up to 6 | 177 | 16 | 10 |
| Shared nonempty EXIF ImageUniqueID beyond distance 6 | 15 | 0 | 0 |

All exact copies are in FreshOrange. The filename numbers are 62/167, 63/168, 27/77, 65/78, 66/79, 74/87 and 75/88. There are 3,193 distinct files and as many distinct decoded images. The pixel check catches metadata-only differences. All source files remain on disk. The split excludes the higher number in each identical pair.

The 64-bit perceptual hash (pHash) compares the lowest 8 × 8 orthonormal DCT coefficients of a 32 × 32 grayscale thumbnail to their median. Pairs with a Hamming distance of six bits or less qualified for manual inspection. The cutoff has no calibrated error rate. The 16 cross-class matches showed similar silhouettes and plain backgrounds without clear evidence of conflicting labels.

![Read each row as two pairs. The right caption in each pair gives Hamming distance.](pairs.jpg)

RottenPomegranate 125 and 126 show a matching damaged area and stem two seconds apart, with equal perceptual hashes and different pixels. FreshBanana 21 and 26 show similar marks and arrangement. Both pairs share their respective group IDs. A crop can also push a likely match beyond the cutoff.

## Capture evidence

Filenames use class names and counters from 1 to 200. Neither the counters nor capture times identify individual fruit. Of 3,000 images with EXIF, 2,999 had parseable capture times. Within each class and camera model, 1,157 of 2,969 consecutive gaps were at most five seconds. In FreshGrape alone, 37 images share one timestamp.

Among 1,750 images with an EXIF ImageUniqueID, 20 pairs shared an ID. Two were identical files and three more met the pHash cutoff. Together, pHash and EXIF flagged 192 nonidentical pairs.

![Aligned orange views, strawberry crops and an apple counterexample](series.jpg)

Each column pairs a view in the first row with one in the second. FreshOrange 163–166 and 58–61 match in ID and time within each column, with similar surface details and different framing. Their distances are 16, 26, 34 and 4. The first three timestamps span 13 seconds. The fourth pair is from another date. RottenStrawberry 126 and 128 suggest overlapping crops. FreshApple 37 and 42 share an ID and time but show different piles of fruit. An image ID cannot establish specimen identity.

## Repeated views

Cropping can hide a match from pHash. FreshApple 66/67 and 85/86 had distances of 8 and 10, but [SIFT](EXP-007.json) found 84/88 and 45/87 geometrically consistent matches on local features. The SIFT analysis covered 638,400 pairs within fruit types across both quality labels.

Preprocessing limited the longer side to 640 pixels. SIFT targeted 160 keypoints per image with a contrast threshold of 0.025. Matching used a descriptor distance ratio below 0.78 and partial affine RANSAC with a four-pixel tolerance. Matches required at least 35% inliers, 0.3% convex hull coverage in each image and six inliers. Four sufficed for adjacent captures within ten seconds or support from either image's ten nearest pHash neighbors. Combining these matches with hash, EXIF and time evidence produced 4,535 candidates.

![Geometric matches on the paper in two Jujube pairs and on the banana itself](inliers.jpg)

Stains and folds on the paper supported 17 inliers in each Jujube example. RottenBanana 151/155 had 36 inliers on the skin despite rotation and cosine similarity of only 0.647. These examples use the [same CC BY 4.0 photos](#source-and-evaluation-protocol), resized and annotated with inlier positions.

A second search for similar scenes with shifted local features used [DINOv2 ViT-B/14](EXP-010.json) with [frozen weights](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415). Mean-color padding preserved the full frame at 224 × 224 pixels. The search ranked images by cosine similarity between L2-normalized CLS vectors. Two images are mutual nearest neighbors if each ranks the other first among all other images. Of 847 mutual nearest-neighbor pairs, 310 were absent from the 4,535 existing candidates. These additional mutual nearest-neighbor pairs identified by DINOv2 brought the total to 4,845. Similar compositions can yield high scores even when the fruit differs.

## Grouping and checks

Each pair appears under the first applicable description. A strong SIFT match satisfies the screening criteria above and has at least 15 geometric inliers. Mutual top-10 support means each image ranks among the other's ten closest neighbors across the dataset.

| Evidence | Pairs |
|---|---:|
| Identical files | 7 |
| Cross-class pairs | 39 |
| SIFT matches bridging two subgroups within a class | 93 |
| Strong SIFT matches with mutual DINOv2 top-10 support | 877 |
| Other strong SIFT matches | 290 |
| Additional DINOv2 mutual nearest neighbors | 308 |
| Other similarity candidates | 1,706 |
| Capture time alone | 1,525 |
| **Total** | **4,845** |

Two of the 310 additional pairs were counted as cross-class pairs, leaving 308 in the DINOv2 row. Manual inspection rejected all 39 cross-class matches.

Different crops and arrangements can share recognizable scars, dried stems or damaged skin. A group can connect overlapping sets of fruit through intermediate views. Keeping these views together reduces the chance of testing on specimens seen during training.

**Automatic merges.** Both Jujube classes were excluded because SIFT can match stains on the paper. For other classes, eligible pairs required strong SIFT matches and mutual DINOv2 top-10 support. Cross-class pairs and the graph bridges listed above were excluded. The algorithm processed eligible pairs in descending order of inlier count, inlier fraction and area, breaking ties by file path. Every pair across the two groups had to qualify (complete linkage). Rejected, uncertain and explicitly unreviewed pairs blocked automatic merging.

**Random check.** Of 322 proposed merges, 43 shared groups with a separate audit. Manual inspection confirmed all 28 proposals sampled without replacement from the remaining 279 (seed 42, sorted path pairs). This sample cannot establish perfect precision.

**Separate audit.** A sample of 72 pairs covered eight fruit types, three cosine similarity tertiles and three sources (existing candidates, additional DINOv2 pairs and pairs outside both sets). The table covers 48 pairs that crossed a provisional split boundary after excluding time-only matches and groups used to develop the rule. Only one was a proposed automatic merge. The sample cannot estimate global recall.

| Source | Linked | Rejected | Uncertain |
|---|---:|---:|---:|
| Outside the candidate set | 0 | 19 | 3 |
| Additional DINOv2 mutual nearest neighbors | 11 | 0 | 5 |
| Other similarity candidates | 3 | 0 | 3 |
| Strong SIFT matches with mutual DINOv2 top-10 support | 2 | 0 | 0 |
| Other strong SIFT matches | 2 | 0 | 0 |
| **Total** | **18** | **19** | **11** |

## Frozen assignment

Complete linkage can miss a recurring fruit when other fruit is added or rotated. A [cross-partition audit](../../experiments.csv) found 300 strong SIFT matches in a provisional split. The final AI-assisted image inspection considered distinct groups regardless of partition. It included pairs with at least 40 inliers and groups with repeated matches supported by DINOv2. The 40-point cutoff only guided inspection. Of 35 group pairs examined in this inspection, 33 showed convincing overlap. Two RottenJujube pairs matched the paper.

The [accepted links](../../data/group_links.csv) record 398 visually reviewed pairs and 190 automatic merges. The table breaks down the reviewed pairs by source.

| Source | Links |
|---|---:|
| Manual inspection, including explicit group confirmations | 242 |
| AI-assisted visual assessments | 84 |
| Previously automatic links verified by AI-assisted image inspection | 72 |
| Automatic complete-link merges | 190 |

The [final allocation](../../data/split.csv) reduced 2,797 reviewed groups to 2,607, including 2,282 singletons. The largest group contains 41 RottenStrawberry training images. Group IDs use the file SHA-256 of the lexicographically first retained path. Within each class, the allocation algorithm shuffled groups with seed 42 and assigned larger groups first. Each partition with enough space had a selection probability proportional to its remaining capacity. Group integrity took priority over the 70/15/15 targets.

### Retained images, groups and accepted pairs by fruit

The [manifest](../../data/split.csv) counts each retained image once. Each distinct `group_id` represents one unit for splitting the dataset. A group can contain several views or multiple specimens. The last column counts [accepted photo pairs](../../data/group_links.csv), including links involving excluded copies that map to retained images.

| Fruit | Fresh images | Fresh groups | Rotten images | Rotten groups | Total images | Total groups | Accepted pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apple | 200 | 175 | 200 | 143 | 400 | 318 | 82 |
| Banana | 200 | 139 | 200 | 140 | 400 | 279 | 121 |
| Grape | 200 | 178 | 200 | 129 | 400 | 307 | 93 |
| Guava | 200 | 182 | 200 | 178 | 400 | 360 | 40 |
| Jujube | 200 | 194 | 200 | 198 | 400 | 392 | 8 |
| Orange | 193 | 158 | 200 | 183 | 393 | 341 | 53 |
| Pomegranate | 200 | 187 | 200 | 148 | 400 | 335 | 65 |
| Strawberry | 200 | 155 | 200 | 120 | 400 | 275 | 126 |
| **Total** | **1,593** | **1,368** | **1,600** | **1,239** | **3,193** | **2,607** | **588** |

Two of the 588 links connected images already in the same group, so 586 merges reduced 3,193 images to 2,607 groups.

### Allocation across partitions

| Class coverage | Train | Validation | Test |
|---|---:|---:|---:|
| Each of 15 classes | 140 | 30 | 30 |
| FreshOrange | 135 | 29 | 29 |
| **Total** | **2,235** | **479** | **479** |

All 16 classes appear in each partition. No accepted group or file SHA-256 crosses a boundary. The SHA-256 of the manifest identifies the split used for evaluation.

## Majority baseline

The [majority-class baseline](../baseline/EXP-023.json) predicts `FreshApple`, the lexicographically first of 15 classes tied at 140 training images. Validation and test each had 30 correct predictions out of 479, yielding **6.263% accuracy** and **0.007367 macro-F1**. Macro-F1 is the mean of all 16 class F1 scores, with undefined scores set to zero. Only training labels determined the prediction.

## Residual leakage risk

Of 4,845 candidates, 1,610 pairs cross partitions after excluding rejected matches. Of these, 720 rely only on capture time. The 84 strong SIFT matches span 81 pairs of groups and include 37 Jujube matches. Ten uncertain pairs cross partitions. Similar backgrounds can produce false matches, while partial overlap can hide shared specimens. Without verified specimen IDs, the number of actual leaks remains unknown.

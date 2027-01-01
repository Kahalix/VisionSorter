# EdgeAI-VisionSorter

[Polska wersja](README.pl.md)

EdgeAI-VisionSorter is a design for a conveyor that sorts fruit by visible signs of spoilage. A Raspberry Pi 3 Model B+ will identify the fruit and assess its visible surface from a single photo.

## Current status

The reference model is **MobileNetV3 Small C in PyTorch FP32**. It classified 473 of 479 images correctly (98.75%) before applying the confidence threshold on the [fixed test set](results/evaluation/README.md#test-results). On [phone images](results/evaluation/README.md#generalization-to-phone-images), it identified the species in 3 of 12 known fruit views and rejected 11 of 32 out-of-distribution (OOD) images. Performance with the OV3660 camera still requires independent measurement.

The first goal is offline JPEG classification on the Raspberry Pi. The next deployment steps are to export MobileNetV3 Small to ONNX and compare FP32 and INT8 inference on the CPU. Initial conveyor tests will use apples, bananas and oranges.

## How sorting will work

In each Stop & Go cycle, the STM32F411 will stop the conveyor with one fruit under the camera. The ESP32-S3 will send a JPEG from the OV3660 camera to the Pi. The Pi will run the model with ONNX Runtime and select a bin. The STM32F411 will position the chute before restarting the belt.

The [confidence-based sorting policy (POL1)](vision/policy.py) uses the highest Softmax score across all 16 classes. The [FP32 threshold](models/EXP-037/metadata.json) was selected on the validation set. Only scores strictly below it are rejected (`confidence < threshold`).

| Bin | Routing rule |
|---|---|
| A | Accepted Fresh prediction (`OK`). |
| B | Confidence falls below the threshold (`UNKNOWN`). The operator checks the fruit manually. |
| C | Accepted Rotten prediction (`BAD`). |

A capture, communication or inference failure (`FAULT`) will stop the cycle without assigning a bin.

The model may confidently misclassify unfamiliar objects. A single photo cannot establish whether a fruit is safe to eat.

## Dataset

The project uses original photos from [Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality](https://data.mendeley.com/datasets/bdd69gyhv8/1), version 1, by Nusrat Sultana, Musfika Jahan and Mohammad Shorif Uddin (2022), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The dataset covers eight fruit types (apple, banana, orange, grape, guava, jujube, pomegranate and strawberry) in two conditions (fresh and rotten). [Table 1 in the paper](https://doi.org/10.1016/j.dib.2022.108552) reports 200 originals per class across 16 classes, or 3,200 images in total. The supplied augmentations are excluded. Random transformations apply only to training images.

See the [design decisions](DECISIONS.md) and [AI usage statement in Polish](AI_USAGE.md).

## Frozen split and baseline on PC

After excluding [seven identical copies](data/exclusions.csv), the [manifest](data/split.csv) assigns 3,193 photos in 2,607 groups to training (2,235), validation (479) and test (479). Each group stays in one partition to reduce [leakage risk](results/eda/README.md#residual-leakage-risk) from repeated views of the same fruit.

All model comparisons use this manifest. The split ID is the SHA-256 digest of `split.csv`. [Git attributes](.gitattributes) preserve line endings in `data/*.csv`.

Run one command at a time from the project root on Linux with Python 3.12. The baseline requires only the standard library, the manifest and the [experiment log](experiments.csv). Each run appends a row to the log and saves a separate JSON result.

```bash
python3 -m ml.baseline
```

The [majority-class baseline](results/baseline/EXP-023.json) always predicts `FreshApple`, the class with the lowest index among 15 classes tied at 140 training images. Validation and test each scored **6.263% accuracy** and **0.007367 macro-F1** across 16 classes.

## Model input on PC

The [PyTorch dataset](ml/data/dataset.py) checks the frozen manifest and loads each photo on demand. Class indices follow the [baseline order](results/baseline/EXP-023.json). After EXIF orientation correction, the RGB image is scaled proportionally to fit 224 × 224 using bilinear interpolation. Gray padding (128 per channel) centers the frame, with any extra pixel on the right or bottom. The output is a float32 tensor in CHW order with ImageNet normalization.

Variant C fine-tunes the last three feature modules and the classifier. Training, validation and inference use deterministic preprocessing A. In the [strategy comparison](results/evaluation/README.md#training-strategy-comparison), C achieved a mean validation macro-F1 of 0.9854 across three seeds. [Threshold selection](results/evaluation/README.md#confidence-threshold-selection) used validation only.

The [evaluation report](results/evaluation/README.md) includes [ten inspection cases](results/evaluation/README.md#error-analysis), OOD results and [instructions for reproducing the evaluation](results/evaluation/README.md#reproducing-the-evaluation). Historical weights and private photos are excluded from the public repository. Archived results can be checked without these files.

## Inspect the originals on PC

Extract only the original images outside the repository. The `--data-dir` argument selects the directory containing the 16 class folders and takes precedence over `DATASET_ROOT`. The default path is `../datasets/sultana-2022/raw/Original Image/` relative to the project root.

Run `python3 -m ml.data.split` to reconstruct the split from the originals and [accepted links](data/group_links.csv) with seed 42 and verify the manifest and exclusions. Verification and baseline evaluation work without SIFT, DINOv2 or an image cache.

Image inspection requires a virtual environment. In PyCharm, select the same `.venv/bin/python` interpreter and run the `ml.prepare` module.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-train.txt
.venv/bin/python -m ml.prepare
```

The `ml.prepare` module updates the log, figures and summary in the [EDA report](results/eda/README.md). The optional `--review-dir` argument also saves an image inventory and pair list for further analysis.

### Optional review of repeated views on PC

The following commands generate the inventory and run a pilot on FreshApple and selected controls. The full pass compares SIFT features within each fruit type across both quality labels and retrieves pHash neighbors across the dataset. Each similarity run writes a separate summary under `results/eda/`.

```bash
.venv/bin/python -m pip install -r requirements-review.txt
.venv/bin/python -m ml.prepare --review-dir "../eda-review"
.venv/bin/python -m ml.similarity --review-dir "../eda-review" --pilot
.venv/bin/python -m ml.similarity --review-dir "../eda-review"
```

The full pass saves pair evidence in `similarity.json` and leaves the manifest unchanged. Keep the review directory, model weights and caches outside the repository. Run `.venv/bin/python -m ml.similarity.examples` to regenerate the [inlier examples](results/eda/inliers.jpg).

### Find similar images with DINOv2 on PC

After the full SIFT pass, the optional [review environment](requirements-review.txt) supports image retrieval with CPU PyTorch and frozen [DINOv2 ViT-B/14](https://huggingface.co/facebook/dinov2-base) weights. Use the same originals throughout.

```bash
review="../eda-review"
revision=f9e44c814b77203eaa57a6bdbbd535f21ede1415
mkdir -p "$review/dinov2-base"
curl -fsSL "https://huggingface.co/facebook/dinov2-base/resolve/$revision/{config.json,preprocessor_config.json,model.safetensors}" -o "$review/dinov2-base/#1"
.venv/bin/python -m ml.embeddings --review-dir "$review" --pilot
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m ml.embeddings --review-dir "$review"
```

The pilot compares two preprocessing variants. The full run ranks all originals using the entire frame. Subsequent runs reuse embeddings when the image SHA-256, model revision and preprocessing variant match. To run without cached results, repeat all review steps in a new review directory.

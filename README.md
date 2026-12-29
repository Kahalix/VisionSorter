# EdgeAI-VisionSorter

[Polska wersja](README.pl.md)

EdgeAI-VisionSorter is a design for a conveyor that sorts fruit by visible signs of spoilage. A Raspberry Pi 3 Model B+ will identify the fruit and assess its visible surface from a single photo.

## Current status

The [EDA report](results/eda/README.md), frozen split and majority-class baseline are available. Model training and hardware trials are planned.

The first goal is offline JPEG classification on the Raspberry Pi. The plan is to fine-tune MobileNet V3 Small in PyTorch on a PC, export it to ONNX and compare FP32 and INT8 inference on the CPU. Initial conveyor tests will use apples, bananas and oranges.

## How sorting will work

In each Stop & Go cycle, the STM32F411 will stop the conveyor with one fruit under the camera. The ESP32-S3 will send a JPEG from the OV3660 camera to the Pi. The Pi will run the model with ONNX Runtime and select a bin. The STM32F411 will position the chute before restarting the belt.

| Bin | Routing rule |
|---|---|
| A | The model predicts fresh fruit with confidence at or above the threshold. |
| B | Confidence falls below the threshold (`UNKNOWN`). The operator checks the fruit manually. |
| C | The model predicts rotten fruit with confidence at or above the threshold. |

The confidence threshold will be selected on the validation set. A capture, communication or inference failure (`FAULT`) will stop the cycle without assigning a bin.

The model may confidently misclassify unfamiliar objects. A single photo cannot establish whether a fruit is safe to eat.

## Dataset

The project uses original photos from [Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality](https://data.mendeley.com/datasets/bdd69gyhv8/1), version 1, by Nusrat Sultana, Musfika Jahan and Mohammad Shorif Uddin (2022), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The dataset covers eight fruit types (apple, banana, orange, grape, guava, jujube, pomegranate and strawberry) in two conditions (fresh and rotten). [Table 1 in the paper](https://doi.org/10.1016/j.dib.2022.108552) reports 200 originals per class across 16 classes, or 3,200 images in total. The supplied augmentations are excluded. Only training images will receive random transformations.

See the [design decisions](DECISIONS.md) and [AI usage statement in Polish](AI_USAGE.md).

## Frozen split and baseline on PC

After excluding [seven identical copies](data/exclusions.csv), the [manifest](data/split.csv) assigns 3,193 photos in 2,607 groups to training (2,235), validation (479) and test (479). Each group stays in one partition to reduce [leakage risk](results/eda/README.md#residual-leakage-risk) from repeated views of the same fruit.

All model comparisons use this manifest. The split ID is the SHA-256 digest of `split.csv`. [Git attributes](.gitattributes) preserve line endings in `data/*.csv`.

Run one command at a time from the project root on Linux with Python 3.12. The baseline requires only the standard library, the manifest and the [experiment log](experiments.csv). Each run appends a row to the log and saves a separate JSON result.

```bash
python3 -m ml.baseline
```

The [majority-class baseline](results/baseline/EXP-023.json) always predicts `FreshApple`, the class with the lowest index among 15 classes tied at 140 training images. Validation and test each scored **6.263% accuracy** and **0.007367 macro-F1** across 16 classes.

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

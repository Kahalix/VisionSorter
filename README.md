# EdgeAI-VisionSorter

[Polska wersja](README.pl.md)

EdgeAI-VisionSorter is a design for a conveyor that sorts fruit by visible signs of spoilage. A Raspberry Pi 3 Model B+ will identify the fruit and assess its visible surface from a single photo.

## Current status

The first goal is to classify a JPEG file offline on the Pi. The plan is to fine-tune MobileNet V3 Small in PyTorch on a PC, export it to ONNX and compare FP32 and INT8 inference on the CPU. Training and hardware trials are still ahead. Initial conveyor tests will use apples, bananas and oranges.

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

The project will use original photos from [Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality](https://data.mendeley.com/datasets/bdd69gyhv8/1), version 1, by Nusrat Sultana, Musfika Jahan and Mohammad Shorif Uddin (2022), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The model will distinguish 16 classes. Each of eight fruits (apple, banana, orange, grape, guava, jujube, pomegranate and strawberry) has two labels, fresh and rotten. [Table 1 in the paper](https://doi.org/10.1016/j.dib.2022.108552) reports 200 original photos per class, or 3,200 in total. A local file count confirmed 200 JPEGs in each of the 16 class folders. We will split the originals first, then apply random transformations on the fly during training only. We will exclude the augmented images supplied with the dataset.

See the [design decisions](DECISIONS.md) and [AI usage statement in Polish](AI_USAGE.md).

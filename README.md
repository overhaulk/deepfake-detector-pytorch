# Deepfake detection with PyTorch

Project code is available under the [MIT License](LICENSE). See the [dataset notes](DATASET.md) and [upstream model cards](FORENSIC_MODEL.md#checkpoints) for the data and pretrained weights.

## Held-out accuracy

The FaceForensics++ specialist with a WildDeepfake-trained linear head reached **79.17% archive accuracy and 77.08% frame accuracy** on the original benchmark. A second test used 36 additional archives with the decision rules frozen. The two-model ensemble reached the 78% frame target on this replication and fell one correct archive short of the archive target. Neither candidate met both targets on either cohort.

| Candidate | Original archives | Original frames | Replication archives | Replication frames |
| --- | ---: | ---: | ---: | ---: |
| GenD CLIP-L/14 | 38/48 (79.17%) | 111/144 (77.08%) | 28/36 (77.78%) | 83/108 (76.85%) |
| CLIP + DINOv3 ensemble | 34/48 (70.83%) | 104/144 (72.22%) | 29/36 (80.56%) | 85/108 (78.70%) |

On the replication set the ensemble caught all 18 fake archives and flagged seven of 18 real archives. The two cohorts contain different archives from the same dataset. The goal is strictly above 83% archive accuracy and at least 78% frame accuracy on the same cohort. CI recomputes accuracy from the recorded predictions. [Run these detectors](FORENSIC_MODEL.md) · [Evaluation files](evaluation/)

## Lightweight v0.2.0 detector

A CPU image classifier for cropped face frames. On a balanced sample of the official WildDeepfake test partition, the detector correctly classified **33 of 48 archives (68.75%)** after averaging three frame scores per archive. [Trained checkpoint](https://github.com/overhaulk/deepfake-detector-pytorch/releases/tag/v0.2.0) · [Scores for every test frame](evaluation/archive-benchmark.json)

| Evaluation unit | Starter CNN on this split | MobileNetV3 + texture features |
| --- | ---: | ---: |
| Archive accuracy (48 archives) | 28/48 · 58.33% | 33/48 · 68.75% |
| Frame accuracy (144 frames) | 83/144 · 57.64% | 88/144 · 61.11% |
| Archive ROC-AUC | 0.582 | 0.625 |
| Frame fake-class F1 | 0.659 | 0.594 |

The new model flagged 16 of 24 fake archives and incorrectly flagged 7 of 24 real archives. It makes fewer false alarms but misses more fakes than the starter CNN. The sample covers a single dataset. Archive grouping and exact-byte overlap checks cannot establish independence of identities or original videos. Performance on full videos, uncropped faces, unseen datasets and new manipulation methods remains unmeasured.

## Run a prediction

Use Python 3.13 and download the trusted detector.pt from release v0.2.0. Supply an already-cropped face image. The score is a classifier output with fake as the positive class. Its calibration as a probability of forgery has not been evaluated.

~~~sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements-benchmark.txt
python detector.py detector.pt face.png
~~~

Checkpoint SHA-256 is 4d8f0ff06c0f34950e8500ee001840d7cdd905f8d971f8ba19339e0731a61415.

## Reproduce the experiment

~~~sh
python prepare_benchmark.py data/archive-benchmark
python train_detector.py data/archive-benchmark artifacts/archive-run
python -m unittest -v
~~~

Use a new data directory for preparation. The sampler pins the upstream dataset revision, deterministically orders archive paths by hash, and reads the first three PNG entries per archive. This favors nearby frames and limits temporal coverage. Each class contributes 48 training and 12 validation archives from the upstream training partition, plus 24 archives from the upstream test partition. The public manifest records each source member and file digest. [Frame manifest](evaluation/frame-manifest.json) · [Upstream WildDeepfake dataset](https://huggingface.co/datasets/xingjunm/WildDeepfake)

The frozen ImageNet MobileNetV3-Small encoder supplies visual embeddings. Intensity differences at three distances supply texture features. The scaler and logistic regression fit training frames. Nine candidate combinations of regularization and threshold are compared on validation archive accuracy before scoring the test set. The released model bundles the encoder and fitted linear head for local inference without a network request. The smaller CNN is retrained on the same sample for comparison. Codex assisted with implementation, testing and evaluation.

## Historical starter study

An EfficientNet-B0 training experiment on a small WildDeepfake frame subset. The previously quoted ROC-AUC of 0.964 is withdrawn as evidence of detector quality. The test set contains just one source sequence per class. Adjacent frames from either sequence cannot establish how the detector ranks unseen videos.

## Reproduce the split audit

From the repository root, run `python audit_splits.py PATH_TO_PREPARED_IMAGEFOLDER`. The audit groups filenames by class and sequence prefix, checks cross-split sequence reuse, and rejects byte-identical PNGs across splits. On the locally available starter export it printed:

```text
split class frames sequences
train fake 304 2
train real 304 3
val fake 61 1
val real 61 1
test fake 56 1
test real 56 1
```

Sequence IDs come from the prepared filenames. Distinct IDs alone cannot establish identity or original-video independence. The legacy notebook uses the real class as positive for its reported classification metrics. A future evaluation needs source-video provenance, more independent videos per class, fake-positive scores and a validation-only threshold before opening the test set.

[Original training notebook](deepfake_detector_colab.ipynb) · [Dataset layout](DATASET.md) · [Code license](LICENSE)

Codex assisted with the split audit and the revision of the evaluation claims.

## Fresh CPU baseline

[Notebook 02](02_evaluation.ipynb) and [the training script](evaluate_baseline.py) train a two-convolution network from random initialization for eight epochs on 32×32 RGB frames. The fake-class threshold maximizes validation F1, with ties broken by proximity to 0.5. Sequence scores average the frame probabilities before applying that same threshold. Run `python -m pip install torch==2.7.1 numpy pillow`, then `python evaluate_baseline.py PATH_TO_PREPARED_IMAGEFOLDER`. Notebook 02 also contains the saved output from a local Jupyter run. The CPU run used PyTorch 2.7.1, Pillow 13.0.0 and seed 42.

| Test unit | Count | True positives | False positives | False negatives | True negatives | Fake F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frame | 112 | 56 | 56 | 0 | 0 | 0.6667 | 0.2844 |
| Source sequence | 2 | 1 | 1 | 0 | 0 | 0.6667 | 0.0000 |

The model called every test frame fake. Its fake-class F1 equals the always-fake baseline on this balanced sample. With only two sequences the sequence AUC describes a single pair. This experiment uses a different architecture from the historical EfficientNet notebook. [Recorded output](starter-evaluation.json)

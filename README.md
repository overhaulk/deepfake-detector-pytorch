# Deepfake detection with PyTorch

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

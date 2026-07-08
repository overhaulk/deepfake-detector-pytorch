# Deepfake Detector With PyTorch

Computer vision project for detecting real vs fake face frames using PyTorch, transfer learning, and model evaluation.

## Overview

This project builds a baseline deepfake detector from face-frame images. It uses a PyTorch training workflow with image transforms, train/validation/test splits, model checkpointing, and evaluation metrics.

The current version is an honest baseline: the model shows strong ranking ability through ROC-AUC, but the default classification threshold still needs tuning before production-style claims.

## Notebook

- [Deepfake detector Colab notebook](notebooks/deepfake_detector_colab.ipynb)

## Dataset

Starter dataset: WildDeepfake starter subset prepared into PyTorch `ImageFolder` format.

Expected structure:

```text
train/
  real/
  fake/
val/
  real/
  fake/
test/
  real/
  fake/
```

The dataset itself is not included in this repository. See [dataset notes](docs/DATASET.md).

## Methods

- PyTorch and TorchVision data loading
- Transfer learning with a pretrained vision model
- Binary classification for real vs fake face frames
- Train/validation/test evaluation
- Accuracy, precision, recall, F1, and ROC-AUC metrics
- Planned Grad-CAM explainability upgrade

## Results

Initial baseline metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.5446 |
| Precision | 1.0000 |
| Recall | 0.0893 |
| F1 | 0.1639 |
| ROC-AUC | 0.9640 |

Class mapping:

```python
{'fake': 0, 'real': 1}
```

Important note: the precision, recall, and F1 values above were computed with `real` as the positive class. For final deepfake reporting, fake-class metrics and threshold tuning should be added.

## Interpretation

The high ROC-AUC suggests the model can rank real/fake examples well. The weak default-threshold classification metrics show that the decision threshold or class handling needs improvement. This is a useful modeling lesson: a model can have good ranking performance but still perform poorly at a default classification threshold.

## Limitations

- Starter dataset is small and should not be treated as a production benchmark.
- Deepfake detection often fails under unseen generation methods, compression, blur, and lighting changes.
- Video-level inference is not yet implemented.
- Grad-CAM explainability is planned but not finalized in this baseline.

## Next Improvements

- Recompute fake-class precision, recall, and F1.
- Tune classification threshold using validation ROC/PR curves.
- Add Grad-CAM visual explanations.
- Add video frame extraction and video-level aggregation.
- Train on a larger WildDeepfake subset.
- Evaluate cross-dataset generalization on FaceForensics++ or Celeb-DF.

## Tech Stack

- Python
- PyTorch
- TorchVision
- scikit-learn
- NumPy
- Matplotlib
- Google Colab

## Resume Bullet

Built a PyTorch-based deepfake detection baseline using transfer learning on real/fake face-frame data, evaluated with accuracy, precision, recall, F1, and ROC-AUC, and identified threshold-tuning limitations through metric analysis.

## License

Code is released under the MIT License. Dataset usage must follow the original dataset license and terms.

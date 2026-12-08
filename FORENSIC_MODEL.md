# Forensic transfer experiment

The experiment compares two GenD classifiers trained by the upstream authors on FaceForensics++. Each classifier produces a fake-class score and an image embedding. On the project's WildDeepfake training subset, logistic regression learns a second classifier from those embeddings. Validation selects how much weight to give each classifier and which threshold to use. All three frames from an archive stay together. Archive decisions use the mean frame score.

The validation search uses three regularization settings, three mixing weights and thresholds from 0.20 to 0.80 in 0.025 increments. It maximizes the smaller of the two accuracy margins relative to the requested targets. On the published test split, passing requires 40 correct archive predictions out of 48 and 113 correct frame predictions out of 144. The test split was previously used to report v0.2.0, so a replication on an additional untouched cohort would provide stronger evidence of generalization.

## Checkpoints

Download the safetensors file from the pinned revision. The loader verifies its SHA-256 digest. The classifier runs locally on already-cropped face images. Training from raw videos and face tracking are outside this benchmark.

| Candidate | Source |
| --- | --- |
| CLIP-L/14 | [Model card and upstream attribution](https://huggingface.co/Ant-One/GenD_CLIP_L_14_FF) · [Pinned weights](https://huggingface.co/Ant-One/GenD_CLIP_L_14_FF/resolve/d5009bb096d5c8c54139da2d5fe5f45b1d67dd24/model.safetensors) |
| DINOv3-L/16 | [Model card and upstream attribution](https://huggingface.co/Ant-One/GenD_DINOv3_L_FF) · [Pinned weights](https://huggingface.co/Ant-One/GenD_DINOv3_L_FF/resolve/de0503f3d86e77c8932a824971a786582598b019/model.safetensors) |

## Reproduce

Use the Python 3.13 CPU environment from the README. Install the optional dependencies and prepare the same frame manifest. Run the fit command once per candidate, using different output rule files. Fit reads training and validation data. Evaluate reads the test frames and exports individual scores and confusion counts.

~~~sh
python -m pip install -r requirements-forensic.txt
python forensic_detector.py fit weights.safetensors data/archive-benchmark rule.json
python forensic_detector.py evaluate weights.safetensors data/archive-benchmark rule.json
python forensic_detector.py predict weights.safetensors face.png rule.json
~~~


## Two-model comparison and replication

The ensemble averages the two signed margins (fake score minus that model's validation threshold). A nonnegative margin predicts fake. The archive decision uses the average of its three frame margins. Both decision rules are shipped in the evaluation directory. Download each upstream checkpoint once using the pinned links above.

~~~sh
python ensemble_detector.py predict clip.safetensors dino.safetensors face.png
python ensemble_detector.py original clip.safetensors dino.safetensors data/archive-benchmark
python prepare_benchmark.py data/replication --replication
python ensemble_detector.py replication clip.safetensors dino.safetensors data/replication
~~~

The replication uses archives 25 through 42 per class in the same deterministic hash order as the original sampler. Its published manifest contains 108 frames from 36 archives. The evaluator checks for any shared archive path or frame digest with the original training, validation and test data. Related identities or source videos may still exist across archives.

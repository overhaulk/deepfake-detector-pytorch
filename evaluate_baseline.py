"""Train a small CPU baseline and evaluate fake-positive frame and sequence predictions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from audit_splits import audit


def load(root, split):
    images, labels, groups = [], [], []
    for label in ("real", "fake"):
        for path in sorted((root / split / label).glob("*.png")):
            with Image.open(path) as image:
                small = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
                images.append(np.asarray(small, dtype=np.float32) / 255)
            labels.append(int(label == "fake"))
            groups.append((label, path.stem.rsplit("_", 1)[0]))
    return torch.tensor(np.stack(images)).permute(0, 3, 1, 2), np.array(labels), groups


def metrics(labels, scores, threshold):
    pred = scores >= threshold
    positive = labels == 1
    tp, fp = int(sum(pred & positive)), int(sum(pred & ~positive))
    fn, tn = int(sum(~pred & positive)), int(sum(~pred & ~positive))
    p, n = scores[positive], scores[~positive]
    auc = np.mean((p[:, None] > n) + 0.5 * (p[:, None] == n))
    return dict(n=len(labels), tp=tp, fp=fp, fn=fn, tn=tn,
                fake_f1=2*tp/max(1, 2*tp+fp+fn), auc=float(auc))


def run(root):
    audit(root)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, labels, _ = load(root, "train")
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(8, 16, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                          nn.Flatten(), nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    target = torch.tensor(labels, dtype=torch.float32)
    for _ in range(8):
        for batch in torch.randperm(len(labels)).split(32):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(train[batch]).flatten(), target[batch])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        val, truth, _ = load(root, "val")
        scores = model(val).flatten().sigmoid().numpy()
        candidates = np.unique(np.append(scores, 0.5))
        threshold = float(max(candidates, key=lambda t: (metrics(truth, scores, t)["fake_f1"], -abs(t-0.5))))
        test, truth, groups = load(root, "test")
        scores = model(test).flatten().sigmoid().numpy()
    by_group = defaultdict(list)
    for group, score in zip(groups, scores):
        by_group[group].append(float(score))
    grouped_truth = np.array([int(label == "fake") for label, _ in by_group])
    grouped_scores = np.array([np.mean(values) for values in by_group.values()])
    return dict(seed=42, threshold=threshold, frames=metrics(truth, scores, threshold),
                sequences=metrics(grouped_truth, grouped_scores, threshold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(run(parser.parse_args().root), indent=2))

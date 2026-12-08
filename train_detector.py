"""Fit on training archives, select on validation archives, then score the official test subset."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from audit_splits import audit
from detector import encoder, features
from evaluate_baseline import metrics, run as starter_run


def pool_scores(paths, labels, scores):
    groups = defaultdict(list)
    for path, label, score in zip(paths, labels, scores, strict=True):
        groups[(int(label), path.stem.rsplit("_", 1)[0])].append(float(score))
    return np.array([key[0] for key in groups]), np.array([np.mean(group) for group in groups.values()])


def report(labels, scores, threshold):
    out = metrics(labels, scores, threshold)
    out["accuracy"] = (out["tp"] + out["tn"]) / len(labels)
    return out


def run(root, out):
    manifest = (root/"manifest.json").read_bytes()
    rows = json.loads(manifest)
    audit(root)
    paths_by_split = {}
    for split in ("train", "val", "test"):
        paths = sorted((root/split).glob("*/*.png"))
        expected = {row["file"]: row["sha256"] for row in rows if row["file"].startswith(split + "/")}
        actual = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
        if actual != expected:
            raise ValueError(f"Manifest mismatch in {split}")
        paths_by_split[split] = paths

    torch.set_num_threads(2)
    net = encoder()
    def extract(split):
        paths = paths_by_split[split]
        return features(net, paths), np.array([int(p.parent.name == "fake") for p in paths])

    x, y = extract("train")
    vx, vy = extract("val")
    scaler = StandardScaler().fit(x)
    best_key = None
    trials = []
    for c in (0.01, 0.1, 1.0):
        head = LogisticRegression(C=c, max_iter=1000, random_state=42).fit(scaler.transform(x), y)
        val_scores = head.predict_proba(scaler.transform(vx))[:, 1]
        labels, scores = pool_scores(paths_by_split["val"], vy, val_scores)
        for threshold in (0.35, 0.5, 0.65):
            accuracy = float(np.mean((scores >= threshold) == labels))
            trials.append(dict(C=c, threshold=threshold, accuracy=accuracy))
            key = (accuracy, -abs(threshold-0.5), -c)
            if best_key is None or key > best_key:
                best_key = key
                chosen = head, threshold, c

    head, threshold, c = chosen
    tx, ty = extract("test")
    test_scores = head.predict_proba(scaler.transform(tx))[:, 1]
    labels, scores = pool_scores(paths_by_split["test"], ty, test_scores)
    old = starter_run(root)
    for unit in ("frames", "sequences"):
        m = old[unit]
        m["accuracy"] = (m["tp"] + m["tn"]) / m["n"]
    results = dict(manifest_sha256=sha256(manifest).hexdigest(), C=c, threshold=threshold,
                   validation_trials=trials, frames=report(ty, test_scores, threshold),
                   archives=report(labels, scores, threshold), starter_same_split=old,
                   predictions=[dict(file=p.relative_to(root).as_posix(), fake_score=float(s))
                                for p,s in zip(paths_by_split["test"], test_scores, strict=True)])
    out.mkdir(exist_ok=True, parents=True)
    coef = head.coef_[0] / scaler.scale_
    torch.save(dict(format_version=1, encoder=net.state_dict(), coef=torch.from_numpy(coef),
                    intercept=float(head.intercept_[0] - coef @ scaler.mean_), threshold=threshold), out/"detector.pt")
    (out/"evaluation.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))

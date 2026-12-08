"""Average the two validation-calibrated specialist margins with fixed equal weights."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from forensic_detector import ForensicEncoder, meets_target, scores
from train_detector import pool_scores, report

EVALUATION = Path(__file__).parent / "evaluation"


def mean_margin(paths, clip, dino):
    total = np.zeros(len(paths))
    for weights, name in ((clip, "forensic-rule.json"), (dino, "forensic-dino-rule.json")):
        rule = json.loads((EVALUATION / name).read_text())
        model = ForensicEncoder(weights)
        if model.digest != rule["weights_sha256"]:
            raise ValueError("Unexpected specialist checkpoint for this rule")
        x, raw = model.extract(paths)
        total += scores(rule, x, raw) - rule["threshold"]
        del model
        gc.collect()
    return total / 2


def test_paths(root, replication):
    original = json.loads((EVALUATION / "frame-manifest.json").read_text())
    rows = json.loads((EVALUATION / "replication-manifest.json").read_text()) if replication else original
    if replication:
        for field in ("archive", "sha256"):
            if {r[field] for r in original} & {r[field] for r in rows}:
                raise ValueError(f"Replication overlap in {field}")
    rows = [r for r in rows if r["file"].startswith("test/")]
    paths = [root / r["file"] for r in rows]
    for row, path in zip(rows, paths, strict=True):
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected frame content: {path.name}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "original", "replication"))
    parser.add_argument("clip", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    paths = [args.input] if args.mode == "predict" else test_paths(args.input, args.mode == "replication")
    margins = mean_margin(paths, args.clip, args.dino)
    if args.mode == "predict":
        print(json.dumps(dict(margin=float(margins[0]), label="fake" if margins[0] >= 0 else "real")))
        return
    labels = np.array([int(path.parent.name == "fake") for path in paths])
    groups, pooled = pool_scores(paths, labels, margins)
    frames, archives = report(labels, margins, 0), report(groups, pooled, 0)
    print(json.dumps(dict(frames=frames, archives=archives,
                          meets_target=meets_target(archives["accuracy"], frames["accuracy"]),
                          predictions=[dict(file=p.relative_to(args.input).as_posix(), margin=float(s))
                                       for p,s in zip(paths,margins,strict=True)]), indent=2))


if __name__ == "__main__":
    main()

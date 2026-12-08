"""Evaluate or apply a FaceForensics++ specialist with a validation-selected decision rule."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
import torch
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel, DINOv3ViTConfig, DINOv3ViTModel

from train_detector import pool_scores, report


EVALUATION = Path(__file__).parent / "evaluation"


class ForensicEncoder:
    def __init__(self, weights):
        with weights.open("rb") as stream:
            self.digest = file_digest(stream, "sha256").hexdigest()
        if self.digest not in {"ff433972982954d15a16654b61fa2752ce221f3ea213c69504398264d38c49ee",
                               "29b3d90e3224ff34276ab95c5900690eb2b11757eea827ba8cec71b86c5f0f14"}:
            raise ValueError("Unsupported specialist checkpoint")
        state = load_file(str(weights))
        self.weight = state["model.linear.weight"]
        self.bias = state["model.linear.bias"]
        self.dino = "feature_extractor.backbone.embeddings.cls_token" in state
        if self.dino:
            config = DINOv3ViTConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                                     num_attention_heads=16, num_register_tokens=4)
            self.net = DINOv3ViTModel(config).eval()
            prefix = "feature_extractor.backbone."
            self.net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, assign=True)
            self.processor = CLIPImageProcessor(size={"height":224, "width":224}, do_center_crop=False,
                                                image_mean=[0.485,0.456,0.406], image_std=[0.229,0.224,0.225])
            return
        config = CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_attention_heads=16,
                                  num_hidden_layers=24, patch_size=14, image_size=224)
        with torch.device("meta"):
            self.net = CLIPVisionModel(config)
        prefix = "feature_extractor."
        vision = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix + "vision_model.")}
        self.net.load_state_dict(vision, assign=True)
        self.net.vision_model.embeddings.position_ids = torch.arange(257).expand(1, -1)
        self.net.eval()
        self.weight = state["model.linear.weight"]
        self.bias = state["model.linear.bias"]
        self.processor = CLIPImageProcessor()

    @torch.inference_mode()
    def extract(self, paths):
        vectors, probabilities = [], []
        for start in range(0, len(paths), 4):
            images = []
            for path in paths[start:start + 4]:
                with Image.open(path) as image:
                    if image.width * image.height > 16_000_000:
                        raise ValueError("Frame exceeds the supported pixel limit")
                    images.append(image.convert("RGB"))
            pixels = self.processor(images=images, return_tensors="pt").pixel_values
            output = self.net(pixels)
            vec = normalize(output.last_hidden_state[:, 0] if self.dino else output.pooler_output)
            prob = (vec @ self.weight.T + self.bias).softmax(dim=1)[:, 1]
            vectors.append(vec.numpy())
            probabilities.append(prob.numpy())
        return np.concatenate(vectors), np.concatenate(probabilities)


def scores(rule, x, specialist):
    linear = expit(x @ np.asarray(rule["coef"]) + rule["intercept"])
    return rule["mix"] * linear + (1 - rule["mix"]) * specialist


def meets_target(archive_accuracy, frame_accuracy):
    return bool(archive_accuracy > 0.83 and frame_accuracy >= 0.78)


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


def read_split(root, split):
    manifest = json.loads((Path(__file__).parent/"evaluation/frame-manifest.json").read_text())
    rows = [row for row in manifest if row["file"].startswith(split + "/")]
    paths = [root/row["file"] for row in rows]
    for row, path in zip(rows, paths, strict=True):
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected frame content: {path.name}")
    return paths, np.array([int(p.parent.name == "fake") for p in paths])


def fit(net, root):
    train, y = read_split(root, "train")
    val, vy = read_split(root, "val")
    x, _ = net.extract(train)
    vx, specialist = net.extract(val)
    best_key, winner = None, None
    for c in (1, 10, 100):
        head = LogisticRegression(C=c, max_iter=1000).fit(x, y)
        for mix in (0, 0.5, 1):
            rule = dict(C=c, mix=mix, coef=head.coef_[0].tolist(), intercept=float(head.intercept_[0]))
            prob = scores(rule, vx, specialist)
            targets, pooled = pool_scores(val, vy, prob)
            for threshold in np.linspace(0.20, 0.80, 25):
                frame = float(np.mean((prob >= threshold) == vy))
                archive = float(np.mean((pooled >= threshold) == targets))
                key = (min(frame - .78, archive - .83), frame + archive, -abs(threshold - .5), -c)
                if best_key is None or key > best_key:
                    best_key = key
                    winner = dict(**rule, threshold=float(threshold), validation_frames=frame, validation_archives=archive)
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "evaluate", "replication", "predict"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("rule", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    net = ForensicEncoder(args.weights)
    if args.mode == "fit":
        rule = fit(net, args.input)
        rule["weights_sha256"] = net.digest
        args.rule.write_text(json.dumps(rule, indent=2)+"\n")
        return
    rule = json.loads(args.rule.read_text())
    if rule.get("weights_sha256") != net.digest:
        raise ValueError("Decision rule and model weights do not match")
    if args.mode == "predict":
        x, raw = net.extract([args.input])
        score = float(scores(rule, x, raw)[0])
        print(json.dumps(dict(fake_score=score, label="fake" if score >= rule["threshold"] else "real")))
        return
    if args.mode == "replication":
        paths = test_paths(args.input, replication=True)
        labels = np.array([int(p.parent.name == "fake") for p in paths])
    else:
        paths, labels = read_split(args.input, "test")
    x, raw = net.extract(paths)
    prob = scores(rule, x, raw)
    targets, pooled = pool_scores(paths, labels, prob)
    frame = report(labels, prob, rule["threshold"])
    archive = report(targets, pooled, rule["threshold"])
    print(json.dumps(dict(frames=frame, archives=archive,
                          meets_target=meets_target(archive["accuracy"], frame["accuracy"]),
                          predictions=[dict(file=p.relative_to(args.input).as_posix(), fake_score=float(s))
                                       for p,s in zip(paths,prob,strict=True)]), indent=2))


if __name__ == "__main__":
    main()

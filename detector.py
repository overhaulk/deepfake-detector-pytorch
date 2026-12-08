"""Frozen MobileNetV3 features, a fitted linear head, and image inference."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def encoder(pretrained=True):
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    network = mobilenet_v3_small(weights=weights)
    network.classifier = torch.nn.Identity()
    return network.eval()


def texture(image):
    gray = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    values = []
    for step in (1, 2, 4):
        for plane in (gray, gray.T):
            residual = np.abs(plane[:, step:] - plane[:, :-step])
            values.extend(np.percentile(residual, [10, 25, 50, 75, 90, 95, 99]))
    return np.array(values, dtype=np.float32)


@torch.inference_mode()
def features(network, paths):
    transform = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    rows = []
    for start in range(0, len(paths), 16):
        pixels, statistics = [], []
        for path in paths[start:start+16]:
            with Image.open(path) as src:
                if src.width * src.height > 16_000_000:
                    raise ValueError("Image exceeds the 16-megapixel input limit")
                image = src.convert("RGB")
            pixels.append(transform(image))
            statistics.append(texture(image))
        embeddings = network(torch.stack(pixels)).numpy()
        rows.append(np.column_stack((embeddings, np.stack(statistics))))
    return np.concatenate(rows)


def predict(checkpoint, image):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if bundle["format_version"] != 1:
        raise ValueError("Unknown checkpoint format")
    network = encoder(pretrained=False)
    network.load_state_dict(bundle["encoder"])
    vector = torch.from_numpy(features(network, [image])[0]).double()
    score = torch.sigmoid(vector @ bundle["coef"] + bundle["intercept"]).item()
    return {"fake_score": score, "threshold": bundle["threshold"], "label": "fake" if score >= bundle["threshold"] else "real"}


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    torch.set_num_threads(2)
    print(json.dumps(predict(**vars(parser.parse_args())), indent=2))

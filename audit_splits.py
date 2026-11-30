"""Audit prepared WildDeepfake frame counts and sequence overlap."""
import argparse
from hashlib import sha256
from pathlib import Path


def audit(root):
    groups, hashes = {}, {}
    rows = []
    for split in ("train", "val", "test"):
        for label in ("fake", "real"):
            sequences = set()
            files = sorted((root / split / label).glob("*.png"))
            if not files:
                raise ValueError(f"No PNG frames in {split}/{label}")
            for path in files:
                sequence, sep, frame = path.stem.rpartition("_")
                if not sep or not sequence or not frame.isdecimal():
                    raise ValueError(f"Expected sequence_frame.png, got {path.name}")
                key = (label, sequence)
                if groups.setdefault(key, split) != split:
                    raise ValueError(f"Sequence overlaps splits: {key}")
                digest = sha256(path.read_bytes()).digest()
                if hashes.setdefault(digest, split) != split:
                    raise ValueError(f"Identical frame bytes across splits: {path.name}")
                sequences.add(sequence)
            rows.append((split, label, len(files), len(sequences)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print("split class frames sequences")
    for row in audit(parser.parse_args().root):
        print(*row)

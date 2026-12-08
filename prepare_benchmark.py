"""Sample three frames per archive from a fixed WildDeepfake revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tarfile
import time
from urllib.request import Request, urlopen

REV = "f3835aaf281dd9f8d79b51c4e02f050d3f7af0b4"
REPO = "xingjunm/WildDeepfake"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"


def plan(replication=False):
    jobs = []
    for label in ("fake", "real"):
        for source in (("test",) if replication else ("train", "test")):
            directory = f"deepfake_in_the_wild/{label}_{source}"
            url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{directory}?limit=1000"
            with urlopen(url, timeout=60) as response:
                files = [v["path"] for v in json.load(response) if v["path"].endswith(".tar.gz")]
            files.sort(key=lambda path: sha256(("42:" + path).encode()).digest())
            count = 60 if source == "train" else 24
            if replication:
                files = files[24:42]
                count = 18
            if len(files) < count:
                raise ValueError(f"Too few archives in {directory}")
            for i, path in enumerate(files[:count]):
                split = ("train" if i < 48 else "val") if source == "train" else "test"
                jobs.append((split, label, path))
    return jobs


def sample(root, job):
    split, label, path = job
    source = PurePosixPath(path)
    archive_id = source.parent.name + "-" + source.name.split(".")[0]
    folder = root / split / label
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    request = Request(BASE + path, headers={"Range": "bytes=0-8388607"})
    with urlopen(request, timeout=60) as stream, tarfile.open(fileobj=stream, mode="r|*") as archive:
        for member in archive:
            if member.isfile() and member.name.lower().endswith(".png"):
                if member.size > 4_000_000:
                    raise ValueError("Unexpectedly large frame")
                data = archive.extractfile(member).read()
                relative = f"{split}/{label}/{archive_id}_{len(rows)}.png"
                (root / relative).write_bytes(data)
                rows.append(dict(file=relative, archive=path, member=member.name, sha256=sha256(data).hexdigest()))
                if len(rows) == 3:
                    return rows
    raise ValueError(f"Too few frames in {path}")


def prepare(root, replication=False):
    root.mkdir(exist_ok=False, parents=True)

    def fetch(job):
        for attempt in range(3):
            try:
                return sample(root, job)
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(8) as pool:
        rows = [row for group in pool.map(fetch, plan(replication)) for row in group]
    (root / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replication", action="store_true", help="Fetch the next 18 test archives per class.")
    args = parser.parse_args()
    prepare(args.output, args.replication)

"""Normalize the pinned ImageNet-1K ViT-L/16 predictions in official image ID order."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np


PINNED_COMMIT = "e08bd7a1b37e8fbf9916a141626f5a27027feb62"
PINNED_PATH = "imagenet1k/val/vit_l_16-IMAGENET1K_V1-imagenet1k-val.csv.gz"
PINNED_BASE = "https://huggingface.co/datasets/ViGeng/prediction-datasets/resolve"
PINNED_URL = f"{PINNED_BASE}/{PINNED_COMMIT}/{PINNED_PATH}"
PINNED_DIGEST = "40dc53beadf610c886ab235828ad0b3c126d5cee6dbee44f18e0c42d2db286c7"
PINNED_BYTES = 190_599_325
ROWS = 50_000
CLASSES = 1_000
IDENTIFIER = re.compile(r"ILSVRC2012_val_(\d{8})(?:_n\d{8})?$")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(source, output):
    if source.stat().st_size != PINNED_BYTES or file_digest(source) != PINNED_DIGEST:
        raise ValueError("The ImageNet prediction archive fails the pinned identity checks.")
    output.mkdir(exist_ok=True, parents=True)
    logits_temp = output / "logits.temp.npy"
    logits = np.lib.format.open_memmap(logits_temp, mode="w+", dtype="<f4", shape=(ROWS, CLASSES))
    labels = np.full(ROWS, -1, dtype="<i8")
    with gzip.open(source, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "label", "logits"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Unexpected prediction columns: {reader.fieldnames}")
        for row in reader:
            match = IDENTIFIER.search(Path(row["id"]).stem)
            if match is None:
                raise ValueError("Prediction row is missing an official ImageNet validation identifier.")
            slot = int(match.group(1)) - 1
            label = int(row["label"])
            values = np.fromstring(row["logits"], dtype="<f4", sep=";")
            if not (0 <= slot < ROWS and labels[slot] < 0 and 0 <= label < CLASSES):
                raise ValueError("Duplicate image, out-of-range image ID, or invalid class index.")
            if values.shape != (CLASSES,) or not np.isfinite(values).all():
                raise ValueError("A prediction row has nonfinite or missing logits.")
            labels[slot] = label
            logits[slot] = values
    if np.any(labels < 0) or not np.array_equal(np.bincount(labels, minlength=CLASSES), np.full(CLASSES, 50)):
        raise ValueError("Incomplete ImageNet validation label roster.")
    logits.flush()
    del logits
    logits_temp.replace(output / "logits.npy")
    np.save(output / "labels.npy", labels, allow_pickle=False)
    receipt = dict(
        dataset="ImageNet-1K official validation",
        checkpoint="torchvision vit_l_16 IMAGENET1K_V1",
        source_release="ViGeng/prediction-datasets mirror",
        source_commit=PINNED_COMMIT,
        source_url=PINNED_URL,
        upstream_bytes=PINNED_BYTES,
        upstream_sha256=PINNED_DIGEST,
        rows=ROWS,
        classes=CLASSES,
        labels="Original source labels. Each of 1,000 classes occurs exactly 50 times.",
        ordering="Ascending ILSVRC2012_val_00000001 to ILSVRC2012_val_00050000",
        logits_npy_sha256=file_digest(output / "logits.npy"),
        labels_npy_sha256=file_digest(output / "labels.npy"),
    )
    (output / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Local path for the pinned source CSV.gz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(exist_ok=True, parents=True)
        urllib.request.urlretrieve(PINNED_URL, args.archive)
    convert(args.archive, args.out)


if __name__ == "__main__":
    main()

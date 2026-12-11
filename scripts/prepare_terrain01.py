"""Build labeled masks and a manifest for the frozen Version 1 split."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from lunar_hazard.data.polar_annotations import (
    parse_polar_annotation_acquisition_key,
    parse_polar_image_acquisition_key,
    prepare_polar_semantic_dataset,
)


def prepare(image_root, label_root, output_root, split_path):
    if (output_root / "manifest.csv").exists():
        raise FileExistsError(f"Prepared manifest already exists in {output_root}")
    with split_path.open(newline="", encoding="utf-8") as stream:
        membership = list(csv.DictReader(stream))
    if not membership or len({row["id"] for row in membership}) != len(membership):
        raise ValueError("Expected nonempty, unique image IDs in the split")

    images = defaultdict(list)
    for path in image_root.rglob("*.png"):
        images[path.stem].append(path)
    labels = defaultdict(list)
    for path in label_root.rglob("*.txt"):
        if key := parse_polar_annotation_acquisition_key(path):
            labels[key].append(path)

    mapping = []
    for record in membership:
        names = images[record["id"]]
        if len(names) != 1:
            raise ValueError(f"Expected one image for {record['id']}, found {len(names)}")
        image = names[0]
        parsed = parse_polar_image_acquisition_key(image)
        if not parsed or parsed["key"][0] != 1:
            raise ValueError(f"Expected the original Terrain 1 image path for {image}")
        candidates = labels[parsed["key"]]
        if len(candidates) != 1:
            raise ValueError(f"Expected one annotation for {image}, found {len(candidates)}")
        mapping.append({
            **record,
            "image": image.relative_to(image_root).as_posix(),
            "label": candidates[0].relative_to(label_root).as_posix(),
            "confirmed": 1,
        })
    if len({row["label"] for row in mapping}) != len(mapping):
        raise ValueError("One annotation matched multiple images")

    with TemporaryDirectory() as temp:
        approved = Path(temp) / "mapping.csv"
        with approved.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=mapping[0].keys())
            writer.writeheader()
            writer.writerows(mapping)
        return prepare_polar_semantic_dataset(
            approved, image_root, label_root, output_root,
            mapping_provenance={"membership": str(split_path), "pairing": "Official POLAR-Sim acquisition keys"},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    print(prepare(args.images, args.labels, args.output, Path("configs/terrain01_split.csv")))

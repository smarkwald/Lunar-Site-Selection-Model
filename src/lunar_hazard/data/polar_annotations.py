"""POLAR-Sim acquisition keys and Version 1 polygon rasterization."""
from pathlib import Path
import csv
import json
import re
import numpy as np
from PIL import Image, ImageDraw


SOURCE_TO_TARGET = {0: 255, 1: 0, 2: 1, 3: 2}


TARGET_CLASSES = {0: "ground", 1: "rock", 2: "shadow"}


POLAR_EXPOSURES = {16, 32, 64, 128, 256, 512, 1024}


def _sun_value(value):
    normalized = re.sub(r"[^a-z0-9]", "", value.casefold())
    return "nosun" if normalized == "nosun" else int(normalized)


def parse_polar_image_acquisition_key(path):
    """Parse the official image path independently of its camera timestamp."""
    text = Path(path).as_posix()
    terrain = re.search(r"(?:^|/)Terrain[_-]?(?P<terrain>\d+)(?:/|_)", text, re.I)
    position = re.search(r"(?:^|/)Pos(?P<position>[ABC])_\d+_L(?P<lighting>on|off)(?:/|$)", text, re.I)
    sun = re.search(r"(?:^|/)(?:Sun[_-]?(?P<angle>\d+)|(?P<nosun>(?:Sun[_-]?)?No[_-]?Sun))(?:/|$)", text, re.I)
    camera = re.search(r"^Cam(?P<side>[LR])[_-](?P<timestamp>[^_.]+)[_-](?P<exposure>\d+)\.(?:png|jpg|jpeg)$", Path(path).name, re.I)
    if not all((terrain, position, sun, camera)):
        return None
    exposure = int(camera.group("exposure"))
    if exposure not in POLAR_EXPOSURES:
        return None
    key = (int(terrain.group("terrain")), position.group("position").upper(), position.group("lighting").lower(),
           "nosun" if sun.group("nosun") else int(sun.group("angle")), camera.group("side").upper(), exposure)
    return {"key": key, "timestamp": camera.group("timestamp")}


def parse_polar_annotation_acquisition_key(path):
    """Parse an official POLAR-Sim label name without consulting image metadata."""
    match = re.fullmatch(
        r"(?P<terrain>\d+)_(?P<position>[ABC])_(?P<lighting>on|off)_(?P<sun>\d+|No_?Sun)_(?P<side>[LR])_(?P<exposure>\d+)\.txt",
        Path(path).name, re.I,
    )
    if not match:
        return None
    exposure = int(match.group("exposure"))
    if exposure not in POLAR_EXPOSURES:
        return None
    return (int(match.group("terrain")), match.group("position").upper(), match.group("lighting").lower(),
            _sun_value(match.group("sun")), match.group("side").upper(), exposure)


def read_yolo_polygons(label_path):
    """Parse normalized YOLO polygons and reject malformed/out-of-range coordinates."""
    polygons = []
    for line_number, line in enumerate(Path(label_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 7 or len(fields) % 2 == 0:
            raise ValueError(f"Invalid polygon at {label_path}:{line_number}")
        try:
            source_class = int(fields[0])
            coordinates = np.asarray([float(v) for v in fields[1:]], dtype=np.float64).reshape(-1, 2)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Invalid polygon value at {label_path}:{line_number}") from error
        if not np.isfinite(coordinates).all() or np.any((coordinates < 0) | (coordinates > 1)):
            raise ValueError(f"Non-normalized polygon at {label_path}:{line_number}")
        polygons.append((source_class, coordinates))
    if not polygons:
        raise ValueError(f"No polygons in {label_path}; absence is not treated as background")
    return polygons


def rasterize_yolo_polygons(label_path, image_size, source_to_target=SOURCE_TO_TARGET, ignore_index=255):
    """Rasterize in source-file order; later polygons overwrite earlier overlaps."""
    width, height = image_size
    mask = Image.new("L", (width, height), color=ignore_index)
    draw = ImageDraw.Draw(mask)
    polygons = read_yolo_polygons(label_path)
    for source_class, coordinates in polygons:
        if source_class not in source_to_target:
            raise ValueError(f"Unmapped source class {source_class} in {label_path}")
        points = [(float(x * (width - 1)), float(y * (height - 1))) for x, y in coordinates]
        draw.polygon(points, fill=int(source_to_target[source_class]))
    return np.asarray(mask, dtype=np.uint8), len(polygons)


def prepare_polar_semantic_dataset(mapping_csv, image_root, label_root, output_root, provenance="POLAR-Sim human Roboflow polygons",
                                   source_to_target=SOURCE_TO_TARGET, source_classes=None, mapping_provenance=None):
    """Convert only explicit image/annotation mappings; never guess correspondence."""
    image_root, label_root, output_root = Path(image_root), Path(label_root), Path(output_root)
    masks = output_root / "masks"; masks.mkdir(parents=True, exist_ok=True)
    with Path(mapping_csv).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"id", "image", "label", "split", "acquisition_group", "confirmed"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Mapping CSV requires columns: {sorted(required)}")
    groups, output = {}, []
    for row in rows:
        if row["confirmed"].strip().lower() not in {"1", "true", "yes"}:
            raise ValueError(f"Mapping row {row['id']} is not explicitly confirmed")
        groups.setdefault(row["acquisition_group"], set()).add(row["split"])
        image_path, label_path = image_root / row["image"], label_root / row["label"]
        if not image_path.exists() or not label_path.exists():
            raise FileNotFoundError(f"Missing explicit pair: {image_path}, {label_path}")
        with Image.open(image_path) as image:
            size = image.size
        mask, count = rasterize_yolo_polygons(label_path, size, source_to_target)
        mask_name = f"{row['id']}.png"; Image.fromarray(mask).save(masks / mask_name)
        output.append({"id": row["id"], "image": row["image"], "mask": mask_name, "split": row["split"], "terrain_id": "Terrain01",
                       "scene_id": row["acquisition_group"], "acquisition_group": row["acquisition_group"], "annotation": row["label"],
                       "annotation_provenance": provenance, "label_schema": "0=ground;1=rock;2=shadow;255=ignore", "polygon_count": count,
                       "evaluation_protocol": "single_terrain_internal_validation"})
    leaking = {g: sorted(s) for g, s in groups.items() if len(s) > 1}
    if leaking:
        raise ValueError(f"Acquisition-group split leakage: {leaking}")
    manifest = output_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0]); writer.writeheader(); writer.writerows(output)
    (output_root / "label_provenance.json").write_text(json.dumps({"source": provenance, "mapping_csv": str(Path(mapping_csv).resolve()),
        "class_mapping": source_to_target, "source_classes": source_classes, "classes": TARGET_CLASSES,
        "mapping_provenance": mapping_provenance, "polygon_overlap_policy": "annotation file order; later polygons overwrite earlier polygons",
        "samples": len(output),
        "limitation": "Human visual semantic labels; not physical landing-safety ground truth."}, indent=2), encoding="utf-8")
    return manifest

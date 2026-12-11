from pathlib import Path
import csv
from PIL import Image
from torch.utils.data import Dataset
from .transforms import PairedTransform

class PairedSegmentationDataset(Dataset):
    """Paired grayscale images and semantic masks with a configurable ignore index."""
    def __init__(self, root, split, image_dir="images", mask_dir="masks", manifest="manifest.csv",
                 image_extensions=(".png",), transform=None, ignore_index=255, allowed_labels=(0,1)):
        self.root, self.split, self.ignore_index = Path(root), split, ignore_index
        self.allowed_labels = {int(x) for x in allowed_labels}
        self.transform = transform or PairedTransform()
        manifest_path = self.root / manifest
        if not manifest_path.exists():
            raise FileNotFoundError(f"Explicit split manifest required: {manifest_path}")
        with manifest_path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("split") == split]
        self.samples = []
        for row in rows:
            image = self.root / image_dir / row["image"]
            mask = self.root / mask_dir / row["mask"]
            if image.suffix.lower() not in {e.lower() for e in image_extensions}: raise ValueError(f"Unsupported image extension: {image}")
            if not image.exists() or not mask.exists(): raise FileNotFoundError(f"Missing pair: {image}, {mask}")
            self.samples.append((image, mask, row))
        if not self.samples: raise ValueError(f"No samples for split '{split}'")
    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        image_path, mask_path, metadata = self.samples[index]
        with Image.open(image_path) as im:
            image = im.copy() if im.mode in {"L","I","I;16","I;16L","I;16B"} else im.convert("L")
        with Image.open(mask_path) as ma: mask = ma.convert("L")
        if image.size != mask.size: raise ValueError(f"Dimension mismatch: {image_path} and {mask_path}")
        image, mask = self.transform(image, mask, metadata)
        valid = mask == self.ignore_index
        for label in self.allowed_labels: valid |= mask == label
        if not bool(valid.all()): raise ValueError(f"Invalid labels in {mask_path}")
        return {"image": image, "mask": mask, "id": metadata.get("id", image_path.stem), "metadata": metadata}

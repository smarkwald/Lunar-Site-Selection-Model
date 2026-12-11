import numpy as np
import torch
from PIL import Image
from .roi import crop_pair_to_roi, validate_roi_config

class PairedTransform:
    """Deterministic paired resize plus image-only normalization."""
    def __init__(self, size=None, mean=(0.5,), std=(0.25,), image_scale=255.0, roi=None):
        self.size, self.mean, self.std, self.image_scale = size, float(mean[0]), float(std[0]), float(image_scale)
        self.roi=validate_roi_config(roi)
        if self.image_scale <= 0: raise ValueError("image_scale must be positive")
    def __call__(self, image, mask, metadata=None):
        image,mask=crop_pair_to_roi(image,mask,self.roi,metadata)
        if self.size:
            hw = (int(self.size[1]), int(self.size[0]))
            image = image.resize(hw, Image.Resampling.BILINEAR)
            mask = mask.resize(hw, Image.Resampling.NEAREST)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).unsqueeze(0) / self.image_scale
        y = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy())
        return (x - self.mean) / self.std, y

"""Documented camera-specific crop and paired image/mask preprocessing."""
import math
from .polar_annotations import parse_polar_image_acquisition_key


def validate_roi_config(config):
    config=dict(config or {"mode":"none"}); mode=config.get("mode","none")
    if mode not in {"none","fixed_roi","camera_fixed_roi"}:
        raise ValueError("ROI mode must be 'none', 'fixed_roi', or 'camera_fixed_roi'")
    if mode=="none": return {"mode":"none"}
    if mode=="camera_fixed_roi":
        unknown=config.get("unknown_camera","full_image")
        if unknown not in {"full_image","error"}: raise ValueError("unknown_camera must be 'full_image' or 'error'")
        rois=config.get("rois")
        if not isinstance(rois,dict) or not rois: raise ValueError("camera_fixed_roi requires a non-empty rois mapping")
        normalized={key:validate_roi_config({"mode":"fixed_roi",**value}) for key,value in rois.items()}
        return {"mode":"camera_fixed_roi","group_by":"terrain_position_side","unknown_camera":unknown,"rois":normalized}
    coordinates={name:float(config[name]) for name in ("x_min","y_min","x_max","y_max")}
    if not (0<=coordinates["x_min"]<coordinates["x_max"]<=1 and 0<=coordinates["y_min"]<coordinates["y_max"]<=1):
        raise ValueError(f"Invalid normalized ROI coordinates: {coordinates}")
    return {"mode":"fixed_roi",**coordinates}


def camera_roi_group(metadata):
    """Return an inference-available geometry key from an image path or manifest row."""
    path=metadata.get("image") if isinstance(metadata,dict) else metadata
    parsed=parse_polar_image_acquisition_key(path) if path else None
    if not parsed: return None
    terrain,position,_,_,side,_=parsed["key"]
    return f"terrain={terrain};position={position};side={side}"


def resolve_roi_config(config, metadata=None):
    roi=validate_roi_config(config)
    if roi["mode"]!="camera_fixed_roi": return roi
    group=camera_roi_group(metadata)
    if group in roi["rois"]: return roi["rois"][group]
    if roi["unknown_camera"]=="full_image": return {"mode":"none"}
    raise ValueError(f"No camera-specific ROI for metadata: {metadata}")


def normalized_roi_box(size, config, metadata=None):
    """Convert a normalized ROI to a conservative PIL box (left, upper, right, lower)."""
    width,height=size; roi=resolve_roi_config(config,metadata)
    if roi["mode"]=="none": return (0,0,width,height)
    box=(math.floor(roi["x_min"]*width),math.floor(roi["y_min"]*height),
         math.ceil(roi["x_max"]*width),math.ceil(roi["y_max"]*height))
    if box[0]>=box[2] or box[1]>=box[3]: raise ValueError(f"ROI is empty at image size {size}: {box}")
    return box


def crop_pair_to_roi(image, mask, config, metadata=None):
    if image.size!=mask.size: raise ValueError("Image and mask dimensions differ before ROI crop")
    box=normalized_roi_box(image.size,config,metadata)
    return image.crop(box),mask.crop(box)

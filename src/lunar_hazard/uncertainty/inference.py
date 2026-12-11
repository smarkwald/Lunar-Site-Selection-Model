"""Checkpoint-compatible original-resolution probability inference."""
from pathlib import Path
import json
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch

from .projection import inverse_map_logits
from ..analysis.visualization import CLASS_COLORS
from ..data.roi import normalized_roi_box
from ..data.transforms import PairedTransform
from ..models import UNet
from ..utils.checkpoint_contract import _validate_checkpoint_contract
from ..utils.checkpointing import load_checkpoint
from ..utils.device import select_device
from .metrics import probability_uncertainty


class ProbabilityPredictor:
    """Deterministic softmax predictor using the exact saved preprocessing contract."""
    def __init__(self,cfg,checkpoint):
        self.cfg=cfg; self.device=select_device(cfg.get("device","auto")); self.model=UNet(**cfg["model"]).to(self.device); saved=load_checkpoint(checkpoint,self.model,map_location=self.device,restore_rng=False); _validate_checkpoint_contract(cfg,saved.get("config",{})); self.model.eval(); self.checkpoint_epoch=saved.get("epoch")
    def predict(self,image,metadata=None):
        data=self.cfg["data"]; roi=self.cfg.get("preprocessing",{}).get("roi",{"mode":"none"}); metadata=metadata or {"image":"unknown"}
        source=image.copy() if image.mode in {"L","I","I;16","I;16L","I;16B"} else image.convert("L"); dummy=Image.new("L",source.size,color=data.get("ignore_index",255))
        transform=PairedTransform(data.get("resize"),data.get("mean",[.5]),data.get("std",[.25]),data.get("image_scale",255),roi); tensor,_=transform(source,dummy,metadata); box=normalized_roi_box(source.size,roi,metadata)
        with torch.no_grad(): logits=self.model(tensor.unsqueeze(0).to(self.device))
        mapped,coverage=inverse_map_logits(logits,source.size,box); probabilities=torch.softmax(mapped,dim=0).cpu().numpy(); coverage=coverage.cpu().numpy()
        if not np.allclose(probabilities[:,coverage].sum(0),1,atol=1e-5): raise RuntimeError("Softmax probabilities do not sum to one")
        return probabilities,coverage,box


def _uint16_map(array):
    return Image.fromarray(np.round(np.clip(array,0,1)*65535).astype(np.uint16))


def infer_single_image(cfg,checkpoint,image_path,output_dir):
    """Write original-size semantic probabilities and uncertainty without ground truth."""
    image_path=Path(image_path); output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    with Image.open(image_path) as opened: image=opened.copy()
    predictor=ProbabilityPredictor(cfg,checkpoint)
    synchronized=bool(predictor.device.type=="cuda")
    if synchronized: torch.cuda.synchronize(predictor.device)
    started=time.perf_counter()
    probabilities,coverage,box=predictor.predict(image,{"image":str(image_path)})
    if synchronized: torch.cuda.synchronize(predictor.device)
    runtime_seconds=time.perf_counter()-started
    covered_probabilities=probabilities[:,coverage]
    if not np.isfinite(covered_probabilities).all(): raise RuntimeError("Inference produced non-finite covered probabilities")
    metrics=probability_uncertainty(covered_probabilities,axis=0)
    prediction=np.zeros(coverage.shape,dtype=np.uint8); prediction[coverage]=probabilities[:,coverage].argmax(0); confidence=np.full(coverage.shape,np.nan,np.float32); entropy=np.full(coverage.shape,np.nan,np.float32); margin=np.full(coverage.shape,np.nan,np.float32)
    confidence[coverage]=metrics["confidence"]; entropy[coverage]=metrics["entropy"]; margin[coverage]=metrics["margin"]; uncertainty=1-confidence
    image.save(output/"original_image.png")
    np.save(output/"predicted_segmentation.npy",prediction)
    Image.fromarray(prediction).save(output/"predicted_segmentation.png"); color=(CLASS_COLORS(np.clip(prediction/2,0,1))*255).astype(np.uint8); color[~coverage]=[32,32,32,255]; Image.fromarray(color,"RGBA").save(output/"predicted_segmentation_color.png")
    np.save(output/"class_probabilities.npy",probabilities.astype(np.float32)); np.save(output/"confidence.npy",confidence); np.save(output/"uncertainty.npy",uncertainty); np.save(output/"entropy.npy",entropy); np.save(output/"margin.npy",margin)
    for index,name in enumerate(cfg["data"].get("class_names",["ground","rock","shadow"])): _uint16_map(np.nan_to_num(probabilities[index])).save(output/f"probability_{name}.png")
    _uint16_map(np.nan_to_num(confidence)).save(output/"confidence.png"); _uint16_map(np.nan_to_num(uncertainty)).save(output/"uncertainty.png"); _uint16_map(np.nan_to_num(entropy)).save(output/"entropy.png")
    fig,axes=plt.subplots(1,4,figsize=(14,3.5)); axes[0].imshow(image,cmap="gray"); axes[0].set_title("Original image"); axes[1].imshow(color); axes[1].set_title("Semantic segmentation"); im=axes[2].imshow(confidence,cmap="viridis",vmin=0,vmax=1); axes[2].set_title("Max softmax confidence"); fig.colorbar(im,ax=axes[2],fraction=.046); im=axes[3].imshow(entropy,cmap="magma",vmin=0,vmax=1); axes[3].set_title("Normalized entropy"); fig.colorbar(im,ax=axes[3],fraction=.046)
    names=cfg["data"].get("class_names",["ground","rock","shadow"]); handles=[Patch(facecolor=CLASS_COLORS(index/max(1,len(names)-1)),label=name.title()) for index,name in enumerate(names)]; axes[1].legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,-.18),ncol=len(names),frameon=False,fontsize=8)
    for ax in axes: ax.axis("off")
    fig.tight_layout(); fig.savefig(output/"uncertainty_composite.png",dpi=300,bbox_inches="tight"); fig.savefig(output/"uncertainty_composite.pdf",bbox_inches="tight"); plt.close(fig)
    shutil.copyfile(output/"uncertainty_composite.png",output/"figure_a_end_to_end_inference.png")
    shutil.copyfile(output/"uncertainty_composite.pdf",output/"figure_a_end_to_end_inference.pdf")
    expected=["original_image.png","predicted_segmentation.png","predicted_segmentation.npy","predicted_segmentation_color.png","class_probabilities.npy","confidence.npy","entropy.npy","margin.npy","uncertainty.npy","confidence.png","entropy.png","uncertainty.png","uncertainty_composite.png","uncertainty_composite.pdf","figure_a_end_to_end_inference.png","figure_a_end_to_end_inference.pdf"]
    expected += [f"probability_{name}.png" for name in cfg["data"].get("class_names",["ground","rock","shadow"])]
    result={"schema_version":1,"ground_truth_used":False,"image":str(image_path.resolve()),"image_identifier":image_path.name,"output_dir":str(output.resolve()),"original_size":list(image.size),"probability_array_shape":list(probabilities.shape),"map_shape":list(coverage.shape),"coordinate_system":"original input-image pixels","roi_pixel_box":list(box),"coverage_pixels":int(coverage.sum()),"probability_sum_max_abs_error":float(np.max(np.abs(covered_probabilities.sum(0)-1))),"finite_covered_probabilities":True,"confidence_range":[float(np.nanmin(confidence)),float(np.nanmax(confidence))],"entropy_range":[float(np.nanmin(entropy)),float(np.nanmax(entropy))],"inference_runtime_seconds":runtime_seconds,"gpu_synchronized_for_timing":synchronized,"device":str(predictor.device),"checkpoint":str(Path(checkpoint).resolve()),"checkpoint_epoch":predictor.checkpoint_epoch,"preprocessing":{"resize":cfg["data"].get("resize"),"image_scale":cfg["data"].get("image_scale"),"mean":cfg["data"].get("mean"),"std":cfg["data"].get("std"),"roi":cfg.get("preprocessing",{}).get("roi",{"mode":"none"})},"output_files":expected}
    (output/"inference_metadata.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    expected.append("inference_metadata.json")
    manifest={"schema_version":1,"files":[{"name":name,"bytes":(output/name).stat().st_size} for name in expected],"ground_truth_inputs":[]}
    (output/"output_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    result["output_files"]=expected+["output_manifest.json"]
    return result

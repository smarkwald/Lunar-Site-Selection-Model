import torch
import torch.nn.functional as F


def inverse_map_logits(logits, original_size, pixel_box):
    """Bilinearly map class logits into one original-image pixel box."""
    width,height=original_size; left,top,right,bottom=pixel_box
    if logits.ndim!=4 or logits.shape[0]!=1: raise ValueError("Expected logits shaped [1,C,H,W]")
    resized=F.interpolate(logits,size=(bottom-top,right-left),mode="bilinear",align_corners=False)[0]
    output=torch.full((logits.shape[1],height,width),float("nan"),dtype=resized.dtype,device=resized.device)
    coverage=torch.zeros((height,width),dtype=torch.bool,device=resized.device)
    output[:,top:bottom,left:right]=resized; coverage[top:bottom,left:right]=True
    return output,coverage

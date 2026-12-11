import torch
import torch.nn.functional as F

def masked_bce_loss(logits, targets, ignore_index=255):
    targets=targets.unsqueeze(1) if targets.ndim==3 else targets; valid=targets!=ignore_index
    if not valid.any(): return logits.sum()*0
    return F.binary_cross_entropy_with_logits(logits[valid],targets[valid].float())

def dice_loss(logits, targets, ignore_index=255, smooth=1e-6):
    targets=targets.unsqueeze(1) if targets.ndim==3 else targets; valid=targets!=ignore_index
    if not valid.any(): return logits.sum()*0
    p=torch.sigmoid(logits)[valid]; t=targets[valid].float()
    return 1-(2*(p*t).sum()+smooth)/(p.sum()+t.sum()+smooth)

def multiclass_dice_loss(logits,targets,ignore_index=255,smooth=1e-6):
    valid=targets!=ignore_index
    if not valid.any(): return logits.sum()*0
    safe_targets=targets.clone(); safe_targets[~valid]=0
    one_hot=F.one_hot(safe_targets,num_classes=logits.shape[1]).permute(0,3,1,2).float()
    valid_channels=valid.unsqueeze(1); probabilities=torch.softmax(logits,dim=1)*valid_channels; one_hot*=valid_channels
    intersection=(probabilities*one_hot).sum(dim=(0,2,3)); denominator=probabilities.sum(dim=(0,2,3))+one_hot.sum(dim=(0,2,3))
    present=denominator>0
    return 1-((2*intersection[present]+smooth)/(denominator[present]+smooth)).mean()

def segmentation_loss(logits, targets, kind="combined", ignore_index=255, dice_weight=.5, class_weights=None):
    if kind=="bce": return masked_bce_loss(logits,targets,ignore_index)
    if kind=="dice": return dice_loss(logits,targets,ignore_index)
    if kind=="combined": return (1-dice_weight)*masked_bce_loss(logits,targets,ignore_index)+dice_weight*dice_loss(logits,targets,ignore_index)
    if kind in {"cross_entropy","multiclass_combined"}:
        weights=None if class_weights is None else torch.as_tensor(class_weights,dtype=logits.dtype,device=logits.device)
        ce=F.cross_entropy(logits,targets.long(),weight=weights,ignore_index=ignore_index)
        return ce if kind=="cross_entropy" else (1-dice_weight)*ce+dice_weight*multiclass_dice_loss(logits,targets,ignore_index)
    raise ValueError(f"Unknown loss: {kind}")

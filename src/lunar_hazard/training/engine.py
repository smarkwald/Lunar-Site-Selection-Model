import json, logging
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from ..data import PairedSegmentationDataset
from ..data.transforms import PairedTransform
from ..models import UNet
from ..utils.device import select_device
from ..utils.reproducibility import seed_everything
from ..utils.checkpointing import save_checkpoint, load_checkpoint
from .losses import segmentation_loss
from .metrics import BinarySegmentationMetrics, MulticlassSegmentationMetrics

log=logging.getLogger(__name__)
def _loader(cfg, split, shuffle=False):
    d=cfg["data"]; roi=cfg.get("preprocessing",{}).get("roi",{"mode":"none"})
    transform=PairedTransform(d.get("resize"),d.get("mean",[.5]),d.get("std",[.25]),d.get("image_scale",255.0),roi)
    ds=PairedSegmentationDataset(d["root"],split,d.get("image_dir","images"),d.get("mask_dir","masks"),d.get("manifest","manifest.csv"),d.get("image_extensions",[".png"]),transform,d.get("ignore_index",255),d.get("allowed_labels",[0,1]))
    limit=d.get(f"max_{split}_samples")
    if limit: ds=Subset(ds,range(min(int(limit),len(ds))))
    return DataLoader(ds,batch_size=cfg["training"]["batch_size"],shuffle=shuffle,num_workers=d.get("num_workers",0))

def build_model(cfg): return UNet(**cfg["model"])
def evaluate(model, loader, device, cfg):
    classes=cfg["model"].get("out_channels",1); names=cfg["data"].get("class_names")
    metric=BinarySegmentationMetrics(cfg["training"].get("threshold",.5),cfg["data"].get("ignore_index",255)) if classes==1 else MulticlassSegmentationMetrics(classes,cfg["data"].get("ignore_index",255),names)
    model.eval(); total=0.; batches=0
    with torch.no_grad():
        for batch in loader:
            x,y=batch["image"].to(device),batch["mask"].to(device); logits=model(x); total+=segmentation_loss(logits,y,cfg["training"]["loss"],cfg["data"].get("ignore_index",255),cfg["training"].get("dice_weight",.5),cfg["training"].get("class_weights")).item(); batches+=1
            if classes==1: metric.update(torch.sigmoid(logits).cpu().numpy(),y.unsqueeze(1).cpu().numpy())
            else: metric.update(logits.argmax(1).cpu().numpy(),y.cpu().numpy())
    result=metric.compute(); result["loss"]=total/max(1,batches); return result

def train(cfg):
    seed_everything(cfg.get("seed",42)); device=select_device(cfg.get("device","auto")); model=build_model(cfg).to(device); tr=cfg["training"]
    history_path=cfg.get("outputs",{}).get("history"); history=[]
    if tr.get("resume") and history_path and Path(history_path).exists(): history=json.loads(Path(history_path).read_text(encoding="utf-8"))
    optimizer=torch.optim.AdamW(model.parameters(),lr=tr["learning_rate"],weight_decay=tr.get("weight_decay",0)); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,tr["epochs"]) if tr.get("scheduler")=="cosine" else None
    amp=bool(tr.get("mixed_precision",False) and device.type=="cuda"); scaler=torch.amp.GradScaler("cuda",enabled=amp); start=0; best=-1.
    if tr.get("resume"):
        cp=load_checkpoint(tr["resume"],model,optimizer,scheduler,scaler,device); start=cp["epoch"]+1; best=cp["best_metric"]; log.info("Resuming at epoch %d",start)
    train_loader,val_loader=_loader(cfg,"train",True),_loader(cfg,"val")
    for epoch in range(start,tr["epochs"]):
        model.train(); running=0.
        for batch in train_loader:
            x,y=batch["image"].to(device),batch["mask"].to(device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp): logits=model(x); loss=segmentation_loss(logits,y,tr["loss"],cfg["data"].get("ignore_index",255),tr.get("dice_weight",.5),tr.get("class_weights"))
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(optimizer); scaler.update(); running+=loss.detach().item()
        if scheduler: scheduler.step()
        train_loss=running/max(1,len(train_loader)); metrics=evaluate(model,val_loader,device,cfg)
        metric_name="iou" if cfg["model"].get("out_channels",1)==1 else "macro_iou"; score=metrics[metric_name] if metrics[metric_name] is not None else -1
        history.append({"epoch":epoch,"train_loss":train_loss,"validation":metrics}); log.info("epoch=%d train_loss=%.4f val=%s",epoch,train_loss,metrics)
        improved=score>best
        if improved: best=score
        latest=Path(cfg["outputs"]["checkpoint"])
        save_checkpoint(latest,model,optimizer,epoch,best,cfg,scheduler,scaler)
        if improved:
            best_path=latest.with_name(f"{latest.stem}.best{latest.suffix}")
            save_checkpoint(best_path,model,optimizer,epoch,best,cfg,scheduler,scaler)
        if history_path:
            path=Path(history_path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(history,indent=2),encoding="utf-8")
    return model, {"best_validation_iou":best,"device":str(device),"parameters":model.parameter_count,"history":history_path}

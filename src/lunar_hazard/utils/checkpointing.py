from pathlib import Path
import torch
from .reproducibility import rng_state, restore_rng_state

def save_checkpoint(path, model, optimizer, epoch, best_metric, config, scheduler=None, scaler=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "scaler": scaler.state_dict() if scaler else None, "epoch": epoch,
                "best_metric": best_metric, "config": config, "rng_state": rng_state()}, path)

def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu", restore_rng=True):
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint.get("optimizer"): optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler"): scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and checkpoint.get("scaler"): scaler.load_state_dict(checkpoint["scaler"])
    if restore_rng: restore_rng_state(checkpoint.get("rng_state"))
    return checkpoint

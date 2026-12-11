def _validate_checkpoint_contract(cfg, checkpoint_cfg):
    if cfg.get("preprocessing",{"roi":{"mode":"none"}})!=checkpoint_cfg.get("preprocessing",{"roi":{"mode":"none"}}):
        raise ValueError("Configuration differs from checkpoint at preprocessing")
    for section,keys in {"model":cfg["model"].keys(),"data":("resize","image_scale","mean","std","ignore_index","allowed_labels","evaluation_split")}.items():
        for key in keys:
            if cfg.get(section,{}).get(key)!=checkpoint_cfg.get(section,{}).get(key):
                raise ValueError(f"Configuration differs from checkpoint at {section}.{key}")

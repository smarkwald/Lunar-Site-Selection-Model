import argparse
import json

from lunar_hazard.uncertainty import infer_single_image
from lunar_hazard.utils.config import load_config


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Single-image deterministic softmax uncertainty inference")
    parser.add_argument("--config",required=True); parser.add_argument("--checkpoint",required=True); parser.add_argument("--image",required=True); parser.add_argument("--output-dir",required=True)
    args=parser.parse_args(); print(json.dumps(infer_single_image(load_config(args.config),args.checkpoint,args.image,args.output_dir),indent=2))

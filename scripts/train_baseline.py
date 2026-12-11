import argparse, logging
from lunar_hazard.utils.config import load_config
from lunar_hazard.training import train

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/model_b.yaml"); a=p.parse_args(); logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s"); print(train(load_config(a.config))[1])

"""Evaluate Model B segmentation and predictive uncertainty on the validation split."""

import argparse

from lunar_hazard.analysis.uncertainty_baseline import run_uncertainty_baseline
from lunar_hazard.analysis.uncertainty_visualization import generate_uncertainty_figures
from lunar_hazard.utils.config import load_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_b.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-validation-count", type=int, default=35)
    args = parser.parse_args()
    path, report = run_uncertainty_baseline(
        load_config(args.config), args.checkpoint, args.output_dir,
        expected_validation_count=args.expected_validation_count,
    )
    generate_uncertainty_figures(report, args.output_dir)
    print(path)

#!/usr/bin/env python
"""Fine-tune the boundary classifier. See configs/boundary.yaml."""

import argparse

from lecture_navigator.segmentation.train import train
from lecture_navigator.utils.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/boundary.yaml")
    ap.add_argument("--model-name")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--output-dir")
    ap.add_argument("--report-to", help="none | wandb | tensorboard")
    a = ap.parse_args()
    train(
        load_config(
            a.config,
            {
                "model_name": a.model_name,
                "epochs": a.epochs,
                "learning_rate": a.learning_rate,
                "output_dir": a.output_dir,
                "report_to": a.report_to,
            },
        )
    )

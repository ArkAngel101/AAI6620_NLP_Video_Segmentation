#!/usr/bin/env python
"""Fine-tune the T5-small title generator. See configs/title.yaml."""

import argparse

from lecture_navigator.titling.train import train
from lecture_navigator.utils.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/title.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--output-dir")
    ap.add_argument("--report-to", help="none | wandb | tensorboard")
    a = ap.parse_args()
    train(
        load_config(
            a.config,
            {
                "epochs": a.epochs,
                "learning_rate": a.learning_rate,
                "output_dir": a.output_dir,
                "report_to": a.report_to,
            },
        )
    )

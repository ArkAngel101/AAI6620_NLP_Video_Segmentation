"""Fine-tune the boundary classifier on YTSeg.

Usage:  python scripts/train_boundary.py --config configs/boundary.yaml
Hyperparameters are tuned on the validation split ONLY (never the test split).
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from lecture_navigator.segmentation.dataset import BoundaryDataset
from lecture_navigator.segmentation.model import build_boundary_model
from lecture_navigator.utils.compat import warmup_kwargs
from lecture_navigator.utils.seed import set_seed


class WeightedTrainer(Trainer):
    """Cross-entropy with a positive-class weight to counter extreme label imbalance."""

    def __init__(self, *args, pos_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = torch.tensor([1.0, self.pos_weight], device=outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return {"precision": p, "recall": r, "f1": f1}


def train(cfg: dict) -> None:
    set_seed(cfg.get("seed", 42))
    tokenizer, model = build_boundary_model(cfg["model_name"])

    ds_kwargs = dict(
        tokenizer=tokenizer,
        left_context=cfg["left_context"],
        right_context=cfg["right_context"],
        max_length=cfg["max_length"],
    )
    train_ds = BoundaryDataset(
        cfg["train_file"],
        max_videos=cfg.get("max_train_videos"),
        neg_pos_ratio=cfg.get("neg_pos_ratio"),
        **ds_kwargs,
    )
    # Validation keeps the natural class balance's *subsampled* form for fast model selection;
    # final boundary F1 / Pk / WindowDiff are computed at video level by the eval framework.
    val_ds = BoundaryDataset(
        cfg["val_file"],
        max_videos=cfg.get("max_val_videos"),
        neg_pos_ratio=cfg.get("val_neg_pos_ratio", 5),
        **ds_kwargs,
    )

    args = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"] * 2,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
        **warmup_kwargs(cfg.get("warmup_ratio", 0.06)),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        report_to=cfg.get("report_to", "none"),
        seed=cfg.get("seed", 42),
        logging_steps=50,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        pos_weight=cfg.get("pos_weight", 1.0),
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"] + "/best")
    tokenizer.save_pretrained(cfg["output_dir"] + "/best")

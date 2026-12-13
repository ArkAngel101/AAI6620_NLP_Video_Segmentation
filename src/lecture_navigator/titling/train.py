"""Fine-tune T5-small on YTSeg (segment text -> chapter title).

Input contract (Abhishek's preprocessing): JSONL, one {"text": str, "title": str} per segment.
Usage:  python scripts/train_title.py --config configs/title.yaml
"""

from __future__ import annotations

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from lecture_navigator.segmentation.gaps import read_jsonl
from lecture_navigator.utils.compat import warmup_kwargs
from lecture_navigator.utils.seed import set_seed

PREFIX = "generate title: "


class TitleDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_input_len=512, max_target_len=32, max_examples=None):
        rows = read_jsonl(path)
        self.rows = rows[:max_examples] if max_examples else rows
        self.tok, self.mi, self.mt = tokenizer, max_input_len, max_target_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        enc = self.tok(PREFIX + r["text"], truncation=True, max_length=self.mi)
        enc["labels"] = self.tok(text_target=r["title"], truncation=True, max_length=self.mt)["input_ids"]
        return enc


def train(cfg: dict) -> None:
    set_seed(cfg.get("seed", 42))
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])
    kw = dict(max_input_len=cfg["max_input_len"], max_target_len=cfg["max_target_len"])
    train_ds = TitleDataset(cfg["train_file"], tok, max_examples=cfg.get("max_train_examples"), **kw)
    val_ds = TitleDataset(cfg["val_file"], tok, max_examples=cfg.get("max_val_examples"), **kw)

    args = Seq2SeqTrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"] * 2,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
        **warmup_kwargs(cfg.get("warmup_ratio", 0.05)),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,  # T5 is unstable in fp16; use bf16 on Ampere+ GPUs via config if wanted
        bf16=bool(cfg.get("bf16", False)) and torch.cuda.is_available(),
        report_to=cfg.get("report_to", "none"),
        seed=cfg.get("seed", 42),
        logging_steps=50,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"] + "/best")
    tok.save_pretrained(cfg["output_dir"] + "/best")

"""Boundary classifier: fine-tuned MiniLM/BERT-base sequence classifier over a sentence window."""

from __future__ import annotations

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def build_boundary_model(model_name: str = "microsoft/MiniLM-L12-H384-uncased"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "no_boundary", 1: "boundary"},
        label2id={"no_boundary": 0, "boundary": 1},
    )
    return tokenizer, model

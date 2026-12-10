"""Title generation inference (fine-tuned T5-small)."""

from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PREFIX = "generate title: "  # must match titling.train.PREFIX


class TitleGenerator:
    def __init__(self, model_dir: str, max_input_len: int = 512, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()
        self.max_input_len = max_input_len

    @torch.no_grad()
    def generate(
        self, texts: list[str], batch_size: int = 16, num_beams: int = 4, max_new_tokens: int = 24
    ) -> list[str]:
        out: list[str] = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(
                [PREFIX + t for t in texts[i : i + batch_size]],
                truncation=True,
                max_length=self.max_input_len,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            ids = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new_tokens)
            out.extend(self.tok.batch_decode(ids, skip_special_tokens=True))
        return [t.strip() for t in out]

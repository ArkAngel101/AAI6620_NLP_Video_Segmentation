"""Synthetic data generators for tests and the end-to-end smoke run (``make smoke``).

Produces YTSeg-like raw records (both upstream schemas) and topic-structured sentences whose
true boundaries are known. Never report numbers computed on this data.
"""

from __future__ import annotations

import random

TOPICS = {
    "gradient": "gradient descent learning rate weights update loss minimize step".split(),
    "backprop": "backpropagation chain rule derivative layer neuron error signal".split(),
    "eigen": "eigenvalue eigenvector matrix linear transformation diagonal basis".split(),
    "bayes": "bayes prior posterior likelihood probability evidence conditional".split(),
    "sorting": "sorting quicksort pivot partition array merge recursion".split(),
    "hashing": "hash table collision bucket key chaining probing".split(),
}
FILLER = "so and the we this is that you can now here".split()


def topic_sentence(rng: random.Random, topic: str, n_words: int = 10) -> str:
    vocab = TOPICS[topic]
    words = [rng.choice(vocab) if rng.random() < 0.6 else rng.choice(FILLER) for _ in range(n_words)]
    return " ".join(words).capitalize() + "."


def make_raw_video(
    video_id: str,
    sizes: list[int],
    topics: list[str] | None = None,
    convention: str = "end",
    seed: int = 0,
    with_markers: bool = True,
    old_schema: bool = False,
) -> dict:
    """A raw YTSeg-like record. ``sizes`` = sentences per chapter."""
    rng = random.Random(seed)
    topics = topics or [list(TOPICS)[i % len(TOPICS)] for i in range(len(sizes))]
    sents, start_labels = [], []
    for n, t in zip(sizes, topics):
        for j in range(n):
            sents.append(topic_sentence(rng, t))
            start_labels.append(1 if j == 0 else 0)
    n = len(sents)
    if convention == "start":
        binary = start_labels[:]
        binary[0] = 0  # upstream files often leave position 0 unmarked
    else:
        binary = [0] * n
        for i in range(1, n):
            if start_labels[i]:
                binary[i - 1] = 1
    titles = [f"{t.title()} part {k}" for k, t in enumerate(topics)]
    if old_schema:
        return {"video_id": video_id, "channel_id": "UC1", "text": sents, "targets": "".join(map(str, binary))}
    marked, idx = [], 0
    for k, size in enumerate(sizes):
        marked.append(f"[CSTART] {titles[k]} [CEND]")
        marked.extend(sents[idx : idx + size])
        idx += size
    rec = {
        "video_id": video_id,
        "channel_id": "UC" + str(seed % 3),
        "text_ref": sents,
        "target_binary_ref": "|=" + "".join(map(str, binary)),
        "chapter_titles": titles,
        "chapter_timestamps": [float(sum(sizes[:k]) * 5) for k in range(len(sizes))],
        "duration": n * 5.0,
        "speaker_category": ["single", "single_weak", "multiple"][seed % 3],
        "num_speakers": 1 + seed % 3,
        # ASR variant: drop a word from every 3rd sentence (simulated recognition errors)
        "text_wt": [(" ".join(s.split()[:-2]) + ".") if i % 3 == 0 else s for i, s in enumerate(sents)],
        "target_binary_wt": "|=" + "".join(map(str, binary)),
    }
    if with_markers:
        rec["target_text_ref"] = "\n".join(marked)
    return rec


# ------------------------------------------------------------------------------------------
# tiny offline models (exercise the real transformers / sentence-transformers code paths)
# ------------------------------------------------------------------------------------------
def _tiny_vocab() -> list[str]:
    words = sorted({w for v in TOPICS.values() for w in v} | set(FILLER))
    words += "what does lecture say about how why part intro".split()
    return ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words + list("abcdefghijklmnopqrstuvwxyz0123456789.,?")


def build_tiny_models(out_dir, seed: int = 0) -> dict[str, str]:
    """Create randomly initialised, ~1 MB models with the same interfaces as the real ones.

    Returns paths for: ``bert`` (sequence classifier = boundary-model init / cross-encoder),
    ``sbert`` (SentenceTransformer), ``t5`` (seq2seq title model). They produce meaningless
    outputs; they exist so integration tests run the *real* training and inference code offline.
    """
    from pathlib import Path

    import torch
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertModel,
        BertTokenizerFast,
        T5Config,
        T5ForConditionalGeneration,
    )

    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab_file = out / "vocab.txt"
    vocab_file.write_text("\n".join(_tiny_vocab()) + "\n")
    tok = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    small = dict(vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                 intermediate_size=64, max_position_embeddings=512)

    paths = {}
    p = out / "tiny-bert-cls"
    BertForSequenceClassification(BertConfig(**small, num_labels=2)).save_pretrained(p)
    tok.save_pretrained(p)
    paths["bert"] = str(p)

    p = out / "tiny-cross-encoder"
    BertForSequenceClassification(BertConfig(**small, num_labels=1)).save_pretrained(p)
    tok.save_pretrained(p)
    paths["cross_encoder"] = str(p)

    from sentence_transformers import SentenceTransformer, models

    p_base = out / "tiny-bert-base"
    BertModel(BertConfig(**small)).save_pretrained(p_base)
    tok.save_pretrained(p_base)
    word = models.Transformer(str(p_base), max_seq_length=128)
    st = SentenceTransformer(modules=[word, models.Pooling(word.get_word_embedding_dimension(), "mean")])
    p = out / "tiny-sbert"
    st.save(str(p))
    paths["sbert"] = str(p)

    p = out / "tiny-t5"
    cfg = T5Config(vocab_size=tok.vocab_size, d_model=32, d_kv=16, d_ff=64, num_layers=2, num_heads=2,
                   pad_token_id=tok.pad_token_id, eos_token_id=tok.sep_token_id, decoder_start_token_id=tok.pad_token_id)
    T5ForConditionalGeneration(cfg).save_pretrained(p)
    t5_tok = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True,
                               model_input_names=["input_ids", "attention_mask"])  # like T5's tokenizer
    t5_tok.save_pretrained(p)
    paths["t5"] = str(p)
    return paths

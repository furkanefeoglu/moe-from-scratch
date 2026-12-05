"""
Prepare TinyStories: train a small BPE tokenizer and write token ids to .bin files.

    python data.py                       # default: 300k stories (~60M tokens)
    python data.py --n_train 100000      # smaller / faster
    python data.py --text_file my.txt    # use a local text file instead (for testing)

Outputs (in data/):  tokenizer.json, train.bin, val.bin  (uint16 token ids)
"""
import argparse
import os

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOS = "<|endoftext|>"


def load_texts(args):
    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            docs = [d.strip() for d in f.read().split("\n\n") if d.strip()]
        n_val = max(1, len(docs) // 20)
        return docs[n_val:], docs[:n_val]
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories")
    train = ds["train"].select(range(min(args.n_train, len(ds["train"]))))["text"]
    val = ds["validation"].select(range(min(args.n_val, len(ds["validation"]))))["text"]
    return train, val


def train_tokenizer(texts, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def encode_to_bin(tok, texts, path):
    eos_id = tok.token_to_id(EOS)
    ids = []
    for enc in tok.encode_batch(list(texts)):
        ids.extend(enc.ids)
        ids.append(eos_id)
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(path)
    return len(arr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_train", type=int, default=300_000)
    p.add_argument("--n_val", type=int, default=5_000)
    p.add_argument("--vocab_size", type=int, default=4096)
    p.add_argument("--text_file", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="data")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train, val = load_texts(args)
    print(f"{len(train):,} train docs, {len(val):,} val docs")

    tok = train_tokenizer(train[:100_000], args.vocab_size)
    tok.save(os.path.join(args.out_dir, "tokenizer.json"))
    n_tr = encode_to_bin(tok, train, os.path.join(args.out_dir, "train.bin"))
    n_va = encode_to_bin(tok, val, os.path.join(args.out_dir, "val.bin"))
    print(f"train tokens: {n_tr:,} | val tokens: {n_va:,} | vocab: {tok.get_vocab_size()}")


if __name__ == "__main__":
    main()

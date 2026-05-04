"""
Step 1: Download and prepare Flickr8k dataset
Run: python prepare_data.py
"""

import os
import pickle
import numpy as np
from collections import Counter

# ── Paths (update if needed) ──────────────────────────────────────────────────
DATA_DIR    = "./flickr8k"          # folder with Images/ and captions.txt
CAPTIONS    = os.path.join(DATA_DIR, "captions.txt")
IMAGES_DIR  = os.path.join(DATA_DIR, "Images")
OUT_DIR     = "./data"
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Parse captions ─────────────────────────────────────────────────────────
def load_captions(path):
    captions = {}
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(",", 1)
            if len(parts) < 2:
                continue
            img, cap = parts
            img = img.split("#")[0].strip()
            cap = cap.strip().lower()
            captions.setdefault(img, []).append(cap)
    return captions

# ── 2. Build vocabulary ───────────────────────────────────────────────────────
def build_vocab(captions, min_freq=5):
    counter = Counter()
    for caps in captions.values():
        for cap in caps:
            counter.update(cap.split())
    vocab = ["<pad>", "<start>", "<end>", "<unk>"] + \
            [w for w, c in counter.items() if c >= min_freq]
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}
    print(f"Vocabulary size: {len(vocab)}")
    return word2idx, idx2word

# ── 3. Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading captions...")
    captions = load_captions(CAPTIONS)
    print(f"Total images: {len(captions)}")

    print("Building vocabulary...")
    word2idx, idx2word = build_vocab(captions)

    with open(os.path.join(OUT_DIR, "word2idx.pkl"), "wb") as f:
        pickle.dump(word2idx, f)
    with open(os.path.join(OUT_DIR, "idx2word.pkl"), "wb") as f:
        pickle.dump(idx2word, f)
    with open(os.path.join(OUT_DIR, "captions.pkl"), "wb") as f:
        pickle.dump(captions, f)

    print("Data preparation complete. Files saved to ./data/")

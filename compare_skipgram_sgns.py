# SkipGram vs SGNS comparison
# PYTHON VERSION: 3.12
from __future__ import annotations
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Import both implementations
from sgns_torch_solution import (
    SGNSDataset,
    SGNSModel,
    build_noise_dist,
    build_pairs as build_pairs_sgns,
    build_vocab as build_vocab_sgns,
    nearest_words as nearest_words_sgns,
    tokenize as tokenize_sgns,
    train_sgns,
)
from skipgram_torch_solution import (
    SkipGramDataset,
    SkipGramModel,
    build_pairs as build_pairs_skipgram,
    build_vocab as build_vocab_skipgram,
    nearest_words as nearest_words_skipgram,
    tokenize as tokenize_skipgram,
    train_skipgram,
)

data = json.loads(Path("wikitext_100.json").read_text(encoding="utf-8"))
TEXT = " ".join(row["row"]["text"] for row in data["rows"])

# TEXT = """
# we love deep learning and we love natural language processing
# language models learn word embeddings from text
# deep learning models learn from context words
# """

# Compare both models on the same data and seed
def run_skipgram():

    torch.manual_seed(42)

    # Build data
    tokens = tokenize_skipgram(TEXT)
    stoi, itos = build_vocab_skipgram(tokens, min_count=1)
    pairs = build_pairs_skipgram(tokens, stoi, window_size=2)
    dataset = SkipGramDataset(pairs)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Train model
    model = SkipGramModel(vocab_size=len(stoi), embed_dim=16)
    losses = train_skipgram(model, loader, epochs=50, lr=0.01)

    return {
        "vocab": len(stoi),
        "pairs": len(pairs),
        "loss": losses[-1],
        "game": nearest_words_skipgram(model, "game", stoi, itos, topk=3),
        "love": nearest_words_skipgram(model, "love", stoi, itos, topk=3),
    }


def run_sgns():

    torch.manual_seed(42)

    # Build data
    tokens = tokenize_sgns(TEXT)
    stoi, itos, counts = build_vocab_sgns(tokens, min_count=1)
    pairs = build_pairs_sgns(tokens, stoi, window_size=2)
    noise_dist = build_noise_dist(stoi, counts, power=0.75)
    dataset = SGNSDataset(pairs)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Train model
    model = SGNSModel(vocab_size=len(stoi), embed_dim=16)
    losses = train_sgns(model, loader, noise_dist, epochs=50, lr=0.01, num_negatives=5)

    return {
        "vocab": len(stoi),
        "pairs": len(pairs),
        "loss": losses[-1],
        "game": nearest_words_sgns(model, "game", stoi, itos, topk=3),
        "love": nearest_words_sgns(model, "love", stoi, itos, topk=3),
    }


def main() -> None:
    # Compare both models
    skipgram = run_skipgram()
    sgns = run_sgns()

    print("skip_loss", round(skipgram["loss"], 4))
    print("sgns_loss", round(sgns["loss"], 4))
    print("same_vocab", skipgram["vocab"] == sgns["vocab"])
    print("same_pairs", skipgram["pairs"] == sgns["pairs"])
    print("skip_game", skipgram["game"])
    print("sgns_game", sgns["game"])
    print("skip_love", skipgram["love"])
    print("sgns_love", sgns["love"])


if __name__ == "__main__":
    main()

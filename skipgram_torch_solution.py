# Skip-gram implementation in PyTorch
# PYTHON VERSION: 3.12
from __future__ import annotations

from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def tokenize(text: str) -> list[str]:
    # Lowercase split
    return text.lower().split()


def build_vocab(tokens: list[str], min_count: int = 1) -> tuple[dict[str, int], dict[int, str]]:
    # Count tokens
    counts = Counter(tokens)
    # Keep words by min count
    words = [word for word, count in counts.items() if count >= min_count]
    # Word to id
    stoi = {word: i for i, word in enumerate(words)}
    # Id to word
    itos = {i: word for i, word in enumerate(words)}
    return stoi, itos


def build_pairs(tokens: list[str], stoi: dict[str, int], window_size: int = 2) -> list[tuple[int, int]]:
    # Convert words to ids
    ids = [stoi[word] for word in tokens if word in stoi]
    pairs: list[tuple[int, int]] = []

    for i, center in enumerate(ids):
        # Context window
        left = max(0, i - window_size)
        right = min(len(ids), i + window_size + 1)
        for j in range(left, right):
            if i != j:
                pairs.append((center, ids[j]))

    return pairs


class SkipGramDataset(Dataset):
    # Pair dataset

    def __init__(self, pairs: list[tuple[int, int]]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, int]:
        return self.pairs[idx]


class SkipGramModel(nn.Module):
    # Two embedding tables

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        # Center embeddings
        self.target_embeddings = nn.Embedding(vocab_size, embed_dim)
        # Context embeddings
        self.context_embeddings = nn.Embedding(vocab_size, embed_dim)

    def forward(self, center_ids, context_ids):
        # Center vectors
        center = self.target_embeddings(center_ids)

        # context = self.context_embeddings(context_ids)
        # Full softmax logits
        logits = center @ self.context_embeddings.weight.T
        return logits


def train_skipgram(
    model: SkipGramModel,
    loader: DataLoader,
    epochs: int = 100,
    lr: float = 0.01,
) -> list[float]:
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []

    for _ in range(epochs):
        total_loss = 0.0
        total_items = 0
        # zero_grad -> forward -> loss -> backward -> step
        for center_ids, context_ids in loader:
            # Clear grads
            optimizer.zero_grad()
            # Forward pass
            logits = model(center_ids, context_ids)
            # Batch loss
            loss = criterion(logits, context_ids)
            # Backprop
            loss.backward()
            # Update params
            optimizer.step()

            batch_size = center_ids.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size

        losses.append(total_loss / total_items)

    return losses


def nearest_words(
    model: SkipGramModel,
    word: str,
    stoi: dict[str, int],
    itos: dict[int, str],
    topk: int = 3,
) -> list[tuple[str, float]]:
    # Query id
    word_id = stoi[word]
    # Embedding matrix
    weights = model.target_embeddings.weight.detach()

    # Normalize query
    target = weights[word_id]
    target = target / target.norm()

    # Normalize all words
    normalized = weights / weights.norm(dim=1, keepdim=True)
    # Cosine scores
    scores = normalized @ target

    # Top matches
    values, indices = torch.topk(scores, k=min(topk + 1, len(stoi)))
    result: list[tuple[str, float]] = []

    for value, index in zip(values.tolist(), indices.tolist()):
        candidate = itos[index]

        # Skip query word
        if candidate != word:
            result.append((candidate, value))
        if len(result) == topk:
            break

    return result


def main() -> None:
    # Demo text
    text = """
    we love deep learning and we love natural language processing
    language models learn word embeddings from text
    deep learning models learn from context words
    and they learn from context words too
    But they do not learn from stop words like "and" or "from"
    And they do not learn from rare words like "too" or "but"
    """

    # Preprocess text
    tokens = tokenize(text)
    stoi, itos = build_vocab(tokens, min_count=1)
    pairs = build_pairs(tokens, stoi, window_size=2)

    # Build loader
    dataset = SkipGramDataset(pairs)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Train model
    model = SkipGramModel(vocab_size=len(stoi), embed_dim=16)
    losses = train_skipgram(model, loader, epochs=100, lr=0.01)

    print("vocab", len(stoi))
    print("pairs", len(pairs))
    print("loss", round(losses[-1], 4))

    if "learning" in stoi:
        print("near", nearest_words(model, "learning", stoi, itos, topk=3))
    
    if "love" in stoi:
        print("near", nearest_words(model, "love", stoi, itos, topk=3))


if __name__ == "__main__":
    main()

# SGNS implementation in PyTorch
# PYTHON VERSION: 3.12
from __future__ import annotations

from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


def tokenize(text: str) -> list[str]:
    # Lowercase split
    return text.lower().split()


def build_vocab(tokens: list[str], min_count: int = 1) -> tuple[dict[str, int], dict[int, str], Counter]:
    # Count tokens
    counts = Counter(tokens)
    # Keep words by min count
    words = [word for word, count in counts.items() if count >= min_count]
    # Word to id
    stoi = {word: i for i, word in enumerate(words)}
    # Id to word
    itos = {i: word for i, word in enumerate(words)}
    return stoi, itos, counts


def build_pairs(tokens: list[str], stoi: dict[str, int], window_size: int = 2) -> list[tuple[int, int]]:
    # Convert words to ids
    ids = [stoi[word] for word in tokens if word in stoi]
    pairs: list[tuple[int, int]] = []

    for i, center in enumerate(ids):
        # Context window
        left = max(0, i - window_size)
        right = min(len(ids), i + window_size + 1)
        for j in range(left, right):
            # Skip same position
            if i != j:
                pairs.append((center, ids[j]))

    return pairs


def build_noise_dist(stoi: dict[str, int], counts: Counter, power: float = 0.75) -> torch.Tensor:
    # Unigram^0.75 noise
    values = torch.tensor([counts[word] for word in stoi], dtype=torch.float32)
    probs = values.pow(power)
    return probs / probs.sum()


class SGNSDataset(Dataset):
    # Pair dataset

    def __init__(self, pairs: list[tuple[int, int]]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, int]:
        return self.pairs[idx]


class SGNSModel(nn.Module):
    # Two embedding tables

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        # Center embeddings
        self.target_embeddings = nn.Embedding(vocab_size, embed_dim)
        # Context embeddings
        self.context_embeddings = nn.Embedding(vocab_size, embed_dim)

    def forward(self, center_ids, pos_ids, neg_ids):
        # Center vectors
        center = self.target_embeddings(center_ids)
        # Positive vectors
        pos = self.context_embeddings(pos_ids)
        # Negative vectors
        neg = self.context_embeddings(neg_ids)

        # Positive scores
        pos_score = torch.sum(center * pos, dim=1)
        # Negative scores
        neg_score = torch.sum(center.unsqueeze(1) * neg, dim=2)
        return pos_score, neg_score

# Draw negative ids
def sample_negatives(
    noise_dist: torch.Tensor,
    pos_ids: torch.Tensor,
    num_negatives: int = 5,
) -> torch.Tensor:
    # Draw negative ids
    negatives = torch.multinomial(
        noise_dist,
        pos_ids.size(0) * num_negatives,
        replacement=True,
    ).view(pos_ids.size(0), num_negatives)

    # Resample positive hits
    mask = negatives.eq(pos_ids.unsqueeze(1))
    while mask.any():
        negatives[mask] = torch.multinomial(noise_dist, int(mask.sum()), replacement=True)
        mask = negatives.eq(pos_ids.unsqueeze(1))

    return negatives

# SGNS loss function
def sgns_loss(pos_score: torch.Tensor, neg_score: torch.Tensor) -> torch.Tensor:
    # Positive term
    pos_loss = F.logsigmoid(pos_score)
    # Negative term
    neg_loss = F.logsigmoid(-neg_score).sum(dim=1)
    # Mean loss
    return -(pos_loss + neg_loss).mean()

# Train SGNS model
def train_sgns(
    model: SGNSModel,
    loader: DataLoader,
    noise_dist: torch.Tensor,
    epochs: int = 100,
    lr: float = 0.01,
    num_negatives: int = 5,
) -> list[float]:
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []

    for _ in range(epochs):
        total_loss = 0.0
        total_items = 0

        for center_ids, pos_ids in loader:
            # Sample negatives
            neg_ids = sample_negatives(noise_dist, pos_ids, num_negatives)

            # Clear grads
            optimizer.zero_grad()
            # Forward pass
            pos_score, neg_score = model(center_ids, pos_ids, neg_ids)
            # Batch loss
            loss = sgns_loss(pos_score, neg_score)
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
    model: SGNSModel,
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
    """

    # Preprocess text
    tokens = tokenize(text)
    stoi, itos, counts = build_vocab(tokens, min_count=1)
    pairs = build_pairs(tokens, stoi, window_size=2)
    noise_dist = build_noise_dist(stoi, counts, power=0.75)

    # Build loader
    dataset = SGNSDataset(pairs)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    # Train model
    model = SGNSModel(vocab_size=len(stoi), embed_dim=16)
    losses = train_sgns(model, loader, noise_dist, epochs=100, lr=0.01, num_negatives=5)

    print("vocab", len(stoi))
    print("pairs", len(pairs))
    print("loss", round(losses[-1], 4))

    if "learning" in stoi:
        print("near", nearest_words(model, "learning", stoi, itos, topk=3))

    if "love" in stoi:
        print("near", nearest_words(model, "love", stoi, itos, topk=3))


if __name__ == "__main__":
    main()

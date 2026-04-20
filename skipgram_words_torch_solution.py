# SkipGram-words in PyTorch
# PYTHON VERSION: 3.12
# This is a SkipGram implementation that predicts the next word from a fixed-size context
from __future__ import annotations

from collections import Counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PAD = "<PAD>"


def tokenize(text: str) -> list[str]:
    # Lowercase split
    return text.lower().split()


def build_vocab(
    tokens: list[str],
    min_count: int = 1,
) -> tuple[dict[str, int], dict[int, str]]:
    # Count tokens
    counts = Counter(tokens)
    # Keep words by min count
    words = [PAD] + [word for word, count in counts.items() if count >= min_count]
    # Word to id
    stoi = {word: i for i, word in enumerate(words)}
    # Id to word
    itos = {i: word for word, i in stoi.items()}
    return stoi, itos


def build_context_target_pairs(
    tokens: list[str],
    stoi: dict[str, int],
    max_context_size: int = 3,
    window_size: int = 2

) -> list[tuple[list[int], int]]:
    # Build fixed-size contexts
    pairs: list[tuple[list[int], int]] = []
    pad_id = stoi[PAD]
    ids = [stoi[word] for word in tokens if word in stoi]

    for i in range(len(ids)):
        # Build several contexts inside the window
        max_len = min(window_size, i, max_context_size)
        for context_len in range(1, max_len + 1):
            context = ids[i - context_len:i]
            # Left-pad short contexts
            context = [pad_id] * (max_context_size - len(context)) + context

            # Add several targets on the right
            right = min(len(ids), i + window_size + 1)
            for j in range(i, right):
                target = ids[j]
                pairs.append((context, target))

    return pairs


class SkipGramWordsDataset(Dataset):
    # Context-target dataset

    def __init__(self, pairs: list[tuple[list[int], int]]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        context, target = self.pairs[idx]
        return torch.tensor(context, dtype=torch.long), target


class SkipGramWordsModel(nn.Module):
    # Context to next word

    def __init__(self, vocab_size: int, embed_dim: int, pad_id: int) -> None:
        super().__init__()
        self.pad_id = pad_id
        # Word embeddings
        self.embeddings = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        # Output layer
        self.output = nn.Linear(embed_dim, vocab_size)

    def forward(self, context_ids: torch.Tensor) -> torch.Tensor:
        # Context vectors
        context = self.embeddings(context_ids)
        # Non-pad mask
        mask = (context_ids != self.pad_id).unsqueeze(-1)
        # Sum context vectors
        summed = (context * mask).sum(dim=1)
        # Count real words
        counts = mask.sum(dim=1).clamp(min=1)
        # Mean context vector
        pooled = summed / counts
        # Next-word logits
        return self.output(pooled)


def train_skipgram_words(
    model: SkipGramWordsModel,
    loader: DataLoader,
    epochs: int = 200,
    lr: float = 0.01,
) -> list[float]:
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []

    for _ in range(epochs):
        total_loss = 0.0
        total_items = 0

        for context_ids, target_ids in loader:
            # Clear grads
            optimizer.zero_grad()
            # Forward pass
            logits = model(context_ids)
            # Batch loss
            loss = criterion(logits, target_ids)
            # Backprop
            loss.backward()
            # Update params
            optimizer.step()

            batch_size = context_ids.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size

        losses.append(total_loss / total_items)

    return losses


def predict_next_word(
    model: SkipGramWordsModel,
    context_words: list[str],
    stoi: dict[str, int],
    itos: dict[int, str],
    max_context_size: int = 3,
    topk: int = 3,
) -> list[tuple[str, float]]:
    # Keep last words
    words = [word.lower() for word in context_words if word.lower() in stoi][-max_context_size:]
    pad_id = stoi[PAD]
    context_ids = [pad_id] * (max_context_size - len(words)) + [stoi[word] for word in words]
    context_tensor = torch.tensor([context_ids], dtype=torch.long)

    with torch.no_grad():
        # Model scores
        logits = model(context_tensor)
        # Probabilities
        probs = torch.softmax(logits, dim=1)
        # Best words
        values, indices = torch.topk(probs[0], k=min(topk, len(itos)))

    result: list[tuple[str, float]] = []
    for value, index in zip(values.tolist(), indices.tolist()):
        word = itos[index]
        if word != PAD:
            result.append((word, value))
    return result


def main() -> None:
    # Demo text
    text = """
    i love this movie and i love this song because the story is warm and the music is bright
    i love this actor and i love this scene because the ending is strong and the dialogue is clear
    i hate this ending but i love this character because the idea is good and the pacing is fast
    this movie is good and this song is good because the rhythm is smooth and the mood is calm
    this actor is great and this director is great because the camera work is clean and the plot is focused
    i love this book and i love this chapter because the writing is simple and the message is clear
    i hate this moment when the story is slow but i love this part when the action is sharp
    this scene is beautiful and this moment is beautiful because the light is soft and the colors are vivid
    the audience loves this movie and the audience loves this actor because the performance is honest and natural
    the critics praise this film and the critics praise this script because the structure is solid and thoughtful
    i enjoy this music when the beat is steady and i enjoy this ending when the final scene is quiet
    this story feels fresh and this story feels human because the characters are kind and the conflict is real
    """

    # Preprocess text
    tokens = tokenize(text)
    stoi, itos = build_vocab(tokens, min_count=1)
    pairs = build_context_target_pairs(tokens, stoi, max_context_size=3)

    # Build loader
    dataset = SkipGramWordsDataset(pairs)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # Train model
    model = SkipGramWordsModel(vocab_size=len(stoi), embed_dim=16, pad_id=stoi[PAD])
    losses = train_skipgram_words(model, loader, epochs=200, lr=0.01)

    print("vocab", len(stoi))
    print("pairs", len(pairs))
    print("loss", round(losses[-1], 4))
    print("next", predict_next_word(model, ["i", "love"], stoi, itos, topk=3))
    print("next", predict_next_word(model, ["i", "hate", "this"], stoi, itos, topk=3))
    print("next", predict_next_word(model, ["this", "movie"], stoi, itos, topk=3))


if __name__ == "__main__":
    main()

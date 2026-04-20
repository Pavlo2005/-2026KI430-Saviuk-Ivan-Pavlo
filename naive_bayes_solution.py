"""Naive Bayes solution."""

from __future__ import annotations

import math


# Counts from the table.
DOCS = [
    {"gut": 1, "schlecht": 1, "lecker": 3, "ungeniessbar": 0, "label": "true"},
    {"gut": 0, "schlecht": 2, "lecker": 0, "ungeniessbar": 0, "label": "false"},
    {"gut": 1, "schlecht": 3, "lecker": 0, "ungeniessbar": 0, "label": "false"},
    {"gut": 1, "schlecht": 5, "lecker": 2, "ungeniessbar": 0, "label": "false"},
    {"gut": 3, "schlecht": 0, "lecker": 3, "ungeniessbar": 0, "label": "true"},
    {"gut": 0, "schlecht": 0, "lecker": 0, "ungeniessbar": 2, "label": "false"},
]

# The code below is for logistic regression and is not part of the Naive Bayes solution
VOCAB = ["gut", "schlecht", "lecker", "ungeniessbar"]
ALPHA = 1

# Query: "gut, lecker, ... ungeniessbar"
QUERY = {"gut": 1, "schlecht": 0, "lecker": 1, "ungeniessbar": 1}

# Class priors P(class) estimated from the data
def priors(docs: list[dict[str, int | str]]) -> dict[str, float]:
    # Class priors P(class) estimated from the data
    total = len(docs)
    labels = {doc["label"] for doc in docs}
    return {label: sum(doc["label"] == label for doc in docs) / total for label in labels}

# Word counts per class
def class_word_counts(
    docs: list[dict[str, int | str]],
    binary: bool = False,
) -> dict[str, dict[str, int]]:
    # Word counts per class
    counts = {"true": {word: 0 for word in VOCAB}, "false": {word: 0 for word in VOCAB}}

    for doc in docs:
        label = str(doc["label"])
        for word in VOCAB:
            value = int(doc[word])
            counts[label][word] += min(value, 1) if binary else value

    return counts

# Conditional probabilities P(word | class) with Laplace smoothing
def cond_probs(
    counts: dict[str, dict[str, int]],
    alpha: float,
) -> dict[str, dict[str, float]]:
    # Conditional probabilities P(word | class) with Laplace smoothing
    probs: dict[str, dict[str, float]] = {}

    for label, word_counts in counts.items():
        total = sum(word_counts.values())
        denom = total + alpha * len(VOCAB)
        probs[label] = {
            word: (word_counts[word] + alpha) / denom for word in VOCAB
        }

    return probs

# Log posterior up to a constant
def score(
    query: dict[str, int],
    class_prior: float,
    word_probs: dict[str, float],
) -> float:
    # Log posterior up to a constant
    value = math.log(class_prior)
    for word, count in query.items():
        if count:
            value += count * math.log(word_probs[word])
    return value

# The main prediction function that combines all steps
def predict(
    docs: list[dict[str, int | str]],
    query: dict[str, int],
    alpha: float = 1,
    binary: bool = False,
) -> tuple[dict[str, float], dict[str, dict[str, float]], dict[str, float], str]:
    # Fit and predict
    class_priors = priors(docs)
    counts = class_word_counts(docs, binary=binary)
    probs = cond_probs(counts, alpha=alpha)
    scores = {
        label: score(query, class_priors[label], probs[label])
        for label in class_priors
    }
    label = max(scores, key=scores.get)
    return class_priors, probs, scores, label


def main() -> None:
    # Run both variants of Naive Bayes and print results
    p1, w1, s1, y1 = predict(DOCS, QUERY, alpha=ALPHA, binary=False)
    p2, w2, s2, y2 = predict(DOCS, QUERY, alpha=ALPHA, binary=True)

    print("nb", y1)
    print("prior", p1)
    print("p_true", w1["true"])
    print("p_false", w1["false"])
    print("score", s1)
    print("type", "generative")
    print()

    print("bnb", y2)
    print("p_true_b", w2["true"])
    print("p_false_b", w2["false"])
    print("score_b", s2)
    print("better", "binarized")


if __name__ == "__main__":
    main()

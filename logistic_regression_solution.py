"""Logistic Regression solution."""

from __future__ import annotations

import numpy as np


# p(c_i | x_i; theta) = sigma(theta^T x_i)^c_i * (1-sigma(theta^T x_i))^(1-c_i)
# J(theta) = -sum_i [c_i log(sigma_i) + (1-c_i) log(1-sigma_i)]
# grad J(theta) = X^T (sigma(X theta) - y)


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid function
    z = np.asarray(z, dtype=float)
    positive_mask = z >= 0
    negative_mask = ~positive_mask

    # For positive z, use the standard formula to avoid overflow
    result = np.empty_like(z, dtype=float)
    result[positive_mask] = 1.0 / (1.0 + np.exp(-z[positive_mask]))

    # For negative z, use an alternative formulation to avoid underflow
    exp_z = np.exp(z[negative_mask])
    result[negative_mask] = exp_z / (1.0 + exp_z)
    return result


def negative_log_likelihood(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    average: bool = False,
) -> float:
    # Negative log-likelihood of the logistic regression model
    logits = X @ theta
    probabilities = sigmoid(logits)

    # Avoid log(0).
    eps = 1e-12
    probabilities = np.clip(probabilities, eps, 1.0 - eps)

    loss = -np.sum(
        y * np.log(probabilities) + (1.0 - y) * np.log(1.0 - probabilities)
    )

    if average:
        # Average the loss over all samples
        loss /= X.shape[0]

    return float(loss)


def gradient(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    average: bool = False,
) -> np.ndarray:
    # Gradient of the negative log-likelihood with respect to theta
    logits = X @ theta
    probabilities = sigmoid(logits)
    grad = X.T @ (probabilities - y)

    if average:
        # Average the gradient over all samples
        grad = grad / X.shape[0]

    return grad


def gradient_descent_step(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    learning_rate: float,
    average: bool = False,
) -> np.ndarray:
    # Perform a single gradient descent step
    return theta - learning_rate * gradient(X, y, theta, average=average)


def main() -> None:
    # demo data
    X = np.array(
        [
            [1.0, 0.2, 1.3],
            [1.0, -0.4, 0.7],
            [1.0, 1.1, -0.8],
            [1.0, 0.6, 0.5],
        ]
    )

    y = np.array([1.0, 0.0, 1.0, 1.0])

    theta = np.array([0.1, -0.2, 0.3])

    print("theta", theta)
    print("loss", negative_log_likelihood(X, y, theta, average=True))
    print("grad", gradient(X, y, theta, average=True))

    updated_theta = gradient_descent_step(
        X=X,
        y=y,
        theta=theta,
        learning_rate=0.01,
        average=True,
    )

    print("next", updated_theta)


if __name__ == "__main__":
    main()

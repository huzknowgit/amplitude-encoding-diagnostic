"""Shared training/evaluation procedure applied identically to both models.

Fairness-critical: every function here treats the two architectures the same
way. The training loop uses BCE-with-logits, Adam, a seeded shuffle generator
(so both models see the same minibatch order for a given seed), and per-epoch
held-out accuracy monitoring. There is no early stopping and no test-based
model selection; the final epoch is always the reported model.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class TrainingHistory:
    """Per-epoch curves plus final-epoch scalars for one training run."""

    train_loss: list[float]
    test_accuracy: list[float]
    final_train_loss: float
    final_test_accuracy: float
    final_test_logits: np.ndarray


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch, and request deterministic kernels."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # warn_only: fall back with a warning rather than crash if a kernel has no
    # deterministic implementation (all kernels used here have one on CPU).
    torch.use_deterministic_algorithms(True, warn_only=True)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Binary accuracy with the standard 0.5 probability (0 logit) threshold."""

    preds = (torch.sigmoid(logits) >= 0.5).float()
    return float((preds == y.float()).double().mean().item())


def _raise_if_nonfinite_loss(loss: torch.Tensor) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss encountered: {float(loss.detach().cpu())}")


def _raise_if_nonfinite_gradients(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise FloatingPointError(f"Non-finite gradient in parameter {name!r}.")


@torch.no_grad()
def predict_logits(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Return logits for X in eval mode without tracking gradients."""

    model.eval()
    return model(X)


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Held-out accuracy in eval mode."""

    model.eval()
    return accuracy_from_logits(model(X), y)


def gradient_diagnostics(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: str = "cpu",
) -> dict[str, float]:
    """Measure initial exact simulator/autograd gradient magnitudes.

    Uses the first ``batch_size`` samples of the (already shuffled) training
    subset. Gradients are zeroed afterwards, so the model is returned in its
    pre-training state; this is a read-only diagnostic that catches vanishing
    (barren-plateau-like), exploding, or disconnected-parameter behavior
    before any tuning conclusions are drawn.
    """

    model.to(device)
    model.train()
    X_batch = torch.as_tensor(X[:batch_size], dtype=torch.float32, device=device)
    y_batch = torch.as_tensor(y[:batch_size], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss()
    model.zero_grad(set_to_none=True)
    loss = loss_fn(model(X_batch), y_batch)
    _raise_if_nonfinite_loss(loss)
    loss.backward()
    _raise_if_nonfinite_gradients(model)

    abs_grads = []
    for param in model.parameters():
        if param.grad is not None:
            abs_grads.append(param.grad.detach().abs().flatten().cpu())
    if abs_grads:
        grads = torch.cat(abs_grads)
        grad_abs_mean = float(grads.mean().item())
        grad_abs_max = float(grads.max().item())
        grad_l2 = float(torch.linalg.vector_norm(grads).item())
    else:
        grad_abs_mean = 0.0
        grad_abs_max = 0.0
        grad_l2 = 0.0

    model.zero_grad(set_to_none=True)
    return {
        "initial_batch_loss": float(loss.item()),
        "grad_abs_mean": grad_abs_mean,
        "grad_abs_max": grad_abs_max,
        "grad_l2": grad_l2,
    }


def train_binary_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str = "cpu",
) -> TrainingHistory:
    """Train one model with the shared protocol and record per-epoch curves.

    The per-epoch test accuracy is recorded for monitoring/diagnostics only;
    it never influences training (fixed epoch budget, no early stopping).
    """

    set_global_seed(seed)
    model.to(device)

    X_train_t = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    X_test_t = torch.as_tensor(X_test, dtype=torch.float32, device=device)
    y_test_t = torch.as_tensor(y_test, dtype=torch.float32, device=device)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    losses: list[float] = []
    accuracies: list[float] = []
    n_train = X_train_t.shape[0]

    for _epoch in range(epochs):
        model.train()
        order = torch.randperm(n_train, generator=generator)
        running_loss = 0.0
        seen = 0

        for start in range(0, n_train, batch_size):
            batch_indices = order[start : start + batch_size].to(device)
            xb = X_train_t[batch_indices]
            yb = y_train_t[batch_indices]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            _raise_if_nonfinite_loss(loss)
            loss.backward()
            _raise_if_nonfinite_gradients(model)
            optimizer.step()

            batch_n = int(xb.shape[0])
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        epoch_loss = running_loss / max(seen, 1)
        losses.append(epoch_loss)
        accuracies.append(evaluate_accuracy(model, X_test_t, y_test_t))

    final_logits = predict_logits(model, X_test_t)
    final_accuracy = (
        accuracies[-1] if accuracies else accuracy_from_logits(final_logits, y_test_t)
    )
    final_loss = losses[-1] if losses else float("nan")
    return TrainingHistory(
        train_loss=losses,
        test_accuracy=accuracies,
        final_train_loss=final_loss,
        final_test_accuracy=final_accuracy,
        final_test_logits=final_logits.detach().cpu().numpy(),
    )

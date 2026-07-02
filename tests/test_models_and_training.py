"""Parameter matching, training determinism, and diagnostics tests."""

from __future__ import annotations

import numpy as np
import torch

from qnn_vs_classical.models import (
    AmplitudeQNN,
    ClassicalTinyNN,
    classical_parameter_count,
    count_trainable_parameters,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from qnn_vs_classical.train import (
    gradient_diagnostics,
    train_binary_classifier,
)


def test_default_models_are_parameter_matched() -> None:
    classical = ClassicalTinyNN(hidden_units=1)
    qnn = AmplitudeQNN(n_layers=5)
    assert count_trainable_parameters(classical) == 67
    assert count_trainable_parameters(qnn) == 67


def test_qnn_parameter_count_formula_matches_model() -> None:
    for n_qubits, n_layers in [(2, 1), (4, 5), (6, 5)]:
        torch.manual_seed(0)
        qnn = AmplitudeQNN(n_qubits=n_qubits, n_layers=n_layers)
        assert count_trainable_parameters(qnn) == qnn_parameter_count(n_qubits, n_layers)


def test_classical_parameter_count_formula_matches_model() -> None:
    for input_dim, hidden in [(16, 2), (32, 2), (64, 1)]:
        model = ClassicalTinyNN(input_dim=input_dim, hidden_units=hidden)
        assert count_trainable_parameters(model) == classical_parameter_count(input_dim, hidden)


def test_parameter_matching_preserves_default_digits_width() -> None:
    target = qnn_parameter_count(n_qubits=6, n_layers=5)
    hidden_units = matched_classical_hidden_units(input_dim=64, target_parameter_count=target)
    assert hidden_units == 1
    assert classical_parameter_count(input_dim=64, hidden_units=hidden_units) == target


def _toy_problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 8)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = (X[:, 0] > 0).astype(np.float32)
    return X[:32], y[:32], X[32:], y[32:]


def test_training_is_deterministic_for_fixed_seed() -> None:
    X_train, y_train, X_test, y_test = _toy_problem()
    results = []
    for _ in range(2):
        torch.manual_seed(123)
        model = AmplitudeQNN(n_qubits=3, n_layers=2)
        history = train_binary_classifier(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            seed=5,
            epochs=3,
            batch_size=8,
            learning_rate=0.03,
        )
        results.append(history)
    assert results[0].train_loss == results[1].train_loss
    assert results[0].test_accuracy == results[1].test_accuracy
    assert np.array_equal(results[0].final_test_logits, results[1].final_test_logits)


def test_history_lengths_match_epochs() -> None:
    X_train, y_train, X_test, y_test = _toy_problem()
    torch.manual_seed(0)
    model = ClassicalTinyNN(input_dim=8, hidden_units=2)
    history = train_binary_classifier(
        model, X_train, y_train, X_test, y_test, seed=0, epochs=4, batch_size=8, learning_rate=0.03
    )
    assert len(history.train_loss) == 4
    assert len(history.test_accuracy) == 4
    assert history.final_test_logits.shape == (len(y_test),)
    assert history.final_test_accuracy == history.test_accuracy[-1]


def test_gradient_diagnostics_do_not_mutate_parameters() -> None:
    X_train, y_train, _, _ = _toy_problem()
    torch.manual_seed(0)
    model = AmplitudeQNN(n_qubits=3, n_layers=2)
    before = [param.detach().clone() for param in model.parameters()]
    diagnostics = gradient_diagnostics(model, X_train, y_train, batch_size=8)
    after = list(model.parameters())
    for original, current in zip(before, after, strict=True):
        assert torch.equal(original, current)
        assert current.grad is None
    assert diagnostics["grad_l2"] > 0.0
    assert np.isfinite(diagnostics["initial_batch_loss"])

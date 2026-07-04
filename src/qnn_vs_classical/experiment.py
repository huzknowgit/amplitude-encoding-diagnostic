"""Experiment orchestration.

For each (fraction, seed) condition the same stratified training subset is
given to both models, which are then trained with an identical procedure. All
raw material needed for downstream statistics and figures is persisted:
per-run results, per-epoch training histories, final test-set predictions,
and model checkpoints.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import (
    DEFAULT_DATASETS,
    DatasetBundle,
    canonical_dataset_name,
    dataset_diagnostics,
    load_dataset,
    stratified_subset_indices,
)
from .models import (
    AmplitudeQNN,
    ClassicalTinyNN,
    count_trainable_parameters,
    matched_classical_hidden_units,
    qnn_parameter_count,
)
from .models_reuploading import ReuploadingQNN, coverage_layers
from .reporting import (
    combined_summary_table,
    plot_accuracy,
    summarize_results,
    write_report,
)
from .resources import environment_info, process_memory_mb
from .train import gradient_diagnostics, set_global_seed, train_binary_classifier

logger = logging.getLogger("qnn_vs_classical")


@dataclass
class ExperimentConfig:
    """All run settings. Defaults reproduce the paper-grade digits protocol."""

    dataset: str = "digits"
    classes: tuple[int, int] | None = None
    fractions: tuple[float, ...] = (1.0, 0.5, 0.25, 0.10, 0.05)
    seeds: tuple[int, ...] = tuple(range(10))
    epochs: int = 80
    batch_size: int = 16
    learning_rate: float = 0.03
    test_size: float = 0.25
    split_seed: int = 2027
    qnn_layers: int = 5
    classical_hidden_units: int | None = None
    model_variant: str = "amplitude"  # "amplitude" | "reuploading"
    preprocessing_variant: str = "baseline"  # "baseline" | "bias_pad" | "positive_orthant"
    device: str = "cpu"
    data_dir: Path | None = None
    output_dir: Path | None = None
    run_name: str | None = None
    save_checkpoints: bool = True
    notes: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def resolved_output_dir(self) -> Path:
        if self.output_dir is not None:
            return Path(self.output_dir)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset = canonical_dataset_name(self.dataset)
        name = self.run_name or f"{dataset}_qnn_vs_classical_{stamp}"
        return Path("outputs") / name

    def to_json_dict(self, resolved_output_dir: Path | None = None) -> dict[str, object]:
        data = asdict(self)
        data["output_dir"] = str(resolved_output_dir or self.resolved_output_dir())
        data["data_dir"] = str(self.data_dir) if self.data_dir is not None else None
        data["classes"] = list(self.classes) if self.classes is not None else None
        data["fractions"] = list(self.fractions)
        data["seeds"] = list(self.seeds)
        data["environment"] = environment_info()
        return data


def _setup_run_logger(log_path: Path) -> logging.Handler:
    """Attach a file handler for this run; console output via basicConfig."""

    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return handler


def _resolved_classical_hidden_units(config: ExperimentConfig, bundle: DatasetBundle) -> int:
    if config.classical_hidden_units is not None:
        return int(config.classical_hidden_units)
    target_count = qnn_parameter_count(bundle.n_qubits, config.qnn_layers)
    return matched_classical_hidden_units(bundle.input_dimension, target_count)


def _make_models(
    config: ExperimentConfig, bundle: DatasetBundle, seed: int
) -> dict[str, nn.Module]:
    """Build both models under the same seed so initialization is paired.

    The classical control is always parameter-matched to the *amplitude*
    baseline QNN (independent of ``model_variant``) so it is identical across
    remedy arms and anchors cross-arm comparisons.
    """

    hidden_units = _resolved_classical_hidden_units(config, bundle)
    set_global_seed(seed)
    classical = ClassicalTinyNN(input_dim=bundle.input_dimension, hidden_units=hidden_units)
    set_global_seed(seed)
    if config.model_variant == "reuploading":
        n_features = int(bundle.original_feature_count)
        quantum: nn.Module = ReuploadingQNN(
            n_qubits=bundle.n_qubits,
            n_layers=coverage_layers(n_features, bundle.n_qubits),
            n_features=n_features,
        )
        quantum_name = "ReuploadingQNN"
    else:
        quantum = AmplitudeQNN(n_qubits=bundle.n_qubits, n_layers=config.qnn_layers)
        quantum_name = "AmplitudeQNN"
    return {
        "ClassicalTinyNN": classical,
        quantum_name: quantum,
    }


def _model_inputs(
    model_name: str, bundle: DatasetBundle
) -> tuple[np.ndarray, np.ndarray]:
    """Training/test inputs per model.

    The re-uploading circuit consumes the raw (scaled, padded, NOT
    amplitude-normalized) features because its input enters through rotation
    angles, not amplitudes; every other model gets the amplitude-normalized
    inputs, exactly as in the baseline protocol.
    """

    if model_name == "ReuploadingQNN":
        return bundle.raw_X_train, bundle.raw_X_test
    return bundle.X_train, bundle.X_test


def _validate_variants(config: ExperimentConfig) -> None:
    if config.model_variant not in {"amplitude", "reuploading"}:
        raise ValueError(f"Unknown model_variant {config.model_variant!r}")
    if config.preprocessing_variant not in {"baseline", "bias_pad", "positive_orthant"}:
        raise ValueError(f"Unknown preprocessing_variant {config.preprocessing_variant!r}")
    if config.model_variant == "reuploading" and config.preprocessing_variant != "baseline":
        raise ValueError(
            "Run one remedy per arm: model_variant='reuploading' requires "
            "preprocessing_variant='baseline'."
        )


def _parameter_counts(config: ExperimentConfig, bundle: DatasetBundle) -> dict[str, int]:
    models = _make_models(config, bundle, seed=0)
    return {name: count_trainable_parameters(model) for name, model in models.items()}


def run_experiment(config: ExperimentConfig) -> dict[str, Path]:
    """Run the full protocol for one dataset and write every artifact."""

    output_dir = config.resolved_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but torch.cuda.is_available() is false.")

    _validate_variants(config)
    dataset_name = canonical_dataset_name(config.dataset)
    bundle = load_dataset(
        dataset_name,
        classes=config.classes,
        test_size=config.test_size,
        split_seed=config.split_seed,
        data_dir=config.data_dir,
        preprocessing_variant=config.preprocessing_variant,
    )
    diagnostics = dataset_diagnostics(bundle)
    model_parameter_counts = _parameter_counts(config, bundle)
    resolved_hidden_units = _resolved_classical_hidden_units(config, bundle)

    config_path = output_dir / "config.json"
    diagnostics_path = output_dir / "data_diagnostics.json"
    results_path = output_dir / "results.csv"
    histories_path = output_dir / "histories.csv"
    predictions_path = output_dir / "predictions.csv"
    summary_path = output_dir / "summary.csv"
    plot_path = output_dir / "accuracy_vs_training_fraction.png"
    report_path = output_dir / "report.md"
    log_path = output_dir / "run.log"
    checkpoints_dir = output_dir / "checkpoints"
    if config.save_checkpoints:
        checkpoints_dir.mkdir(exist_ok=True)

    config_json = config.to_json_dict(output_dir)
    config_json.update(
        {
            "dataset": bundle.dataset_name,
            "display_name": bundle.display_name,
            "resolved_classes": list(diagnostics["classes"]),  # type: ignore[call-overload]
            "input_dimension": bundle.input_dimension,
            "n_qubits": bundle.n_qubits,
            "resolved_classical_hidden_units": resolved_hidden_units,
        }
    )
    config_path.write_text(json.dumps(config_json, indent=2), encoding="utf-8")
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    handler = _setup_run_logger(log_path)
    try:
        logger.info(
            "dataset=%s input_dimension=%d n_qubits=%d classical_hidden_units=%d",
            bundle.dataset_name,
            bundle.input_dimension,
            bundle.n_qubits,
            resolved_hidden_units,
        )

        rows: list[dict[str, object]] = []
        history_rows: list[dict[str, object]] = []
        prediction_rows: list[dict[str, object]] = []
        total_runs = len(config.fractions) * len(config.seeds) * 2
        completed = 0

        for fraction in sorted(config.fractions, reverse=True):
            for seed in config.seeds:
                # Distinct deterministic RNG stream per (fraction, seed):
                # fraction contributes a disjoint high-order namespace so
                # subsets never collide across conditions.
                subset_seed = int(seed + 10_000 * round(fraction * 1000))
                subset = stratified_subset_indices(bundle.y_train, fraction, subset_seed)
                y_train = bundle.y_train[subset]

                models = _make_models(config, bundle, seed=seed)
                for model_name, model in models.items():
                    model_X_train_full, model_X_test = _model_inputs(model_name, bundle)
                    X_train = model_X_train_full[subset]
                    grad = gradient_diagnostics(
                        model,
                        X_train,
                        y_train,
                        batch_size=min(config.batch_size, len(X_train)),
                        device=config.device,
                    )
                    start_time = time.perf_counter()
                    history = train_binary_classifier(
                        model,
                        X_train,
                        y_train,
                        model_X_test,
                        bundle.y_test,
                        seed=seed,
                        epochs=config.epochs,
                        batch_size=config.batch_size,
                        learning_rate=config.learning_rate,
                        device=config.device,
                    )
                    training_time_seconds = time.perf_counter() - start_time
                    memory = process_memory_mb()
                    completed += 1
                    logger.info(
                        "[%03d/%03d] dataset=%s fraction=%.2f seed=%d model=%s "
                        "acc=%.3f time=%.2fs",
                        completed,
                        total_runs,
                        bundle.dataset_name,
                        fraction,
                        seed,
                        model_name,
                        history.final_test_accuracy,
                        training_time_seconds,
                    )
                    rows.append(
                        {
                            "dataset": bundle.dataset_name,
                            "display_name": bundle.display_name,
                            "model": model_name,
                            "fraction": fraction,
                            "seed": seed,
                            "train_size": int(len(X_train)),
                            "test_size": int(len(bundle.y_test)),
                            "input_dimension": bundle.input_dimension,
                            "n_qubits": bundle.n_qubits,
                            "test_accuracy": history.final_test_accuracy,
                            "final_train_loss": history.final_train_loss,
                            "parameter_count": model_parameter_counts[model_name],
                            "training_time_seconds": training_time_seconds,
                            "process_rss_mb": memory["current_rss_mb"],
                            "process_peak_rss_mb": memory["peak_rss_mb"],
                            "initial_batch_loss": grad["initial_batch_loss"],
                            "initial_grad_abs_mean": grad["grad_abs_mean"],
                            "initial_grad_abs_max": grad["grad_abs_max"],
                            "initial_grad_l2": grad["grad_l2"],
                        }
                    )
                    for epoch, (loss, acc) in enumerate(
                        zip(history.train_loss, history.test_accuracy, strict=True)
                    ):
                        history_rows.append(
                            {
                                "dataset": bundle.dataset_name,
                                "model": model_name,
                                "fraction": fraction,
                                "seed": seed,
                                "epoch": epoch,
                                "train_loss": loss,
                                "test_accuracy": acc,
                            }
                        )
                    for index, logit in enumerate(history.final_test_logits):
                        prediction_rows.append(
                            {
                                "dataset": bundle.dataset_name,
                                "model": model_name,
                                "fraction": fraction,
                                "seed": seed,
                                "sample_index": index,
                                "label": float(bundle.y_test[index]),
                                "logit": float(logit),
                            }
                        )
                    if config.save_checkpoints:
                        checkpoint_path = (
                            checkpoints_dir / f"{model_name}_f{fraction:.2f}_s{seed}.pt"
                        )
                        torch.save(model.state_dict(), checkpoint_path)
                    # Full rewrite each run: cheap at this scale (<= 500 rows)
                    # and keeps partial results on disk if a run is interrupted.
                    pd.DataFrame(rows).to_csv(results_path, index=False)

        results = pd.DataFrame(rows)
        pd.DataFrame(history_rows).to_csv(histories_path, index=False)
        pd.DataFrame(prediction_rows).to_csv(predictions_path, index=False)
        summary = summarize_results(results)
        summary.to_csv(summary_path, index=False)
        plot_accuracy(
            summary,
            plot_path,
            title=f"{bundle.display_name}: accuracy as training data shrinks",
            seed_count=len(config.seeds),
        )
        write_report(
            output_path=report_path,
            config=config_json,
            diagnostics=diagnostics,
            model_parameter_counts=model_parameter_counts,
            summary=summary,
            plot_filename=plot_path.name,
        )
    finally:
        logger.removeHandler(handler)
        handler.close()

    return {
        "output_dir": output_dir,
        "config": config_path,
        "diagnostics": diagnostics_path,
        "results": results_path,
        "histories": histories_path,
        "predictions": predictions_path,
        "summary": summary_path,
        "plot": plot_path,
        "report": report_path,
        "log": log_path,
    }


def run_experiment_suite(
    config: ExperimentConfig,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
) -> dict[str, Path]:
    """Run the same protocol for each dataset and write a combined summary table."""

    if config.output_dir is not None:
        root_output_dir = Path(config.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = config.run_name or f"all_datasets_qnn_vs_classical_{stamp}"
        root_output_dir = Path("outputs") / run_name

    root_output_dir.mkdir(parents=True, exist_ok=True)
    suite_config_path = root_output_dir / "suite_config.json"
    suite_config = config.to_json_dict(root_output_dir)
    suite_config["datasets"] = [canonical_dataset_name(name) for name in datasets]
    suite_config_path.write_text(json.dumps(suite_config, indent=2), encoding="utf-8")

    summary_frames: list[pd.DataFrame] = []
    paths: dict[str, Path] = {
        "output_dir": root_output_dir,
        "suite_config": suite_config_path,
    }
    for dataset in datasets:
        dataset_name = canonical_dataset_name(dataset)
        dataset_config = replace(
            config,
            dataset=dataset_name,
            output_dir=root_output_dir / dataset_name,
            run_name=None,
        )
        dataset_paths = run_experiment(dataset_config)
        paths[f"{dataset_name}_output_dir"] = dataset_paths["output_dir"]
        summary_frames.append(pd.read_csv(dataset_paths["summary"]))

    combined = combined_summary_table(summary_frames)
    combined_path = root_output_dir / "combined_summary.csv"
    combined.to_csv(combined_path, index=False)
    paths["combined_summary"] = combined_path
    return paths

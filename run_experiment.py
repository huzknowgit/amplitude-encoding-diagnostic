from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qnn_vs_classical import ExperimentConfig, run_experiment, run_experiment_suite
from qnn_vs_classical.data import DEFAULT_DATASETS


def _parse_int_pair(values: list[str] | None) -> tuple[int, int] | None:
    if values is None:
        return None
    if len(values) != 2:
        raise argparse.ArgumentTypeError("Exactly two class labels are required.")
    return int(values[0]), int(values[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the QNN vs classical NN data-efficiency experiment."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="digits",
        choices=[*DEFAULT_DATASETS, "all"],
        help="Dataset to run, or 'all' for the full suite.",
    )
    parser.add_argument(
        "--all-datasets",
        action="store_true",
        help="Run the same protocol for every supported dataset.",
    )
    parser.add_argument(
        "--classes",
        nargs=2,
        default=None,
        help="Two class labels for image datasets. "
        "Defaults to digits 3 vs 8 or Fashion-MNIST 2 vs 4.",
    )
    parser.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[1.0, 0.5, 0.25, 0.10, 0.05],
        help="Training-pool fractions to test.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="NUMBER of seeds to run (uses seeds 0..N-1), not a seed value. "
        "Use --seed-list for explicit seed values.",
    )
    parser.add_argument(
        "--seed-list",
        type=str,
        default=None,
        help="Comma-separated explicit seed list. Overrides --seeds.",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--split-seed", type=int, default=2027)
    parser.add_argument("--qnn-layers", type=int, default=5)
    parser.add_argument(
        "--classical-hidden-units",
        type=int,
        default=None,
        help="Override automatic classical hidden-width parameter matching.",
    )
    parser.add_argument(
        "--model-variant",
        type=str,
        default="amplitude",
        choices=["amplitude", "reuploading"],
        help="Quantum model: amplitude-encoded baseline or data re-uploading remedy.",
    )
    parser.add_argument(
        "--preprocessing-variant",
        type=str,
        default="baseline",
        choices=["baseline", "bias_pad", "positive_orthant"],
        help="Symmetry-breaking preprocessing remedy applied to the dataset.",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Skip saving model state_dicts (saves disk space on large sweeps).",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Short smoke run: 2 seeds, 5 epochs, 100% and 10% training fractions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    classes = _parse_int_pair(args.classes)
    fractions = tuple(args.fractions)
    seeds = tuple(range(args.seeds))
    epochs = args.epochs

    if args.seed_list:
        seeds = tuple(int(part.strip()) for part in args.seed_list.split(",") if part.strip())

    if args.quick:
        fractions = (1.0, 0.10)
        seeds = (0, 1)
        epochs = 5

    config = ExperimentConfig(
        dataset=args.dataset if args.dataset != "all" else "digits",
        classes=classes,
        fractions=fractions,
        seeds=seeds,
        epochs=epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        test_size=args.test_size,
        split_seed=args.split_seed,
        qnn_layers=args.qnn_layers,
        classical_hidden_units=args.classical_hidden_units,
        model_variant=args.model_variant,
        preprocessing_variant=args.preprocessing_variant,
        device=args.device,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        run_name=args.run_name,
        save_checkpoints=not args.no_checkpoints,
    )
    if args.all_datasets or args.dataset == "all":
        paths = run_experiment_suite(config)
    else:
        paths = run_experiment(config)

    print("\nFinished experiment.")
    for label, path in paths.items():
        print(f"{label}: {path.resolve()}")


if __name__ == "__main__":
    main()

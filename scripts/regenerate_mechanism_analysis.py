"""Regenerate the pre-training diagnostic table for the mechanism analysis.

Loads each of the five binary datasets, runs :func:`encoding_diagnostics`, writes
``<suite>/diagnostic_table.csv``, and prints a comparison against the committed
``<suite>/mechanism_analysis.json``.

Usage::

    python scripts/regenerate_mechanism_analysis.py --suite outputs/final_suite \
        [--out outputs/final_suite/diagnostic_table.csv]

fashion_mnist downloads via torchvision if not cached under ``data/``. If the
download fails offline, that dataset is skipped with a warning and the other
four rows are still emitted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Make src/ importable when run as a plain script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qnn_vs_classical.datasets import (  # noqa: E402
    ALL_DATASETS,
    DEFAULT_DATASETS,
    EXTENDED_DATASETS,
    load_dataset,
)
from qnn_vs_classical.diagnostics import encoding_diagnostics  # noqa: E402

DATASETS = DEFAULT_DATASETS

# Named collections selectable from the --datasets flag.
_DATASET_GROUPS = {
    "default": DEFAULT_DATASETS,
    "extended": EXTENDED_DATASETS,
    "all": ALL_DATASETS,
}


def _resolve_datasets(tokens: list[str] | None) -> tuple[str, ...]:
    """Expand --datasets tokens (group names or dataset names) to a name tuple."""

    if not tokens:
        return DEFAULT_DATASETS
    resolved: list[str] = []
    for token in tokens:
        group = _DATASET_GROUPS.get(token.strip().lower())
        if group is not None:
            resolved.extend(name for name in group if name not in resolved)
        elif token not in resolved:
            resolved.append(token)
    return tuple(resolved)

COLUMNS = (
    "dataset",
    "cos_class_means",
    "trace_distance",
    "helstrom_ceiling",
    "linear_logreg_cv_accuracy",
    "even_quadratic_logreg_cv_accuracy",
)


def _compute_rows(
    preprocessing_variant: str = "baseline",
    datasets: tuple[str, ...] = DATASETS,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name in datasets:
        try:
            bundle = load_dataset(name, preprocessing_variant=preprocessing_variant)
        except Exception as exc:  # noqa: BLE001 - offline download failure is expected
            if name == "fashion_mnist":
                print(
                    f"WARNING: skipping fashion_mnist (could not load dataset: {exc}).",
                    file=sys.stderr,
                )
                continue
            raise
        diagnostics = encoding_diagnostics(bundle)
        rows.append({"dataset": name, **diagnostics})
    return rows


def _print_comparison(rows: list[dict[str, object]], suite: Path) -> None:
    reference_path = suite / "mechanism_analysis.json"
    if not reference_path.exists():
        print(f"No reference file at {reference_path}; skipping comparison.")
        return

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    ref_datasets = reference.get("datasets", {})

    print(f"\nComparison against {reference_path} (recomputed vs committed):")
    compared_keys = (
        "cos_class_means",
        "linear_logreg_cv_accuracy",
        "even_quadratic_logreg_cv_accuracy",
    )
    header = f"{'dataset':<15}" + "".join(f"{key:>34}" for key in compared_keys)
    print(header)
    for row in rows:
        name = str(row["dataset"])
        ref = ref_datasets.get(name, {})
        cells = []
        for key in compared_keys:
            new_value = float(row[key])  # type: ignore[arg-type]
            if key in ref:
                old_value = float(ref[key])
                cells.append(f"{new_value:.3f} (committed {old_value:.3f})")
            else:
                cells.append(f"{new_value:.3f} (no reference)")
        print(f"{name:<15}" + "".join(f"{cell:>34}" for cell in cells))

    # The new trace-distance diagnostic has no committed reference; surface it.
    print("\nNew diagnostic (trace_distance T and Helstrom ceiling):")
    print(f"{'dataset':<15}{'trace_distance':>18}{'helstrom_ceiling':>20}")
    for row in rows:
        print(
            f"{str(row['dataset']):<15}"
            f"{float(row['trace_distance']):>18.3f}"  # type: ignore[arg-type]
            f"{float(row['helstrom_ceiling']):>20.3f}"  # type: ignore[arg-type]
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("outputs/final_suite"),
        help="Suite directory holding mechanism_analysis.json and receiving the CSV.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: <suite>/diagnostic_table[_<variant>].csv).",
    )
    parser.add_argument(
        "--preprocessing-variant",
        type=str,
        default="baseline",
        choices=["baseline", "bias_pad", "positive_orthant"],
        help="Compute the diagnostics AFTER applying this remedy (predicts recovery).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=(
            "Datasets to compute diagnostics for. Accepts individual names or the "
            "groups 'default' (original 5), 'extended' (new 10), or 'all' (15). "
            "Defaults to the original five."
        ),
    )
    args = parser.parse_args(argv)
    datasets = _resolve_datasets(args.datasets)

    suite: Path = args.suite
    variant: str = args.preprocessing_variant
    default_name = (
        "diagnostic_table.csv" if variant == "baseline" else f"diagnostic_table_{variant}.csv"
    )
    out_path: Path = args.out if args.out is not None else suite / default_name

    rows = _compute_rows(variant, datasets)
    if not rows:
        print("ERROR: no datasets could be loaded; nothing to write.", file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"Wrote {len(frame)} rows to {out_path} (preprocessing_variant={variant})")

    if variant == "baseline":
        _print_comparison(rows, suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

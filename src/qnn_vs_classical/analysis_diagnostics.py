"""Diagnostic-outcome statistics and figures for the paper's core claim.

The paper argues that a *pre-training* diagnostic ``T`` (the class-mean trace
distance of the amplitude-encoded states, with the class-mean cosine as its sign
proxy) predicts when an amplitude QNN will fail, and that remedies recover
performance *selectively* on the datasets ``T`` flags. This module turns the
experiment CSVs into that evidence:

- ``remedy_ab_statistics``: paired A/B test of a remedy arm against the baseline
  amplitude QNN (remedy accuracy minus baseline QNN accuracy per matched
  (dataset, fraction, seed) triple), with the same paired-inference machinery as
  ``analysis.paired_statistics`` (bootstrap CI, Holm across fractions).
- ``diagnostic_outcome_table`` / ``correlate_diagnostic_outcome``: the
  classical-minus-QNN accuracy gap joined to ``T``, and its correlation.
- ``selective_recovery_summary``: the mechanism-confirming interaction - remedies
  help on flagged datasets and not on unflagged ones.
- Four publication figures following ``figures.py`` conventions.

Sign conventions mirror the rest of the codebase: recovery is *remedy minus
baseline QNN* (positive = the remedy helped); the outcome ``gap`` is *classical
minus QNN* (positive = the QNN underperforms, i.e. failure). With ~10 seeds the
tests have limited power; absence of significance is not evidence of equivalence.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import _bootstrap_ci, holm_correction

QNN = "AmplitudeQNN"
CLASSICAL = "ClassicalTinyNN"
REUPLOADING = "ReuploadingQNN"
MODEL_COLORS = {CLASSICAL: "#1f77b4", QNN: "#d62728"}

_RC = {
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
}

# The quantum model in a remedy arm is whichever of these appears; preprocessing
# remedies keep the AmplitudeQNN name, the re-uploading remedy renames it.
_QUANTUM_MODELS = (QNN, REUPLOADING)


def _quantum_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Rows whose model is one of the recognised quantum models."""

    present = [m for m in _QUANTUM_MODELS if m in set(results["model"])]
    if not present:
        raise ValueError(
            f"No quantum model rows found; expected one of {list(_QUANTUM_MODELS)}."
        )
    if len(present) > 1:
        raise ValueError(
            f"Ambiguous: multiple quantum models present {present}; expected exactly one."
        )
    return results[results["model"] == present[0]]


def remedy_ab_statistics(
    baseline_results: pd.DataFrame,
    remedy_results: pd.DataFrame,
    remedy_name: str,
    *,
    alpha: float = 0.05,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
) -> pd.DataFrame:
    """Paired remedy-vs-baseline A/B test on the quantum model's accuracy.

    Pairs the quantum-model rows of the two arms on (dataset, fraction, seed);
    recovery is *remedy accuracy minus baseline AmplitudeQNN accuracy*. Per
    (dataset, fraction) it reports mean/std recovery, a paired t-test, a Wilcoxon
    signed-rank test, Cohen's d_z, a percentile bootstrap CI (reusing
    ``analysis._bootstrap_ci``), and Holm-corrected p-values across the fractions
    within each dataset (reusing ``analysis.holm_correction``). Row order is
    irrelevant: pairing is by key, not position. Seeds present in only one arm
    are dropped (a warning is emitted) rather than propagated as NaN.
    """

    baseline_q = _quantum_rows(baseline_results)[["dataset", "fraction", "seed", "test_accuracy"]]
    remedy_q = _quantum_rows(remedy_results)[["dataset", "fraction", "seed", "test_accuracy"]]

    merged = baseline_q.merge(
        remedy_q,
        on=["dataset", "fraction", "seed"],
        how="inner",
        suffixes=("_baseline", "_remedy"),
    )

    n_baseline = len(baseline_q)
    n_remedy = len(remedy_q)
    if len(merged) < max(n_baseline, n_remedy):
        dropped = max(n_baseline, n_remedy) - len(merged)
        import warnings

        warnings.warn(
            f"remedy '{remedy_name}': {dropped} (dataset, fraction, seed) triple(s) present in "
            f"only one arm were dropped from the paired analysis.",
            stacklevel=2,
        )

    merged["recovery"] = merged["test_accuracy_remedy"] - merged["test_accuracy_baseline"]

    rows: list[dict[str, object]] = []
    for (dataset, fraction), group in merged.groupby(["dataset", "fraction"]):
        diffs = group["recovery"].to_numpy(dtype=float)
        n = len(diffs)
        mean_diff = float(diffs.mean())
        std_diff = float(diffs.std(ddof=1)) if n > 1 else 0.0

        if n > 1 and std_diff > 0:
            t_stat, p_t = stats.ttest_rel(
                group["test_accuracy_remedy"], group["test_accuracy_baseline"]
            )
            cohen_dz = mean_diff / std_diff
        elif n > 1 and mean_diff != 0.0:
            # Identical nonzero difference in every pair: t diverges. Report as
            # maximally consistent rather than (wrongly) non-significant.
            t_stat = math.inf if mean_diff > 0 else -math.inf
            p_t = 0.0
            cohen_dz = t_stat
        else:
            t_stat, p_t = float("nan"), 1.0
            cohen_dz = float("nan")

        nonzero = diffs[diffs != 0.0]
        if len(nonzero) > 0 and n > 1:
            try:
                _, p_w = stats.wilcoxon(diffs)
            except ValueError:
                p_w = 1.0
        else:
            p_w = 1.0

        ci_low, ci_high = _bootstrap_ci(diffs, n_bootstrap, bootstrap_seed, alpha)

        rows.append(
            {
                "remedy": remedy_name,
                "dataset": dataset,
                "fraction": fraction,
                "n_seeds": n,
                "mean_baseline_qnn": float(group["test_accuracy_baseline"].mean()),
                "mean_remedy_qnn": float(group["test_accuracy_remedy"].mean()),
                "mean_recovery": mean_diff,
                "std_recovery": std_diff,
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
                "p_paired_t": float(p_t),
                "p_wilcoxon": float(p_w),
                "cohen_dz": float(cohen_dz),
            }
        )

    table = pd.DataFrame(
        rows,
        columns=[
            "remedy",
            "dataset",
            "fraction",
            "n_seeds",
            "mean_baseline_qnn",
            "mean_remedy_qnn",
            "mean_recovery",
            "std_recovery",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
            "p_paired_t",
            "p_wilcoxon",
            "cohen_dz",
        ],
    )
    for column, adjusted_column in (
        ("p_paired_t", "p_paired_t_holm"),
        ("p_wilcoxon", "p_wilcoxon_holm"),
    ):
        table[adjusted_column] = np.nan
        for _dataset, group in table.groupby("dataset"):
            table.loc[group.index, adjusted_column] = holm_correction(
                group[column].to_numpy()
            )
    table["significant_t_holm"] = table["p_paired_t_holm"] < alpha
    table["significant_wilcoxon_holm"] = table["p_wilcoxon_holm"] < alpha
    return table.sort_values(
        ["dataset", "fraction"], ascending=[True, False]
    ).reset_index(drop=True)


def diagnostic_outcome_table(
    suite_results: pd.DataFrame,
    diagnostic_table: pd.DataFrame,
) -> pd.DataFrame:
    """Per (dataset, fraction) accuracy gap joined to the pre-training diagnostic.

    ``gap`` is mean classical accuracy minus mean QNN accuracy (positive = QNN
    failure). Joined against the diagnostic table's ``trace_distance`` and
    ``cos_class_means`` (and ``helstrom_ceiling`` when present) on ``dataset``.
    """

    means = (
        suite_results.groupby(["dataset", "fraction", "model"])["test_accuracy"]
        .mean()
        .unstack("model")
    )
    missing = {QNN, CLASSICAL} - set(means.columns)
    if missing:
        raise ValueError(f"Suite results missing model(s): {sorted(missing)}")
    outcome = means.reset_index()[["dataset", "fraction", QNN, CLASSICAL]].rename(
        columns={QNN: "mean_qnn_accuracy", CLASSICAL: "mean_classical_accuracy"}
    )
    outcome["gap"] = outcome["mean_classical_accuracy"] - outcome["mean_qnn_accuracy"]

    if "cos_class_means" not in diagnostic_table.columns:
        raise ValueError("diagnostic_table must contain a 'cos_class_means' column.")
    diagnostic_columns = ["dataset", "cos_class_means"]
    for optional in ("trace_distance", "helstrom_ceiling"):
        if optional in diagnostic_table.columns:
            diagnostic_columns.append(optional)
    joined = outcome.merge(
        diagnostic_table[diagnostic_columns], on="dataset", how="left"
    )
    # Guarantee trace_distance exists (all-NaN when the diagnostic table omits it)
    # so downstream correlation/scatter code can rely on the column.
    if "trace_distance" not in joined.columns:
        joined["trace_distance"] = np.nan
    return joined.sort_values(["dataset", "fraction"], ascending=[True, False]).reset_index(
        drop=True
    )


def correlate_diagnostic_outcome(
    outcome_table: pd.DataFrame,
    *,
    diagnostic_col: str = "trace_distance",
    outcome_col: str = "gap",
) -> dict[str, float]:
    """Pearson and Spearman correlation between a diagnostic and the outcome.

    Rows with a NaN in either column are dropped (e.g. an absent
    ``trace_distance``). Returns NaN statistics when fewer than two usable pairs
    remain rather than raising.
    """

    frame = outcome_table[[diagnostic_col, outcome_col]].dropna()
    x = frame[diagnostic_col].to_numpy(dtype=float)
    y = frame[outcome_col].to_numpy(dtype=float)
    n = len(x)
    if n < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return {
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "n": n,
        }
    pearson = stats.pearsonr(x, y)
    spearman = stats.spearmanr(x, y)
    return {
        "pearson_r": float(pearson[0]),
        "pearson_p": float(pearson[1]),
        "spearman_rho": float(spearman[0]),
        "spearman_p": float(spearman[1]),
        "n": n,
    }


def dataset_level_outcome(
    outcome_table: pd.DataFrame,
    *,
    at_fraction: float = 1.0,
) -> pd.DataFrame:
    """Collapse the per-(dataset, fraction) outcome table to one row per dataset.

    The pre-training diagnostic is a single value per dataset, so correlating it
    against every (dataset, fraction) row treats the same diagnostic value as
    several independent observations (pseudo-replication) and manufactures
    degrees of freedom. This returns exactly one row per dataset, using the
    full-data outcome (the row at ``at_fraction``; if a dataset lacks that
    fraction, its largest available fraction is used), so that the correlation's
    unit of independence is the dataset.
    """

    rows: list[pd.DataFrame] = []
    for _, group in outcome_table.groupby("dataset", sort=False):
        exact = group[np.isclose(group["fraction"], at_fraction)]
        chosen = exact if not exact.empty else group[group["fraction"] == group["fraction"].max()]
        rows.append(chosen.iloc[[0]])
    return pd.concat(rows, ignore_index=True)


def _permutation_p_value(
    x: np.ndarray,
    y: np.ndarray,
    observed: float,
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_permutations: int,
    seed: int,
    max_exact_n: int = 8,
) -> tuple[float, str]:
    """Two-sided permutation p-value for a correlation statistic over datasets.

    Permutes the outcome vector across datasets (the correct exchangeable unit)
    and recounts how often ``|stat|`` meets or exceeds the observed value. Uses
    exact enumeration of all ``n!`` permutations when ``n <= max_exact_n``
    (``8! = 40320``), otherwise a Monte-Carlo estimate with an add-one
    correction so the p-value is never zero. ``stat_fn`` computes the statistic
    (Spearman rho or Pearson r) from ``(x, permuted_y)``.
    """

    from itertools import permutations
    from math import factorial

    n = len(x)
    threshold = abs(observed) - 1e-12

    def _stat(perm_y: np.ndarray) -> float:
        value = stat_fn(x, perm_y)
        return 0.0 if np.isnan(value) else abs(float(value))

    if n <= max_exact_n:
        total = factorial(n)
        count = sum(
            1 for perm in permutations(range(n)) if _stat(y[list(perm)]) >= threshold
        )
        return count / total, f"exact ({total} permutations)"

    rng = np.random.default_rng(seed)
    y_work = y.copy()
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(y_work)
        if _stat(y_work) >= threshold:
            count += 1
    return (count + 1) / (n_permutations + 1), f"monte-carlo ({n_permutations} permutations)"


def _spearman_stat(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.spearmanr(a, b).statistic)


def _pearson_stat(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.pearsonr(a, b).statistic)


def correlate_diagnostic_outcome_by_dataset(
    outcome_table: pd.DataFrame,
    *,
    diagnostic_col: str = "cos_class_means",
    outcome_col: str = "gap",
    at_fraction: float = 1.0,
    n_permutations: int = 100_000,
    seed: int = 0,
) -> dict[str, float | str | int]:
    """Dataset-level correlation with a dataset-permutation significance test.

    This is the statistically honest version of
    :func:`correlate_diagnostic_outcome`: it first collapses to one row per
    dataset (:func:`dataset_level_outcome`) so ``n`` is the number of datasets,
    then reports Spearman/Pearson with a permutation p-value that permutes whole
    datasets rather than relying on the parametric formula's assumption of
    ``n`` independent (dataset, fraction) pairs.
    """

    collapsed = dataset_level_outcome(outcome_table, at_fraction=at_fraction)
    frame = collapsed[[diagnostic_col, outcome_col]].dropna()
    x = frame[diagnostic_col].to_numpy(dtype=float)
    y = frame[outcome_col].to_numpy(dtype=float)
    n = len(x)
    if n < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return {
            "diagnostic_col": diagnostic_col,
            "spearman_rho": float("nan"),
            "spearman_perm_p": float("nan"),
            "pearson_r": float("nan"),
            "pearson_perm_p": float("nan"),
            "n_datasets": n,
            "at_fraction": at_fraction,
            "permutation_method": "insufficient data",
        }

    spearman_rho = float(stats.spearmanr(x, y).statistic)
    pearson_r = float(stats.pearsonr(x, y).statistic)
    spearman_perm_p, method = _permutation_p_value(
        x, y, spearman_rho, _spearman_stat, n_permutations=n_permutations, seed=seed
    )
    pearson_perm_p, _ = _permutation_p_value(
        x, y, pearson_r, _pearson_stat, n_permutations=n_permutations, seed=seed
    )
    return {
        "diagnostic_col": diagnostic_col,
        "spearman_rho": spearman_rho,
        "spearman_perm_p": float(spearman_perm_p),
        "pearson_r": pearson_r,
        "pearson_perm_p": float(pearson_perm_p),
        "n_datasets": n,
        "at_fraction": at_fraction,
        "permutation_method": method,
    }


def selective_recovery_summary(
    ab_tables: list[pd.DataFrame],
    diagnostic_table: pd.DataFrame,
    *,
    flag_threshold: float = -0.9,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
) -> pd.DataFrame:
    """Mean remedy recovery on flagged vs. unflagged datasets, and the gap.

    A dataset is *flagged* when ``cos_class_means < flag_threshold`` (the sign
    proxy for a large class-mean trace distance, i.e. the failure regime). For
    each remedy this reports the mean recovery over flagged datasets, over
    unflagged datasets, and their difference - the interaction that confirms the
    remedy acts selectively where the diagnostic predicts failure - each with a
    percentile bootstrap CI over the pooled per-condition recoveries.
    """

    flags = diagnostic_table[["dataset", "cos_class_means"]].copy()
    flags["flagged"] = flags["cos_class_means"] < flag_threshold
    flag_map = dict(zip(flags["dataset"], flags["flagged"], strict=True))

    rows: list[dict[str, object]] = []
    for table in ab_tables:
        if table.empty:
            continue
        remedy = str(table["remedy"].iloc[0])
        labelled = table.assign(flagged=table["dataset"].map(flag_map))
        flagged = labelled[labelled["flagged"] == True]["mean_recovery"].to_numpy(dtype=float)  # noqa: E712
        unflagged = labelled[labelled["flagged"] == False]["mean_recovery"].to_numpy(dtype=float)  # noqa: E712

        flagged_mean = float(flagged.mean()) if len(flagged) else float("nan")
        unflagged_mean = float(unflagged.mean()) if len(unflagged) else float("nan")

        flagged_ci = (
            _bootstrap_ci(flagged, n_bootstrap, bootstrap_seed, 0.05)
            if len(flagged) > 0
            else (float("nan"), float("nan"))
        )
        unflagged_ci = (
            _bootstrap_ci(unflagged, n_bootstrap, bootstrap_seed, 0.05)
            if len(unflagged) > 0
            else (float("nan"), float("nan"))
        )
        interaction = (
            flagged_mean - unflagged_mean
            if len(flagged) and len(unflagged)
            else float("nan")
        )
        interaction_ci = (
            _bootstrap_interaction_ci(flagged, unflagged, n_bootstrap, bootstrap_seed)
            if len(flagged) and len(unflagged)
            else (float("nan"), float("nan"))
        )

        rows.append(
            {
                "remedy": remedy,
                "n_flagged_conditions": len(flagged),
                "n_unflagged_conditions": len(unflagged),
                "mean_recovery_flagged": flagged_mean,
                "flagged_ci95_low": flagged_ci[0],
                "flagged_ci95_high": flagged_ci[1],
                "mean_recovery_unflagged": unflagged_mean,
                "unflagged_ci95_low": unflagged_ci[0],
                "unflagged_ci95_high": unflagged_ci[1],
                "selective_interaction": interaction,
                "interaction_ci95_low": interaction_ci[0],
                "interaction_ci95_high": interaction_ci[1],
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_interaction_ci(
    flagged: np.ndarray,
    unflagged: np.ndarray,
    n_bootstrap: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the difference of two independent means."""

    rng = np.random.default_rng(seed)
    fa = rng.choice(flagged, size=(n_bootstrap, len(flagged)), replace=True).mean(axis=1)
    ua = rng.choice(unflagged, size=(n_bootstrap, len(unflagged)), replace=True).mean(axis=1)
    diff = fa - ua
    return float(np.quantile(diff, alpha / 2)), float(np.quantile(diff, 1 - alpha / 2))


def bootstrap_fraction_mean_recovery(
    baseline_results: pd.DataFrame,
    remedy_results: pd.DataFrame,
    remedy_name: str,
    *,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Mean recovery over fractions with a bootstrap CI computed directly.

    For each dataset, recovery is paired on (fraction, seed). The point estimate
    is the unweighted mean of the per-fraction mean recoveries (matching the
    per-fraction rows in :func:`remedy_ab_statistics` and the plotted bars). The
    interval resamples seeds with replacement within each fraction, averages the
    resampled fraction means, and repeats; it is therefore a percentile CI for
    the fraction-averaged mean itself, not an average of per-fraction interval
    endpoints. Returns one row per dataset with the column names expected by
    :func:`plot_remedy_recovery`.
    """

    baseline_q = _quantum_rows(baseline_results)[["dataset", "fraction", "seed", "test_accuracy"]]
    remedy_q = _quantum_rows(remedy_results)[["dataset", "fraction", "seed", "test_accuracy"]]
    merged = baseline_q.merge(
        remedy_q,
        on=["dataset", "fraction", "seed"],
        how="inner",
        suffixes=("_baseline", "_remedy"),
    )
    merged["recovery"] = merged["test_accuracy_remedy"] - merged["test_accuracy_baseline"]

    rng = np.random.default_rng(bootstrap_seed)
    rows: list[dict[str, object]] = []
    for dataset, group in merged.groupby("dataset", sort=True):
        fraction_arrays = [
            fraction_group["recovery"].to_numpy(dtype=float)
            for _, fraction_group in group.groupby("fraction", sort=True)
        ]
        point = float(np.mean([arr.mean() for arr in fraction_arrays]))
        boot_parts = []
        for arr in fraction_arrays:
            indices = rng.integers(0, len(arr), size=(n_bootstrap, len(arr)))
            boot_parts.append(arr[indices].mean(axis=1))
        boot = np.mean(boot_parts, axis=0)
        ci_low, ci_high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        rows.append(
            {
                "remedy": remedy_name,
                "dataset": dataset,
                "mean_recovery": point,
                "bootstrap_ci95_low": float(ci_low),
                "bootstrap_ci95_high": float(ci_high),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "remedy",
            "dataset",
            "mean_recovery",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
        ],
    )


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #


def plot_sweep_headline(sweep: pd.DataFrame, output_path: Path) -> None:
    """Accuracy vs. class-alignment sweep with the diagnostic overlaid.

    x = ``cos_theta_target``; mean +- 1 s.d. accuracy per model (classical is the
    flat control, the QNN recovers as the classes become quadratically
    separable). The Helstrom ceiling 0.5 * (1 + T) is an accuracy and is plotted
    on the left accuracy axis with the models. Only the mean ``trace_distance``
    is plotted on the secondary right axis.
    """

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for model in (CLASSICAL, QNN):
            subset = sweep[sweep["model"] == model]
            grouped = subset.groupby("cos_theta_target")["test_accuracy"]
            mean = grouped.mean()
            std = grouped.std().fillna(0.0)
            color = MODEL_COLORS.get(model, "#333333")
            ax.plot(mean.index, mean, marker="o", color=color, label=model, linewidth=1.6)
            ax.fill_between(
                mean.index, mean - std, mean + std, color=color, alpha=0.18, linewidth=0
            )
        diagnostic = (
            sweep.groupby("cos_theta_target")[["trace_distance", "helstrom_ceiling"]]
            .mean()
            .sort_index()
        )
        # The single-shot ceiling is an accuracy, so it belongs on the accuracy axis.
        ax.plot(
            diagnostic.index,
            diagnostic["helstrom_ceiling"],
            color="#9467bd",
            linestyle=":",
            marker="^",
            markersize=3,
            linewidth=1.2,
            label="Helstrom ceiling 0.5(1+T)",
        )
        ax.set_xlabel("Target class-mean cosine (cos_theta_target)")
        ax.set_ylabel("Held-out test accuracy")
        ax.set_title("Accuracy across the class-alignment sweep")

        ax2 = ax.twinx()
        ax2.grid(False)
        ax2.plot(
            diagnostic.index,
            diagnostic["trace_distance"],
            color="#2ca02c",
            linestyle="--",
            marker="s",
            markersize=3,
            linewidth=1.2,
            label="Trace distance T",
        )
        ax2.set_ylabel("Trace distance T")

        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc="best")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_diagnostic_scatter(outcome_table: pd.DataFrame, output_path: Path) -> None:
    """Diagnostic T (x) vs. accuracy gap (y), one point per dataset x fraction.

    Points are labelled by dataset and the Pearson/Spearman correlation is
    annotated. Falls back to ``cos_class_means`` on the x-axis when
    ``trace_distance`` is entirely absent.
    """

    frame = outcome_table.copy()
    diagnostic_col = "trace_distance"
    if frame[diagnostic_col].isna().all():
        diagnostic_col = "cos_class_means"
    frame = frame.dropna(subset=[diagnostic_col, "gap"])
    stats_dict = correlate_diagnostic_outcome(frame, diagnostic_col=diagnostic_col)

    datasets = sorted(frame["dataset"].unique())
    cmap = plt.get_cmap("tab10")
    color_map = {ds: cmap(i % 10) for i, ds in enumerate(datasets)}

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        for dataset in datasets:
            subset = frame[frame["dataset"] == dataset]
            ax.scatter(
                subset[diagnostic_col],
                subset["gap"] * 100,
                color=color_map[dataset],
                label=dataset,
                s=42,
                edgecolor="black",
                linewidth=0.4,
                alpha=0.85,
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        label = "Trace distance T" if diagnostic_col == "trace_distance" else "cos(class means)"
        ax.set_xlabel(f"Pre-training diagnostic ({label})")
        ax.set_ylabel("Classical - QNN accuracy gap (pp)")
        ax.set_title("Pre-training diagnostic vs. observed QNN accuracy gap")
        annotation = (
            f"Pearson r = {stats_dict['pearson_r']:.2f} (p = {stats_dict['pearson_p']:.3f})\n"
            f"Spearman rho = {stats_dict['spearman_rho']:.2f} "
            f"(p = {stats_dict['spearman_p']:.3f}), n = {stats_dict['n']}"
        )
        ax.text(
            0.03,
            0.97,
            annotation,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_remedy_recovery(ab_summary: pd.DataFrame, output_path: Path) -> None:
    """Grouped bars of recovery per remedy per dataset with bootstrap CI whiskers.

    Expects one row per (remedy, dataset) with columns ``mean_recovery,
    bootstrap_ci95_low, bootstrap_ci95_high`` and an optional boolean
    ``flagged`` column (flagged datasets are marked with a hatch). The interval
    must be for the fraction-averaged recovery itself, such as the direct
    bootstrap produced by :func:`bootstrap_fraction_mean_recovery`; interval
    endpoints are not averaged across fractions.
    """

    has_flags = "flagged" in ab_summary.columns
    aggregated = ab_summary.copy()
    if aggregated.duplicated(subset=["remedy", "dataset"]).any():
        raise ValueError(
            "plot_remedy_recovery expects one row per (remedy, dataset) with a "
            "CI for the fraction-averaged recovery, not one row per fraction."
        )
    aggregated = aggregated.rename(
        columns={"bootstrap_ci95_low": "ci_low", "bootstrap_ci95_high": "ci_high"}
    )
    if has_flags:
        aggregated["flagged"] = aggregated["flagged"].fillna(False)

    remedies = sorted(aggregated["remedy"].unique())
    datasets = sorted(aggregated["dataset"].unique())
    x = np.arange(len(datasets))
    n_remedies = max(len(remedies), 1)
    width = 0.8 / n_remedies
    cmap = plt.get_cmap("Set2")

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(max(7.5, 1.4 * len(datasets) + 2.0), 4.6))
        for i, remedy in enumerate(remedies):
            rows = aggregated[aggregated["remedy"] == remedy].set_index("dataset").reindex(datasets)
            offset = (i - (n_remedies - 1) / 2) * width
            means = rows["mean_recovery"].to_numpy(dtype=float) * 100
            lows = rows["ci_low"].to_numpy(dtype=float) * 100
            highs = rows["ci_high"].to_numpy(dtype=float) * 100
            yerr = np.vstack([means - lows, highs - means])
            yerr = np.clip(yerr, 0.0, None)
            hatches = None
            if has_flags:
                hatches = ["//" if bool(f) else "" for f in rows["flagged"].fillna(False)]
            bars = ax.bar(
                x + offset,
                means,
                width=width,
                yerr=yerr,
                capsize=3,
                color=cmap(i % 8),
                alpha=0.85,
                label=remedy,
                edgecolor="black",
                linewidth=0.5,
            )
            if hatches is not None:
                for bar, hatch in zip(bars, hatches, strict=True):
                    if hatch:
                        bar.set_hatch(hatch)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x, datasets, rotation=15)
        ax.set_ylabel("Recovery: remedy - baseline QNN (pp)")
        title = "Remedy recovery per dataset (mean over fractions, bootstrap 95% CI)"
        if has_flags:
            title += "; hatched = flagged by diagnostic"
        ax.set_title(title)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


def plot_accuracy_vs_ceiling(outcome_table: pd.DataFrame, output_path: Path) -> None:
    """QNN accuracy vs. the Helstrom ceiling, with a y = x reference line.

    The Helstrom ceiling is a heuristic single-shot ceiling and is labelled as
    such on the axis; points on or below the y = x line are consistent with the
    QNN operating at or under that heuristic bound.
    """

    frame = outcome_table.dropna(subset=["helstrom_ceiling", "mean_qnn_accuracy"])
    datasets = sorted(frame["dataset"].unique())
    cmap = plt.get_cmap("tab10")
    color_map = {ds: cmap(i % 10) for i, ds in enumerate(datasets)}

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(6.2, 6.0))
        for dataset in datasets:
            subset = frame[frame["dataset"] == dataset]
            ax.scatter(
                subset["helstrom_ceiling"],
                subset["mean_qnn_accuracy"],
                color=color_map[dataset],
                label=dataset,
                s=42,
                edgecolor="black",
                linewidth=0.4,
                alpha=0.85,
            )
        if len(frame):
            lo = float(min(frame["helstrom_ceiling"].min(), frame["mean_qnn_accuracy"].min()))
            hi = float(max(frame["helstrom_ceiling"].max(), frame["mean_qnn_accuracy"].max()))
        else:
            lo, hi = 0.0, 1.0
        pad = 0.02
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", linewidth=0.9, alpha=0.6)
        ax.set_xlabel("Helstrom ceiling (heuristic single-shot ceiling)")
        ax.set_ylabel("Mean QNN test accuracy")
        ax.set_title("QNN accuracy vs. heuristic single-shot (Helstrom) ceiling")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_aspect("equal", adjustable="box")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Reporting                                                                   #
# --------------------------------------------------------------------------- #


def _write_report(
    output_path: Path,
    outcome_table: pd.DataFrame | None,
    correlation: dict[str, float] | None,
    ab_tables: list[pd.DataFrame],
    selective: pd.DataFrame | None,
) -> None:
    """Conservative markdown summary, mirroring analysis.write_statistical_report."""

    lines = [
        "# A1 Diagnostic-Outcome Analysis",
        "",
        "The pre-training diagnostic T (class-mean trace distance of the encoded",
        "states; cos(class means) as its sign proxy) is tested as a predictor of",
        "amplitude-QNN failure, and remedies are A/B-tested for selective recovery.",
        "The accuracy gap is classical minus QNN (positive = QNN underperforms).",
        "Recovery is remedy minus baseline QNN (positive = the remedy helped).",
        "All p-values are Holm-corrected across fractions within each dataset; with",
        "~10 seeds the tests have limited power, so absence of significance is not",
        "evidence of equivalence.",
        "",
    ]

    if correlation is not None:
        lines += [
            "## Diagnostic-outcome correlation",
            "",
            f"- Pearson r = {correlation['pearson_r']:.3f} "
            f"(p = {correlation['pearson_p']:.3g})",
            f"- Spearman rho = {correlation['spearman_rho']:.3f} "
            f"(p = {correlation['spearman_p']:.3g})",
            f"- n = {correlation['n']} (dataset x fraction) points",
            "",
        ]

    if outcome_table is not None and not outcome_table.empty:
        lines += ["## Accuracy gap by dataset", ""]
        for dataset, group in outcome_table.groupby("dataset"):
            gaps = group["gap"] * 100
            lines.append(
                f"- {dataset}: mean gap {gaps.mean():+.1f} pp "
                f"(range {gaps.min():+.1f} to {gaps.max():+.1f} pp over fractions)"
            )
        lines.append("")

    for table in ab_tables:
        if table.empty:
            continue
        remedy = str(table["remedy"].iloc[0])
        n_sig = int(table["significant_wilcoxon_holm"].sum())
        lines += [
            f"## Remedy: {remedy}",
            "",
            f"{n_sig} of {len(table)} (dataset, fraction) conditions show a "
            f"Holm-corrected Wilcoxon p < 0.05 for recovery. Per-dataset mean recovery:",
            "",
        ]
        for dataset, group in table.groupby("dataset"):
            rec = group["mean_recovery"] * 100
            lines.append(f"- {dataset}: {rec.mean():+.1f} pp mean recovery over fractions")
        lines.append("")

    if selective is not None and not selective.empty:
        lines += [
            "## Selective recovery (flagged vs. unflagged)",
            "",
            "A dataset is flagged when cos(class means) < the failure threshold.",
            "The interaction (flagged minus unflagged recovery) is the",
            "mechanism-confirming quantity: remedies should help where T flags failure.",
            "",
        ]
        for _, row in selective.iterrows():
            lines.append(
                f"- {row['remedy']}: flagged {row['mean_recovery_flagged'] * 100:+.1f} pp "
                f"vs. unflagged {row['mean_recovery_unflagged'] * 100:+.1f} pp; "
                f"interaction {row['selective_interaction'] * 100:+.1f} pp "
                f"(95% CI [{row['interaction_ci95_low'] * 100:+.1f}, "
                f"{row['interaction_ci95_high'] * 100:+.1f}] pp)"
            )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #


def _load_suite_results(suite_dir: Path) -> pd.DataFrame:
    """Concatenate every ``results.csv`` under a suite directory."""

    suite_dir = Path(suite_dir)
    direct = suite_dir / "results.csv"
    if direct.exists():
        frames = [pd.read_csv(direct)]
    else:
        frames = [pd.read_csv(path) for path in sorted(suite_dir.glob("*/results.csv"))]
    if not frames:
        raise FileNotFoundError(f"No results.csv found under {suite_dir}")
    return pd.concat(frames, ignore_index=True)


def _parse_remedy(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"remedy must be name=path, got {spec!r}"
        )
    name, path = spec.split("=", 1)
    return name.strip(), Path(path.strip())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m qnn_vs_classical.analysis_diagnostics",
        description="Diagnostic-outcome statistics and figures for the QNN paper.",
    )
    parser.add_argument("baseline_suite", type=Path, help="Baseline suite directory.")
    parser.add_argument(
        "--remedy",
        action="append",
        default=[],
        type=_parse_remedy,
        metavar="NAME=DIR",
        help="Remedy arm suite directory (repeatable).",
    )
    parser.add_argument("--diagnostic-table", type=Path, default=None)
    parser.add_argument("--sweep", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_results = _load_suite_results(args.baseline_suite)

    diagnostic_table: pd.DataFrame | None = None
    if args.diagnostic_table is not None:
        diagnostic_table = pd.read_csv(args.diagnostic_table)

    outcome_table: pd.DataFrame | None = None
    correlation: dict[str, float] | None = None
    if diagnostic_table is not None:
        outcome_table = diagnostic_outcome_table(baseline_results, diagnostic_table)
        outcome_table.to_csv(output_dir / "diagnostic_outcome_table.csv", index=False)
        if not outcome_table["trace_distance"].isna().all():
            correlation = correlate_diagnostic_outcome(outcome_table)
        else:
            correlation = correlate_diagnostic_outcome(
                outcome_table, diagnostic_col="cos_class_means"
            )
        # Statistically honest, dataset-level correlations with a dataset-permutation
        # test (one observation per dataset; avoids the fraction-row pseudo-replication
        # that inflates the parametric p-value). This is the headline significance test.
        by_dataset = {
            "cos_class_means": correlate_diagnostic_outcome_by_dataset(
                outcome_table, diagnostic_col="cos_class_means"
            ),
            "trace_distance": correlate_diagnostic_outcome_by_dataset(
                outcome_table, diagnostic_col="trace_distance"
            ),
        }
        (output_dir / "diagnostic_correlation_by_dataset.json").write_text(
            json.dumps(by_dataset, indent=2), encoding="utf-8"
        )
        dataset_level_outcome(outcome_table).to_csv(
            output_dir / "diagnostic_outcome_by_dataset.csv", index=False
        )
        plot_diagnostic_scatter(outcome_table, output_dir / "diagnostic_scatter.png")
        if "helstrom_ceiling" in outcome_table.columns and not outcome_table[
            "helstrom_ceiling"
        ].isna().all():
            plot_accuracy_vs_ceiling(outcome_table, output_dir / "accuracy_vs_ceiling.png")

    ab_tables: list[pd.DataFrame] = []
    plot_summaries: list[pd.DataFrame] = []
    for name, remedy_dir in args.remedy:
        remedy_results = _load_suite_results(remedy_dir)
        table = remedy_ab_statistics(baseline_results, remedy_results, name)
        table.to_csv(output_dir / f"remedy_ab_{name}.csv", index=False)
        ab_tables.append(table)
        plot_summaries.append(
            bootstrap_fraction_mean_recovery(baseline_results, remedy_results, name)
        )

    selective: pd.DataFrame | None = None
    if ab_tables and diagnostic_table is not None:
        selective = selective_recovery_summary(ab_tables, diagnostic_table)
        selective.to_csv(output_dir / "selective_recovery_summary.csv", index=False)

        flags = diagnostic_table[["dataset", "cos_class_means"]].copy()
        flags["flagged"] = flags["cos_class_means"] < -0.9
        combined = pd.concat(plot_summaries, ignore_index=True).merge(
            flags[["dataset", "flagged"]], on="dataset", how="left"
        )
        plot_remedy_recovery(combined, output_dir / "remedy_recovery.png")

    if args.sweep is not None:
        sweep = pd.read_csv(args.sweep)
        plot_sweep_headline(sweep, output_dir / "sweep_headline.png")

    _write_report(
        output_dir / "a1_analysis_report.md",
        outcome_table,
        correlation,
        ab_tables,
        selective,
    )

    if correlation is not None:
        print("Fraction-level correlation (pseudo-replicated, kept for reference):")
        print(json.dumps(correlation, indent=2))
    if diagnostic_table is not None:
        print("\nDataset-level correlation (headline; dataset-permutation p-value):")
        print(json.dumps(by_dataset, indent=2))


if __name__ == "__main__":
    main()

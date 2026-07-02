"""Inferential statistics for finished experiment runs.

The experimental design is paired: for each (dataset, fraction, seed) both
models are trained on the identical subset with identical procedure, so the
per-seed accuracy difference is the natural unit of analysis. For each
(dataset, fraction) condition this module computes:

- paired t-test on per-seed accuracy differences,
- Wilcoxon signed-rank test (nonparametric complement; accuracy differences
  over 10 seeds are neither guaranteed normal nor free of ties),
- Shapiro-Wilk normality check on the differences (advisory: which of the two
  tests is more trustworthy),
- a bootstrap 95% percentile CI of the mean difference (seeded, paired
  resampling of seeds),
- the paired effect size Cohen's d_z = mean(diff) / sd(diff),
- Holm-Bonferroni correction across the fractions within each dataset
  (one family per dataset per test type).

Conventions: differences are QNN minus classical, so positive numbers favor
the quantum model. Significance requires the Holm-corrected p < alpha.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

QNN = "AmplitudeQNN"
CLASSICAL = "ClassicalTinyNN"


def holm_correction(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1)."""

    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p[index])
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def _paired_differences(results: pd.DataFrame) -> pd.DataFrame:
    """Pivot per-run accuracies into per-seed paired differences."""

    pivot = results.pivot_table(
        index=["dataset", "fraction", "seed"],
        columns="model",
        values="test_accuracy",
    ).reset_index()
    missing = {QNN, CLASSICAL} - set(pivot.columns)
    if missing:
        raise ValueError(f"Results are missing model(s): {sorted(missing)}")
    pivot["difference"] = pivot[QNN] - pivot[CLASSICAL]
    return pivot


def _bootstrap_ci(
    differences: np.ndarray,
    n_bootstrap: int,
    seed: int,
    alpha: float,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences."""

    rng = np.random.default_rng(seed)
    n = len(differences)
    samples = rng.choice(differences, size=(n_bootstrap, n), replace=True)
    means = samples.mean(axis=1)
    lower = float(np.quantile(means, alpha / 2))
    upper = float(np.quantile(means, 1 - alpha / 2))
    return lower, upper


def paired_statistics(
    results: pd.DataFrame,
    *,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Full paired comparison per (dataset, fraction). Positive = QNN better."""

    paired = _paired_differences(results)
    rows: list[dict[str, object]] = []
    for (dataset, fraction), group in paired.groupby(["dataset", "fraction"]):
        diffs = group["difference"].to_numpy(dtype=float)
        n = len(diffs)
        mean_diff = float(diffs.mean())
        std_diff = float(diffs.std(ddof=1)) if n > 1 else 0.0

        if n > 1 and std_diff > 0:
            t_stat, p_t = stats.ttest_rel(group[QNN], group[CLASSICAL])
            cohen_dz = mean_diff / std_diff
        elif n > 1 and mean_diff != 0.0:
            # Zero variance with a nonzero mean: the difference is identical in
            # every pair. The t statistic diverges; report it as maximally
            # consistent rather than (incorrectly) as non-significant.
            t_stat = math.inf if mean_diff > 0 else -math.inf
            p_t = 0.0
            cohen_dz = t_stat
        else:
            t_stat, p_t = float("nan"), 1.0
            cohen_dz = float("nan")

        nonzero = diffs[diffs != 0.0]
        if len(nonzero) > 0 and n > 1:
            try:
                w_stat, p_w = stats.wilcoxon(diffs)
            except ValueError:
                w_stat, p_w = float("nan"), 1.0
        else:
            w_stat, p_w = float("nan"), 1.0

        if n >= 3 and std_diff > 0:
            _, shapiro_p = stats.shapiro(diffs)
        else:
            shapiro_p = float("nan")

        ci_low, ci_high = _bootstrap_ci(diffs, n_bootstrap, bootstrap_seed, alpha)

        rows.append(
            {
                "dataset": dataset,
                "fraction": fraction,
                "n_seeds": n,
                "mean_classical": float(group[CLASSICAL].mean()),
                "mean_qnn": float(group[QNN].mean()),
                "mean_difference": mean_diff,
                "std_difference": std_diff,
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
                "t_statistic": float(t_stat),
                "p_paired_t": float(p_t),
                "wilcoxon_statistic": float(w_stat),
                "p_wilcoxon": float(p_w),
                "cohen_dz": float(cohen_dz),
                "shapiro_p": float(shapiro_p),
            }
        )

    table = pd.DataFrame(rows)
    # One Holm family per dataset (its set of fractions), per test type.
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
    return table.sort_values(["dataset", "fraction"], ascending=[True, False]).reset_index(
        drop=True
    )


def per_seed_auc(predictions: pd.DataFrame) -> pd.DataFrame:
    """ROC AUC per (dataset, model, fraction, seed) from saved logits.

    Skips degenerate conditions where the test labels contain one class only
    (cannot happen with the stratified split, but guarded anyway).
    """

    rows: list[dict[str, object]] = []
    group_columns = ["dataset", "model", "fraction", "seed"]
    for keys, group in predictions.groupby(group_columns):
        labels = group["label"].to_numpy()
        if len(np.unique(labels)) < 2:
            continue
        auc = roc_auc_score(labels, group["logit"].to_numpy())
        rows.append(dict(zip(group_columns, keys, strict=True)) | {"auc": float(auc)})
    return pd.DataFrame(rows)


def _describe_condition(row: pd.Series) -> str:
    direction = "QNN" if row["mean_difference"] > 0 else "classical"
    significant = bool(row["significant_wilcoxon_holm"]) and bool(row["significant_t_holm"])
    partially = bool(row["significant_wilcoxon_holm"]) != bool(row["significant_t_holm"])
    if significant:
        strength = (
            f"significant (both tests, Holm-corrected p < 0.05), "
            f"favoring the {direction} model"
        )
    elif partially:
        strength = (
            f"borderline: only one of the two tests is significant after Holm correction; "
            f"the mean favors the {direction} model but treat this cautiously"
        )
    else:
        strength = "not statistically significant after Holm correction"
    return (
        f"fraction {row['fraction'] * 100:.0f}%: mean difference "
        f"{row['mean_difference'] * 100:+.1f} pp "
        f"(bootstrap 95% CI [{row['bootstrap_ci95_low'] * 100:+.1f}, "
        f"{row['bootstrap_ci95_high'] * 100:+.1f}] pp, d_z = {row['cohen_dz']:+.2f}) - {strength}."
    )


def write_statistical_report(
    statistics: pd.DataFrame,
    auc_table: pd.DataFrame,
    output_path,
    alpha: float = 0.05,
) -> None:
    """Human-readable statistical summary, deliberately conservative in tone."""

    lines = [
        "# Statistical Analysis",
        "",
        "All differences are QNN minus classical (positive favors the quantum model).",
        "The design is paired (identical subsets, seeds, and procedure for both models),",
        "so paired tests on per-seed accuracy differences are used. p-values are",
        "Holm-Bonferroni corrected across the fractions within each dataset. With 10",
        "seeds the tests have limited power; absence of significance is not evidence of",
        "equivalence.",
        "",
    ]
    for dataset, group in statistics.groupby("dataset"):
        lines.append(f"## {dataset}")
        lines.append("")
        for _, row in group.sort_values("fraction", ascending=False).iterrows():
            lines.append("- " + _describe_condition(row))
        if not auc_table.empty:
            dataset_auc = auc_table[auc_table["dataset"] == dataset]
            if not dataset_auc.empty:
                mean_auc = (
                    dataset_auc.groupby("model")["auc"].agg(["mean", "std"]).round(3)
                )
                lines.append("")
                lines.append("Mean ROC AUC across all fractions and seeds:")
                for model, stats_row in mean_auc.iterrows():
                    lines.append(
                        f"- {model}: {stats_row['mean']:.3f} +- {stats_row['std']:.3f}"
                    )
        lines.append("")

    n_significant = int(statistics["significant_wilcoxon_holm"].sum())
    n_total = len(statistics)
    lines.append("## Overall")
    lines.append("")
    lines.append(
        f"{n_significant} of {n_total} (dataset, fraction) conditions show a "
        f"Holm-corrected Wilcoxon p < {alpha}. Conditions not listed as significant "
        "should be described as 'no detectable difference at this sample size', not as ties."
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")

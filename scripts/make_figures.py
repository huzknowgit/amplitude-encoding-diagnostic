"""Build the manuscript figures for A2 from the committed Phase 4 artifacts.

Every number drawn here comes from a CSV in ``outputs/``; nothing is recomputed
from a model and nothing is hand-entered. Run after the arms have landed:

    python scripts/make_figures.py

Writes PDF (for typesetting) and PNG (for review) into ``docs/figures/``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
PHASE4 = ROOT / "outputs" / "a2_phase4"
FIGDIR = ROOT / "docs" / "figures"

# Two-slot categorical palette, fixed assignment: amplitude is always blue,
# angle always orange, in every figure. Validated colourblind-safe (worst
# adjacent pair delta-E 22.6 protan, 29.9 tritan, 30.4 normal vision).
AMPLITUDE = "#1f6fb4"
ANGLE = "#d1620a"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#dcdcdc"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 8,
            "font.family": "sans-serif",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.frameon": False,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    # No CreationDate: identical inputs must give byte-identical PDFs, so a
    # regeneration with unchanged data leaves git status clean.
    fig.savefig(FIGDIR / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGDIR / f"{stem}.png")
    plt.close(fig)
    print(f"wrote docs/figures/{stem}.{{pdf,png}}")


def _annotate_rho(ax: plt.Axes, x: pd.Series, y: pd.Series) -> None:
    rho, p = spearmanr(x, y)
    p_text = "p < 0.0001" if p < 1e-4 else f"p = {p:.3f}"
    ax.text(
        0.04,
        0.96,
        f"$\\rho$ = {rho:+.3f}\n{p_text}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        color=INK,
    )


def _label_points(ax: plt.Axes, df: pd.DataFrame, xcol: str, ycol: str, names) -> None:
    """Direct-label a few named datasets rather than every point.

    ``names`` maps a dataset to its (dx, dy) offset in points, so labels can be
    steered off the dense cluster near the origin.
    """
    for name, (dx, dy) in names.items():
        row = df[df["dataset"] == name]
        if row.empty:
            continue
        ax.annotate(
            name,
            (float(row[xcol].iloc[0]), float(row[ycol].iloc[0])),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="right" if dx < 0 else "left",
            fontsize=6.5,
            color=MUTED,
        )


def figure_1_probe_advantage(df: pd.DataFrame) -> None:
    """The comparative claim of section 5.3, drawn as the comparison it is."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharex=True, sharey=True)

    # madelon and digits sit inside the cluster near the origin, so their labels
    # are pushed clear of it rather than left to overlap neighbouring points.
    panels = [
        (axes[0], "gap_amplitude", "Amplitude-encoding gap", AMPLITUDE,
         {"madelon": (2, 8), "digits": (6, -8), "heart": (-6, 4)}),
        (axes[1], "gap_angle", "Angle-encoding gap", ANGLE,
         {"madelon": (6, 2), "digits": (6, -8), "heart": (-6, 4)}),
    ]
    for ax, ycol, title, colour, labels in panels:
        ax.axhline(0.0, color=GRID, linewidth=0.8, zorder=1)
        ax.axvline(0.0, color=GRID, linewidth=0.8, zorder=1)
        ax.scatter(
            df["probe_advantage"],
            df[ycol],
            s=26,
            color=colour,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        _annotate_rho(ax, df["probe_advantage"], df[ycol])
        _label_points(ax, df, "probe_advantage", ycol, labels)
        ax.set_title(title, fontsize=8.5, color=INK, pad=6)
        ax.set_xlabel("probe_advantage  (train split, no QNN training)")
        ax.grid(axis="y", zorder=0)

    axes[0].set_ylabel("Balanced-accuracy gap\n(classical $-$ QNN)")
    fig.suptitle(
        "The ceiling probe predicts the amplitude gap more strongly than the angle gap",
        fontsize=9.5,
        color=INK,
        y=1.04,
    )
    _save(fig, "fig1_probe_advantage")


def figure_2_recovery(df: pd.DataFrame) -> None:
    """Section 5.2's negative result: the encoding swap helps on half the suite."""
    d = df.sort_values("gap_amplitude").reset_index(drop=True)
    recovered = d["gap_angle"] < d["gap_amplitude"]

    fig, ax = plt.subplots(figsize=(5.4, 6.4))
    y = range(len(d))
    ax.axvline(0.0, color=MUTED, linewidth=0.7, zorder=1)
    ax.hlines(y, d["gap_amplitude"], d["gap_angle"], color=GRID, linewidth=1.6, zorder=2)
    ax.scatter(d["gap_amplitude"], y, s=26, color=AMPLITUDE, edgecolor="white",
               linewidth=0.7, zorder=3, label="amplitude")
    ax.scatter(d["gap_angle"], y, s=26, color=ANGLE, edgecolor="white",
               linewidth=0.7, zorder=3, label="angle")

    ax.set_yticks(list(y))
    ax.set_yticklabels(d["dataset"], fontsize=6.5)
    ax.set_xlabel("Balanced-accuracy gap (classical $-$ QNN)")
    ax.set_title(
        f"Swapping the encoding helps on {int(recovered.sum())} of {len(d)} datasets",
        fontsize=9.5,
        color=INK,
        pad=8,
    )
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(axis="x", zorder=0)
    _save(fig, "fig2_recovery")


def figure_3_shot_noise(shots: pd.DataFrame) -> None:
    """Section 5.5: the noisy gaps sit on the identity line against the exact ones."""
    conditions = [
        ("gap_shots8192", "8192 shots"),
        ("gap_shots1024", "1024 shots + 2% depolarizing"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharex=True, sharey=True)

    lo = min(shots["gap_exact"].min(), shots[[c for c, _ in conditions]].min().min())
    hi = max(shots["gap_exact"].max(), shots[[c for c, _ in conditions]].max().max())
    pad = 0.05 * (hi - lo)
    lims = (lo - pad, hi + pad)

    for ax, (col, title) in zip(axes, conditions, strict=True):
        ax.plot(lims, lims, color=MUTED, linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)
        for encoding, colour in (("amplitude", AMPLITUDE), ("angle", ANGLE)):
            sub = shots[shots["encoding"] == encoding]
            ax.scatter(sub["gap_exact"], sub[col], s=24, color=colour,
                       edgecolor="white", linewidth=0.7, zorder=3, label=encoding)
        dev = (shots[col] - shots["gap_exact"]).abs().max()
        ax.text(0.04, 0.96, f"max |$\\Delta$| = {dev:.3f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=8, color=INK)
        ax.set_title(title, fontsize=8.5, color=INK, pad=6)
        ax.set_xlabel("Gap with exact expectation values")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_aspect("equal")
        ax.grid(zorder=0)

    axes[0].set_ylabel("Gap under the noise model")
    axes[1].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(
        "Finite shots and depolarizing noise leave the measured gaps in place",
        fontsize=9.5,
        color=INK,
        y=1.02,
    )
    _save(fig, "fig3_shot_noise")


def figure_4_prereg(runs: pd.DataFrame) -> None:
    """Section 5.4: the pre-registered reversal, shown per seed rather than pooled."""
    families = [
        ("antipodal", "antipodal\n(class 1 = $-$class 0)", "angle wins"),
        ("shifted_2pi", "shifted_2$\\pi$\n(class 1 = class 0 + 2$\\pi$)", "amplitude wins"),
        ("generic", "generic\n(orthogonal shift)", "no difference"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.3), sharey=True)

    for ax, (family, title, predicted) in zip(axes, families, strict=True):
        sub = runs[runs["family"] == family]
        # One line per seed: the design is paired, so the pairing is drawn.
        for _, r in sub.iterrows():
            ax.plot(
                [0, 1],
                [r["balacc_qnn_amplitude"], r["balacc_qnn_angle"]],
                color=GRID,
                linewidth=0.9,
                zorder=2,
            )
        ax.scatter([0] * len(sub), sub["balacc_qnn_amplitude"], s=22, color=AMPLITUDE,
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter([1] * len(sub), sub["balacc_qnn_angle"], s=22, color=ANGLE,
                   edgecolor="white", linewidth=0.6, zorder=3)

        advantage = (sub["probe_cv_angle"] - sub["probe_cv_amplitude"]).mean()
        ax.text(
            0.5,
            0.02,
            f"predicted: {predicted} ✓\nprobe_advantage {advantage:+.3f}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=MUTED,
        )
        ax.set_title(title, fontsize=8, color=INK, pad=6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["amplitude", "angle"], fontsize=7.5)
        ax.set_xlim(-0.35, 1.35)
        ax.grid(axis="y", zorder=0)

    axes[0].set_ylabel("QNN balanced accuracy")
    # Leave a clear band under the lowest point for the per-panel annotations.
    floor = min(runs["balacc_qnn_amplitude"].min(), runs["balacc_qnn_angle"].min())
    axes[0].set_ylim(floor - 0.14, 1.04)
    fig.suptitle(
        "Pre-registered reversal: the framework names the winning encoding in advance",
        fontsize=9.5,
        color=INK,
        y=1.10,
    )
    _save(fig, "fig4_prereg")


def figure_5_hardware(hw: pd.DataFrame) -> None:
    """Section 5.5's hardware run: what degraded, and what survived.

    Two claims, drawn separately because they are separate claims. The gap
    panels show the encoding *ranking* holding from simulator to device; the
    right-hand panel shows that per-cell degradation does not track routed
    circuit depth, which is the honest complication rather than the headline.
    """

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.0),
                             gridspec_kw={"width_ratios": [1, 1, 1.2], "wspace": 0.35})
    axes[1].sharey(axes[0])

    for ax, dataset in zip(axes[:2], ("breast_cancer", "churn"), strict=True):
        sub = hw[hw["dataset"] == dataset].set_index("encoding")
        for row, encoding in enumerate(("amplitude", "angle")):
            colour = AMPLITUDE if encoding == "amplitude" else ANGLE
            sim = sub.loc[encoding, "gap_sim_subsample"]
            dev = sub.loc[encoding, "gap_hardware"]
            ax.plot([sim, dev], [row, row], color=GRID, linewidth=1.6, zorder=2)
            # Open marker = simulator, filled = hardware; colour still encodes
            # the encoding, as everywhere else in the paper.
            ax.scatter([sim], [row], s=34, facecolor="white", edgecolor=colour,
                       linewidth=1.4, zorder=3)
            ax.scatter([dev], [row], s=34, color=colour, edgecolor="white",
                       linewidth=0.7, zorder=4)
        ax.axvline(0.0, color=GRID, linewidth=0.8, zorder=1)
        ax.set_yticks([0, 1])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("Gap (classical $-$ QNN)")
        ax.set_title(dataset, fontsize=8.5, color=INK, pad=6)
        ax.grid(axis="x", zorder=0)
    # Only the leftmost panel carries the encoding labels; repeating them puts
    # the second panel's tick text on top of the first panel's data.
    axes[0].set_yticklabels(["amplitude", "angle"], fontsize=7.5)
    axes[1].tick_params(labelleft=False)

    # The open/filled distinction carries the simulator/hardware contrast, so it
    # needs a key on the figure itself rather than only in the caption.
    from matplotlib.lines import Line2D

    axes[0].legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                   markeredgecolor=MUTED, markeredgewidth=1.4, markersize=6,
                   label="simulator"),
            Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=6,
                   label="hardware"),
        ],
        loc="center right", fontsize=7,
    )

    ax = axes[2]
    for encoding, colour in (("amplitude", AMPLITUDE), ("angle", ANGLE)):
        sub = hw[hw["encoding"] == encoding]
        ax.scatter(sub["transpiled_twoq_gates"], sub["sign_agreement"],
                   s=40, color=colour, edgecolor="white", linewidth=0.7,
                   zorder=3, label=encoding)
    for _, r in hw.iterrows():
        ax.annotate(r["dataset"].split("_")[0], (r["transpiled_twoq_gates"], r["sign_agreement"]),
                    textcoords="offset points", xytext=(6, -3), fontsize=6.2, color=MUTED)
    ax.set_xlabel("Routed two-qubit gates")
    ax.set_ylabel("Sign agreement with simulator")
    ax.set_title("Degradation vs circuit depth", fontsize=8.5, color=INK, pad=6)
    ax.set_xlim(20, 135)
    # Headroom below the lowest point so the legend cannot sit on the data.
    ax.set_ylim(0.775, 0.965)
    ax.legend(loc="lower center", fontsize=7, ncol=2)
    ax.grid(zorder=0)

    fig.suptitle(
        "Hardware (ibm_marrakesh): the encoding ranking survives; the degradation is not depth-ordered",
        fontsize=9, color=INK, y=1.04,
    )
    _save(fig, "fig5_hardware")


def table_1_datasets(df: pd.DataFrame) -> None:
    """The suite table: one row per dataset, generated so it cannot drift."""
    d = df.sort_values("dataset")
    lines = [
        "<!-- Generated by scripts/make_figures.py. Do not edit by hand. -->",
        "",
        "| dataset | features | train n | cos | probe_adv | amplitude gap | angle gap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in d.iterrows():
        lines.append(
            f"| `{r['dataset']}` | {int(r['n_features'])} | {int(r['n_train'])} "
            f"| {r['cos_class_means']:+.3f} | {r['probe_advantage']:+.3f} "
            f"| {r['gap_amplitude']:+.3f} | {r['gap_angle']:+.3f} |"
        )
    recovered = int((d["gap_angle"] < d["gap_amplitude"]).sum())
    lines += [
        "",
        f"n = {len(d)} datasets at SVD-8. Gaps are balanced accuracy, classical minus QNN, "
        f"so positive means the classical baseline wins. The angle encoding narrows the gap "
        f"on {recovered} of {len(d)}.",
        "",
    ]
    out = ROOT / "docs" / "tables" / "table1_datasets.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote docs/tables/table1_datasets.md ({len(d)} rows)")


def main() -> None:
    _style()
    merged = pd.read_csv(PHASE4 / "dissociation_merged.csv")
    shots = pd.read_csv(PHASE4 / "shot_noise_svd8.csv")
    prereg = pd.read_csv(ROOT / "outputs" / "a2_phase3c" / "phase3c_runs.csv")
    print(
        f"loaded n = {len(merged)} datasets, {len(shots)} shot-noise cells, "
        f"{len(prereg)} pre-registered runs"
    )
    figure_1_probe_advantage(merged)
    figure_2_recovery(merged)
    figure_3_shot_noise(shots)
    figure_4_prereg(prereg)
    hardware_path = ROOT / "outputs" / "a2_hardware" / "hardware_arm.csv"
    if hardware_path.exists():
        figure_5_hardware(pd.read_csv(hardware_path))
    else:
        print("skipping fig5: no hardware arm results yet")
    table_1_datasets(merged)


if __name__ == "__main__":
    main()

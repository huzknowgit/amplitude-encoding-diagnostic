# Changelog

All notable changes. The 0.2.0 entry covers the pre-publication audit
(2026-07-02). Issue numbers reference `docs/AUDIT.md`.

## [2.0.0] — 2026-12-02

Release packaging for both papers. No experiment was re-run and no reported number changed.

### Papers
- **A1 v2 now has figures.** Both earlier A1 PDFs had none and only pointed at PNG paths.
  Three are embedded with captions checked against the tables: the synthetic sweep, the
  n = 15 cosine-vs-gap scatter (the headline), and remedy recovery. `diagnostic_scatter.png`
  is deliberately left out: its annotation is the pooled n = 25 statistic the paper rejects
  as pseudo-replicated.
- **A2 cites A1.** The self-citation that waited on "a venue or arXiv identifier" now cites
  the A1 Zenodo preprint (DOI 10.5281/zenodo.22323357), which has existed since 2026-09-05.
- **A2 gained a Statements and Declarations section** (data and code availability, funding,
  competing interests, ethics, author contributions, IBM Quantum acknowledgement, AI-tool
  disclosure). npj requires these; A2 had none.
- Both PDFs rebuilt; both LaTeX sources now compile unmodified from a flat bundle
  (`figures/` first on the `\graphicspath`).

### Packaging
- `scripts/package_release.py`: builds both submission bundles, compiles each from a clean
  temporary copy and rejects undefined references or missing figures, writes the
  `git archive` code deposit and a SHA-256 manifest. Refuses a dirty tree.
- `CITATION.cff`, `requirements-lock.txt` (exact verified versions), `docs/RELEASE.md`,
  `docs/ROADMAP.md`. `pyproject.toml` 0.2.0 → 2.0.0 with `qiskit`, `hardware` and `dev`
  extras; `qiskit` added to `requirements.txt` (the cross-framework tests need it).

### Fixed
- `scripts/make_figures.py` wrote a creation timestamp into every PDF, so regenerating
  unchanged figures dirtied git. PDFs are now byte-reproducible.
- `heart`, `ionosphere` and OpenML loaders unpacked a possibly-`None` cache reload; they now
  raise a clear error if the offline cache fails to round-trip.
- Lint and typing are clean again (`ruff`: 66 → 0; `mypy`: 7 → 0). Equal-length `zip`s are
  now `strict=True`, so a length mismatch fails loudly instead of silently dropping a figure
  panel or a resume key. Research scripts get scoped ignores for long report lines.
- Kaggle runner notebook: mojibake (`â€”`) in a markdown cell.

### Docs
- README rewritten for both papers. HANDOFF, A2 status board and the A1 cover letter
  corrected: "Phase 0 banking" had been listed as the blocker since August although the
  preprint and the v2 declarations already existed.
- `DISSERTATION_A1.md` marked as the superseded v1 record; `FUTURE_WORK.md` marked
  historical.

## [0.2.0] — 2026-07-02

### Fixed (correctness / scientific validity)

- **QNN simulator, degenerate entangler (audit #1, #18):** `_cnot_permutation`
  now rejects `control == target`, and the ring entangler is skipped entirely
  for `n_qubits < 2`. Previously a 1-qubit model read uninitialized memory.
- **Statistical overclaiming (audit #5):** the per-run report no longer labels
  conditions "QNN higher / classical higher" from raw means with an arbitrary
  1-pp threshold. It now reports descriptive differences against the combined
  95% CIs and defers all significance claims to the new inferential pipeline
  (`run_analysis.py`): paired t-test, Wilcoxon signed-rank, seeded bootstrap
  CIs of the mean difference, Cohen's d_z, and Holm-Bonferroni correction
  across fractions within each dataset. Zero-variance nonzero differences are
  reported as maximally consistent rather than non-significant.
- **Misleading combined table (audit #6):** the cross-dataset table no longer
  sums both models' training times into one unlabeled number; classical and
  quantum mean times are separate columns with units.
- **Lost training histories (audit #2):** per-epoch train loss and test
  accuracy are now persisted to `histories.csv` for every run.
- **Missing predictions (audit #3):** final test-set logits and labels are
  persisted to `predictions.csv`, enabling confusion matrices, ROC and PR
  analysis without retraining.
- **Missing checkpoints (audit #4):** every trained model's `state_dict` is
  saved under `checkpoints/` (disable with `--no-checkpoints`).
- **Reproducibility (audit #8):** each run's `config.json` now embeds the
  Python/torch/numpy/pandas/scikit-learn versions, platform, processor,
  thread count, and CUDA availability. `set_global_seed` additionally requests
  deterministic torch algorithms (`warn_only=True`).
- **Fashion-MNIST protocol distortion (audit #9):** the ~14,000-sample binary
  task is now capped at 1,600 samples per class (stratified, deterministic in
  `split_seed`, applied before the split, identical for both models, recorded
  in the preprocessing steps and diagnostics). Without the cap, the "5%"
  condition held more data than other datasets' full pools and the suite was
  computationally impractical.
- **Accuracy precision:** accuracy is now reduced in float64 (was float32,
  which introduced ~1e-8 rounding visible when cross-checking against saved
  logits).

### Changed (performance — mathematically exact, verified)

- **QNN forward pass rewritten (audit #10):** per-qubit RY/RZ pairs are fused
  into single 2x2 matrices built in one vectorized pass; each layer is
  assembled as a dense 2^n x 2^n unitary via einsum-batched Kronecker
  products; the CNOT ring is precomposed into a single index permutation
  applied as a row permutation of the layer unitary. One matmul per layer
  replaces ~12 gate applications. Verified against an independent NumPy
  dense-unitary reference (max logit deviation ~2e-7) and against finite
  differences for gradients. Wall-clock: ~34 ms -> ~4.7 ms per
  forward+backward on a batch of 16 (6 qubits, 5 layers), ~7x faster.

### Fixed post-suite

- **Win32 memory API signatures (`resources.py`):** `GetProcessMemoryInfo` was
  called without `argtypes`/`restype`, truncating the 64-bit pseudo-handle and
  silently returning 0 — so the `process_rss_mb`/`process_peak_rss_mb` columns
  of the 2026-07-02 `final_suite` run are all 0.0 and must not be interpreted
  (timing columns were unaffected). Fixed with explicit signatures; a
  post-fix microbenchmark with methodology notes was recorded honestly in
  `outputs/final_suite/memory_microbenchmark.json` instead of backfilling the
  flawed columns.

### Added

- `run_analysis.py` + `src/qnn_vs_classical/analysis.py`: inferential
  statistics (see above) written to `statistical_analysis.csv`,
  `auc_per_seed.csv`, and `statistical_report.md`.
- `src/qnn_vs_classical/figures.py`: publication figures (300 dpi) —
  training curves with ±1 s.d. bands, per-seed accuracy box plots, confusion
  matrices, ROC/PR curves, initial-gradient (trainability) diagnostics,
  runtime comparison, and a cross-dataset significance-annotated difference
  heatmap.
- `src/qnn_vs_classical/resources.py`: stdlib-only process memory capture
  (Win32 / POSIX) and environment capture; per-run RSS columns in
  `results.csv` (audit #12).
- 95% confidence intervals in `summary.csv` and CI error bars (instead of
  unlabeled ±1 s.d.) on the accuracy plot, with the seed count stated in the
  legend (audit #14, #15).
- Structured logging (console + per-run `run.log`) via the `logging` module
  (audit #13).
- Test suite expanded from 6 to 46 tests, including simulator-vs-reference
  verification for 5 circuit sizes, unitarity, autograd-vs-finite-difference,
  determinism, subset stratification, statistics (Holm known-example,
  constant-shift, identical-models), and end-to-end artifact consistency.
  Tests now write to pytest tmp dirs, not `outputs/` (audit #11).
- Tooling: ruff + mypy configuration, build-system table, packaged `src`
  layout in `pyproject.toml`; scipy dependency (audit #16).
- `docs/ARCHITECTURE.md` (phase-1 map) and `docs/AUDIT.md` (phase-2 issue
  catalogue).

### Documented (deliberate design decisions, not changed)

- StandardScaler statistics are fit on the full training split even for
  subset conditions — keeps the input representation constant across
  fractions and applies identically to both models; now documented in code,
  report, and audit (audit #7).
- Fashion-MNIST merges the official train/test splits before applying the
  shared split protocol (uniform protocol across datasets) (audit #25).
- `results.csv` is rewritten after every run for crash resilience (audit #20).
- Parameter matching is exact for 64-dimensional inputs (67 vs 67) and
  approximate otherwise (heart 37 vs 45, breast cancer 69 vs 56); the counts
  are reported in every table rather than hidden (audit #17).

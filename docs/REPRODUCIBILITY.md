# Reproducibility Checklist

Modelled on the NeurIPS-style reproducibility checklist. Every item states
where in the repository it is satisfied.

## Code and environment

- [x] **All code released**: full pipeline in this repository (`src/`,
  `run_experiment.py`, `run_analysis.py`).
- [x] **Dependencies declared**: `requirements.txt` / `pyproject.toml`.
- [x] **Exact environment recorded per run**: every `config.json` embeds
  Python, torch, numpy, pandas, scikit-learn versions, platform string,
  processor, thread count, and CUDA availability (`resources.environment_info`).
- [x] **Single-command reproduction**:
  `python run_experiment.py --all-datasets --seeds 10 --epochs 80 --fractions 1.0 0.5 0.25 0.10 0.05`
  followed by `python run_analysis.py outputs/<suite_dir>`.
- [x] **Tests**: `python -m pytest` (46 tests, incl. simulator verification
  against an independent dense-unitary reference and determinism checks).

## Randomness

- [x] **All seeds fixed and enumerated**: seeds 0..9; recorded in
  `config.json`.
- [x] **Split seed separate from trial seeds**: `split_seed=2027` fixes the
  train/test split independently of the trial seeds.
- [x] **Subset draws deterministic**: `subset_seed = seed + 10_000 *
  round(fraction * 1000)` gives every (fraction, seed) condition a disjoint,
  reproducible RNG stream.
- [x] **Deterministic kernels requested**: `torch.use_deterministic_algorithms(True,
  warn_only=True)` in `set_global_seed`.
- [x] **Bootstrap seeded**: `bootstrap_seed=0` in `analysis.paired_statistics`.
- [x] **Determinism verified by test**:
  `test_training_is_deterministic_for_fixed_seed`.

## Data

- [x] **All datasets public**: sklearn digits & breast cancer (bundled),
  OpenML ids 53 & 59 (auto-downloaded, cached under `data/`), Fashion-MNIST
  via torchvision (auto-downloaded).
- [x] **Preprocessing fully specified and recorded**: the executed
  preprocessing steps are stored in each run's `data_diagnostics.json`.
- [x] **Train/test split**: stratified 75/25, seed 2027, created before any
  model training; identical for both models and all conditions.
- [x] **No test-set leakage**: standardization fit on the training split only;
  per-epoch test accuracy used for monitoring only (fixed epoch budget, no
  early stopping or test-based selection).

## Experiments and statistics

- [x] **Number of runs**: 10 seeds x 5 fractions x 2 models per dataset
  (500 runs for the 5-dataset suite); all raw rows in `results.csv`.
- [x] **Error bars defined**: summary tables report s.d. and t-based 95% CI;
  figure legends state the semantics and the seed count.
- [x] **Significance testing**: paired t-test and Wilcoxon signed-rank on
  per-seed differences with Holm-Bonferroni correction across fractions
  within each dataset; bootstrap 95% CIs; Cohen's d_z effect sizes
  (`statistical_analysis.csv`).
- [x] **Compute reported**: per-run wall-clock training time and process
  memory columns in `results.csv`; aggregate runtime figure.
- [x] **All artifacts persisted**: per-epoch histories, final logits,
  trained model checkpoints — figures and statistics can be regenerated
  without retraining.

## Known deviations / caveats (stated, not hidden)

1. Parameter matching is exact only for 64-dimensional inputs; nearest
   achievable counts are used otherwise and printed in every table.
2. StandardScaler statistics come from the full training split even in
   reduced-data conditions (constant representation across fractions;
   identical for both models). See docs/AUDIT.md item 7.
3. Fashion-MNIST is capped at 1,600 samples/class (deterministic, documented
   in diagnostics) to align pool sizes across datasets.
4. Memory columns are process-wide RSS (Windows working set), not per-model
   allocations; treat as coarse context.
5. complex64 simulator precision: logit error ~1e-7 vs float64 reference
   (verified by test), negligible relative to observed effect sizes.

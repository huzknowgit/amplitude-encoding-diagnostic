# Exhaustive Audit (Phase 2 output)

Every file was read in full. The quantum simulator was verified empirically against an
independent NumPy Kronecker-product implementation before the audit conclusions below
were drawn (logits agree to ~3e-7; unitarity preserved to ~2e-7; autograd gradients
match central finite differences to ~3e-5 in complex64).

Severity: **[C]** correctness/scientific validity, **[M]** moderate (quality, robustness,
missing capability needed for publication), **[m]** minor (style, docs, hygiene).

## Verified correct (no action needed)

- RY, RZ gate matrices and big-endian bit conventions are mathematically correct.
- CNOT permutation construction is correct for control != target (CNOT is an
  involution; verified against a dense reference unitary).
- Z-expectation readout diagonals are correct and consistent with the bit ordering.
- Single-qubit gate application via reshape/permute/einsum is correct (verified).
- Autograd gradients through the simulator match finite differences.
- Train-only StandardScaler: no train/test leakage in preprocessing.
- Per-sample amplitude normalization: no cross-sample leakage.
- Stratified fixed split with a dedicated split seed; stratified subsets are
  deterministic; per-epoch test accuracy is used for monitoring only (no early stopping
  or test-based selection, so no selection leakage).
- Paired design: both models get identical subsets, shuffle order, optimizer settings.
- Parameter matching is exact (67 = 67) for 64-dimensional datasets.

## Issues found

### Correctness / scientific validity

1. **[C] Uninitialized CNOT permutation for n_qubits=1.** `_cnot_permutation` with
   control == target (the degenerate ring on one qubit) writes index 0 twice and leaves
   index 1 uninitialized (`torch.empty`), producing nondeterministic behavior. A ring
   entangler is meaningless for n < 2 and a self-CNOT is not a valid gate.
2. **[C] Per-epoch training histories were computed and then discarded.** Loss and
   accuracy curves — required to validate training dynamics, diagnose over/underfitting,
   and produce publication figures — were never persisted.
3. **[C] No test-set predictions were saved**, making confusion matrices, ROC and PR
   analysis impossible without retraining.
4. **[C] No model checkpoints were saved** (final deliverables require trained models).
5. **[C] No statistical testing anywhere.** The report labelled conditions "QNN higher"
   / "classical higher" from raw mean differences with an arbitrary 1-percentage-point
   tie threshold and no significance testing, inviting overclaiming from noise.
6. **[C] Misleading combined-table column.** `combined_summary_table` summed the two
   models' mean training times into a single unlabeled "Training Time" number, hiding
   the (large) runtime asymmetry between the models and lacking units.
7. **[C] Preprocessing statistics vs. simulated data scarcity.** The StandardScaler is
   fit on the *full* training pool, while the experiment simulates having only a
   fraction of it. Kept deliberately (it isolates model data-efficiency from
   scaler-statistics variance and applies identically to both models, preserving
   fairness) but it was undocumented. Now documented as an explicit design decision and
   limitation.
8. **[C] Reproducibility gaps.** Library versions, Python version, and platform were not
   recorded with each run; deterministic algorithms were not requested from PyTorch.
9. **[C] Fashion-MNIST pool size distorted the protocol.** With ~10,500 training
   samples, the "5% fraction" condition contained more data than other datasets' *full*
   pools, and one QNN run at fraction 1.0 costs ~30 minutes, making the full suite
   impractical (~12 h). Fixed by capping the pool at 1,600 samples per class
   (stratified, deterministic, applied before the split, identical for both models, and
   recorded in diagnostics), which brings the pool (2,400 train) into line with the
   other datasets (200–430) while keeping the smallest condition at 120 samples.
10. **[C] QNN gate application was ~2x slower than necessary.** RY and RZ were applied
    as two separate gate applications per qubit (fusible into one 2x2 product), and the
    ring of n CNOT permutations was applied as n separate index operations (fusible
    into one precomposed permutation). Fused with verified numerical equivalence.

### Moderate

11. **[M] Tests wrote into `outputs/`** instead of pytest tmp_path (pollution).
12. **[M] No memory usage capture** (needed for the resource-usage analysis).
13. **[M] Logging via bare `print` + manual file writes** instead of the logging module.
14. **[M] Summary lacked confidence intervals**; only mean/std/min/max.
15. **[M] Plot error bars unlabeled** (they are ±1 s.d. over seeds) and no seed count on
    the figure.
16. **[M] `pyproject.toml` lacked a build system, tool configuration (ruff/mypy), and
    the scipy dependency** needed for statistics.
17. **[M] README overclaims**: "67 parameters for each default model" holds only for
    64-dimensional datasets (heart is 37 vs 45; breast cancer is 69 vs 56). Parameter
    matching is approximate for padded tabular datasets — must be stated.
18. **[M] No CNOT control==target validation**; no guard on degenerate configs.
19. **[M] `--seeds` CLI flag means "number of seeds", easily misread as a seed value.**
    Help text clarified.
20. **[M] results.csv rewritten in full after every run** (O(n^2) writes). Kept — it is
    deliberate crash resilience and n <= 500 — but now documented.

### Minor

21. **[m]** `typing.Sequence`/`typing.Callable` instead of `collections.abc` imports.
22. **[m]** Magic numbers undocumented (subset-seed formula, theta init scale, the
    1-pp interpretation threshold).
23. **[m]** `_parameter_counts` instantiated both models a second time (trivial waste).
24. **[m]** `dataset_diagnostics` special-cased a redundant `raw_pixel_range_train` key
    for digits (duplicated data).
25. **[m]** Fashion-MNIST merging of the official train/test splits before re-splitting
    was undocumented (deliberate: one uniform protocol across datasets).
26. **[m]** requirements.txt unpinned; environment now recorded per run instead of
    pinning (pins would fight with users' existing torch installs).
27. **[m]** `_ry`/`_rz` return complex64; adequate (verified) but the precision choice
    was undocumented.
28. **[m]** No `__all__`/docstring in several modules; assorted docstring gaps.

## Fairness review summary (feeds Phase 4)

Same data, same preprocessing, same fixed split, same stratified subsets (drawn once
per condition, shared by both models), same loss, same optimizer/learning
rate/batch/epochs, same evaluation metric and test set, same seeds, paired by
construction. Initialization uses the same seed for both models; each model uses its
architecture's natural initialization scheme. Residual threats (documented, not
"fixed", because any change would bias the design): a single shared learning rate may
favor one architecture; parameter matching is approximate off the 64-dim tasks; scaler
statistics come from the full pool (see item 7).

# Scientific Fairness Verification (Phase 4 output)

Checklist of every control that makes the QNN-vs-classical comparison valid,
with the code location enforcing it.

| Control | Status | Enforced by |
|---|---|---|
| Same dataset & preprocessing | Yes — both models receive the *identical* amplitude-normalized float32 matrix | `DatasetBundle.X_train/X_test` built once per dataset (`datasets/common.py`); no model-specific branches |
| Same train/test split | Yes — one stratified split per dataset, fixed `split_seed=2027`, `test_size=0.25`, created before any model exists | `make_dataset_bundle` / `digits.load_dataset` |
| Same training subsets | Yes — the stratified subset for each (fraction, seed) is drawn once and reused by both models | `run_experiment` draws `subset` before the model loop (`experiment.py`) |
| Same optimizer | Yes — Adam for both | `train_binary_classifier` |
| Same learning rate | Yes — one shared `learning_rate` (default 0.03) | `ExperimentConfig` |
| Same batch size | Yes — shared `batch_size` (default 16) | `ExperimentConfig` |
| Same epochs / stopping criterion | Yes — fixed epoch budget (default 80), no early stopping for either model | `train_binary_classifier` |
| Same minibatch order | Yes — shuffle generator seeded with the same seed for both models | `torch.Generator` in `train_binary_classifier` |
| Same loss | Yes — `BCEWithLogitsLoss` for both | `train_binary_classifier`, `gradient_diagnostics` |
| Same evaluation metric & test set | Yes — held-out accuracy on the one fixed test set; identical thresholding (logit >= 0) | `accuracy_from_logits` |
| Same initialization policy | Yes — both models constructed under `set_global_seed(seed)`; each uses its architecture's standard init (PyTorch default for the classical net; scaled Gaussian angles + uniform readout for the QNN) | `_make_models` |
| Same number of repeated trials | Yes — identical seed list for both models; paired by construction | `run_experiment` loop |
| Same random seeds | Yes — seed s controls subset draw, init, and shuffling identically for both models | `_make_models`, `train_binary_classifier` |
| Parameter budget | Exactly matched for 64-dim inputs (67 vs 67); nearest achievable otherwise (heart 37 vs 45, breast cancer 69 vs 56) — reported, never hidden | `matched_classical_hidden_units`; counts in every results table |
| Test-set hygiene | Per-epoch test accuracy is recorded for monitoring only; it never feeds back into training or model selection | `train_binary_classifier` docstring + fixed-epoch design |

## Residual threats (documented, deliberately not "fixed")

1. **Shared learning rate.** One learning rate cannot be simultaneously optimal
   for two different loss landscapes. Tuning per-model would introduce a
   different fairness problem (tuning effort asymmetry); the shared value is
   the standard controlled-comparison compromise and is stated in the report.
2. **Approximate parameter matching off the 64-dim tasks.** The nearest
   achievable classical width is used; the sign of the imbalance differs by
   dataset (classical has fewer parameters on heart, more on breast cancer),
   so it does not systematically favor one architecture across the suite.
3. **Scaler statistics from the full pool** (audit #7): identical for both
   models; affects the realism of the low-data simulation, not model fairness.
4. **Amplitude encoding is the QNN's native representation.** The classical
   model consumes the same unit-norm vectors. This shared representation is
   required for input equality; it discards per-sample scale information that
   a classical model on raw features could exploit. The comparison is
   therefore "given identical amplitude-encoded inputs", which is the stated
   research question, not "best possible classical pipeline".
5. **Initialization distributions differ across architectures** (they must —
   the parameters mean different things). Policy, seed, and trial count are
   identical.

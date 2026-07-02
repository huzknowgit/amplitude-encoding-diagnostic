# Architecture Map (Phase 1 output)

## What the project demonstrates

A controlled **data-efficiency comparison** between a small variational quantum neural
network (QNN, statevector-simulated in PyTorch) and a parameter-matched classical
neural network on binary classification tasks. The research question:

> Does a small amplitude-encoded variational QNN outperform, match, or underperform a
> parameter-matched classical NN in held-out accuracy as the available training data
> shrinks?

The protocol trains both models on stratified subsets (100%, 50%, 25%, 10%, 5%) of a
fixed training pool, over multiple seeds, and evaluates on one fixed held-out test set.
The design is **paired**: for each (dataset, fraction, seed) condition, both models see
exactly the same training subset, the same shuffling order, the same optimizer settings,
and the same test set.

## Component map

```
run_experiment.py            CLI entry point -> ExperimentConfig -> run_experiment / run_experiment_suite
run_analysis.py              (added in Phase 3) statistics + publication figures from a finished run
src/qnn_vs_classical/
  __init__.py                public API: ExperimentConfig, run_experiment, run_experiment_suite
  data.py                    thin re-export shim over the datasets package (backwards compatibility)
  datasets/
    __init__.py              registry: canonical_dataset_name(), load_dataset() dispatch
    common.py                DatasetBundle dataclass; amplitude normalization; power-of-two
                             zero-padding; train-only StandardScaler; stratified fixed split;
                             stratified_subset_indices(); dataset_diagnostics()
    digits.py                sklearn load_digits, 3-vs-8 (default), pixels/16, 64-dim -> 6 qubits
    fashion_mnist.py         torchvision FashionMNIST, Pullover-vs-Coat (default), merged
                             train+test, resized to 8x8, pixels/255, 64-dim -> 6 qubits
    heart.py                 OpenML data_id=53 (heart-statlog), standardized, 13 -> pad 16 -> 4 qubits
    ionosphere.py            OpenML data_id=59, standardized, 34 -> pad 64 -> 6 qubits
    breast_cancer.py         sklearn breast cancer, standardized, 30 -> pad 32 -> 5 qubits
  models.py                  ClassicalTinyNN (Linear-Tanh-Linear); AmplitudeQNN (statevector
                             simulator: RY/RZ layers + ring CNOT entanglement, trainable
                             linear readout over per-qubit Z expectations); parameter-count
                             matching helpers
  train.py                   seeding; BCE-with-logits Adam training loop (full-batch shuffled
                             minibatches); per-epoch test-accuracy monitoring; initial-gradient
                             diagnostics; logit prediction
  experiment.py              orchestration: load dataset -> for fraction x seed -> stratified
                             subset -> both models: gradient diagnostics, train, time, save
                             results/histories/predictions/checkpoints -> summary, plot, report
  reporting.py               summary aggregation (mean/std/CI), accuracy plot, markdown report,
                             cross-dataset combined table
  analysis.py                (added in Phase 3) paired statistics: t-test, Wilcoxon, bootstrap
                             CIs, effect sizes, Holm correction
  figures.py                 (added in Phase 3) publication figures from run outputs
tests/                       unit + integration tests incl. simulator-vs-reference verification
outputs/                     one directory per run (config, diagnostics, results, histories,
                             predictions, checkpoints, summary, plots, report, log)
data/                        cached raw datasets (gitignored)
```

## Data flow

1. **Load**: dataset loader produces a `DatasetBundle` with a fixed stratified
   train/test split (`split_seed=2027`, `test_size=0.25`). Tabular data is standardized
   with statistics fit on the training split only, then zero-padded to the next
   power-of-two dimension, then amplitude-normalized (unit L2 norm per sample). Image
   data is scaled to [0, 1] (and resized to 8x8 for Fashion-MNIST) then
   amplitude-normalized. Both models receive the identical amplitude-normalized vectors.
2. **Subset**: for each (fraction, seed), `stratified_subset_indices` draws a
   deterministic stratified subset of the training pool
   (`subset_seed = seed + 10_000 * round(fraction * 1000)`).
3. **Train**: both models are constructed under the same seed, then trained with
   identical procedure (BCE-with-logits, Adam, lr 0.03, batch 16, 80 epochs, same
   shuffle order via a seeded generator).
4. **Evaluate**: held-out accuracy on the fixed test set each epoch; the final epoch is
   the reported score (no early stopping, no test-based model selection).
5. **Report**: per-run rows -> results.csv; grouped summary; accuracy-vs-fraction plot;
   markdown report. Suite mode repeats for every dataset and writes a combined table.

## Quantum model (AmplitudeQNN)

- **Encoding**: amplitude encoding; a 2^n-dimensional unit vector is loaded directly as
  the statevector of n qubits (big-endian bit ordering, qubit 0 = most significant bit).
- **Ansatz**: L layers; each layer applies RY(theta_1) then RZ(theta_2) on every qubit,
  followed by a ring of CNOTs (q -> q+1 mod n).
- **Readout**: per-qubit Pauli-Z expectations <Z_q> = sum_i |psi_i|^2 * (+-1), combined
  by a trainable linear layer into one binary logit.
- **Parameters**: 2*L*n rotation angles + n readout weights + 1 bias.
- **Gradients**: exact autograd through the simulator (verified against finite
  differences), not parameter-shift estimates.

The simulator was verified against an independent NumPy Kronecker-product reference
implementation (max logit deviation ~3e-7 in complex64) and preserves state norm to
~2e-7. See `tests/test_quantum_correctness.py`.

## Classical model (ClassicalTinyNN)

`input_dim -> hidden -> 1` with tanh, hidden width chosen so the total parameter count
is as close as possible to the QNN's (exactly 67 = 67 for the 64-dim/6-qubit default).

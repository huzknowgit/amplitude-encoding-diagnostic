# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Spambase` from `sklearn.datasets.fetch_openml(data_id=44)`, restricted to classes 0 vs 1. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=44)",
  "dataset_name": "spambase",
  "display_name": "Spambase",
  "classes": [
    "0",
    "1"
  ],
  "image_shape": null,
  "feature_count": 64,
  "original_feature_count": 57,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 3450,
  "test_size": 1151,
  "train_class_counts": {
    "0": 2091,
    "1": 1359
  },
  "test_class_counts": {
    "0": 697,
    "1": 454
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_64"
  ],
  "pre_amplitude_feature_range_train": [
    -0.9350262880325317,
    46.98575210571289
  ],
  "amplitude_norm_range_train": [
    0.9999998211860657,
    1.0000001192092896
  ],
  "amplitude_norm_range_test": [
    0.9999998211860657,
    1.0000001192092896
  ]
}
```

## Models and fairness controls

- `AmplitudeQNN`: 6-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 64 -> 1 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 67, "AmplitudeQNN": 67}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset  | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| -------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| spambase | 1.0      | 3450       | AmplitudeQNN    | 85.3%         | 1.0%         | 83.9%        | 86.5%        | 10   | 0.3352494081396987  | 0.007246100110168512  | 94.94519971999834          | 0.009797823196277023 | 0.22212817743420601 | 67              | 0.7%          |
| spambase | 1.0      | 3450       | ClassicalTinyNN | 92.8%         | 0.4%         | 92.4%        | 93.3%        | 10   | 0.18178083986065524 | 0.0013785635885051925 | 18.827099779999845         | 0.012480845861136913 | 0.23886137455701828 | 67              | 0.3%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -7.6 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

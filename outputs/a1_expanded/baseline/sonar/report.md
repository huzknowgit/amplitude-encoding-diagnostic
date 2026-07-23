# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Sonar (Mines vs Rocks)` from `sklearn.datasets.fetch_openml(data_id=40)`, restricted to classes Mine vs Rock. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=40)",
  "dataset_name": "sonar",
  "display_name": "Sonar (Mines vs Rocks)",
  "classes": [
    "Mine",
    "Rock"
  ],
  "image_shape": null,
  "feature_count": 64,
  "original_feature_count": 60,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 156,
  "test_size": 52,
  "train_class_counts": {
    "Mine": 83,
    "Rock": 73
  },
  "test_class_counts": {
    "Mine": 28,
    "Rock": 24
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_64"
  ],
  "pre_amplitude_feature_range_train": [
    -2.7795796394348145,
    7.590815544128418
  ],
  "amplitude_norm_range_train": [
    0.9999998807907104,
    1.0000001192092896
  ],
  "amplitude_norm_range_test": [
    0.9999998807907104,
    1.0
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

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean    | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | -------------------- | -------------------------- | --------------------- | ------------------- | --------------- | ------------- |
| sonar   | 1.0      | 156        | AmplitudeQNN    | 71.5%         | 8.0%         | 57.7%        | 84.6%        | 10   | 0.12804156750058518 | 0.016243847390265624 | 4.493568120001146          | 0.0057042299304157495 | 0.11027826946228743 | 67              | 5.8%          |
| sonar   | 1.0      | 156        | ClassicalTinyNN | 74.6%         | 0.8%         | 73.1%        | 75.0%        | 10   | 0.15609104352024122 | 0.012593277050740507 | 0.8898071800002072         | 0.010783415753394365  | 0.1464514307677746  | 67              | 0.6%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -3.1 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

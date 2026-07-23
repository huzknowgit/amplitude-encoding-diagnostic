# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `QSAR Biodegradation` from `sklearn.datasets.fetch_openml(data_id=1494)`, restricted to classes 1 vs 2. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=1494)",
  "dataset_name": "qsar_biodeg",
  "display_name": "QSAR Biodegradation",
  "classes": [
    "1",
    "2"
  ],
  "image_shape": null,
  "feature_count": 64,
  "original_feature_count": 41,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 791,
  "test_size": 264,
  "train_class_counts": {
    "1": 524,
    "2": 267
  },
  "test_class_counts": {
    "1": 175,
    "2": 89
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_64"
  ],
  "pre_amplitude_feature_range_train": [
    -6.8700432777404785,
    21.241106033325195
  ],
  "amplitude_norm_range_train": [
    0.9999998807907104,
    1.0000001192092896
  ],
  "amplitude_norm_range_test": [
    0.9999998807907104,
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

| dataset     | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ----------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| qsar_biodeg | 1.0      | 791        | AmplitudeQNN    | 84.8%         | 1.6%         | 81.8%        | 87.1%        | 10   | 0.3111060540402584  | 0.005311543890443406 | 21.84896285000068          | 0.009654560545459389 | 0.24887066334486008 | 67              | 1.1%          |
| qsar_biodeg | 1.0      | 791        | ClassicalTinyNN | 87.9%         | 1.5%         | 86.4%        | 90.2%        | 10   | 0.29480989540111174 | 0.002239549671744871 | 4.396755440000561          | 0.012758688419125974 | 0.28049999177455903 | 67              | 1.1%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -3.1 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

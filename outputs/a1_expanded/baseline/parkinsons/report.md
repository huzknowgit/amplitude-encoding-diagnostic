# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Parkinsons` from `sklearn.datasets.fetch_openml(data_id=1488)`, restricted to classes 1 vs 2. The model input has 32 amplitude features, requiring 5 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=1488)",
  "dataset_name": "parkinsons",
  "display_name": "Parkinsons",
  "classes": [
    "1",
    "2"
  ],
  "image_shape": null,
  "feature_count": 32,
  "original_feature_count": 22,
  "encoded_feature_count": 32,
  "qubits_for_amplitude_encoding": 5,
  "train_size": 146,
  "test_size": 49,
  "train_class_counts": {
    "1": 36,
    "2": 110
  },
  "test_class_counts": {
    "1": 12,
    "2": 37
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_32"
  ],
  "pre_amplitude_feature_range_train": [
    -2.8886537551879883,
    6.6471638679504395
  ],
  "amplitude_norm_range_train": [
    0.9999998807907104,
    1.0000001192092896
  ],
  "amplitude_norm_range_test": [
    0.9999999403953552,
    1.0000001192092896
  ]
}
```

## Models and fairness controls

- `AmplitudeQNN`: 5-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 32 -> 2 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 69, "AmplitudeQNN": 56}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset    | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss      | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ---------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | ------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| parkinsons | 1.0      | 146        | AmplitudeQNN    | 84.1%         | 3.6%         | 77.6%        | 87.8%        | 10   | 0.26482125708756793 | 0.03273769105505682 | 2.6535144700013915         | 0.017847955133765935 | 0.30977624356746675 | 56              | 2.6%          |
| parkinsons | 1.0      | 146        | ClassicalTinyNN | 85.9%         | 2.2%         | 81.6%        | 87.8%        | 10   | 0.13957352317879232 | 0.00583246866166903 | 0.800044990000606          | 0.012402747222222388 | 0.30844299867749214 | 69              | 1.6%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -1.8 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

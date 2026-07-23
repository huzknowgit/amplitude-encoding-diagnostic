# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Blood Transfusion Service Center` from `sklearn.datasets.fetch_openml(data_id=1464)`, restricted to classes 1 vs 2. The model input has 4 amplitude features, requiring 2 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=1464)",
  "dataset_name": "blood_transfusion",
  "display_name": "Blood Transfusion Service Center",
  "classes": [
    "1",
    "2"
  ],
  "image_shape": null,
  "feature_count": 4,
  "original_feature_count": 4,
  "encoded_feature_count": 4,
  "qubits_for_amplitude_encoding": 2,
  "train_size": 561,
  "test_size": 187,
  "train_class_counts": {
    "1": 428,
    "2": 133
  },
  "test_class_counts": {
    "1": 142,
    "2": 45
  },
  "preprocessing": [
    "standardize_train_split_only"
  ],
  "pre_amplitude_feature_range_train": [
    -1.3287712335586548,
    8.205700874328613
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

- `AmplitudeQNN`: 2-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 4 -> 4 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 25, "AmplitudeQNN": 23}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset           | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean  | mean_grad_abs_max  | parameter_count | ci95_accuracy |
| ----------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | ------------------- | ------------------ | --------------- | ------------- |
| blood_transfusion | 1.0      | 561        | AmplitudeQNN    | 75.9%         | 0.0%         | 75.9%        | 75.9%        | 10   | 0.5418484271316392  | 0.0016671739055881065 | 7.250920350001979          | 0.04110730439424515 | 0.3047036036849022 | 23              | 0.0%          |
| blood_transfusion | 1.0      | 561        | ClassicalTinyNN | 80.8%         | 0.3%         | 80.2%        | 81.3%        | 10   | 0.47096143090788695 | 0.00521978237945515   | 3.194802769998205          | 0.04251344110816717 | 0.2986286669969559 | 25              | 0.2%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -4.9 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

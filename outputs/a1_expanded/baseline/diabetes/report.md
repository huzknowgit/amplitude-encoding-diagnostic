# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Pima Indians Diabetes` from `sklearn.datasets.fetch_openml(data_id=37)`, restricted to classes tested_negative vs tested_positive. The model input has 8 amplitude features, requiring 3 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=37)",
  "dataset_name": "diabetes",
  "display_name": "Pima Indians Diabetes",
  "classes": [
    "tested_negative",
    "tested_positive"
  ],
  "image_shape": null,
  "feature_count": 8,
  "original_feature_count": 8,
  "encoded_feature_count": 8,
  "qubits_for_amplitude_encoding": 3,
  "train_size": 576,
  "test_size": 192,
  "train_class_counts": {
    "tested_negative": 375,
    "tested_positive": 201
  },
  "test_class_counts": {
    "tested_negative": 125,
    "tested_positive": 67
  },
  "preprocessing": [
    "standardize_train_split_only"
  ],
  "pre_amplitude_feature_range_train": [
    -4.055390357971191,
    6.630056858062744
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

- `AmplitudeQNN`: 3-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 8 -> 3 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 31, "AmplitudeQNN": 34}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset  | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| -------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| diabetes | 1.0      | 576        | AmplitudeQNN    | 63.9%         | 1.1%         | 61.5%        | 65.1%        | 10   | 0.5877516777151162  | 0.004402460416248791 | 8.022928100001446          | 0.01928097503259778  | 0.12733538150787355 | 34              | 0.8%          |
| diabetes | 1.0      | 576        | ClassicalTinyNN | 78.3%         | 1.1%         | 77.1%        | 80.7%        | 10   | 0.44433652477131946 | 0.002231551144070978 | 3.1719700899986494         | 0.021210737572982908 | 0.13706916980445386 | 31              | 0.8%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -14.4 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

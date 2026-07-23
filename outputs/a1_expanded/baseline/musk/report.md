# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Musk (Version 1)` from `sklearn.datasets.fetch_openml(data_id=1116)`, restricted to classes 0 vs 1. The model input has 256 amplitude features, requiring 8 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=1116)",
  "dataset_name": "musk",
  "display_name": "Musk (Version 1)",
  "classes": [
    "0",
    "1"
  ],
  "image_shape": null,
  "feature_count": 256,
  "original_feature_count": 166,
  "encoded_feature_count": 256,
  "qubits_for_amplitude_encoding": 8,
  "train_size": 4948,
  "test_size": 1650,
  "train_class_counts": {
    "0": 4185,
    "1": 763
  },
  "test_class_counts": {
    "0": 1396,
    "1": 254
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_256"
  ],
  "pre_amplitude_feature_range_train": [
    -5.457851886749268,
    13.828897476196289
  ],
  "amplitude_norm_range_train": [
    0.9999998211860657,
    1.0000001192092896
  ],
  "amplitude_norm_range_test": [
    0.9999998807907104,
    1.0000001192092896
  ]
}
```

## Models and fairness controls

- `AmplitudeQNN`: 8-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 256 -> 1 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 259, "AmplitudeQNN": 89}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| musk    | 1.0      | 4948       | AmplitudeQNN    | 92.0%         | 0.8%         | 91.0%        | 93.8%        | 10   | 0.1993858733409436  | 0.003668204492722395  | 388.7040736699986          | 0.006046780850738287 | 0.3162010729312897  | 89              | 0.5%          |
| musk    | 1.0      | 4948       | ClassicalTinyNN | 94.9%         | 0.4%         | 94.3%        | 95.5%        | 10   | 0.12774007144228236 | 0.0013853421243456233 | 29.3201253299987           | 0.004776262491941452 | 0.32630795165896415 | 259             | 0.3%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -3.0 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

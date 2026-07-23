# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Climate Model Simulation Crashes` from `sklearn.datasets.fetch_openml(data_id=40994)`, restricted to classes 0 vs 1. The model input has 32 amplitude features, requiring 5 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=40994)",
  "dataset_name": "climate_crashes",
  "display_name": "Climate Model Simulation Crashes",
  "classes": [
    "0",
    "1"
  ],
  "image_shape": null,
  "feature_count": 32,
  "original_feature_count": 18,
  "encoded_feature_count": 32,
  "qubits_for_amplitude_encoding": 5,
  "train_size": 405,
  "test_size": 135,
  "train_class_counts": {
    "0": 35,
    "1": 370
  },
  "test_class_counts": {
    "0": 11,
    "1": 124
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_32"
  ],
  "pre_amplitude_feature_range_train": [
    -1.7789583206176758,
    1.8093732595443726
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

- `AmplitudeQNN`: 5-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 32 -> 2 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 69, "AmplitudeQNN": 56}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset         | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| --------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| climate_crashes | 1.0      | 405        | AmplitudeQNN    | 88.7%         | 1.0%         | 87.4%        | 91.1%        | 10   | 0.13971301201363037 | 0.010426857017151379  | 7.652415670000482          | 0.01877032294869423  | 0.39319132566452025 | 56              | 0.7%          |
| climate_crashes | 1.0      | 405        | ClassicalTinyNN | 96.2%         | 1.1%         | 94.1%        | 97.0%        | 10   | 0.06336651952185576 | 0.0036740088801499433 | 2.2612676299999293         | 0.013154507847502828 | 0.41255982518196105 | 69              | 0.8%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -7.5 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

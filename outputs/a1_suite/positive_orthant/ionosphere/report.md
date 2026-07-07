# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Ionosphere` from `sklearn.datasets.fetch_openml(data_id=59)`, restricted to classes b vs g. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=59)",
  "dataset_name": "ionosphere",
  "display_name": "Ionosphere",
  "classes": [
    "b",
    "g"
  ],
  "image_shape": null,
  "feature_count": 64,
  "original_feature_count": 34,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 263,
  "test_size": 88,
  "train_class_counts": {
    "b": 94,
    "g": 169
  },
  "test_class_counts": {
    "b": 32,
    "g": 56
  },
  "preprocessing": [
    "positive_orthant_minmax_train_split_only",
    "zero_pad_to_64"
  ],
  "pre_amplitude_feature_range_train": [
    0.0,
    1.0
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

| dataset    | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ---------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| ionosphere | 0.05     | 13         | AmplitudeQNN    | 69.5%         | 5.4%         | 61.4%        | 78.4%        | 10   | 0.21814076006412506 | 0.09785204050610138  | 0.44931068000005325        | 0.005861419951543212 | 0.10512221381068229 | 67              | 3.8%          |
| ionosphere | 0.05     | 13         | ClassicalTinyNN | 69.8%         | 4.4%         | 61.4%        | 77.3%        | 10   | 0.1762644000351429  | 0.08428934246509202  | 0.09090711000026204        | 0.005630347720580175 | 0.09296935237944126 | 67              | 3.1%          |
| ionosphere | 0.1      | 26         | AmplitudeQNN    | 73.9%         | 5.1%         | 65.9%        | 83.0%        | 10   | 0.24667930740576524 | 0.056221924348170305 | 0.7967753900005846         | 0.007159182592295111 | 0.15161387622356415 | 67              | 3.6%          |
| ionosphere | 0.1      | 26         | ClassicalTinyNN | 74.8%         | 3.8%         | 70.5%        | 80.7%        | 10   | 0.20744540250072113 | 0.04575266265103434  | 0.15727389000003314        | 0.009832707408349961 | 0.14852669537067414 | 67              | 2.7%          |
| ionosphere | 0.25     | 66         | AmplitudeQNN    | 79.1%         | 4.6%         | 72.7%        | 86.4%        | 10   | 0.31292563410419405 | 0.05862508848054958  | 1.8877009700001508         | 0.008075508545152843 | 0.18529140651226045 | 67              | 3.3%          |
| ionosphere | 0.25     | 66         | ClassicalTinyNN | 82.2%         | 5.8%         | 70.5%        | 88.6%        | 10   | 0.208581129596992   | 0.060354695161844725 | 0.3768064299996695         | 0.011109097581356763 | 0.15480440557003022 | 67              | 4.1%          |
| ionosphere | 0.5      | 131        | AmplitudeQNN    | 82.3%         | 2.5%         | 77.3%        | 86.4%        | 10   | 0.31531011061245245 | 0.04773310527828061  | 3.545091070000126          | 0.005687309219501913 | 0.10544838160276412 | 67              | 1.8%          |
| ionosphere | 0.5      | 131        | ClassicalTinyNN | 88.3%         | 4.2%         | 81.8%        | 94.3%        | 10   | 0.18892700267770818 | 0.046689260801128105 | 0.7106867299997248         | 0.005415631688083522 | 0.10205770097672939 | 67              | 3.0%          |
| ionosphere | 1.0      | 263        | AmplitudeQNN    | 87.5%         | 2.1%         | 84.1%        | 90.9%        | 10   | 0.2871507957011121  | 0.016401334971663753 | 6.295701100000042          | 0.00809850199148059  | 0.1763513579964638  | 67              | 1.5%          |
| ionosphere | 1.0      | 263        | ClassicalTinyNN | 91.1%         | 0.7%         | 89.8%        | 92.0%        | 10   | 0.18383504103146805 | 0.013410838974243926 | 1.230325300000004          | 0.010230299376416951 | 0.1588129114359617  | 67              | 0.5%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -3.6 pp; classical mean higher (confirm with the paired analysis).
- 50% training data: QNN - classical = -6.0 pp; classical mean higher (confirm with the paired analysis).
- 25% training data: QNN - classical = -3.1 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -0.9 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -0.2 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Digits 3 vs 8` from `sklearn.datasets.load_digits`, restricted to classes 3 vs 8. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.load_digits",
  "dataset_name": "digits",
  "display_name": "Digits 3 vs 8",
  "classes": [
    3,
    8
  ],
  "image_shape": [
    8,
    8
  ],
  "feature_count": 64,
  "original_feature_count": 64,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 267,
  "test_size": 90,
  "train_class_counts": {
    "3": 137,
    "8": 130
  },
  "test_class_counts": {
    "3": 46,
    "8": 44
  },
  "preprocessing": [
    "scale_pixels_by_16",
    "positive_orthant_minmax_train_split_only"
  ],
  "pre_amplitude_feature_range_train": [
    0.05000000074505806,
    1.0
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

- `AmplitudeQNN`: 6-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 64 -> 1 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 67, "AmplitudeQNN": 67}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss       | std_final_loss         | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max    | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | --------------------- | ---------------------- | -------------------------- | -------------------- | -------------------- | --------------- | ------------- |
| digits  | 0.05     | 13         | AmplitudeQNN    | 94.0%         | 2.7%         | 90.0%        | 97.8%        | 10   | 0.09419617094099522   | 0.030692259743088885   | 0.4505404899999121         | 0.004560523852705956 | 0.036168404296040534 | 67              | 1.9%          |
| digits  | 0.05     | 13         | ClassicalTinyNN | 94.3%         | 2.4%         | 91.1%        | 97.8%        | 10   | 0.08343399465084075   | 0.012876402013088135   | 0.09067441999904986        | 0.007761140214279294 | 0.09527463503181935  | 67              | 1.7%          |
| digits  | 0.1      | 27         | AmplitudeQNN    | 94.7%         | 2.6%         | 91.1%        | 100.0%       | 10   | 0.06619356787867016   | 0.027438740344902724   | 0.8064234000001307         | 0.004794614715501666 | 0.06667443607002496  | 67              | 1.8%          |
| digits  | 0.1      | 27         | ClassicalTinyNN | 96.3%         | 1.4%         | 93.3%        | 97.8%        | 10   | 0.034160573890915626  | 0.0057059830859355915  | 0.160717040000236          | 0.008846155225182884 | 0.0883636758197099   | 67              | 1.0%          |
| digits  | 0.25     | 66         | AmplitudeQNN    | 95.6%         | 1.6%         | 93.3%        | 98.9%        | 10   | 0.033770947663508584  | 0.010527645377098792   | 1.89996730999992           | 0.005537044373340905 | 0.08439600933343172  | 67              | 1.1%          |
| digits  | 0.25     | 66         | ClassicalTinyNN | 97.2%         | 1.8%         | 93.3%        | 98.9%        | 10   | 0.010342962302577991  | 0.0020527885600935534  | 0.37538054000069676        | 0.007422030868474394 | 0.09269074350595474  | 67              | 1.3%          |
| digits  | 0.5      | 133        | AmplitudeQNN    | 97.3%         | 2.2%         | 92.2%        | 100.0%       | 10   | 0.019884775824148097  | 0.00503680312155518    | 3.2951774799996203         | 0.005504458304494619 | 0.09260860905051231  | 67              | 1.6%          |
| digits  | 0.5      | 133        | ClassicalTinyNN | 98.1%         | 1.1%         | 96.7%        | 100.0%       | 10   | 0.003928818148945955  | 0.0006458234834473188  | 0.6524362699998164         | 0.010215232672635466 | 0.1344792617019266   | 67              | 0.8%          |
| digits  | 1.0      | 267        | AmplitudeQNN    | 98.6%         | 1.6%         | 95.6%        | 100.0%       | 10   | 0.013783931771179047  | 0.005937632054621568   | 6.430136710000079          | 0.006043908325955272 | 0.10534303449094296  | 67              | 1.1%          |
| digits  | 1.0      | 267        | ClassicalTinyNN | 98.9%         | 0.0%         | 98.9%        | 98.9%        | 10   | 0.0014387122603601598 | 0.00011666516904730887 | 1.3351417299996684         | 0.008347000979119912 | 0.10487477406859398  | 67              | 0.0%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -0.3 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -0.8 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -1.7 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -1.7 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -0.3 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Heart Disease` from `sklearn.datasets.fetch_openml(data_id=53)`, restricted to classes absent vs present. The model input has 16 amplitude features, requiring 4 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=53)",
  "dataset_name": "heart",
  "display_name": "Heart Disease",
  "classes": [
    "absent",
    "present"
  ],
  "image_shape": null,
  "feature_count": 16,
  "original_feature_count": 13,
  "encoded_feature_count": 16,
  "qubits_for_amplitude_encoding": 4,
  "train_size": 202,
  "test_size": 68,
  "train_class_counts": {
    "absent": 112,
    "present": 90
  },
  "test_class_counts": {
    "absent": 38,
    "present": 30
  },
  "preprocessing": [
    "standardize_train_split_only",
    "append_bias_feature_1.0",
    "zero_pad_to_16"
  ],
  "pre_amplitude_feature_range_train": [
    -2.858419418334961,
    5.923632621765137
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

- `AmplitudeQNN`: 4-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 16 -> 2 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 37, "AmplitudeQNN": 45}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss      | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | -------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| heart   | 0.05     | 10         | AmplitudeQNN    | 62.4%         | 6.7%         | 52.9%        | 70.6%        | 10   | 0.06329204924404622  | 0.007547191910614287 | 0.22812354999950912        | 0.015737015940248966 | 0.11394617706537247 | 45              | 4.8%          |
| heart   | 0.05     | 10         | ClassicalTinyNN | 70.4%         | 4.6%         | 64.7%        | 76.5%        | 10   | 0.036875470727682116 | 0.044365480129121664 | 0.08431168999923103        | 0.021826927550137043 | 0.11227176114916801 | 37              | 3.3%          |
| heart   | 0.1      | 20         | AmplitudeQNN    | 65.9%         | 8.5%         | 44.1%        | 73.5%        | 10   | 0.0707284738868475   | 0.019365782857030504 | 0.3944837600000028         | 0.011218290124088526 | 0.07441640868782998 | 45              | 6.0%          |
| heart   | 0.1      | 20         | ClassicalTinyNN | 70.7%         | 5.9%         | 60.3%        | 79.4%        | 10   | 0.01822037941776216  | 0.01461351146209962  | 0.15217529000001379        | 0.020478107687085866 | 0.0988619565963745  | 37              | 4.2%          |
| heart   | 0.25     | 50         | AmplitudeQNN    | 69.7%         | 3.0%         | 66.2%        | 75.0%        | 10   | 0.08406150384992361  | 0.03065387147728648  | 0.759282699999676          | 0.012907973164692521 | 0.13531902953982353 | 45              | 2.1%          |
| heart   | 0.25     | 50         | ClassicalTinyNN | 71.8%         | 6.2%         | 60.3%        | 79.4%        | 10   | 0.08108334468398243  | 0.058828229862922125 | 0.28104065999978045        | 0.022567968349903822 | 0.14764816164970399 | 37              | 4.5%          |
| heart   | 0.5      | 101        | AmplitudeQNN    | 71.0%         | 5.4%         | 57.4%        | 77.9%        | 10   | 0.1050519442499274   | 0.0316699590537276   | 1.2961703299999499         | 0.013280241843312978 | 0.1081960953772068  | 45              | 3.9%          |
| heart   | 0.5      | 101        | ClassicalTinyNN | 78.1%         | 2.7%         | 73.5%        | 82.4%        | 10   | 0.15511130911694598  | 0.037890176598625085 | 0.4752979699995194         | 0.020191751699894667 | 0.10923570767045021 | 37              | 1.9%          |
| heart   | 1.0      | 202        | AmplitudeQNN    | 72.9%         | 4.2%         | 64.7%        | 79.4%        | 10   | 0.16991632173925933  | 0.019249378086813852 | 2.3603039100005843         | 0.013136409968137742 | 0.11931122988462448 | 45              | 3.0%          |
| heart   | 1.0      | 202        | ClassicalTinyNN | 77.4%         | 3.3%         | 72.1%        | 80.9%        | 10   | 0.22056232523726355  | 0.020761731982825406 | 0.8802415900001506         | 0.022250254545360802 | 0.14289018660783767 | 37              | 2.3%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -4.4 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -7.1 pp; classical mean higher (confirm with the paired analysis).
- 25% training data: QNN - classical = -2.1 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -4.9 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -8.1 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

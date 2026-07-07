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
    "positive_orthant_minmax_train_split_only",
    "zero_pad_to_16"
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
| heart   | 0.05     | 10         | AmplitudeQNN    | 69.0%         | 4.6%         | 61.8%        | 76.5%        | 10   | 0.09627426005899906  | 0.03971251193800955  | 0.2597519599999941         | 0.013276735693216324 | 0.09129279479384422 | 45              | 3.3%          |
| heart   | 0.05     | 10         | ClassicalTinyNN | 69.1%         | 4.9%         | 61.8%        | 75.0%        | 10   | 0.047731442004442216 | 0.036483646906118564 | 0.09710025000022142        | 0.015343848615884781 | 0.10878036879003047 | 37              | 3.5%          |
| heart   | 0.1      | 20         | AmplitudeQNN    | 70.3%         | 6.9%         | 57.4%        | 77.9%        | 10   | 0.14989996761083604  | 0.07252007080557027  | 0.4782872300005693         | 0.012554045021533965 | 0.08183484636247158 | 45              | 4.9%          |
| heart   | 0.1      | 20         | ClassicalTinyNN | 71.6%         | 5.7%         | 60.3%        | 76.5%        | 10   | 0.09132659023627639  | 0.08296125711567255  | 0.17495189000001118        | 0.013441544864326716 | 0.09013233762234449 | 37              | 4.1%          |
| heart   | 0.25     | 50         | AmplitudeQNN    | 70.7%         | 6.2%         | 61.8%        | 80.9%        | 10   | 0.1974683667421341   | 0.050892810912831786 | 0.9026507699996728         | 0.014158654538914562 | 0.1199377303943038  | 45              | 4.4%          |
| heart   | 0.25     | 50         | ClassicalTinyNN | 72.2%         | 4.8%         | 63.2%        | 80.9%        | 10   | 0.21148845729231835  | 0.058477653176510595 | 0.33019344999920575        | 0.01836627023294568  | 0.15200042836368083 | 37              | 3.4%          |
| heart   | 0.5      | 101        | AmplitudeQNN    | 75.6%         | 2.3%         | 72.1%        | 77.9%        | 10   | 0.22428066864757254  | 0.041469378215555595 | 1.5128691399997478         | 0.013224539626389743 | 0.09766230173408985 | 45              | 1.7%          |
| heart   | 0.5      | 101        | ClassicalTinyNN | 76.9%         | 1.6%         | 75.0%        | 79.4%        | 10   | 0.26003005029172593  | 0.04443153752585191  | 0.5689126700002817         | 0.013942410424351692 | 0.10250035189092159 | 37              | 1.1%          |
| heart   | 1.0      | 202        | AmplitudeQNN    | 75.1%         | 1.9%         | 72.1%        | 77.9%        | 10   | 0.2652947590013247   | 0.011700683767564031 | 2.676059389999864          | 0.015920899994671344 | 0.12829227261245252 | 45              | 1.4%          |
| heart   | 1.0      | 202        | ClassicalTinyNN | 75.7%         | 1.7%         | 73.5%        | 79.4%        | 10   | 0.29659383657692684  | 0.00787661440053909  | 0.9757325300000957         | 0.018494962621480225 | 0.14828739650547504 | 37              | 1.2%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -0.6 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -1.3 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -1.5 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -1.3 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -0.1 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

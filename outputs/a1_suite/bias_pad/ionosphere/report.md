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
    "standardize_train_split_only",
    "append_bias_feature_1.0",
    "zero_pad_to_64"
  ],
  "pre_amplitude_feature_range_train": [
    -3.3154730796813965,
    2.1747090816497803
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
| ionosphere | 0.05     | 13         | AmplitudeQNN    | 78.3%         | 5.6%         | 71.6%        | 89.8%        | 10   | 0.07990454286336898 | 0.03470338493211454  | 0.469055589999698          | 0.00768676046282053  | 0.12089172825217247 | 67              | 4.0%          |
| ionosphere | 0.05     | 13         | ClassicalTinyNN | 79.3%         | 6.9%         | 68.2%        | 88.6%        | 10   | 0.08105728588998318 | 0.01900783826397723  | 0.08852356999996118        | 0.008301053155446426 | 0.09526539519429207 | 67              | 4.9%          |
| ionosphere | 0.1      | 26         | AmplitudeQNN    | 80.1%         | 5.7%         | 69.3%        | 89.8%        | 10   | 0.06834573239947742 | 0.016064205775407674 | 0.9191546600002767         | 0.007772091217339039 | 0.1641164243221283  | 67              | 4.1%          |
| ionosphere | 0.1      | 26         | ClassicalTinyNN | 82.0%         | 4.2%         | 72.7%        | 87.5%        | 10   | 0.0525926501561816  | 0.046118706443210145 | 0.16952512000025308        | 0.008678742649499327 | 0.14832407496869565 | 67              | 3.0%          |
| ionosphere | 0.25     | 66         | AmplitudeQNN    | 88.0%         | 1.1%         | 86.4%        | 89.8%        | 10   | 0.06287466966137854 | 0.03521794616970557  | 1.9174409799998102         | 0.009640114847570658 | 0.20040920078754426 | 67              | 0.8%          |
| ionosphere | 0.25     | 66         | ClassicalTinyNN | 88.8%         | 1.3%         | 87.5%        | 90.9%        | 10   | 0.03655285749330439 | 0.04183110236818933  | 0.3739899799998966         | 0.01087634654249996  | 0.1541854187846184  | 67              | 0.9%          |
| ionosphere | 0.5      | 131        | AmplitudeQNN    | 90.2%         | 3.6%         | 85.2%        | 96.6%        | 10   | 0.08434692337675347 | 0.03601837451251772  | 3.486748190000071          | 0.007117104437202215 | 0.12111608572304249 | 67              | 2.6%          |
| ionosphere | 0.5      | 131        | ClassicalTinyNN | 90.9%         | 1.8%         | 87.5%        | 93.2%        | 10   | 0.0423662623863326  | 0.024227366626173818 | 0.6715444400000706         | 0.007910939847351982 | 0.10875192359089851 | 67              | 1.3%          |
| ionosphere | 1.0      | 263        | AmplitudeQNN    | 92.0%         | 2.6%         | 88.6%        | 96.6%        | 10   | 0.08675362179870275 | 0.013383119979265284 | 6.369524810000439          | 0.009235625760629773 | 0.18589882999658586 | 67              | 1.9%          |
| ionosphere | 1.0      | 263        | ClassicalTinyNN | 90.9%         | 0.0%         | 90.9%        | 90.9%        | 10   | 0.07891289862474789 | 0.003920520916392186 | 1.3024781500000244         | 0.010260135028511285 | 0.15546635314822196 | 67              | 0.0%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = +1.1 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -0.7 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -0.8 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -1.9 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -1.0 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

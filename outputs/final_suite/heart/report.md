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
    1.0000001192092896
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

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| heart   | 0.05     | 10         | AmplitudeQNN    | 56.5%         | 3.8%         | 48.5%        | 60.3%        | 10   | 0.07397514022886753 | 0.017814676814899184 | 0.31609776000259443        | 0.014470134396106005 | 0.10433646366000175 | 45              | 2.7%          |
| heart   | 0.05     | 10         | ClassicalTinyNN | 70.0%         | 4.6%         | 64.7%        | 77.9%        | 10   | 0.02880092728883028 | 0.018514442786113375 | 0.11089290000018082        | 0.021814522705972193 | 0.1121880616992712  | 37              | 3.3%          |
| heart   | 0.1      | 20         | AmplitudeQNN    | 57.1%         | 6.3%         | 50.0%        | 66.2%        | 10   | 0.12039734907448292 | 0.037113834925509084 | 0.6024643999990076         | 0.010050572128966451 | 0.07065066490322351 | 45              | 4.5%          |
| heart   | 0.1      | 20         | ClassicalTinyNN | 70.6%         | 6.2%         | 58.8%        | 79.4%        | 10   | 0.01609351495280862 | 0.009983200883216584 | 0.21664843000107795        | 0.020603165961802006 | 0.09912856575101614 | 37              | 4.4%          |
| heart   | 0.25     | 50         | AmplitudeQNN    | 57.5%         | 7.5%         | 47.1%        | 70.6%        | 10   | 0.171258125603199   | 0.05294567299180154  | 1.039550360001158          | 0.01221106960438192  | 0.13035229556262493 | 45              | 5.4%          |
| heart   | 0.25     | 50         | ClassicalTinyNN | 71.5%         | 6.5%         | 60.3%        | 79.4%        | 10   | 0.0808029470546171  | 0.06212395931904953  | 0.38108055000047897        | 0.02227562516927719  | 0.14782444201409817 | 37              | 4.7%          |
| heart   | 0.5      | 101        | AmplitudeQNN    | 55.4%         | 5.1%         | 48.5%        | 63.2%        | 10   | 0.2584625383562381  | 0.06247570925159679  | 1.7431046500001686         | 0.012013934366405011 | 0.10607623048126698 | 45              | 3.7%          |
| heart   | 0.5      | 101        | ClassicalTinyNN | 78.1%         | 2.4%         | 75.0%        | 82.4%        | 10   | 0.15198604800360332 | 0.03642778380880499  | 0.6390566999994917         | 0.020343078579753638 | 0.10940485261380672 | 37              | 1.7%          |
| heart   | 1.0      | 202        | AmplitudeQNN    | 60.7%         | 3.7%         | 55.9%        | 66.2%        | 10   | 0.38230336352740185 | 0.015460350463562983 | 3.155594499999279          | 0.01172099718824029  | 0.11878548860549927 | 45              | 2.6%          |
| heart   | 1.0      | 202        | ClassicalTinyNN | 76.5%         | 3.5%         | 72.1%        | 80.9%        | 10   | 0.2206833020996044  | 0.022701985100134513 | 1.1427134400008072         | 0.022271232213824987 | 0.14543254151940346 | 37              | 2.5%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -15.7 pp; classical mean higher (confirm with the paired analysis).
- 50% training data: QNN - classical = -22.6 pp; classical mean higher (confirm with the paired analysis).
- 25% training data: QNN - classical = -14.0 pp; classical mean higher (confirm with the paired analysis).
- 10% training data: QNN - classical = -13.5 pp; classical mean higher (confirm with the paired analysis).
- 5% training data: QNN - classical = -13.5 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

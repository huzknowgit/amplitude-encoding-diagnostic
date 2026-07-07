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
- Parameter counts: `{"ClassicalTinyNN": 37, "ReuploadingQNN": 53}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss      | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | -------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| heart   | 0.05     | 10         | ClassicalTinyNN | 70.0%         | 4.6%         | 64.7%        | 77.9%        | 10   | 0.02880092728883028  | 0.018514442786113375 | 0.08788922999974602        | 0.021814522705972193 | 0.1121880616992712  | 37              | 3.3%          |
| heart   | 0.05     | 10         | ReuploadingQNN  | 63.7%         | 7.3%         | 50.0%        | 75.0%        | 10   | 0.053940020687878135 | 0.014615786220270805 | 0.41395569000032995        | 0.02833498977124691  | 0.22857917845249176 | 53              | 5.2%          |
| heart   | 0.1      | 20         | ClassicalTinyNN | 70.6%         | 6.2%         | 58.8%        | 79.4%        | 10   | 0.01609351495280862  | 0.009983200883216584 | 0.150603780000165          | 0.020603165961802006 | 0.09912856575101614 | 37              | 4.4%          |
| heart   | 0.1      | 20         | ReuploadingQNN  | 68.4%         | 2.8%         | 64.7%        | 75.0%        | 10   | 0.03944874875247478  | 0.01967340811597981  | 0.653204469999946          | 0.022119338624179363 | 0.1644454702734947  | 53              | 2.0%          |
| heart   | 0.25     | 50         | ClassicalTinyNN | 71.5%         | 6.5%         | 60.3%        | 79.4%        | 10   | 0.0808029470546171   | 0.06212395931904953  | 0.30479503000005936        | 0.02227562516927719  | 0.14782444201409817 | 37              | 4.7%          |
| heart   | 0.25     | 50         | ReuploadingQNN  | 69.7%         | 5.6%         | 58.8%        | 76.5%        | 10   | 0.06560446493327618  | 0.028647375942566618 | 1.3079018700000233         | 0.026406070962548257 | 0.22210848852992057 | 53              | 4.0%          |
| heart   | 0.5      | 101        | ClassicalTinyNN | 78.1%         | 2.4%         | 75.0%        | 82.4%        | 10   | 0.15198604800360332  | 0.03642778380880499  | 0.5277366199996323         | 0.020343078579753638 | 0.10940485261380672 | 37              | 1.7%          |
| heart   | 0.5      | 101        | ReuploadingQNN  | 71.8%         | 3.5%         | 66.2%        | 76.5%        | 10   | 0.0744311213382695   | 0.024620650599328633 | 2.2397729199999956         | 0.023859083373099565 | 0.19866773784160613 | 53              | 2.5%          |
| heart   | 1.0      | 202        | ClassicalTinyNN | 76.5%         | 3.5%         | 72.1%        | 80.9%        | 10   | 0.2206833020996044   | 0.022701985100134513 | 0.952151650000269          | 0.022271232213824987 | 0.14543254151940346 | 37              | 2.5%          |
| heart   | 1.0      | 202        | ReuploadingQNN  | 71.0%         | 2.9%         | 66.2%        | 75.0%        | 10   | 0.1460675251536477   | 0.02936670262086133  | 4.2406036400003355         | 0.019122867938131095 | 0.14322132244706154 | 53              | 2.1%          |

## Interpretation

The run did not contain both model families, so no architecture comparison was computed.

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

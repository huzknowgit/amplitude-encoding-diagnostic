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
    "amplitude_normalize"
  ],
  "pre_amplitude_feature_range_train": [
    0.0,
    1.0
  ],
  "amplitude_norm_range_train": [
    0.9999998807907104,
    1.0
  ],
  "amplitude_norm_range_test": [
    0.9999999403953552,
    1.0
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
| digits  | 0.05     | 13         | AmplitudeQNN    | 93.4%         | 2.8%         | 88.9%        | 97.8%        | 10   | 0.07821530587971211   | 0.02829519471160333    | 0.5354130400017312         | 0.00491776003036648  | 0.038292767107486726 | 67              | 2.0%          |
| digits  | 0.05     | 13         | ClassicalTinyNN | 94.8%         | 2.0%         | 91.1%        | 97.8%        | 10   | 0.08224840760231018   | 0.014294493650544856   | 0.10276558000041405        | 0.007296521938405931 | 0.09329023770987988  | 67              | 1.5%          |
| digits  | 0.1      | 27         | AmplitudeQNN    | 95.3%         | 1.5%         | 92.2%        | 97.8%        | 10   | 0.04959532630940278   | 0.022244550461410682   | 1.0125850200005515         | 0.005216556414961815 | 0.06916225757449865  | 67              | 1.0%          |
| digits  | 0.1      | 27         | ClassicalTinyNN | 96.1%         | 1.5%         | 93.3%        | 97.8%        | 10   | 0.03228542245924473   | 0.005678135654245551   | 0.1978355000006559         | 0.008041928481543437 | 0.0850414046086371   | 67              | 1.1%          |
| digits  | 0.25     | 66         | AmplitudeQNN    | 96.0%         | 1.8%         | 93.3%        | 98.9%        | 10   | 0.026711551723014     | 0.007991178813218187   | 2.1388392700013354         | 0.005827580252662301 | 0.08489742334932089  | 67              | 1.3%          |
| digits  | 0.25     | 66         | ClassicalTinyNN | 97.0%         | 1.7%         | 93.3%        | 98.9%        | 10   | 0.009647132374459143  | 0.0017286229206421144  | 0.4142348900008074         | 0.007126197632169351 | 0.09239103607833385  | 67              | 1.2%          |
| digits  | 0.5      | 133        | AmplitudeQNN    | 97.3%         | 1.2%         | 95.6%        | 98.9%        | 10   | 0.01612081417876919   | 0.004161459223678751   | 4.046649780000007          | 0.005786110134795308 | 0.09334664344787598  | 67              | 0.9%          |
| digits  | 0.5      | 133        | ClassicalTinyNN | 97.9%         | 0.8%         | 96.7%        | 98.9%        | 10   | 0.003648675295884924  | 0.0005908316890833879  | 0.7798992500000168         | 0.009401235706172883 | 0.1327553794719279   | 67              | 0.6%          |
| digits  | 1.0      | 267        | AmplitudeQNN    | 99.0%         | 1.6%         | 95.6%        | 100.0%       | 10   | 0.0100468485282598    | 0.0028871965000170662  | 7.525296769999841          | 0.006529689766466618 | 0.10251444578170776  | 67              | 1.2%          |
| digits  | 1.0      | 267        | ClassicalTinyNN | 98.9%         | 0.0%         | 98.9%        | 98.9%        | 10   | 0.0013075363658558688 | 0.00013142378982644893 | 1.5063023700022313         | 0.008026609371881932 | 0.10450188610702753  | 67              | 0.0%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = +0.1 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -0.6 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -1.0 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -0.8 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -1.3 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

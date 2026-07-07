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
- Parameter counts: `{"ClassicalTinyNN": 67, "ReuploadingQNN": 151}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss       | std_final_loss         | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | --------------------- | ---------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| digits  | 0.05     | 13         | ClassicalTinyNN | 94.8%         | 2.0%         | 91.1%        | 97.8%        | 10   | 0.08224840760231018   | 0.014294493650544856   | 0.09961587999969197        | 0.007296521938405931 | 0.09329023770987988 | 67              | 1.5%          |
| digits  | 0.05     | 13         | ReuploadingQNN  | 88.0%         | 5.5%         | 75.6%        | 93.3%        | 10   | 0.023490467574447393  | 0.01458304986684256    | 2.188335040000129          | 0.011983063630759716 | 0.20800429731607437 | 151             | 3.9%          |
| digits  | 0.1      | 27         | ClassicalTinyNN | 96.1%         | 1.5%         | 93.3%        | 97.8%        | 10   | 0.03228542245924473   | 0.005678135654245551   | 0.17543402000028435        | 0.008041928481543437 | 0.0850414046086371  | 67              | 1.1%          |
| digits  | 0.1      | 27         | ReuploadingQNN  | 91.6%         | 3.4%         | 84.4%        | 96.7%        | 10   | 0.010860770236683526  | 0.006223944689078176   | 3.5253012900004252         | 0.010870243213139475 | 0.18864627927541733 | 151             | 2.5%          |
| digits  | 0.25     | 66         | ClassicalTinyNN | 97.0%         | 1.7%         | 93.3%        | 98.9%        | 10   | 0.009647132374459143  | 0.0017286229206421144  | 0.4205905699998766         | 0.007126197632169351 | 0.09239103607833385 | 67              | 1.2%          |
| digits  | 0.25     | 66         | ReuploadingQNN  | 96.2%         | 2.2%         | 93.3%        | 98.9%        | 10   | 0.006559373541721002  | 0.0034224341091521645  | 7.382892430000174          | 0.008591658133082093 | 0.1446394957602024  | 151             | 1.6%          |
| digits  | 0.5      | 133        | ClassicalTinyNN | 97.9%         | 0.8%         | 96.7%        | 98.9%        | 10   | 0.003648675295884924  | 0.0005908316890833879  | 0.7117179199996826         | 0.009401235706172883 | 0.1327553794719279  | 67              | 0.6%          |
| digits  | 0.5      | 133        | ReuploadingQNN  | 96.9%         | 1.5%         | 94.4%        | 98.9%        | 10   | 0.0032718859559110595 | 0.0007731858676649941  | 13.461740080000164         | 0.013322125491686165 | 0.232665241509676   | 151             | 1.0%          |
| digits  | 1.0      | 267        | ClassicalTinyNN | 98.9%         | 0.0%         | 98.9%        | 98.9%        | 10   | 0.0013075363658558688 | 0.00013142378982644893 | 1.2837719999997717         | 0.008026609371881932 | 0.10450188610702753 | 67              | 0.0%          |
| digits  | 1.0      | 267        | ReuploadingQNN  | 99.0%         | 1.4%         | 95.6%        | 100.0%       | 10   | 0.001956150699507145  | 0.0007774578172690377  | 24.024326040000233         | 0.010951449861750007 | 0.18811158277094364 | 151             | 1.0%          |

## Interpretation

The run did not contain both model families, so no architecture comparison was computed.

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

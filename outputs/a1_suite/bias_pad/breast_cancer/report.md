# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Breast Cancer Wisconsin` from `sklearn.datasets.load_breast_cancer`, restricted to classes 0 vs 1. The model input has 32 amplitude features, requiring 5 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.load_breast_cancer",
  "dataset_name": "breast_cancer",
  "display_name": "Breast Cancer Wisconsin",
  "classes": [
    0,
    1
  ],
  "image_shape": null,
  "feature_count": 32,
  "original_feature_count": 30,
  "encoded_feature_count": 32,
  "qubits_for_amplitude_encoding": 5,
  "train_size": 426,
  "test_size": 143,
  "train_class_counts": {
    "0": 159,
    "1": 267
  },
  "test_class_counts": {
    "0": 53,
    "1": 90
  },
  "preprocessing": [
    "standardize_train_split_only",
    "append_bias_feature_1.0",
    "zero_pad_to_32"
  ],
  "pre_amplitude_feature_range_train": [
    -3.1839559078216553,
    11.261259078979492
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

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss      | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | -------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| breast_cancer | 0.05     | 21         | AmplitudeQNN    | 83.4%         | 7.3%         | 70.6%        | 93.0%        | 10   | 0.0563955036391105   | 0.01614051367764766  | 0.5487852999991446         | 0.00861908746883273  | 0.1096002820879221  | 56              | 5.2%          |
| breast_cancer | 0.05     | 21         | ClassicalTinyNN | 96.9%         | 2.6%         | 90.2%        | 99.3%        | 10   | 0.011324611512411919 | 0.003442761619808554 | 0.16273794999942764        | 0.013406882341951133 | 0.12982532754540443 | 69              | 1.8%          |
| breast_cancer | 0.1      | 43         | AmplitudeQNN    | 92.4%         | 3.9%         | 83.2%        | 96.5%        | 10   | 0.04357740311818414  | 0.013828453876252457 | 0.8166544000003342         | 0.009650969551876188 | 0.14070457629859448 | 56              | 2.8%          |
| breast_cancer | 0.1      | 43         | ClassicalTinyNN | 96.9%         | 2.0%         | 93.7%        | 100.0%       | 10   | 0.006744647575109157 | 0.001414777872031534 | 0.2404937200000859         | 0.014516926743090153 | 0.15652447938919067 | 69              | 1.4%          |
| breast_cancer | 0.25     | 107        | AmplitudeQNN    | 95.5%         | 1.7%         | 93.0%        | 98.6%        | 10   | 0.038489397085994206 | 0.013471259105521351 | 1.7417173199999525         | 0.009695542929694056 | 0.14812457598745823 | 56              | 1.2%          |
| breast_cancer | 0.25     | 107        | ClassicalTinyNN | 98.2%         | 1.4%         | 95.8%        | 99.3%        | 10   | 0.011141083634645619 | 0.01711956918601157  | 0.5278982499999983         | 0.014857127424329519 | 0.16096131429076194 | 69              | 1.0%          |
| breast_cancer | 0.5      | 214        | AmplitudeQNN    | 96.2%         | 1.6%         | 94.4%        | 98.6%        | 10   | 0.03394774982583857  | 0.017695971126812406 | 3.360999390000143          | 0.009390164585784077 | 0.13332266211509705 | 56              | 1.2%          |
| breast_cancer | 0.5      | 214        | ClassicalTinyNN | 99.0%         | 0.9%         | 97.2%        | 100.0%       | 10   | 0.01222548706970552  | 0.015173053471255617 | 1.0398770299987519         | 0.013152232533320785 | 0.1117384247481823  | 69              | 0.6%          |
| breast_cancer | 1.0      | 426        | AmplitudeQNN    | 96.1%         | 2.7%         | 90.2%        | 99.3%        | 10   | 0.06954958032545559  | 0.014344921827556189 | 6.554801319999024          | 0.010799352871254086 | 0.17275428473949433 | 56              | 1.9%          |
| breast_cancer | 1.0      | 426        | ClassicalTinyNN | 99.3%         | 0.0%         | 99.3%        | 99.3%        | 10   | 0.016177759506865588 | 0.002082868519173682 | 2.055932710000343          | 0.016006317641586065 | 0.20585280917584897 | 69              | 0.0%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -3.2 pp; classical mean higher (confirm with the paired analysis).
- 50% training data: QNN - classical = -2.7 pp; classical mean higher (confirm with the paired analysis).
- 25% training data: QNN - classical = -2.7 pp; classical mean higher (confirm with the paired analysis).
- 10% training data: QNN - classical = -4.4 pp; classical mean higher (confirm with the paired analysis).
- 5% training data: QNN - classical = -13.4 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

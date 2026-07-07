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
    "positive_orthant_minmax_train_split_only",
    "zero_pad_to_32"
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

- `AmplitudeQNN`: 5-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 32 -> 2 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 69, "AmplitudeQNN": 56}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| breast_cancer | 0.05     | 21         | AmplitudeQNN    | 87.0%         | 3.4%         | 80.4%        | 92.3%        | 10   | 0.27756108215876985 | 0.04830360345215786  | 0.5250884000000952         | 0.009264719439670444 | 0.11640572175383568 | 56              | 2.5%          |
| breast_cancer | 0.05     | 21         | ClassicalTinyNN | 87.6%         | 4.6%         | 79.0%        | 93.7%        | 10   | 0.17049392016515846 | 0.0486902276875944   | 0.15290896999995313        | 0.00866829922888428  | 0.13477225676178933 | 69              | 3.3%          |
| breast_cancer | 0.1      | 43         | AmplitudeQNN    | 90.8%         | 3.9%         | 82.5%        | 96.5%        | 10   | 0.18773253331350725 | 0.040776870991572206 | 0.7738589900003717         | 0.011848588846623898 | 0.14166426453739406 | 56              | 2.8%          |
| breast_cancer | 0.1      | 43         | ClassicalTinyNN | 92.3%         | 3.6%         | 83.9%        | 97.2%        | 10   | 0.08928218408552713 | 0.037742893102087165 | 0.23560376000023098        | 0.009457298484630883 | 0.15657991915941238 | 69              | 2.6%          |
| breast_cancer | 0.25     | 107        | AmplitudeQNN    | 96.0%         | 1.7%         | 93.0%        | 97.9%        | 10   | 0.19000036173682905 | 0.049705385430696615 | 1.6995671500002572         | 0.011278738174587489 | 0.14611757323145866 | 56              | 1.2%          |
| breast_cancer | 0.25     | 107        | ClassicalTinyNN | 97.1%         | 1.1%         | 95.1%        | 98.6%        | 10   | 0.11117521408449198 | 0.05508580033843933  | 0.5083503699996073         | 0.010506754997186363 | 0.16553748100996019 | 69              | 0.8%          |
| breast_cancer | 0.5      | 214        | AmplitudeQNN    | 95.7%         | 2.5%         | 90.2%        | 98.6%        | 10   | 0.14909028327614765 | 0.02381025058026686  | 3.3707399499999156         | 0.011193831358104945 | 0.13012026883661748 | 56              | 1.8%          |
| breast_cancer | 0.5      | 214        | ClassicalTinyNN | 97.3%         | 1.1%         | 95.1%        | 98.6%        | 10   | 0.0941855938111815  | 0.02063551687661654  | 0.9965728299999682         | 0.006574525334872306 | 0.10594881866127252 | 69              | 0.8%          |
| breast_cancer | 1.0      | 426        | AmplitudeQNN    | 97.9%         | 0.8%         | 96.5%        | 99.3%        | 10   | 0.15202036414103048 | 0.015321289634953137 | 6.420683000000281          | 0.012224185583181679 | 0.1630343370139599  | 56              | 0.6%          |
| breast_cancer | 1.0      | 426        | ClassicalTinyNN | 97.4%         | 1.3%         | 94.4%        | 98.6%        | 10   | 0.12572564258985658 | 0.013644398984256388 | 1.9718385600001056         | 0.013488569506444037 | 0.21303380727767945 | 69              | 0.9%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = +0.5 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -1.6 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -1.0 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -1.5 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -0.6 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

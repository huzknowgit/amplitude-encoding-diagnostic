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

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss      | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | -------------------- | --------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| breast_cancer | 0.05     | 21         | AmplitudeQNN    | 57.8%         | 6.5%         | 46.9%        | 65.7%        | 10   | 0.12392632755495252  | 0.029167222511351575  | 0.5777805500001705         | 0.008176116272807121 | 0.11124803237617016 | 56              | 4.7%          |
| breast_cancer | 0.05     | 21         | ClassicalTinyNN | 96.9%         | 2.5%         | 90.9%        | 99.3%        | 10   | 0.011266880203038454 | 0.003523109549542677  | 0.17922023000137416        | 0.013402393879368901 | 0.12957185320556164 | 69              | 1.8%          |
| breast_cancer | 0.1      | 43         | AmplitudeQNN    | 67.0%         | 5.7%         | 59.4%        | 77.6%        | 10   | 0.16052649489842183  | 0.06764024413462286   | 0.8317038000008324         | 0.009764738893136383 | 0.14235282503068447 | 56              | 4.1%          |
| breast_cancer | 0.1      | 43         | ClassicalTinyNN | 97.1%         | 1.9%         | 93.7%        | 100.0%       | 10   | 0.006685187004853127 | 0.0013826634222292254 | 0.25637902000016766        | 0.014521509688347579 | 0.15592733435332776 | 69              | 1.4%          |
| breast_cancer | 0.25     | 107        | AmplitudeQNN    | 71.6%         | 3.6%         | 66.4%        | 78.3%        | 10   | 0.2288888564455175   | 0.04814363553405851   | 1.6569001800002296         | 0.009619992086663842 | 0.14737861827015877 | 56              | 2.6%          |
| breast_cancer | 0.25     | 107        | ClassicalTinyNN | 98.0%         | 1.6%         | 95.1%        | 99.3%        | 10   | 0.010888495623290747 | 0.017036462899258305  | 0.5048421399988001         | 0.014827366592362523 | 0.15992808286100627 | 69              | 1.1%          |
| breast_cancer | 0.5      | 214        | AmplitudeQNN    | 75.4%         | 2.4%         | 72.7%        | 79.7%        | 10   | 0.2837517542294531   | 0.039571693824010976  | 3.4449139399999695         | 0.009279263764619827 | 0.1339668646454811  | 56              | 1.7%          |
| breast_cancer | 0.5      | 214        | ClassicalTinyNN | 98.8%         | 0.9%         | 97.2%        | 100.0%       | 10   | 0.009691265534550261 | 0.013749804185538261  | 1.0515254999991157         | 0.013257404370233417 | 0.11270042676478624 | 69              | 0.6%          |
| breast_cancer | 1.0      | 426        | AmplitudeQNN    | 78.4%         | 2.9%         | 72.7%        | 81.8%        | 10   | 0.38023708543867013  | 0.014161283510591335  | 6.436330830000952          | 0.010768223972991108 | 0.17194941453635693 | 56              | 2.0%          |
| breast_cancer | 1.0      | 426        | ClassicalTinyNN | 99.3%         | 0.0%         | 99.3%        | 99.3%        | 10   | 0.01680201535371606  | 0.004674208235196865  | 2.0083336899988353         | 0.015869809268042444 | 0.20525099001824856 | 69              | 0.0%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -20.9 pp; classical mean higher (confirm with the paired analysis).
- 50% training data: QNN - classical = -23.4 pp; classical mean higher (confirm with the paired analysis).
- 25% training data: QNN - classical = -26.4 pp; classical mean higher (confirm with the paired analysis).
- 10% training data: QNN - classical = -30.1 pp; classical mean higher (confirm with the paired analysis).
- 5% training data: QNN - classical = -39.0 pp; classical mean higher (confirm with the paired analysis).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

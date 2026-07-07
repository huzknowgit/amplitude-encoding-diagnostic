# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Digits 3 vs 8` from `sklearn.datasets.load_digits`, restricted to classes 3 vs 8. The model input has 128 amplitude features, requiring 7 qubits. The same amplitude-normalized vectors are given to both models.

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
  "feature_count": 128,
  "original_feature_count": 64,
  "encoded_feature_count": 128,
  "qubits_for_amplitude_encoding": 7,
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
    "append_bias_feature_1.0",
    "zero_pad_to_128"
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

- `AmplitudeQNN`: 7-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 128 -> 1 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 131, "AmplitudeQNN": 78}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss       | std_final_loss         | mean_training_time_seconds | mean_grad_abs_mean    | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | --------------------- | ---------------------- | -------------------------- | --------------------- | ------------------- | --------------- | ------------- |
| digits  | 0.05     | 13         | AmplitudeQNN    | 93.7%         | 3.4%         | 87.8%        | 97.8%        | 10   | 0.09794120192527771   | 0.02818863381016112    | 0.6351618300006521         | 0.004234231193549931  | 0.04939014092087746 | 78              | 2.5%          |
| digits  | 0.05     | 13         | ClassicalTinyNN | 94.6%         | 2.4%         | 91.1%        | 97.8%        | 10   | 0.08054475598037243   | 0.017120871338466296   | 0.0853992800002743         | 0.004259353462839499  | 0.12026754561811685 | 131             | 1.7%          |
| digits  | 0.1      | 27         | AmplitudeQNN    | 94.7%         | 2.1%         | 92.2%        | 98.9%        | 10   | 0.059338643926161304  | 0.019823067906537435   | 1.1346029800002726         | 0.004358739545568824  | 0.07457357719540596 | 78              | 1.5%          |
| digits  | 0.1      | 27         | ClassicalTinyNN | 96.1%         | 1.5%         | 93.3%        | 97.8%        | 10   | 0.03295365763069303   | 0.005041933789949148   | 0.1424907800006622         | 0.003615057107526809  | 0.10113089084625244 | 131             | 1.1%          |
| digits  | 0.25     | 66         | AmplitudeQNN    | 95.9%         | 2.3%         | 91.1%        | 97.8%        | 10   | 0.03612091604436776   | 0.010592295614209515   | 2.6261431099996115         | 0.004846429196186363  | 0.0891102448105812  | 78              | 1.6%          |
| digits  | 0.25     | 66         | ClassicalTinyNN | 96.9%         | 1.7%         | 93.3%        | 98.9%        | 10   | 0.010084698685078008  | 0.0016916586804982387  | 0.344481820000874          | 0.004661555821076036  | 0.11953063607215882 | 131             | 1.2%          |
| digits  | 0.5      | 133        | AmplitudeQNN    | 96.9%         | 1.5%         | 93.3%        | 97.8%        | 10   | 0.0184543039407266    | 0.004952094811088419   | 4.612213169999086          | 0.00499720978550613   | 0.09802817404270173 | 78              | 1.0%          |
| digits  | 0.5      | 133        | ClassicalTinyNN | 97.9%         | 0.8%         | 96.7%        | 98.9%        | 10   | 0.003827245797807897  | 0.00034245015899956265 | 0.6034421099993779         | 0.005315913463709876  | 0.14682344584725798 | 131             | 0.6%          |
| digits  | 1.0      | 267        | AmplitudeQNN    | 98.9%         | 1.4%         | 95.6%        | 100.0%       | 10   | 0.012853904731993734  | 0.005152824436650212   | 8.717315069998586          | 0.0052441009785979984 | 0.10584690272808076 | 78              | 1.0%          |
| digits  | 1.0      | 267        | ClassicalTinyNN | 98.9%         | 0.0%         | 98.9%        | 98.9%        | 10   | 0.0013385801181704684 | 0.00015695337192750156 | 1.1349486899998737         | 0.005942099064122885  | 0.17710474021732808 | 131             | 0.0%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = +0.0 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -1.0 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -1.0 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = -1.4 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = -0.9 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

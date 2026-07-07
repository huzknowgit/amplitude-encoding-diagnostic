# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Fashion-MNIST Pullover vs Coat` from `torchvision.datasets.FashionMNIST`, restricted to classes 2 vs 4. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "torchvision.datasets.FashionMNIST",
  "dataset_name": "fashion_mnist",
  "display_name": "Fashion-MNIST Pullover vs Coat",
  "classes": [
    2,
    4
  ],
  "image_shape": [
    8,
    8
  ],
  "feature_count": 64,
  "original_feature_count": 64,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 2400,
  "test_size": 800,
  "train_class_counts": {
    "2": 1200,
    "4": 1200
  },
  "test_class_counts": {
    "2": 400,
    "4": 400
  },
  "preprocessing": [
    "scale_pixels_by_255",
    "resize_to_8x8",
    "stratified_cap_1600_per_class_seed_2027",
    "positive_orthant_minmax_train_split_only"
  ],
  "pre_amplitude_feature_range_train": [
    0.05000000074505806,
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

- `AmplitudeQNN`: 6-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 64 -> 1 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 67, "AmplitudeQNN": 67}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean    | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | --------------------- | ------------------- | --------------- | ------------- |
| fashion_mnist | 0.05     | 120        | AmplitudeQNN    | 76.5%         | 2.9%         | 72.0%        | 80.5%        | 10   | 0.35184065441290535 | 0.045465135602022144  | 2.8789229400003022         | 0.00341491112485528   | 0.05171643104404211 | 67              | 2.1%          |
| fashion_mnist | 0.05     | 120        | ClassicalTinyNN | 76.3%         | 2.4%         | 71.5%        | 78.9%        | 10   | 0.27532423990468186 | 0.036410285190220285  | 0.561097289999816          | 0.007333968247985467  | 0.08795521501451731 | 67              | 1.7%          |
| fashion_mnist | 0.1      | 240        | AmplitudeQNN    | 77.9%         | 1.8%         | 74.6%        | 79.8%        | 10   | 0.37197304382920265 | 0.05827016703891779   | 6.807419109999865          | 0.004951233486644923  | 0.10412282813340426 | 67              | 1.3%          |
| fashion_mnist | 0.1      | 240        | ClassicalTinyNN | 77.6%         | 1.5%         | 75.0%        | 79.6%        | 10   | 0.34674532651901246 | 0.046783990044990696  | 1.3129203900001811         | 0.00964998996932991   | 0.11055358201265335 | 67              | 1.1%          |
| fashion_mnist | 0.25     | 600        | AmplitudeQNN    | 79.0%         | 1.4%         | 76.0%        | 81.2%        | 10   | 0.40457917533318205 | 0.01161910041477423   | 15.561951090000184         | 0.004823407437652349  | 0.10027139894664287 | 67              | 1.0%          |
| fashion_mnist | 0.25     | 600        | ClassicalTinyNN | 79.3%         | 0.9%         | 78.4%        | 81.0%        | 10   | 0.38571028097470605 | 0.01485973845580472   | 3.0152495700000146         | 0.008767893369076773  | 0.13446947745978832 | 67              | 0.6%          |
| fashion_mnist | 0.5      | 1200       | AmplitudeQNN    | 79.5%         | 1.3%         | 77.4%        | 81.6%        | 10   | 0.43201097083091733 | 0.010099153194912641  | 29.80212188999976          | 0.004248787311371416  | 0.08954695044085384 | 67              | 0.9%          |
| fashion_mnist | 0.5      | 1200       | ClassicalTinyNN | 80.6%         | 1.0%         | 78.5%        | 81.9%        | 10   | 0.4154181759059429  | 0.009695967915103229  | 5.846345470000233          | 0.00611150695476681   | 0.11453106664121152 | 67              | 0.7%          |
| fashion_mnist | 1.0      | 2400       | AmplitudeQNN    | 79.6%         | 1.4%         | 77.4%        | 81.6%        | 10   | 0.4384831285874049  | 0.008229310515168103  | 59.606617200000436         | 0.0047792186960577965 | 0.08487057872116566 | 67              | 1.0%          |
| fashion_mnist | 1.0      | 2400       | ClassicalTinyNN | 80.1%         | 1.3%         | 77.1%        | 81.0%        | 10   | 0.42837360194325447 | 0.0034595329643596225 | 11.544121090000043         | 0.00915395982156042   | 0.11129279527813196 | 67              | 0.9%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -0.5 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -1.0 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -0.3 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = +0.4 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = +0.2 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Fashion-MNIST Pullover vs Coat` from `torchvision.datasets.FashionMNIST`, restricted to classes 2 vs 4. The model input has 128 amplitude features, requiring 7 qubits. The same amplitude-normalized vectors are given to both models.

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
  "feature_count": 128,
  "original_feature_count": 64,
  "encoded_feature_count": 128,
  "qubits_for_amplitude_encoding": 7,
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
    1.0000001192092896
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

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean    | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | --------------------- | ------------------- | --------------- | ------------- |
| fashion_mnist | 0.05     | 120        | AmplitudeQNN    | 76.6%         | 2.3%         | 72.5%        | 79.2%        | 10   | 0.34029463479916255 | 0.03169757307639713   | 4.670871239999906          | 0.002759095816873014  | 0.05319289090111852 | 78              | 1.6%          |
| fashion_mnist | 0.05     | 120        | ClassicalTinyNN | 76.2%         | 2.6%         | 70.2%        | 78.6%        | 10   | 0.25942168054481346 | 0.040929708630449875  | 0.6005593099998805         | 0.004358607192989439  | 0.13481736592948437 | 131             | 1.9%          |
| fashion_mnist | 0.1      | 240        | AmplitudeQNN    | 78.6%         | 1.9%         | 75.1%        | 81.6%        | 10   | 0.37479011972745263 | 0.04924108490528565   | 7.887731269999494          | 0.003921788069419563  | 0.10302624553442001 | 78              | 1.4%          |
| fashion_mnist | 0.1      | 240        | ClassicalTinyNN | 77.7%         | 1.5%         | 75.4%        | 79.8%        | 10   | 0.3376157223433256  | 0.04858354283584735   | 1.0298761499998363         | 0.0047393311891937625 | 0.11108459122478961 | 131             | 1.1%          |
| fashion_mnist | 0.25     | 600        | AmplitudeQNN    | 79.0%         | 1.4%         | 76.4%        | 80.6%        | 10   | 0.39898481164375943 | 0.01688335992641331   | 19.58552694000027          | 0.003932599886320531  | 0.10329054184257984 | 78              | 1.0%          |
| fashion_mnist | 0.25     | 600        | ClassicalTinyNN | 79.5%         | 0.8%         | 78.4%        | 80.9%        | 10   | 0.38064071173469227 | 0.013195582006616665  | 2.605178949999754          | 0.00539581214543432   | 0.16463279128074645 | 131             | 0.5%          |
| fashion_mnist | 0.5      | 1200       | AmplitudeQNN    | 79.0%         | 1.6%         | 76.5%        | 80.6%        | 10   | 0.4267672465046247  | 0.010501610499811147  | 38.41744590000017          | 0.0033455625991337    | 0.08741578701883554 | 78              | 1.2%          |
| fashion_mnist | 0.5      | 1200       | ClassicalTinyNN | 80.7%         | 0.9%         | 79.1%        | 82.0%        | 10   | 0.4133060361246268  | 0.009535307928284976  | 5.088270680000642          | 0.004549586621578783  | 0.1413194864988327  | 131             | 0.7%          |
| fashion_mnist | 1.0      | 2400       | AmplitudeQNN    | 80.5%         | 1.2%         | 78.4%        | 82.4%        | 10   | 0.4322564236571392  | 0.005529089324167371  | 198.14140844999966         | 0.003656560915987939  | 0.08668051827698946 | 78              | 0.9%          |
| fashion_mnist | 1.0      | 2400       | ClassicalTinyNN | 80.6%         | 1.2%         | 77.6%        | 81.5%        | 10   | 0.4270783444245656  | 0.0030858117257920366 | 10.290472619999491         | 0.00525725357583724   | 0.1215489293448627  | 131             | 0.9%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -0.1 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -1.7 pp; difference within the combined 95% CIs (treat as noise here).
- 25% training data: QNN - classical = -0.6 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = +0.8 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = +0.4 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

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
    "stratified_cap_1600_per_class_seed_2027"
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
| fashion_mnist | 0.05     | 120        | AmplitudeQNN    | 76.2%         | 2.9%         | 70.8%        | 79.4%        | 10   | 0.33734476402401925 | 0.05432175724109263   | 3.2778976899986447         | 0.0035463645472191274 | 0.0524867975153029  | 67              | 2.0%          |
| fashion_mnist | 0.05     | 120        | ClassicalTinyNN | 75.8%         | 2.6%         | 70.6%        | 78.8%        | 10   | 0.2650477769225836  | 0.037737749082479004  | 0.6617147799988743         | 0.007149914390174672  | 0.08764971825294196 | 67              | 1.8%          |
| fashion_mnist | 0.1      | 240        | AmplitudeQNN    | 78.3%         | 1.3%         | 76.8%        | 81.1%        | 10   | 0.3601093805332979  | 0.05090830324227133   | 5.580128760000662          | 0.00515173003077507   | 0.10456749424338341 | 67              | 0.9%          |
| fashion_mnist | 0.1      | 240        | ClassicalTinyNN | 77.5%         | 1.5%         | 74.6%        | 78.9%        | 10   | 0.3382050123810768  | 0.0485162644413697    | 1.0877139499985788         | 0.009429031668696552  | 0.11041048243641853 | 67              | 1.1%          |
| fashion_mnist | 0.25     | 600        | AmplitudeQNN    | 79.1%         | 1.2%         | 76.4%        | 80.4%        | 10   | 0.400524000565211   | 0.011456914352215101  | 13.69427410999997          | 0.00497316881082952   | 0.10036275330930948 | 67              | 0.8%          |
| fashion_mnist | 0.25     | 600        | ClassicalTinyNN | 79.2%         | 0.8%         | 77.8%        | 80.9%        | 10   | 0.3857172900636991  | 0.012448441994224683  | 2.7208282500003405         | 0.008623685786733403  | 0.13429650329053403 | 67              | 0.6%          |
| fashion_mnist | 0.5      | 1200       | AmplitudeQNN    | 79.1%         | 0.7%         | 77.8%        | 80.4%        | 10   | 0.4268218330740929  | 0.009715567708637142  | 29.686589479999384         | 0.004359083587769419  | 0.08980057807639241 | 67              | 0.5%          |
| fashion_mnist | 0.5      | 1200       | ClassicalTinyNN | 80.5%         | 0.9%         | 79.1%        | 81.9%        | 10   | 0.4154131845235825  | 0.010660180242052638  | 5.65293359999996           | 0.0061383327469229695 | 0.11446530651301146 | 67              | 0.7%          |
| fashion_mnist | 1.0      | 2400       | AmplitudeQNN    | 80.0%         | 0.9%         | 77.9%        | 81.0%        | 10   | 0.435688517510891   | 0.009395755142752024  | 61.329696220001644         | 0.004982085851952434  | 0.08535439483821392 | 67              | 0.7%          |
| fashion_mnist | 1.0      | 2400       | ClassicalTinyNN | 80.0%         | 1.0%         | 77.6%        | 81.2%        | 10   | 0.42900859490036963 | 0.0031176210161573525 | 12.354550169999857         | 0.008967070456128568  | 0.11071737613528967 | 67              | 0.8%          |

## Interpretation

Descriptive mean differences per fraction are listed below. These are not significance statements; run `python run_analysis.py <output_dir>` for paired tests, effect sizes, and multiple-comparison correction.
- 100% training data: QNN - classical = -0.0 pp; difference within the combined 95% CIs (treat as noise here).
- 50% training data: QNN - classical = -1.3 pp; classical mean higher (confirm with the paired analysis).
- 25% training data: QNN - classical = -0.0 pp; difference within the combined 95% CIs (treat as noise here).
- 10% training data: QNN - classical = +0.8 pp; difference within the combined 95% CIs (treat as noise here).
- 5% training data: QNN - classical = +0.3 pp; difference within the combined 95% CIs (treat as noise here).

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

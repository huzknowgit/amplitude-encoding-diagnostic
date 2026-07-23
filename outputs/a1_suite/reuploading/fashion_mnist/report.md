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
- Parameter counts: `{"ClassicalTinyNN": 67, "ReuploadingQNN": 151}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss     | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean    | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | ------------------- | --------------------- | -------------------------- | --------------------- | ------------------- | --------------- | ------------- |
| fashion_mnist | 0.05     | 120        | ClassicalTinyNN | 75.8%         | 2.6%         | 70.6%        | 78.8%        | 10   | 0.2650477769225836  | 0.037737749082479004  | 0.6407362400001148         | 0.007149914390174672  | 0.08764971825294196 | 67              | 1.8%          |
| fashion_mnist | 0.05     | 120        | ReuploadingQNN  | 74.9%         | 1.5%         | 72.4%        | 77.2%        | 10   | 0.10088895307232937 | 0.03447683479312891   | 18.014583980001042         | 0.011222951952368021  | 0.19774136021733285 | 151             | 1.1%          |
| fashion_mnist | 0.1      | 240        | ClassicalTinyNN | 77.5%         | 1.5%         | 74.6%        | 78.9%        | 10   | 0.3382050123810768  | 0.0485162644413697    | 1.1911944100007532         | 0.009429031668696552  | 0.11041048243641853 | 67              | 1.1%          |
| fashion_mnist | 0.1      | 240        | ReuploadingQNN  | 74.2%         | 1.5%         | 72.4%        | 76.4%        | 10   | 0.17159551959484814 | 0.048778692430747034  | 28.34459066000054          | 0.010008903627749532  | 0.16993538215756415 | 151             | 1.1%          |
| fashion_mnist | 0.25     | 600        | ClassicalTinyNN | 79.2%         | 0.8%         | 77.8%        | 80.9%        | 10   | 0.3857172900636991  | 0.012448441994224683  | 2.9647557999996934         | 0.008623685786733403  | 0.13429650329053403 | 67              | 0.6%          |
| fashion_mnist | 0.25     | 600        | ReuploadingQNN  | 76.6%         | 1.9%         | 74.1%        | 79.1%        | 10   | 0.3015739749719699  | 0.02710854682367121   | 59.1995305099983           | 0.012486844277009367  | 0.21967984847724437 | 151             | 1.4%          |
| fashion_mnist | 0.5      | 1200       | ClassicalTinyNN | 80.5%         | 0.9%         | 79.1%        | 81.9%        | 10   | 0.4154131845235825  | 0.010660180242052638  | 5.863610490000428          | 0.0061383327469229695 | 0.11446530651301146 | 67              | 0.7%          |
| fashion_mnist | 0.5      | 1200       | ReuploadingQNN  | 77.4%         | 2.1%         | 72.6%        | 79.5%        | 10   | 0.37041376571853957 | 0.015415745211744453  | 111.59842942999967         | 0.008401087881065906  | 0.14178011305630206 | 151             | 1.5%          |
| fashion_mnist | 1.0      | 2400       | ClassicalTinyNN | 80.0%         | 1.0%         | 77.6%        | 81.2%        | 10   | 0.42900859490036963 | 0.0031176210161573525 | 12.285463750000053         | 0.008967070456128568  | 0.11071737613528967 | 67              | 0.8%          |
| fashion_mnist | 1.0      | 2400       | ReuploadingQNN  | 80.0%         | 1.1%         | 78.6%        | 81.9%        | 10   | 0.4044221252103647  | 0.006132071232396092  | 221.8752394600004          | 0.011183442280162126  | 0.1902026291936636  | 151             | 0.8%          |

## Interpretation

The run did not contain both model families, so no architecture comparison was computed.

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

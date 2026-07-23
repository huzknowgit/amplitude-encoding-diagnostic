# QNN vs Classical NN Data-Efficiency Report

## Research question

Does a small variational quantum neural network outperform, match, or underperform a small classical neural network in held-out accuracy as the available training data shrinks?

## Dataset choice

This run uses `Ionosphere` from `sklearn.datasets.fetch_openml(data_id=59)`, restricted to classes b vs g. The model input has 64 amplitude features, requiring 6 qubits. The same amplitude-normalized vectors are given to both models.

Diagnostics:

```json
{
  "dataset": "sklearn.datasets.fetch_openml(data_id=59)",
  "dataset_name": "ionosphere",
  "display_name": "Ionosphere",
  "classes": [
    "b",
    "g"
  ],
  "image_shape": null,
  "feature_count": 64,
  "original_feature_count": 34,
  "encoded_feature_count": 64,
  "qubits_for_amplitude_encoding": 6,
  "train_size": 263,
  "test_size": 88,
  "train_class_counts": {
    "b": 94,
    "g": 169
  },
  "test_class_counts": {
    "b": 32,
    "g": 56
  },
  "preprocessing": [
    "standardize_train_split_only",
    "zero_pad_to_64"
  ],
  "pre_amplitude_feature_range_train": [
    -3.3154730796813965,
    2.1747090816497803
  ],
  "amplitude_norm_range_train": [
    0.9999998807907104,
    1.0000001192092896
  ],
  "amplitude_norm_range_test": [
    0.9999999403953552,
    1.0000001192092896
  ]
}
```

## Models and fairness controls

- `AmplitudeQNN`: 6-qubit amplitude-encoded statevector simulator, 5 RY/RZ variational layers, ring CNOT entanglement, and a trainable linear readout over per-qubit Z expectations.
- `ClassicalTinyNN`: 64 -> 1 -> 1 tanh neural network.
- Parameter counts: `{"ClassicalTinyNN": 67, "ReuploadingQNN": 79}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset    | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss      | std_final_loss       | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ---------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | -------------------- | -------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| ionosphere | 0.05     | 13         | ClassicalTinyNN | 78.2%         | 6.4%         | 67.0%        | 87.5%        | 10   | 0.08120650537312031  | 0.01910902531233814  | 0.12780291000017313        | 0.00829696490545757  | 0.09597017653286458 | 67              | 4.6%          |
| ionosphere | 0.05     | 13         | ReuploadingQNN  | 78.6%         | 5.7%         | 69.3%        | 87.5%        | 10   | 0.01911364505067468  | 0.009943958420830757 | 1.587945700000637          | 0.008106441423296928 | 0.06794878430664539 | 79              | 4.1%          |
| ionosphere | 0.1      | 26         | ClassicalTinyNN | 81.4%         | 4.1%         | 72.7%        | 86.4%        | 10   | 0.06113616573409392  | 0.05906230802423302  | 0.23489638999999443        | 0.008500494598411023 | 0.14954878576099873 | 67              | 2.9%          |
| ionosphere | 0.1      | 26         | ReuploadingQNN  | 82.2%         | 4.0%         | 76.1%        | 88.6%        | 10   | 0.036037539081791276 | 0.019238904919479282 | 2.622777529999803          | 0.010633388860151171 | 0.08404535874724388 | 79              | 2.9%          |
| ionosphere | 0.25     | 66         | ClassicalTinyNN | 86.9%         | 2.7%         | 80.7%        | 89.8%        | 10   | 0.04133863594721664  | 0.047690572421865265 | 0.5223535200002516         | 0.010795082175172865 | 0.1555381864309311  | 67              | 1.9%          |
| ionosphere | 0.25     | 66         | ReuploadingQNN  | 87.3%         | 3.5%         | 80.7%        | 92.0%        | 10   | 0.05268274410768892  | 0.036765370209278336 | 5.268055979999554          | 0.01253372016362846  | 0.10436834245920182 | 79              | 2.5%          |
| ionosphere | 0.5      | 131        | ClassicalTinyNN | 90.3%         | 2.6%         | 86.4%        | 93.2%        | 10   | 0.04335097242528857  | 0.02655861324660631  | 0.9382399999998597         | 0.00790454396046698  | 0.10949854962527752 | 67              | 1.9%          |
| ionosphere | 0.5      | 131        | ReuploadingQNN  | 91.0%         | 2.0%         | 88.6%        | 94.3%        | 10   | 0.07319025115975542  | 0.041346552091972785 | 9.114682349998839          | 0.009532764460891486 | 0.08256475254893303 | 79              | 1.5%          |
| ionosphere | 1.0      | 263        | ClassicalTinyNN | 91.2%         | 0.5%         | 90.9%        | 92.0%        | 10   | 0.09025988452873077  | 0.003224668215880593 | 1.7302299100003438         | 0.01021182481199503  | 0.15599586106836796 | 67              | 0.4%          |
| ionosphere | 1.0      | 263        | ReuploadingQNN  | 91.9%         | 1.9%         | 89.8%        | 95.5%        | 10   | 0.07148607504118532  | 0.007712481515214391 | 17.4241335600007           | 0.01427426552399993  | 0.1244533509016037  | 79              | 1.4%          |

## Interpretation

The run did not contain both model families, so no architecture comparison was computed.

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

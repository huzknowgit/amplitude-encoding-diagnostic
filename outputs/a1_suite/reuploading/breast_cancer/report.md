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
- Parameter counts: `{"ClassicalTinyNN": 69, "ReuploadingQNN": 66}` (matching is exact for 64-dimensional inputs and approximate otherwise; the residual is reported here rather than hidden).
- Both models use BCE-with-logits loss, Adam, the same learning rate, the same epoch count, the same fixed held-out test set, and the same stratified subset for each seed/fraction condition.
- Preprocessing note: where standardization applies, scaler statistics are fit on the full training split (not the subset) so the input representation is constant across fraction conditions; this applies identically to both models. See docs/AUDIT.md item 7.
- QNN gradients are exact PyTorch autograd gradients through the local statevector simulator. The run records initial gradient magnitudes to catch vanishing, exploding, or disconnected-parameter behavior.


## Results

![Accuracy vs training fraction](accuracy_vs_training_fraction.png)

| dataset       | fraction | train_size | model           | mean_accuracy | std_accuracy | min_accuracy | max_accuracy | runs | mean_final_loss      | std_final_loss        | mean_training_time_seconds | mean_grad_abs_mean   | mean_grad_abs_max   | parameter_count | ci95_accuracy |
| ------------- | -------- | ---------- | --------------- | ------------- | ------------ | ------------ | ------------ | ---- | -------------------- | --------------------- | -------------------------- | -------------------- | ------------------- | --------------- | ------------- |
| breast_cancer | 0.05     | 21         | ClassicalTinyNN | 96.9%         | 2.5%         | 90.9%        | 99.3%        | 10   | 0.011266880203038454 | 0.003523109549542677  | 0.1799539099996764         | 0.013402393879368901 | 0.12957185320556164 | 69              | 1.8%          |
| breast_cancer | 0.05     | 21         | ReuploadingQNN  | 90.3%         | 4.0%         | 82.5%        | 94.4%        | 10   | 0.02243098578016673  | 0.011009919306268741  | 1.1719799600003171         | 0.012320557842031121 | 0.08970497623085975 | 66              | 2.9%          |
| breast_cancer | 0.1      | 43         | ClassicalTinyNN | 97.1%         | 1.9%         | 93.7%        | 100.0%       | 10   | 0.006685187004853127 | 0.0013826634222292254 | 0.2591790599999513         | 0.014521509688347579 | 0.15592733435332776 | 69              | 1.4%          |
| breast_cancer | 0.1      | 43         | ReuploadingQNN  | 92.5%         | 2.8%         | 88.1%        | 95.8%        | 10   | 0.021643906727779744 | 0.015888582392380612  | 1.728139829999418          | 0.013236092869192362 | 0.10994634553790092 | 66              | 2.0%          |
| breast_cancer | 0.25     | 107        | ClassicalTinyNN | 98.0%         | 1.6%         | 95.1%        | 99.3%        | 10   | 0.010888495623290747 | 0.017036462899258305  | 0.5737412000002223         | 0.014827366592362523 | 0.15992808286100627 | 69              | 1.1%          |
| breast_cancer | 0.25     | 107        | ReuploadingQNN  | 95.0%         | 1.9%         | 93.0%        | 98.6%        | 10   | 0.0355354454349857   | 0.01637475962364531   | 3.616471950000414          | 0.014354405552148819 | 0.1093964621424675  | 66              | 1.4%          |
| breast_cancer | 0.5      | 214        | ClassicalTinyNN | 98.8%         | 0.9%         | 97.2%        | 100.0%       | 10   | 0.009691265534550261 | 0.013749804185538261  | 1.1168843500006915         | 0.013257404370233417 | 0.11270042676478624 | 69              | 0.6%          |
| breast_cancer | 0.5      | 214        | ReuploadingQNN  | 96.1%         | 1.8%         | 93.0%        | 97.9%        | 10   | 0.04014047487360364  | 0.014930685264400998  | 7.060284859999956          | 0.014978693798184395 | 0.12074038460850715 | 66              | 1.3%          |
| breast_cancer | 1.0      | 426        | ClassicalTinyNN | 99.3%         | 0.0%         | 99.3%        | 99.3%        | 10   | 0.01680201535371606  | 0.004674208235196865  | 2.171751220000078          | 0.015869809268042444 | 0.20525099001824856 | 69              | 0.0%          |
| breast_cancer | 1.0      | 426        | ReuploadingQNN  | 97.5%         | 1.8%         | 93.7%        | 99.3%        | 10   | 0.0692827335540249   | 0.0092050854403592    | 13.471306599999298         | 0.017307840287685394 | 0.14244140610098838 | 66              | 1.3%          |

## Interpretation

The run did not contain both model families, so no architecture comparison was computed.

## What to check next

- Run `python run_analysis.py <output_dir>` for paired statistics and publication figures.
- If the QNN underperforms, inspect `results.csv` for gradient diagnostics before tuning blindly.
- Try alternative digit pairs or 3-class extensions only after preserving this paired, fixed-test-set design.
- If moving to hardware later, keep this simulator run as the baseline and rerun only a small confirmatory subset on IBM Quantum hardware.

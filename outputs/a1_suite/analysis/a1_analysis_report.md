# A1 Diagnostic-Outcome Analysis

The pre-training diagnostic T (class-mean trace distance of the encoded
states; cos(class means) as its sign proxy) is tested as a predictor of
amplitude-QNN failure, and remedies are A/B-tested for selective recovery.
The accuracy gap is classical minus QNN (positive = QNN underperforms).
Recovery is remedy minus baseline QNN (positive = the remedy helped).
All p-values are Holm-corrected across fractions within each dataset; with
~10 seeds the tests have limited power, so absence of significance is not
evidence of equivalence.

## Diagnostic-outcome correlation

- Pearson r = -0.400 (p = 0.0473)
- Spearman rho = 0.020 (p = 0.926)
- n = 25 (dataset x fraction) points

## Accuracy gap by dataset

- breast_cancer: mean gap +28.0 pp (range +20.9 to +39.0 pp over fractions)
- digits: mean gap +0.7 pp (range -0.1 to +1.3 pp over fractions)
- fashion_mnist: mean gap +0.1 pp (range -0.8 to +1.3 pp over fractions)
- heart: mean gap +15.9 pp (range +13.5 to +22.6 pp over fractions)
- ionosphere: mean gap +1.0 pp (range +0.2 to +1.4 pp over fractions)

## Remedy: bias_pad

8 of 25 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05 for recovery. Per-dataset mean recovery:

- breast_cancer: +22.7 pp mean recovery over fractions
- digits: -0.2 pp mean recovery over fractions
- fashion_mnist: +0.2 pp mean recovery over fractions
- heart: +10.9 pp mean recovery over fractions
- ionosphere: +1.1 pp mean recovery over fractions

## Remedy: positive_orthant

15 of 25 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05 for recovery. Per-dataset mean recovery:

- breast_cancer: +23.4 pp mean recovery over fractions
- digits: -0.2 pp mean recovery over fractions
- fashion_mnist: -0.0 pp mean recovery over fractions
- heart: +14.7 pp mean recovery over fractions
- ionosphere: -6.1 pp mean recovery over fractions

## Remedy: reuploading

15 of 25 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05 for recovery. Per-dataset mean recovery:

- breast_cancer: +24.2 pp mean recovery over fractions
- digits: -1.9 pp mean recovery over fractions
- fashion_mnist: -1.9 pp mean recovery over fractions
- heart: +11.5 pp mean recovery over fractions
- ionosphere: +1.6 pp mean recovery over fractions

## Selective recovery (flagged vs. unflagged)

A dataset is flagged when cos(class means) < the failure threshold.
The interaction (flagged minus unflagged recovery) is the
mechanism-confirming quantity: remedies should help where T flags failure.

- bias_pad: flagged +16.8 pp vs. unflagged +0.4 pp; interaction +16.4 pp (95% CI [+12.4, +20.6] pp)
- positive_orthant: flagged +19.1 pp vs. unflagged -2.1 pp; interaction +21.2 pp (95% CI [+17.7, +25.0] pp)
- reuploading: flagged +17.9 pp vs. unflagged -0.7 pp; interaction +18.6 pp (95% CI [+14.0, +23.5] pp)

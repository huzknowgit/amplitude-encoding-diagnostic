# Statistical Analysis

All differences are QNN minus classical (positive favors the quantum model).
The design is paired (identical subsets, seeds, and procedure for both models),
so paired tests on per-seed accuracy differences are used. p-values are
Holm-Bonferroni corrected across the fractions within each dataset. With 10
seeds the tests have limited power; absence of significance is not evidence of
equivalence.

## fashion_mnist

- fraction 100%: mean difference -0.0 pp (bootstrap 95% CI [-0.9, +0.8] pp, d_z = -0.02) - not statistically significant after Holm correction.
- fraction 50%: mean difference -1.3 pp (bootstrap 95% CI [-2.2, -0.6] pp, d_z = -0.98) - not statistically significant after Holm correction.
- fraction 25%: mean difference -0.0 pp (bootstrap 95% CI [-0.9, +0.7] pp, d_z = -0.04) - not statistically significant after Holm correction.
- fraction 10%: mean difference +0.8 pp (bootstrap 95% CI [-0.1, +2.0] pp, d_z = +0.45) - not statistically significant after Holm correction.
- fraction 5%: mean difference +0.3 pp (bootstrap 95% CI [-0.4, +1.1] pp, d_z = +0.24) - not statistically significant after Holm correction.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.856 +- 0.018
- ClassicalTinyNN: 0.851 +- 0.020

## Overall

0 of 5 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05. Conditions not listed as significant should be described as 'no detectable difference at this sample size', not as ties.
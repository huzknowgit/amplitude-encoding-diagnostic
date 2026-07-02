# Statistical Analysis

All differences are QNN minus classical (positive favors the quantum model).
The design is paired (identical subsets, seeds, and procedure for both models),
so paired tests on per-seed accuracy differences are used. p-values are
Holm-Bonferroni corrected across the fractions within each dataset. With 10
seeds the tests have limited power; absence of significance is not evidence of
equivalence.

## ionosphere

- fraction 100%: mean difference -0.2 pp (bootstrap 95% CI [-1.4, +0.7] pp, d_z = -0.13) - not statistically significant after Holm correction.
- fraction 50%: mean difference -1.4 pp (bootstrap 95% CI [-3.5, +0.9] pp, d_z = -0.36) - not statistically significant after Holm correction.
- fraction 25%: mean difference -1.2 pp (bootstrap 95% CI [-4.3, +1.8] pp, d_z = -0.24) - not statistically significant after Holm correction.
- fraction 10%: mean difference -1.1 pp (bootstrap 95% CI [-4.3, +1.8] pp, d_z = -0.22) - not statistically significant after Holm correction.
- fraction 5%: mean difference -1.1 pp (bootstrap 95% CI [-5.3, +3.2] pp, d_z = -0.15) - not statistically significant after Holm correction.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.932 +- 0.042
- ClassicalTinyNN: 0.886 +- 0.051

## Overall

0 of 5 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05. Conditions not listed as significant should be described as 'no detectable difference at this sample size', not as ties.
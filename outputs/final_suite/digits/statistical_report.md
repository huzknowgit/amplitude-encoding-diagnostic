# Statistical Analysis

All differences are QNN minus classical (positive favors the quantum model).
The design is paired (identical subsets, seeds, and procedure for both models),
so paired tests on per-seed accuracy differences are used. p-values are
Holm-Bonferroni corrected across the fractions within each dataset. With 10
seeds the tests have limited power; absence of significance is not evidence of
equivalence.

## digits

- fraction 100%: mean difference +0.1 pp (bootstrap 95% CI [-0.9, +1.0] pp, d_z = +0.07) - not statistically significant after Holm correction.
- fraction 50%: mean difference -0.6 pp (bootstrap 95% CI [-1.4, +0.3] pp, d_z = -0.37) - not statistically significant after Holm correction.
- fraction 25%: mean difference -1.0 pp (bootstrap 95% CI [-2.2, +0.2] pp, d_z = -0.49) - not statistically significant after Holm correction.
- fraction 10%: mean difference -0.8 pp (bootstrap 95% CI [-1.3, -0.2] pp, d_z = -0.85) - not statistically significant after Holm correction.
- fraction 5%: mean difference -1.3 pp (bootstrap 95% CI [-2.9, +0.2] pp, d_z = -0.50) - not statistically significant after Holm correction.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.995 +- 0.008
- ClassicalTinyNN: 0.996 +- 0.006

## Overall

0 of 5 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05. Conditions not listed as significant should be described as 'no detectable difference at this sample size', not as ties.
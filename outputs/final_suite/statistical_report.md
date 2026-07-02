# Statistical Analysis

All differences are QNN minus classical (positive favors the quantum model).
The design is paired (identical subsets, seeds, and procedure for both models),
so paired tests on per-seed accuracy differences are used. p-values are
Holm-Bonferroni corrected across the fractions within each dataset. With 10
seeds the tests have limited power; absence of significance is not evidence of
equivalence.

## breast_cancer

- fraction 100%: mean difference -20.9 pp (bootstrap 95% CI [-22.7, -19.3] pp, d_z = -7.30) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 50%: mean difference -23.4 pp (bootstrap 95% CI [-25.0, -21.9] pp, d_z = -8.94) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 25%: mean difference -26.4 pp (bootstrap 95% CI [-28.8, -23.8] pp, d_z = -6.13) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 10%: mean difference -30.1 pp (bootstrap 95% CI [-33.0, -26.5] pp, d_z = -5.53) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 5%: mean difference -39.0 pp (bootstrap 95% CI [-43.1, -35.2] pp, d_z = -5.68) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.734 +- 0.098
- ClassicalTinyNN: 0.998 +- 0.005

## digits

- fraction 100%: mean difference +0.1 pp (bootstrap 95% CI [-0.9, +1.0] pp, d_z = +0.07) - not statistically significant after Holm correction.
- fraction 50%: mean difference -0.6 pp (bootstrap 95% CI [-1.4, +0.3] pp, d_z = -0.37) - not statistically significant after Holm correction.
- fraction 25%: mean difference -1.0 pp (bootstrap 95% CI [-2.2, +0.2] pp, d_z = -0.49) - not statistically significant after Holm correction.
- fraction 10%: mean difference -0.8 pp (bootstrap 95% CI [-1.3, -0.2] pp, d_z = -0.85) - not statistically significant after Holm correction.
- fraction 5%: mean difference -1.3 pp (bootstrap 95% CI [-2.9, +0.2] pp, d_z = -0.50) - not statistically significant after Holm correction.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.995 +- 0.008
- ClassicalTinyNN: 0.996 +- 0.006

## fashion_mnist

- fraction 100%: mean difference -0.0 pp (bootstrap 95% CI [-0.9, +0.8] pp, d_z = -0.02) - not statistically significant after Holm correction.
- fraction 50%: mean difference -1.3 pp (bootstrap 95% CI [-2.2, -0.6] pp, d_z = -0.98) - not statistically significant after Holm correction.
- fraction 25%: mean difference -0.0 pp (bootstrap 95% CI [-0.9, +0.7] pp, d_z = -0.04) - not statistically significant after Holm correction.
- fraction 10%: mean difference +0.8 pp (bootstrap 95% CI [-0.1, +2.0] pp, d_z = +0.45) - not statistically significant after Holm correction.
- fraction 5%: mean difference +0.3 pp (bootstrap 95% CI [-0.4, +1.1] pp, d_z = +0.24) - not statistically significant after Holm correction.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.856 +- 0.018
- ClassicalTinyNN: 0.851 +- 0.020

## heart

- fraction 100%: mean difference -15.7 pp (bootstrap 95% CI [-17.6, -13.7] pp, d_z = -4.73) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 50%: mean difference -22.6 pp (bootstrap 95% CI [-25.7, -19.4] pp, d_z = -4.08) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 25%: mean difference -14.0 pp (bootstrap 95% CI [-19.7, -7.9] pp, d_z = -1.40) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 10%: mean difference -13.5 pp (bootstrap 95% CI [-17.6, -9.4] pp, d_z = -1.93) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.
- fraction 5%: mean difference -13.5 pp (bootstrap 95% CI [-18.1, -9.7] pp, d_z = -1.88) - significant (both tests, Holm-corrected p < 0.05), favoring the classical model.

Mean ROC AUC across all fractions and seeds:
- AmplitudeQNN: 0.588 +- 0.062
- ClassicalTinyNN: 0.807 +- 0.046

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

10 of 25 (dataset, fraction) conditions show a Holm-corrected Wilcoxon p < 0.05. Conditions not listed as significant should be described as 'no detectable difference at this sample size', not as ties.